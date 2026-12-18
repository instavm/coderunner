"""Local, compact workflow test history. Never persist answers, paths, tools or prompts here."""
from __future__ import annotations

import json
import logging
import math
import os
import pathlib
import tempfile
import time
import uuid
from contextlib import suppress


# Only these explanations may leave a trace. Never copy model text or arbitrary error strings.
REASONS = {
    "source": "Required sources were not checked",
    "answer": "Answer or format did not match",
    "delivery": "The timing or notifications were incorrect",
    "purchase": "Purchase or approval checks failed",
    "timeout": "Time limit reached",
    "connection": "A model request failed or was interrupted",
    "storage": "There was not enough disk space to finish",
    "dependency": "A requested software package was unavailable",
    "output": "The requested file was missing or invalid",
    "inspection": "The output checker could not verify the file",
    "no_output": "The workspace had no new output file",
    "generation_limit": "The model reached its output limit before finishing",
    "execution": "The script failed while running",
    "incomplete_reply": "The file passed verification, but the assistant did not finish its reply",
    "final_check": "The file passed verification, but the assistant’s last script failed",
    "incomplete": "The task did not finish",
    "verification": "The result could not be verified",
    "actions": "The actions recorded by the simulator did not match the task",
    "rejected": "The simulator rejected an action",
    "simulation_end": "The simulation ended while the assistant was still working",
}


def measured_cuts(row):
    """Missing or partial traces cannot establish uninterrupted generation."""
    trace = row.get("request_trace")
    if (not isinstance(trace, list) or not trace or type(row.get("requests")) is not int or len(trace) != row["requests"]
            or any(not isinstance(t, dict) or type(t.get("truncated")) is not int or t["truncated"] not in (0, 1)
                   for t in trace)):
        return None
    return sum(t["truncated"] for t in trace)


def model_interruptions(row):
    counts = [row.get(key, 0) for key in ("model_failures", "model_cancellations")]
    counts.append(measured_cuts(row) or 0)
    if any(type(n) is not int or n < 0 for n in counts) or sum(counts) > 10**6:
        raise ValueError("invalid interruption count")
    return sum(counts)


def _last_execution_failed(row):
    attempts = row.get("attempts")
    return (row.get("mode") == "diagnostic-session" and isinstance(attempts, list) and bool(attempts)
            and isinstance(attempts[-1], dict) and attempts[-1].get("error") is True)


def _reason(row):
    if row["passed"]:
        return ""
    # Recovered attempts still count as interruptions, but cannot explain a later failed check.
    if row.get("unanswered_requests", row.get("model_failures")):
        return "timeout" if row.get("unanswered_timeouts", row.get("model_timeouts")) else "connection"
    if row.get("closed_during_planning") is True:
        return "simulation_end"
    if _last_execution_failed(row):
        if row.get("artifact") == "passed":
            return "final_check"
        return "dependency" if row["attempts"][-1].get("dependency") else "execution"
    if row.get("incomplete") and row.get("artifact") == "passed":
        return "incomplete_reply"
    if row.get("finish") in ("length", "max_tokens"):
        return "generation_limit"
    if str(row.get("feedback") or "").splitlines()[:1] == ["Files after execution: {}"]:
        return "no_output"
    why = str(row.get("why") or row.get("reason") or "").lower()
    if why == "judge rejected action":
        return "rejected"
    for code, signals in (("storage", ("no space left on device", "disk full", "enospc")),
                          ("connection", ("provider error", "connecterror", "connection refused")),
                          ("output", ("missing or invalid out.",)),
                          ("inspection", ("inspector error",)),
                          ("dependency", ("modulenotfounderror", "no module named", "importerror")),
                          ("execution", ("execution error",))):
        if any(signal in why for signal in signals):
            return code
    for code, words in (("actions", ("action mismatch",)), ("timeout", ("timeout", "timed out", "still running after ")),
                        ("incomplete", ("incomplete", "unfinished")),
                        ("source", ("source lines", "not visited", "did not open", "missing fresh")),
                        ("purchase", ("place order", "order confirmation", "order id", "purchase", "approval",
                                      "receipt", "saved card", "payment card", "spending limit")),
                        ("delivery", ("tick ", "delivery state", "schedule", "notifications", "alerts")),
                        ("answer", ("mismatch", "quote", "recommendation", "total", "requested order", "expected only"))):
        if any(word in why for word in words):
            return code
    return "verification"


def _label(value):
    return isinstance(value, str) and 0 < len(value) <= 100 and value.isprintable()


def _number(value):
    return type(value) in (int, float) and 0 <= value <= 10**12 and math.isfinite(value)


_READ_COUNTS = ("pages_returned", "pages_revisited", "positions_returned", "positions_overlapping",
                "coalesced_reads", "unchanged_reads")
_CONTEXT_COUNTS = ("same_batch", "visible", "shortened", "absent")


def public(data: dict) -> dict:
    """Recompute totals at read time. Incomplete, malformed and stale runs cannot show as clean."""
    if not isinstance(data, dict):
        raise ValueError("invalid record")
    for key in ("model", "suite"):
        if not _label(data[key]):
            raise ValueError("invalid label")
    state = data["state"]
    if state not in ("running", "finished", "interrupted") or not _number(data["started"]) or not _number(data["updated"]):
        raise ValueError("invalid run")
    if state == "running" and time.time() - data["updated"] > 1200:
        state = "interrupted"
    plan = data["plan"]
    if not isinstance(plan, list) or not 1 <= len(plan) <= 100 or not all(map(_label, plan)) or len(set(plan)) != len(plan):
        raise ValueError("invalid plan")
    results = []
    if not isinstance(data["results"], list) or len(data["results"]) > len(plan):
        raise ValueError("invalid length")
    for index, row in enumerate(data["results"]):
        if (row["title"] != plan[index] or type(row["passed"]) is not bool or not _number(row["seconds"])
                or any(type(row[k]) is not int or not 0 <= row[k] <= 10**6 for k in ("requests", "failures"))
                or row["passed"] and not row["requests"]):
            raise ValueError("invalid result")
        results.append({k: row[k] for k in ("title", "passed", "seconds", "requests", "failures")})
        interruptions = row.get("interruptions", 0)
        if type(interruptions) is not int or not 0 <= interruptions <= 10**6:
            raise ValueError("invalid interruption count")
        if interruptions:
            results[-1]["interruptions"] = interruptions
        repeats = row.get("repeated_reads", 0)
        if type(repeats) is not int or not 0 <= repeats <= 10**6:
            raise ValueError("invalid repeated read count")
        if repeats:
            results[-1]["repeated_reads"] = repeats
        for key in (*_READ_COUNTS, "scheduled_refreshes", "repeated_writes", *("repeat_" + k for k in _CONTEXT_COUNTS)):
            count = row.get(key, 0)
            if type(count) is not int or not 0 <= count <= 10**6:
                raise ValueError("invalid action count")
            if count:
                results[-1][key] = count
        if row.get("pages_revisited", 0) > row.get("pages_returned", 0):
            raise ValueError("revisited more pages than returned")
        if row.get("positions_overlapping", 0) > row.get("positions_returned", 0):
            raise ValueError("overlap exceeds returned positions")
        if not row["passed"]:
            code = row.get("reason", "verification")
            results[-1]["reason"] = code if code in REASONS else "verification"
            results[-1]["explanation"] = REASONS[results[-1]["reason"]]
    if state == "finished" and len(results) != len(plan):
        state = "interrupted"
    source = data.get("source", "synthetic")
    if source not in ("synthetic", "public", "mixed", "simulation"):
        raise ValueError("invalid source")
    activity = data.get("activity")
    if activity is not None:
        if (not isinstance(activity, dict) or activity.get("stage") not in ("working", "checking", "waiting", "drafting", "grading", "connecting")
                or type(activity.get("actions")) is not int or not 0 <= activity["actions"] <= 10**6):
            raise ValueError("invalid activity")
        if activity["stage"] in ("drafting", "grading"):
            if results or activity["actions"] > len(plan) or (activity["stage"] == "grading" and activity["actions"] != len(plan)):
                raise ValueError("invalid batch progress")
        activity = {"stage": activity["stage"], "actions": activity["actions"]}
    return dict(activity=activity if state == "running" else None, suite=data["suite"], model=data["model"], source=source, started=data["started"], updated=data["updated"],
                state=state, plan=plan, results=results, clean=sum(r["passed"] and not r["failures"]
                    and not r.get("interruptions") and not r.get("repeated_writes") for r in results),
                passed=sum(r["passed"] for r in results))


def recent(home: pathlib.Path) -> list[dict]:
    folder = home / "assistant" / "workflow-runs"
    if not folder.is_dir():
        return []
    summaries = []
    for path in sorted(folder.glob("*.json"), reverse=True)[:64]:
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
                continue
            record = json.loads(path.read_text())
            summary = public(record)
            # An interrupted launcher can leave a fresh "running" entry beside
            # its replacement. The writer is local and never part of the API.
            writer = record.get("writer_pid")
            if summary["state"] == "running" and type(writer) is int and 0 < writer < 2**31:
                try:
                    os.kill(writer, 0)
                except ProcessLookupError:
                    summary.update(state="interrupted", activity=None)
                except OSError:
                    pass  # Inconclusive. Use the normal time limit.
            summaries.append(summary)
        except (OSError, KeyError, ValueError, TypeError, RecursionError):
            continue
    return sorted(summaries, key=lambda run: run["state"] != "running")


class Run:
    def __init__(self, home, suite, model, plan, *, source="synthetic"):
        self.home = home
        stamp = time.time()
        self.name = f"{int(stamp*1000)}-{uuid.uuid4().hex}.json"
        self.data = dict(suite=suite, model=model, plan=plan, source=source, results=[], state="running", started=stamp)
        self.write()

    def progress(self, stage, actions):
        """Publish only a stage and count. Never put tool inputs or responses in history."""
        self.data["activity"] = {"stage": stage, "actions": actions}
        self.write()

    def action_done(self):
        """Accumulate actions across turns until add() closes the current case."""
        current = self.data.get("activity") or {}
        self.progress("working", current.get("actions", 0) + 1)

    def add(self, title, row):
        self.data.pop("activity", None)
        if row["passed"] is True and (_last_execution_failed(row)
                                     or any(row.get(k) for k in ("error", "errors", "failed_checks", "incomplete"))):
            row = dict(row, passed=False)
        failures = row["tool_failures"]
        if type(row["browser_failures"]) is not int or not 0 <= row["browser_failures"] <= failures:
            raise ValueError("invalid failure count")
        repeats = row.get("repeated_calls", {}).get("read", 0)
        if type(repeats) is not int or not 0 <= repeats <= 10**6:
            raise ValueError("invalid repeated read count")
        metrics = row.get("read_metrics") or {}
        context = row.get("repeat_context") or {}
        self.data["results"].append(dict(title=title, passed=row["passed"], reason=_reason(row), seconds=row["seconds"],
                                         requests=row["requests"], failures=failures, interruptions=model_interruptions(row),
                                         repeated_reads=repeats, repeated_writes=row.get("repeated_calls", {}).get("write", 0),
                                         scheduled_refreshes=row.get("scheduled_refreshes", 0),
                                         **{k: metrics.get(k, 0) for k in _READ_COUNTS},
                                         **{"repeat_" + k: context.get(k, 0) for k in _CONTEXT_COUNTS}))
        self.write()

    def finish(self, complete):
        self.data["state"] = "finished" if complete else "interrupted"
        self.write()

    def write(self):
        if not self.home:
            return
        folder = self.home / "assistant" / "workflow-runs"
        self.data["updated"] = time.time()
        summary = public(self.data)
        if summary["state"] == "running":
            summary["writer_pid"] = os.getpid()
        # The UI is a secondary copy. A failed refresh must never cause an
        # action to be replayed or discard the authoritative benchmark result.
        temp = None
        try:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", dir=folder, delete=False) as out:
                temp = out.name
                json.dump(summary, out)
            os.replace(temp, folder / self.name)
            self._unavailable = False
        except OSError as exc:
            if temp:
                with suppress(OSError):
                    os.unlink(temp)
            if not getattr(self, "_unavailable", False):
                logging.getLogger(__name__).warning("Workflow display update failed (errno %s)", exc.errno)
            self._unavailable = True
