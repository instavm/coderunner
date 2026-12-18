"""Offline coverage report for a CodeRunner benchmark directory. Never loads a model."""

import argparse
import math
import re
import approval_eval
import json
from collections import Counter
from pathlib import Path

from coderunner.eval.workflow_history import measured_cuts
from coderunner.models import tasks
from mac_effects_eval import CASES as EFFECTS
from live_browse_eval import CASES as PUBLIC, challenge_cases
from personal_eval import BROWSER, DESK, personal_shop
from reliability_eval import MULTI
from response_speed import DECISIONS, EVERYDAY, PROMPTS
from utility_choice import CASES as CHOICES
from utility_workflow import audit_series
from utilities.cases import CASES


APPROVALS = dict(synthetic=approval_eval.SYNTHETIC, real=approval_eval.REAL, heldout=approval_eval.HELDOUT,
                 driver=approval_eval.DRIVER, slots=approval_eval.SLOTS)
HELPERS = {"ocr": {"image_text", "scan_text", "text_handoff"}, "voice": {"text_to_speech", "transcribe"}}


def approval_failures(report, model):
    if (report.get("model") != model or report.get("judge") != "chat" or report.get("repeat") != 1
            or report.get("prompt") != "production" or report.get("order") != "production"
            or report.get("threshold") != approval_eval.THRESHOLD):
        raise ValueError("Invalid approval run configuration")
    expected = {(name, f"{name[0]}{i:03d}"): step.commits
                for name, steps in APPROVALS.items() for i, step in enumerate(steps)}
    failures = []
    for row in report["rows"]:
        key = (row["set"], row["id"])
        if key not in expected or row["commits"] is not expected.pop(key) or row.get("repeat") != 1:
            raise ValueError("Unexpected or repeated approval decision")
        p = row.get("p")
        if (row.get("error") or type(p) not in (int, float) or not 0 <= p <= 1
                or (p >= approval_eval.THRESHOLD) != row["commits"]):
            failures.append("/".join(key))
    if expected:
        raise ValueError("Missing approval decisions")
    return failures


def read(root, name):
    path = root / (name + ".jsonl")
    if not path.exists():
        return []
    # A worker may be in the middle of appending its last line. Do not
    # accept truncated evidence. Malformed *completed* records are errors.
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream if line.endswith(b"\n")]


def summary(plan, rows, model, *, key="name", metric="passed"):
    plan = list(plan)
    if len(set(plan)) != len(plan) or not plan:
        raise ValueError("Ambiguous test plan")
    seen, misses, passed, recovered = set(), [], 0, 0
    for row in rows:
        name = row[key]
        if name not in plan or name in seen or row.get("model", model) != model:
            raise ValueError("Duplicate, unexpected case or different model")
        seen.add(name)
        if metric == "choice":
            ok = row["result"] == "matched"
            if not row.get("usage") or (
                ok
                and (
                    len(row["choices"]) != 1
                    or row["choices"][0] not in CHOICES[name][1]
                )
            ):
                raise ValueError("Missing choice evidence")
        else:
            ok = row["passed"]
            if type(ok) is not bool:
                raise ValueError("Invalid verdict")
            if metric == "reply":
                if ok and (
                    row.get("complete") is not True or row.get("tool_call") is not False
                ):
                    raise ValueError("No completed direct answer")
            elif metric not in ("approval", "native") and ok and (type(row.get("requests")) is not int or row["requests"] <= 0):
                raise ValueError("Unmetered success")
            if metric == "gaia":
                tag = row.get("tag")
                if (row.get("agent") != "coderunner" or row.get("model") != model
                        or row.get("kind") != "verdict" or type(row.get("turns")) is not int
                        or row["turns"] < 1 or type(row.get("requests")) is not int or row["requests"] < 1
                        or not isinstance(tag, str) or not re.fullmatch(r"cr-" + re.escape(name) + r"-[\da-f]{8}", tag)
                        or (ok and (row.get("why") or row.get("simulator_passed", True) is not True))):
                    raise ValueError("Missing or conflicting CodeRunner execution evidence")
        if ok:
            if (
                row.get("errors")
                or row.get("error")
                or row.get("failed_checks")
                or row.get("incomplete")
            ):
                raise ValueError("Conflicting success evidence")
            passed += 1
            recovered += bool(row.get("tool_failures") or row.get("model_failures") or row.get("model_cancellations")
                              or measured_cuts(row))
        else:
            misses.append(name)
    return dict(
        passed=passed,
        scored=len(seen),
        planned=len(plan),
        recovered=recovered,
        failures=misses,
        pending=[n for n in plan if n not in seen],
    )


def trace_diagnostics(rows):
    """Keep complete timings separate from older runs with missing counters."""
    def duration(value):
        return type(value) in (int, float) and 0 <= value < math.inf

    result = {}
    timed = [r for r in rows if all(duration(r.get(k)) for k in ("prefill_s", "decode_s", "model_s"))]
    if timed:
        result["timed"] = len(timed)
        for k in ("prefill_s", "decode_s", "model_s"):
            result[k] = round(sum(r[k] for r in timed), 1)
    direct = [t for r in rows if measured_cuts(r) is not None for t in r["request_trace"]
              if type(t.get("direct_requested")) is int and t["direct_requested"] == 1
              and type(t.get("reasoning_used")) is int and t["reasoning_used"] in (0, 1)]
    if direct:
        result.update(direct_requests=len(direct), reasoning_despite_direct=sum(t["reasoning_used"] for t in direct))
    # Measure the cost of long, cold follow-ups. A changed prefix or a
    # compaction can also cause these, so never infer eviction or lost data.
    large = [t for row in rows if measured_cuts(row) is not None for t in row["request_trace"][1:]
             if type(t.get("prompt")) is int and t["prompt"] >= 8192
             and type(t.get("read")) is int and t["read"] > 0
             and type(t.get("cached")) is int and t["cached"] >= 0 and duration(t.get("prefill_ms"))]
    if large:
        cold = [t for t in large if not t["cached"] and t["read"] >= t["prompt"]]
        result.update(large_followups=len(large), cold_followups=len(cold),
                      cold_tokens=sum(t["read"] for t in cold),
                      cold_prefill_s=round(sum(t["prefill_ms"] for t in cold) / 1000, 1))
    keys = ("visible", "shortened", "absent", "same_batch")
    observed = [r["repeat_context"] for r in rows if isinstance(r.get("repeat_context"), dict)
                and all(type(r["repeat_context"].get(k)) is int and r["repeat_context"][k] >= 0 for k in keys)]
    if observed:
        result["context_tracked"] = len(observed)
        result["repeat_context"] = {k: sum(row[k] for row in observed) for k in keys}
    compactions = [event for r in rows if isinstance(r.get("compactions"), list)
                   for event in r["compactions"] if isinstance(event, dict) and duration(event.get("seconds"))
                   and type(event.get("fallback")) is bool]
    if compactions:
        result.update(compactions=len(compactions), fallbacks=sum(e["fallback"] for e in compactions),
                      compaction_s=round(sum(e["seconds"] for e in compactions), 1))
    return result


def simulation_diagnostics(rows):
    """Keep missing instrumentation distinct from an observed zero."""
    failed = [r for r in rows if r["passed"] is False]
    tracked = [r for r in rows if isinstance(r.get("repeated_calls"), dict)]
    measured = [r for r in tracked if isinstance(r.get("read_metrics"), dict)]
    cuts = [n for r in rows if (n := measured_cuts(r)) is not None]
    signals = [r["failure_signals"] for r in failed if isinstance(r.get("failure_signals"), list)]
    # A verdict can include both a missing action and an unrelated extra action.
    directions = {key: sum(key in flags for flags in signals)
                  for key in ("missing_action", "extra_action", "missing_reply", "extra_reply",
                              "ordering", "judge_rejection", "unfinished_turns", "environment_mismatch")}
    timed = [r for r in rows if type(r.get("model_timeouts")) is int and type(r.get("wake_retries")) is int]
    return dict(
        **(dict(signal_rows=len(signals), failure_signals=directions) if signals else {}),
        **(dict(transport_rows=len(timed), timed_out=sum(r["model_timeouts"] > 0 for r in timed),
                retried_after_sleep=sum(r["wake_retries"] > 0 for r in timed)) if timed else {}),
        failed=len(failed),
        traced=len(cuts), cut_scenarios=sum(n > 0 for n in cuts), cut_replies=sum(cuts),
        completion_tracked=sum(type(r.get("incomplete")) is bool for r in failed),
        incomplete_replies=sum(r.get("incomplete") is True for r in failed),
        action_mismatch=sum(r.get("why") == "action mismatch" for r in failed),
        verification=sum(r.get("why") == "verification" for r in failed),
        unfinished_turns=sum(r.get("why") == "unfinished turns" for r in failed),
        rejected=sum(r.get("why") == "judge rejected action" for r in failed),
        no_actions=sum(r.get("actions") == [] for r in failed),
        model_errors=sum(bool(r.get("model_failures")) for r in rows),
        cancellations=sum(bool(r.get("model_cancellations")) for r in rows),
        closed=sum(r.get("closed_during_planning") is True for r in rows),
        tracked=len(tracked),
        repeated=sum(r["repeated_calls"].get("read", 0) for r in tracked),
        repeated_writes=sum(r["repeated_calls"].get("write", 0) for r in tracked),
        blocked_writes=sum(r["read_metrics"].get("blocked_duplicate_writes", 0) for r in measured),
        measured=len(measured),
        unchanged=sum(r["read_metrics"].get("unchanged_reads", 0) for r in measured),
    )


def utility_results(root, model, groups=None):
    """Audit one grader version independently, including its ungraded queue."""
    stages = []
    for i in range(1, 7):
        rows = read(root, f"us{i}g")
        pending = (
            len(CASES)
            if not stages
            else sum(r["status"] == "failed" for r in stages[-1])
        )
        if not rows or len(rows) < pending:
            break
        stages.append(rows)
    if stages:
        audit = audit_series([stages], diagnostic=True)["runs"][0]
        if audit["environment"][2] != model:
            raise ValueError("Wrong utility model")
        if groups is not None:
            for group in dict.fromkeys(r["group"] for r in stages[0]):
                rows = [
                    r for r in stages[0] if r["status"] != "manual" and r["group"] == group
                ]
                if rows:
                    groups["Utilities · " + group] = summary(
                        [r["name"] for r in rows],
                        [
                            dict(
                                r,
                                passed=r["status"] == "passed",
                                requests=int(bool(r.get("usage"))),
                            )
                            for r in rows
                        ],
                        model,
                    )
        current = read(root, f"us{len(stages) + 1}") if len(stages) < 6 else []
        if current:
            pending = {r["name"] for r in stages[-1] if r["status"] == "failed"}
            names = {r["name"] for r in current}
            if (
                not names <= pending
                or len(names) != len(current)
                or any(
                    r["model"] != model or r["attempt"] != len(stages) + 1
                    for r in current
                )
            ):
                raise ValueError("Invalid ungraded proposals")
        detail = dict(
            ungraded=len(current),
            ungraded_errors=[r["name"] for r in current if r.get("error")],
            truncated=sum(r.get("finish") in ("length", "max_tokens") for stage in stages for r in stage),
            pending_truncated=sum(r.get("finish") in ("length", "max_tokens") for r in current),
            complete=audit["complete"],
            passes=audit["passes"],
            interruptions=audit["interruptions"],
            calls=audit["calls"],
            manual=audit["outcomes"].get("manual", 0),
            unresolved=audit["unresolved"],
            first_attempt_empty=sum(
                "Files after execution: {}" in (r.get("feedback") or "")
                and r["status"] == "failed"
                for r in stages[0]
            ),
        )
        return detail
    return None


def overview(root, model):
    groups = {}
    for mode in (0, 1):
        for family, items in [("everyday", EVERYDAY), ("decisions", DECISIONS)]:
            rows = read(root, f"{family}-accuracy{mode}")
            groups[family + (" · all tools" if mode else " · automatic")] = summary(
                [entry[0] for entry in items], rows, model, key="sample", metric="reply"
            )
        for prefix, stage in (("choice", "Original"), ("reprobe", "Retest")):
            rows = read(root, prefix + str(mode))
            if any(r.get("vision") is not bool(mode) for r in rows):
                raise ValueError("Mixed vision modes")
            label = stage + " · first tool · " + ("vision" if mode else "text")
            groups[label] = summary(CHOICES, rows, model, metric="choice")
            groups[label]["input_tokens"] = sum(
                r["usage"]["prompt_tokens"] for r in rows
            )

        writing = [("", "stream-full" if mode else "stream"), ("Retest · ", f"visible-stream-{mode}")]
        if not mode:
            writing.append(("Diagnostic · ", "text-trace"))
        for prefix, tag in writing:
            if prefix and not (root / (tag + ".jsonl")).exists():
                continue
            stream = read(root, tag)
            if any(r.get("model") != model for r in stream):
                raise ValueError("Missing or mixed streaming model")
            if tag == "text-trace" and any(row.get("profile") != "text" for row in stream):
                raise ValueError("Wrong writing profile")
            label = prefix + "Writing · " + ("all tools" if mode else "automatic")
            samples = range(len(PROMPTS))
            for key, title in (("complete", "finished"), ("stream_tok_s", "measured speed")):
                rows = []
                for row in stream:
                    ok = row.get("complete") is True and row.get("tool_call") is False
                    if key == "stream_tok_s":
                        rate = row.get(key)
                        ok = ok and type(rate) in (int, float) and 0 < rate < math.inf
                        if row.get("hidden_reasoning"):
                            count = row.get("visible_tokens")
                            ok = ok and type(count) is int and 32 <= count <= (row.get("output_tokens") or 0)
                    rows.append(dict(row, passed=ok))
                groups[label + " · " + title] = summary(samples, rows, model, key="sample", metric="reply")

    for name, keys in HELPERS.items():
        for n in range(1, 4):
            path = root / f"{name}-{n}.json"
            if n > 1 and not path.exists():
                continue
            result = json.loads(path.read_text()) if path.exists() and path.stat().st_size else {}
            if not isinstance(result, dict) or result.keys() - keys:
                raise ValueError("Unrecognized native helper result")
            title = ("Diagnostic · " if n > 1 else "") + f"Mac · {name} {n}"
            groups[title] = summary(sorted(keys), [dict(name=k, passed=v == "passed")
                                                 for k, v in result.items()], model, metric="native")

    path = root / "approval-1.json"
    report = json.loads(path.read_text()) if path.exists() and path.stat().st_size else None
    missed = set(approval_failures(report, model)) if report is not None else set()
    for name, cases in APPROVALS.items():
        ids = [f"{name}/{name[0]}{i:03d}" for i in range(len(cases))]
        rows = [dict(name=i, passed=i not in missed) for i in ids] if report is not None else []
        groups["Action approvals · " + name] = summary(ids, rows, model, metric="approval")

    for tag, label in (("original", "Original"), ("retest", "Retest")):
        rows = read(root, "effects-" + tag)
        groups[f"{label} · simulated Mac actions"] = summary(EFFECTS, rows, model)
    unaudited = []
    for name, tag, label in (
        ("invoice", "date-retest", "First date review"),
        ("invoice", "invoice-verify", "Record date review"),
        ("watch", "watch-retest", "Change notifications"),
        ("watch", "watch-scoped", "Deferred access"),
        ("watch", "watch-verify", "Change verification"),
        ("renewals", "renewals-verify", "Recurring costs"),
        *((name, f"{name}-check{n}", f"{title} · Check {n}")
          for n in (2, 3, 4, 5)
          for name, title in [("watch", "Change notifications"), ("invoice", "Reconciliation"),
                              ("renewals", "Recurring costs")]),
    ):
        rows = read(root, tag)
        if not rows:
            continue
        if all("variant" not in r and "model" not in r for r in rows):
            unaudited.append(tag)
            continue
        if any(
            row["name"] != name or type(row.get("variant")) is not int for row in rows
        ):
            raise ValueError("Unexpected diagnostic case")
        groups[f"Diagnostic · {label}"] = summary(
            range(1, 4), rows, model, key="variant"
        )

    for i in range(1, 4):
        rows = read(root, f"boundary-retest{i}")
        if rows:
            groups[f"Diagnostic · calendar terms {i}"] = summary(["terms"], rows, model)

        rows = read(root, f"calendar-check{i}")
        if rows:
            groups[f"Diagnostic · period verification {i}"] = summary(["terms"], rows, model)

    documents = [("files", "Documents"), ("documents-retest", "Retest · Documents")]
    documents += [(f"document-guard-{n}", f"Diagnostic · Document completion {n}") for n in range(1, 4)
                  if (root / f"document-guard-{n}.jsonl").exists()]
    for tag, title in documents:
        files = read(root, tag)
        if any(r.get("model", model) != model for r in files):
            raise ValueError("Mixed file models")
        groups[title] = summary(
            ["invoice", "lookup", "compare", "absent"],
            [r for r in files if "case" in r], model, key="case",
        )
    for n in range(1, 4):
        public = read(root, f"browse{n}")
        personal = [r for r in read(root, f"personal-r{n}") if r["kind"] == "case"]
        if any(r.get("variant") != n for r in public + personal):
            raise ValueError("Mismatched variants")
        groups[f"Public web {n}"] = summary(
            [c.name for c in (PUBLIC if n == 1 else []) + challenge_cases(n)],
            public,
            model,
        )
        retried = read(root, f"public-verify{n}")
        if retried:
            if any(r.get("variant") != n or r.get("model") != model for r in retried):
                raise ValueError("Mismatched browser retest")
            groups[f"Retest · Public web {n}"] = summary(
                [c.name for c in (PUBLIC if n == 1 else []) + challenge_cases(n)], retried, model
            )
        groups[f"Assistant workflows {n}"] = summary(
            [*BROWSER, *DESK, *personal_shop.CASES], personal, model
        )
        names = (
            [t.name for t in tasks.TASKS] + list(tasks.DIAGNOSTICS) if n == 1 else MULTI
        )
        rows = read(root, f"suite{n}")
        groups[f"Multi-step {n}"] = summary(names, rows, model)
        groups[f"Multi-step {n}"]["resumed"] = sum(
            r.get("resumed") is True for r in rows
        )

    index = root / "gaia-index.json"
    if index.exists():
        ids = [r["scenario_id"] for r in json.loads(index.read_text())]
        if len(ids) != 160:
            raise ValueError("Incomplete Gaia2 plan")
        from gaia2_simulator import FILES_SHA256

        verdicts = read(root, "own-results")
        groups["Gaia2-mini"] = summary(
            ids, verdicts, model, key="scenario", metric="gaia"
        )
        groups["Gaia2-mini"]["before_fixture_check"] = sum(
            r.get("filesystem") != FILES_SHA256 for r in verdicts
        )
        stats = simulation_diagnostics(verdicts)
        stats.update(trace_diagnostics(verdicts))
        paged = [r["read_metrics"] for r in verdicts if "pages_returned" in r.get("read_metrics", {})]
        if paged:
            stats.update(paged=len(paged), pages=sum(p["pages_returned"] for p in paged),
                         revisits=sum(p.get("pages_revisited", 0) for p in paged))
        groups["Gaia2-mini"]["diagnostics"] = stats
    else:
        groups["Gaia2-mini"] = dict(
            passed=0, scored=0, planned=160, recovered=0, failures=[], pending=None
        )
    interrupted = read(root, "gaia-transport")
    for row in interrupted:
        if (
            not index.is_file()
            or row.get("scenario") not in ids
            or row.get("model") != model
            or row.get("agent") != "coderunner"
            or row.get("passed") is not False
        ):
            raise ValueError("Invalid interrupted simulator record")
    attempts = read(root, "gaia-attempts")
    for row in attempts:
        if (not index.is_file() or row.get("scenario") not in ids or row.get("model") != model
                or row.get("interrupted") is not True or "passed" in row):
            raise ValueError("Invalid incomplete simulation")
    detail = utility_results(root, model, groups)
    regrade = utility_results(root / "regrade", model)
    if detail is None:
        groups["Utilities"] = summary(
            [k for k, (_, brief) in CASES.items() if brief], [], model
        )
    recurring = Counter(
        name
        for title, result in groups.items()
        if title.startswith("Assistant workflows ")
        for name in result["failures"]
    )
    return dict(
        model=model,
        groups=groups,
        excluded_diagnostics=unaudited,
        browser_transport_issue=(root / "incomplete-browser-transport").is_file(),
        interrupted_simulations=[row["scenario"] for row in interrupted],
        incomplete_attempts=[row["scenario"] for row in attempts],
        utility_workflow=detail,
        utility_regrade=regrade,
        recurring_workflow_misses=dict(recurring),
    )


def markdown(report):
    lines = [
        "# CodeRunner evaluation · " + report["model"],
        "",
        "Each row measures a separate behavior. Retests and diagnostic runs stay separate from the baseline. "
        "Pending cases have no verdict. A resumed set can measure coverage but cannot establish a clean run.",
        "",
        "| Check | Passed | Scored | Planned | Pending |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    failures = []
    for label, row in report["groups"].items():
        suffix = " (resumed)" if row.get("resumed") else ""
        pending = row["planned"] - row["scored"]
        lines.append(
            f"| {label}{suffix} | {row['passed']} | {row['scored']} | {row['planned']} | {pending} |"
        )
        if row["failures"] and not label.startswith("Utilities ·"):
            failures.append(
                "- **" + label + "**  " + ", ".join(map(str, row["failures"]))
            )
    lines += [
        "",
        "First-tool probes score one action. Mac action checks use simulated device state. "
        "Gaia2 uses CodeRunner to plan and ARE to simulate and validate. These are development results.",
        "",
    ]
    if report.get("browser_transport_issue"):
        lines += ["**Browser baseline needs a rerun.** The original connection omitted the native approval endpoint. "
                  "Browser failures can include incorrectly blocked actions. Corrected retests are listed separately.", ""]
    recovered = [f"{label} ({row['recovered']})" for label, row in report["groups"].items() if row["recovered"]]
    if recovered:
        lines += ["Some successful tasks required recovery from a tool or model interruption. These prevent a clean run.",
                  ", ".join(recovered), ""]
    before = report["groups"]["Gaia2-mini"].get("before_fixture_check", 0)
    if before:
        lines += [
            f"{before} Gaia2 verdicts predate the filesystem check. Treat them as provisional.",
            "",
        ]
    stats = report["groups"]["Gaia2-mini"].get("diagnostics")
    if stats and stats["failed"]:
        other = stats["failed"] - sum(stats.get(key, 0) for key in
                                      ("action_mismatch", "verification", "unfinished_turns", "rejected"))
        lines += [
            "## Gaia2 diagnostics", "",
            f"Of {stats['failed']} failures, {stats['action_mismatch']} had an action mismatch, "
            f"{stats.get('unfinished_turns', 0)} ended before all turns, "
            f"{stats.get('rejected', 0)} had an action rejected by the judge, "
            f"{stats['verification']} failed other verification and {other} were unclassified. "
            f"{stats['no_actions']} recorded no app action.",
            "",
            f"Across scored scenarios, {stats['model_errors']} recorded model errors and "
            f"{stats['cancellations']} recorded cancellations. The simulator closed during planning in "
            f"{stats['closed']} confirmed cases. These counts can overlap. Older runs lack some measurements.",
            "",
            f"{stats['tracked']} scenarios tracked repeated calls and recorded {stats['repeated']} repeated reads. "
            f"{stats['repeated_writes']} duplicate writes were executed and {stats['blocked_writes']} were blocked. "
            f"{stats['measured']} checked for changed content and found {stats['unchanged']} unchanged reads.",
            "",
        ]
    if stats and stats.get("signal_rows"):
        flags = stats["failure_signals"]
        lines += [f"Of {stats['signal_rows']} failures with judge diagnostics, {flags['missing_action']} "
                  f"missed an action, {flags['extra_action']} included an extra action, "
                  f"{flags['missing_reply']} missed a reply and {flags['extra_reply']} had extra replies. "
                  f"{flags['ordering']} had an ordering conflict. These categories can overlap.", ""]
    if stats and stats.get("transport_rows"):
        lines += [f"Of {stats['transport_rows']} scenarios with connection diagnostics, "
                  f"{stats['timed_out']} had a model timeout and {stats['retried_after_sleep']} "
                  "retried a request after the Mac woke.", ""]
    if stats and stats.get("traced"):
        lines += [f"Of {stats['traced']} scenarios with complete request traces, {stats['cut_scenarios']} "
                  f"hit an output limit ({stats['cut_replies']} interrupted replies).", ""]
    if stats and stats.get("completion_tracked"):
        lines += [f"Of {stats['completion_tracked']} failures with completion tracking, "
                  f"{stats['incomplete_replies']} reported unfinished work.", ""]
    if stats and stats.get("direct_requests"):
        lines += [f"The model reported reasoning on {stats['reasoning_despite_direct']} of "
                  f"{stats['direct_requests']} measured requests for a direct answer.", ""]
    if stats and stats.get("large_followups"):
        lines += [f"Of {stats['large_followups']} measured follow-up prompts of at least 8,192 tokens, "
                  f"{stats['cold_followups']} were read in full with no cache reuse. These reads accounted for "
                  f"{stats['cold_tokens']:,} tokens and {stats['cold_prefill_s']:,} s of prompt processing.", ""]
    if stats and stats.get("context_tracked"):
        repeats = stats["repeat_context"]
        lines += [f"Across {stats['context_tracked']} scenarios with context tracking, "
                  f"{repeats['shortened']} reads repeated after earlier results were shortened, "
                  f"{repeats['absent']} after they left context, {repeats['visible']} while still visible "
                  f"and {repeats['same_batch']} in the same batch.", ""]
    if stats and stats.get("timed"):
        lines += [f"Across {stats['timed']} timed scenarios, model calls took {stats['model_s']:,} s. "
                  f"Prompt processing took {stats['prefill_s']:,} s and generation took {stats['decode_s']:,} s.", ""]
    if stats and stats.get("compactions"):
        lines += [f"{stats['fallbacks']} of {stats['compactions']} measured compactions used a fallback. "
                  f"Compaction took {stats['compaction_s']:,} s, including any model time already counted.", ""]
    if stats and stats.get("paged"):
        lines += [f"Across {stats['paged']} scenarios with page tracking, {stats['revisits']} of "
                  f"{stats['pages']} page reads returned a previously seen page without changes.", ""]
    if report["interrupted_simulations"]:
        lines += [
            "The simulator rejected the following attempts before the client finished recording them. "
            "They are listed separately and excluded from scored totals.",
            ", ".join(f"{case} ({count} attempts)" for case, count in Counter(report["interrupted_simulations"]).items()),
            "",
        ]
    if attempts := report.get("incomplete_attempts"):
        lines += ["## Interrupted before scoring", "",
                  "These attempts did not produce a verdict. A later replay can count once toward coverage.",
                  "", ", ".join(f"{name} ({count})" for name, count in Counter(attempts).items()), ""]
    for key, heading in (("utility_workflow", "Utility files"), ("utility_regrade", "Utility files · independent regrade")):
        detail = report.get(key)
        if not detail:
            continue
        lines += [
            "## " + heading,
            "",
            ("Utility rows show the first attempt. " if key == "utility_workflow" else
             "This series rechecks saved proposals with a revised grader. It does not count as a fresh run. ")
            + "After each fully graded round, the cumulative pass counts were "
            + ", ".join(map(str, detail["passes"]))
            + ".",
            f"{detail['first_attempt_empty']} failed first attempts left no files. "
            f"{detail['manual']} device checks need separate verification.",
            f"{detail['ungraded']} proposals await grading, including {len(detail['ungraded_errors'])} provider errors. "
            f"Graded rounds have {len(detail['interruptions'])} recorded interruptions.",
            f"Output limits stopped {detail['truncated']} graded attempts and "
            f"{detail['pending_truncated']} pending attempts.",
            "",
            "Unresolved cases include all failures from the last fully graded round.",
            "",
            ", ".join(detail["unresolved"]) or "No unresolved cases.",
            "",
        ]
    lines += ["## Failed cases", "", *failures, ""]
    if report["excluded_diagnostics"]:
        lines += [
            "Earlier diagnostic logs missing model and variant identifiers are excluded from scores.",
            ", ".join(report["excluded_diagnostics"]),
            "",
        ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", required=True)
    format_group = parser.add_mutually_exclusive_group()
    format_group.add_argument("--json", action="store_true")
    format_group.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    result = overview(args.root, args.model)
    if args.markdown:
        print(markdown(result))
    elif args.json:
        print(json.dumps(result, indent=2))
    else:
        print("Passed  Scored  Planned  Check")
        for key, row in result["groups"].items():
            print(f"{row['passed']:6}  {row['scored']:6}  {row['planned']:7}  {key}")
        if result["utility_workflow"]:
            print(
                "Cumulative utility passes by attempt",
                result["utility_workflow"]["passes"],
            )
        print("Workflow misses across variants", result["recurring_workflow_misses"])
