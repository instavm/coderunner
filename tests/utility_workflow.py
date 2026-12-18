"""Audit complete utility workflows. Give each --run its grade files in chronological order."""

import argparse
import json
from collections import Counter
from pathlib import Path

from utilities.cases import CASES
from utilities.runner import check_sheet

ENV = ("version", "profile", "model", "destination", "grader", "image")


def audit(stages, *, diagnostic=False):
    if not 1 <= len(stages) <= 6:
        raise ValueError("Expected one to six stages")
    pending, state, passes = set(CASES), {}, []
    env = None
    calls = 0
    interruptions = []
    attempts, tokens = Counter(), Counter()
    for step, rows in enumerate(stages, 1):
        if not pending or {r["name"] for r in rows} != pending:
            raise ValueError(
                "Expected exactly the unresolved failures from the previous stage"
            )
        check_sheet([dict(r, code=None) for r in rows], list(pending))
        for row in rows:
            name = row["name"]
            fingerprint = tuple(row[k] for k in ENV)
            if env is None:
                env = fingerprint
            if env != fingerprint or not all(fingerprint) or row["attempt"] != step:
                raise ValueError("Changed environment or wrong attempt")
            if CASES[name][1] is None:
                if row["status"] != "manual":
                    raise ValueError("A separate device check cannot be graded here")
            else:
                if row["status"] not in ("passed", "failed", "unsafe", "review"):
                    raise ValueError("Missing automated outcome")
                if row.get("error") or not row.get("finish") or not row.get("usage"):
                    # A transport interruption consumes an attempt. Keep the
                    # failure and permit diagnosis without certifying the run.
                    if not (
                        diagnostic
                        and row.get("destination") == "loopback"
                        and row.get("status") == "failed"
                        and row.get("error") == "LLMError"
                        and not row.get("finish")
                        and not row.get("usage")
                        and row.get("reason") == "Provider error"
                    ):
                        raise ValueError("Missing successful model response")
                    interruptions.append(dict(name=name, attempt=step))
                    state[name] = "failed"
                    calls += 1
                    attempts[name] += 1
                    continue
                retries = row.get("model_failures", 0)
                if type(retries) is not int or retries < 0:
                    raise ValueError("Invalid model interruption count")
                if retries:
                    # Keep the independently verified artifact score, but a
                    # recovered request cannot certify an uninterrupted run.
                    interruptions.append(dict(name=name, attempt=step))
                usage = row["usage"]
                if not isinstance(usage, dict):
                    raise ValueError("Invalid model usage")
                if row["status"] == "passed" and (
                    row["finish"] not in ("tool_calls", "tool_use", "stop", "end_turn")
                    or type(usage.get("completion_tokens")) is not int
                    or usage["completion_tokens"] <= 0
                ):
                    raise ValueError("Incomplete or unmetered utility success")
                calls += 1
                attempts[name] += 1
                for metric in (
                    "prompt_tokens",
                    "completion_tokens",
                    "cache_read_input_tokens",
                ):
                    value = usage.get(metric)
                    if metric in usage:
                        if type(value) is not int or value < 0:
                            raise ValueError("Invalid model token count")
                        tokens[metric] += value
            state[name] = row["status"]
        pending = {k for k, v in state.items() if v == "failed"}
        passes.append(sum(s == "passed" for s in state.values()))
    outcomes = Counter(state.values())
    return dict(
        environment=env,
        calls=calls,
        passes=passes,
        first_call=passes[0],
        within_two=passes[1] if len(passes) > 1 else passes[0] if not pending else None,
        tokens=dict(tokens),
        retries={name: count - 1 for name, count in attempts.items() if count > 1},
        outcomes=dict(outcomes),
        interruptions=interruptions,
        complete=not interruptions
        and outcomes["passed"] == sum(bool(brief) for _, brief in CASES.values()),
        unresolved=[k for k, v in state.items() if v not in ("manual", "passed")],
    )


def audit_series(runs, *, diagnostic=False):
    results = [audit(stages, diagnostic=diagnostic) for stages in runs]
    if not results or len({r["environment"] for r in results}) != 1:
        raise ValueError("Use one model, profile, grader and image")
    seen = set()
    for stages in runs:
        # Reject reused individual results as well as copies of full rounds.
        for stage in stages:
            for row in stage:
                if row["status"] == "manual":
                    continue
                if row["destination"] == "haiku":
                    if not row.get("request_id"):
                        raise ValueError("Missing provider request ID")
                    key = row["request_id"]
                else:
                    key = (
                        row["name"],
                        row["attempt"],
                        row.get("seconds"),
                        json.dumps(row.get("usage"), sort_keys=True),
                    )
                if key in seen:
                    raise ValueError("Repeated observation")
                seen.add(key)
    return {
        "runs": results,
        "three_complete": len(results) >= 3
        and all(r["complete"] for r in results[-3:]),
    }


def load_run(paths):
    if any((path.parent / "interrupted.json").exists() for path in paths):
        raise ValueError("Interrupted grading cannot count towards a clean series")
    return [
        [json.loads(line) for line in path.read_text().splitlines()] for path in paths
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = audit_series([load_run(group) for group in args.run])
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result["three_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
