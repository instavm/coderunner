"""Read reliability_eval JSON lines without replaying any model or tool requests."""

from __future__ import annotations

import argparse
import json
import math
import statistics


def report(rounds: list[dict], speeds: list[float]) -> str:
    """Compare the same output volume at different speeds, retaining failed attempts."""
    if not speeds or not all(math.isfinite(s) and s > 0 for s in speeds):
        raise ValueError("Specify a positive token speed.")
    if not rounds or not all(r.get("checks") for r in rounds):
        raise ValueError("Expected a reliability run with checks on each line.")
    if len({(r.get("model"), r.get("suite")) for r in rounds}) > 1:
        raise ValueError("Report different models and suites separately.")
    groups = {}
    for run in rounds:
        for check in run["checks"]:
            groups.setdefault(check["name"], []).append(check)

    def measure(rows, key):
        values = [row.get(key) for row in rows]
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
            return None
        # Some runtimes return zero when usage was not supplied. Missing usage
        # must not make an unmeasured run look faster or smaller.
        if key in ("initial_prompt", "largest_prompt", "wrote_tokens") and 0 in values:
            return None
        return max(values) if key == "largest_prompt" else statistics.median(values)

    lines = ["Medians across recorded attempts, including failures. Peak is the largest single prompt. "
             "Estimates cover generation only.",
             "Task | Passed | Calls | First prompt | Peak | First call | Total | Output | " +
             " | ".join(f"At {s:g} tok/s" for s in speeds)]
    for name, rows in groups.items():
        values = [measure(rows, key)
                  for key in ("requests", "initial_prompt", "largest_prompt", "first_request_s", "seconds", "wrote_tokens")]
        cells = [str(name), f"{sum(r.get('passed') is True for r in rows)}/{len(rows)}"]
        for value, fmt in zip(values, ("g", "g", "g", ".2f", ".1f", "g"), strict=True):
            cells.append(format(value, fmt) + ("s" if fmt != "g" else "") if value is not None else "—")
        written = values[-1]
        cells.extend(f"{written / s:.1f}s" if written is not None else "—" for s in speeds)
        lines.append(" | ".join(cells))
    for run in rounds:
        for check in run["checks"]:
            if check.get("review"):
                lines.append(f"Review variant {run.get('variant', '—')}, {check['name']} — " +
                             ", ".join(check["review"]))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=argparse.FileType("r"))
    parser.add_argument("--tps", type=float, action="append", required=True, help="Output tokens per second, repeatable")
    args = parser.parse_args()
    try:
        print(report([json.loads(line) for line in args.input if line.strip()], args.tps))
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
