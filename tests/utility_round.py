"""Run one complete, bounded utility workflow with a fresh sandbox per stage.

Only synthetic inventory, briefs, proposed code and sandbox observations go to
the model. Grading is local. Keep the output directory private.
"""

import argparse
import asyncio
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from utilities.cases import CASES
from utilities.environment import check_host
from utilities.runner import grade
from coderunner.eval.workflow_history import Run
from utility_eval import MODEL, generate
from utility_inventory import inventory
from utility_workflow import audit_series


def check_space(folder):
    # The default Apple container store is on the home volume, which can differ
    # from an external results drive. Avoid spending the budget on ungradable work.
    for volume in {Path.home(), folder}:
        if shutil.disk_usage(volume).free < 512 * 1024**2:
            raise ValueError(
                f"Low disk space at {volume}. Free space before running the sandbox."
            )


def title(key):
    return key.replace("_", " ").capitalize()


async def run(args):
    root = args.output
    check_space(root.parent if root.parent.exists() else Path.home())
    if root.exists():
        raise FileExistsError(root)
    check_host()
    manifest = inventory()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    facts = root / "inventory.json"
    facts.write_text(json.dumps(manifest, sort_keys=True))
    stages, names = [], list(CASES)
    limit = args.max_requests
    prior = observations = None
    for step in range(1, args.steps + 1):
        count = sum(CASES[k][1] is not None for k in names)
        if args.haiku and count > limit:
            raise ValueError(
                f"Budget exhausted before stage {step}. This round is incomplete."
            )
        proposals = root / f"proposals-{step}.jsonl"
        results = root / f"grades-{step}.jsonl"
        options = SimpleNamespace(
            haiku=args.haiku,
            model=args.model,
            port=args.port,
            input_facts=facts,
            output=proposals,
            max_requests=count if args.haiku else None,
            follow_up=prior,
            observations=observations,
            step=step,
        )
        check_space(root)
        history = Run(
            getattr(args, "report_home", None),
            f"Utility files · Step {step}",
            MODEL if args.haiku else args.model,
            [title(k) for k in names if CASES[k][1]],
        )
        options.progress = history.progress
        try:
            history.progress("drafting", 0)
            await generate(options, names)
            if args.haiku:
                limit -= count
            check_space(root)
            history.progress("grading", count)
            grade(SimpleNamespace(grade=proposals, output=results), names)
            rows = [json.loads(line) for line in results.read_text().splitlines()]
            stages.append(rows)
            result = audit_series([stages])["runs"][0]
            for row in rows:
                if row["status"] == "manual":
                    continue
                history.add(
                    title(row["name"]),
                    dict(
                        passed=row["status"] == "passed",
                        requests=int(bool(row.get("usage"))),
                        seconds=row.get("seconds", 0),
                        why=row.get("reason", ""),
                        feedback=row.get("feedback"),
                        finish=row.get("finish"),
                        tool_failures=int(row.get("reason") == "Execution error"),
                        model_failures=row.get("model_failures", 0) + int(bool(row.get("error"))),
                        unanswered_requests=int(bool(row.get("error"))),
                        browser_failures=0,
                    ),
                )
            history.finish(True)
        except BaseException as exc:
            history.finish(False)
            (root / "interrupted.json").write_text(
                json.dumps(
                    {
                        "complete": False,
                        "stage": step,
                        "error": type(exc).__name__,
                        "proposals": proposals.name,
                    }
                )
            )
            raise
        print(f"After step {step}, {result['passes'][-1]} passed", flush=True)
        (root / "summary.json").write_text(json.dumps(result, indent=2))
        if result["complete"]:
            return True
        if any(r["status"] in ("unsafe", "review") for r in rows):
            break
        names = [r["name"] for r in rows if r["status"] == "failed"]
        prior, observations = proposals, results
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--haiku", action="store_true")
    mode.add_argument("--model", help="Loopback model name")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--report-home", type=Path, help="Show progress in this CodeRunner profile"
    )
    parser.add_argument(
        "--max-requests", type=int, help="Paid call ceiling for the whole round"
    )
    parser.add_argument("--steps", type=int, choices=range(1, 7), default=2)
    args = parser.parse_args()
    if args.haiku:
        if not args.max_requests or args.max_requests < sum(
            bool(v[1]) for v in CASES.values()
        ):
            parser.error("Set a paid request budget covering at least the first stage")
    elif args.max_requests is not None:
        parser.error("Use --max-requests with --haiku only")
    try:
        return 0 if asyncio.run(run(args)) else 1
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
