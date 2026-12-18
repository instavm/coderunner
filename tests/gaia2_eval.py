"""Run the pinned Gaia2-mini pilot or full validation set with CodeRunner as the agent.

The worker command must launch gaia2_simulator.py with Meta ARE installed on the
simulator machine. It receives scenario IDs and tool calls over a private pipe.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
import uuid
from pathlib import Path

from coderunner.eval.workflow_history import Run
from gaia2_agent import SimulatorStartupError, exercise
from gaia2_inventory import CATEGORIES, membership, select


def plan(rows, full):
    pinned = json.loads(Path(__file__).with_name("gaia2_pilot.json").read_text())
    if select(rows) != pinned:
        raise ValueError("Pilot membership changed")
    groups = pinned["pilot"]
    pilot = [(group, groups[group][index]) for index in range(4) for group in CATEGORIES]
    remaining = sorted({(r["category"], r["scenario_id"]) for r in rows if r["dataset"] == "mini"} - set(pilot))
    return pilot + remaining if full else pilot


STARTUP_TIMEOUT = 120


async def trial(args, scenario, progress):
    stamp = uuid.uuid4().hex
    start = time.monotonic()
    # SSH can wait for interactive verification even after connecting in batch
    # mode. Its stderr can contain a one-time sign-in link. Never archive it.
    with tempfile.TemporaryFile() as log:
        try:
            process = await asyncio.create_subprocess_exec(
                *args.worker, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log,
                limit=8 * 1024**2,
            )
        except OSError:
            raise SimulatorStartupError("launch") from None
        try:
            payload = dict(scenario=scenario, model=args.model, output=f"results/{stamp}")
            try:
                process.stdin.write((json.dumps(payload) + "\n").encode())
                await process.stdin.drain()
            except ConnectionError:
                raise SimulatorStartupError("disconnect") from None
            row = await asyncio.wait_for(
                exercise(process, scenario, args.endpoint, args.model, os.environ.get("CODERUNNER_EVAL_KEY", ""),
                         progress, startup_timeout=STARTUP_TIMEOUT),
                timeout=2100,
            )
            if await asyncio.wait_for(process.wait(), 30):
                raise RuntimeError("Worker exited unsuccessfully")
            return dict(**row, seconds=round(time.monotonic() - start, 2), trace=stamp)
        except SimulatorStartupError:
            diagnostic = os.pread(log.fileno(), 16384, 0).lower()
            if b"requires an additional check" in diagnostic or b"permission denied (publickey" in diagnostic:
                raise SimulatorStartupError("authentication") from None
            raise
        finally:
            process.stdin.close()
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 10)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()


async def run(args):
    if not args.worker:
        raise ValueError("Supply a simulator command with --worker")
    rows = plan(list(membership()), args.full)[:args.limit]
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    passed = 0
    for base in range(0, len(rows), 20):
        group = rows[base:base + 20]
        labels = [category.capitalize() + " · " + name.removeprefix("scenario_universe_") for category, name in group]
        history = Run(args.report_home, f"Gaia2-mini · CodeRunner · Set {base//20 + 1}", args.model, labels,
                      source="simulation")
        complete = False
        try:
            for label, (_, name) in zip(labels, group, strict=True):
                print(name, flush=True)

                actions = 0

                def progress(kind, value, history=history):
                    nonlocal actions
                    actions += int(kind == "action")
                    print(kind, value, flush=True)
                    history.progress("waiting" if kind == "answer" else "working", actions)

                history.progress("connecting", 0)
                started = time.monotonic()
                try:
                    row = await trial(args, name, progress)
                except SimulatorStartupError as error:
                    interruption = dict(scenario=name, model=args.model, interrupted=True,
                                        stage="startup", reason=error.code,
                                        seconds=round(time.monotonic() - started, 2))
                    with (args.output / "interruptions.jsonl").open("a") as out:
                        print(json.dumps(interruption), file=out)
                    raise
                with (args.output / "results.jsonl").open("a") as out:
                    print(json.dumps(row), file=out)
                history.add(label, row)
                passed += int(row["passed"])
                print(f"{name} {'passed' if row['passed'] else 'failed'}", flush=True)
            complete = True
        finally:
            history.finish(complete)
    print(f"{passed}/{len(rows)} validated with CodeRunner")
    return int(passed != len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--endpoint", required=True, help="OpenAI-compatible model API base URL")
    parser.add_argument("--report-home", type=Path, help="Show summary checks in this app profile")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="Run all 160 cases, starting with the fixed pilot")
    parser.add_argument("--limit", type=int, choices=range(1, 161), default=160, metavar="N")
    parser.add_argument("--worker", nargs=argparse.REMAINDER, help="Last option, followed by the worker executable and args")
    os.umask(0o077)
    raise SystemExit(asyncio.run(run(parser.parse_args())))
