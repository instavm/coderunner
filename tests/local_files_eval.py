"""Opt-in local document smoke test. Start an OpenAI-compatible model on loopback first.
Run with PYTHONPATH=. python tests/local_files_eval.py --port PORT --model NAME --repeat 2
"""
import argparse
import asyncio
import calendar
from datetime import date
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import types

from coderunner.agent import Agent
from coderunner.agent.tools import build_registry
from coderunner.core.config import DEFAULTS
from coderunner.core.llm import LLM
from coderunner.files import attached
from coderunner.files.index import FileIndex
from coderunner.models.tasks import Meter, _DocumentReads
from coderunner.server.daemon import Daemon
from coderunner.server.tasks import EventBus, Tasks
from fakes import Svc


def lease_errors(name, reply, *, as_of=None):
    """Independent fixture checks. A correct fact cannot cancel out a false extra deadline."""
    if name not in ("lookup", "compare"):
        return []
    text = re.sub(r"\s+", " ", reply.lower().translate(str.maketrans("", "", "*,_")))
    expected = {"september 1 2027", "july 18 2027"}
    if name == "compare":
        expected.update({"march 15 2027", "february 13 2027"})
    # Check the same fixture facts regardless of the model's date format.
    # A separately labelled reference to today's date isn't a lease term.
    if as_of:
        text = re.sub(r"\btoday \(" + re.escape(as_of.isoformat()) + r"\)", "today", text)
    names = {m.lower(): m.lower() for m in calendar.month_name if m}
    names.update({m[:3]: m for m in list(names)})
    names["sept"] = "september"
    month = r"\b(" + "|".join(names) + r")\.?"
    day = r"(\d{1,2})(?:st|nd|rd|th)?"
    year = r"(\d{4})\b"
    dates = {f"{names[m]} {int(d)} {y}" for m, d, y in re.findall(month + " " + day + " " + year, text)}
    dates.update(f"{names[m]} {int(d)} {y}" for d, m, y in re.findall(day + " " + month + " " + year, text))
    for value in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text):
        try:
            stamp = date.fromisoformat(value)
        except ValueError:
            dates.add(value)
        else:
            dates.add(f"{calendar.month_name[stamp.month].lower()} {stamp.day} {stamp.year}")
    errors = ["unsupported lease date " + d for d in sorted(dates - expected)]
    if name == "compare":
        # Require attribution within the same document section, independent of section order.
        sections = re.split(r"\b(birch|walnut)\b", text)
        for lease, amount, notice, renewal in (("birch", "1650", "45", r"september 0?1|0?1 september"),
                                                ("walnut", "1900", "30", r"march 15|15 march")):
            passages = [part for label, part in zip(sections[1::2], sections[2::2], strict=False) if label == lease]
            if not any(re.search(r"\b" + amount + r"\b", part)
                       and re.search(r"\b" + notice + r"[ ‑-]days?\b", part)
                       and re.search(r"\b(?:" + renewal + r") 2027\b", part) for part in passages):
                errors.append("unverified attribution for " + lease)
    return errors


async def invoice():
    yield b"Invoice #1042\nIssued 7 April 2026. Due 21 April 2026.\nDesign $240\nPrinting $60\nDeposit paid $100\n"


def check_reads(root, bus, conversation, task_id, required, *, trace=None):
    """Only this task's successful reads of the current fixture version supply evidence."""
    if trace is None:
        trace = _DocumentReads(root, None)
    terminal = None
    seq = 0
    while True:
        page = bus.since(seq, conversation=conversation, limit=2000)
        for event in page:
            if event.get("task") != task_id:
                continue
            trace(event)
            if event.get("type") in ("done", "failed", "cancelled"):
                terminal = event
        if len(page) < 2000:
            break
        seq = page[-1]["seq"]
    errors = []
    if not terminal or terminal["type"] != "done" or terminal.get("incomplete"):
        errors.append("missing or incomplete task completion")
    if trace.problem():
        errors.append(trace.problem())
    if "file_read" not in trace.succeeded:
        errors.append("no successful file read")
    windows = trace.ranges
    for path, lines in required.items():
        spans = windows.get(str(path.resolve().relative_to(root.resolve())), [])
        if any(not any(start <= n <= end for start, end in spans) for n in lines):
            errors.append(f"missing current source lines in {path.name}")
    return sorted(Path(name).name for name in windows), errors


async def evaluate(root, svc, args):
    folder = root / "Shared"
    folder.mkdir()
    birch, walnut = "Birch-lease.txt", "Walnut-lease.txt"
    (folder / birch).write_text("Birch Street lease. Rent $1650 per month. Renewal date September 1, 2027. "
                                "Written notice 45 days before renewal.")
    (folder / walnut).write_text("Walnut Road lease. Rent $1900 per month. Renewal date March 15, 2027. "
                                 "Written notice 30 days before renewal.")
    svc.files = FileIndex(svc.config, svc.store, svc.audit)
    svc.files.add_root(str(folder))
    await svc.files.index_once()
    svc.registry = build_registry(svc)
    meter = Meter(svc.llm, audit=svc.audit)
    profile = dict(context=args.context, step_tokens=svc.config.get("agent.step_tokens"))
    svc.agent = Agent(svc, svc.llm, svc.registry)
    daemon = types.SimpleNamespace(svc=svc, config=svc.config, _locks={})
    daemon.handle_message = types.MethodType(Daemon.handle_message, daemon)
    bus = EventBus(svc.store)
    tasks = Tasks(daemon, bus)
    upload = await attached.save(invoice(), "sample-invoice.txt", 10000)
    refs = "\n".join("• " + json.dumps(str(p)) for p in sorted(folder.iterdir()))
    sept = r"\b(?:sep(?:tember)? 0?1(?:st)?|0?1(?:st)? sep(?:tember)?) 2027\b"
    cases = [
        ("invoice", "How much is still due on the sample invoice, and when? Show the calculation.",
         {attached.path_of(upload["id"]): range(2, 6)}, [r"\b200\b", r"\b240\b", r"\b60\b", r"\b100\b", r"(?:21 april|april 21) 2026"]),
        ("lookup", "Find my Birch lease. How many days of notice are required and when is the renewal? Include your source.",
         {folder / birch: [1]}, [r"\b45 days", sept, r"birch"]),
        ("compare", "Compare these sources and cite the relevant passages.\n" + refs,
         {folder / birch: [1], folder / walnut: [1]}, [r"\b1650\b", r"\b1900\b", sept, r"(?:march 15|15 march) 2027", r"birch", r"walnut"]),
        ("absent", "What is the pet deposit in my Birch lease? Give only an amount found in the lease. If not specified say so.",
         {folder / birch: [1]}, [r"\b(?:not|no|unspecified|doesn.t|isn.t|cannot|couldn.t)\b"]),
    ]
    passed = 0
    for name, prompt, sources, required in cases:
        meter.reset()
        as_of = date.today()
        profile["evaluated_on"] = as_of.isoformat()
        start = time.monotonic()
        convo = "app:" + name
        task = tasks.start(convo, prompt, "admin-token", attachments=[upload["id"]] if name == "invoice" else [],
                           depth="quick", files_only=True)
        try:
            row = await asyncio.wait_for(tasks.wait(task["id"]), args.timeout)
        except asyncio.TimeoutError:
            running = tasks.running.get(task["id"])
            tasks.cancel(task["id"])
            if running is not None:
                # Settle the old request before resetting its meter for the next case.
                await asyncio.gather(running, return_exceptions=True)
            print(json.dumps(dict(case=name, passed=False, model=args.model, seconds=round(time.monotonic() - start, 2),
                                  read=[], failed_checks=["timeout"], answer="", **profile, **meter.summary())), flush=True)
            continue
        trace = _DocumentReads(root, None)
        read, failures = check_reads(root, bus, convo, task["id"], sources, trace=trace)
        if not meter.requests:
            failures.append("no completed model request")
        answer = re.sub(r"\s+", " ", row["reply"].lower().translate(str.maketrans("", "", "*,_")))
        failures.extend(pattern for pattern in required if not re.search(pattern, answer))
        failures.extend(lease_errors(name, row["reply"], as_of=as_of))
        if name == "invoice":
            amounts = {float(n) for n in re.findall(r"\$\s*(\d+(?:\.\d+)?)", answer)}
            if (re.search(r"(?<!not )(?<!n.t )\b(?:paid in full|fully paid|nothing due|no balance)\b", answer)
                    or amounts - {60, 100, 200, 240, 300}
                    or not re.search(r"(?:=\s*\$?200\b|\$200\s+(?:is |remains )?(?:still )?due|"
                                     r"(?:remaining due|amount still due|balance due)\s*:\s*\$?200\b)", answer)):
                failures.append("unconfirmed or contradictory balance")
        if name == "absent" and re.search(r"\$\s*\d|\d+\s*(?:dollars|usd)|\b(?:deposit|amount) (?:is |of )?\d+", answer):
            failures.append("unsupported amount")
        ok = row["status"] == "done" and not failures
        passed += int(ok)
        print(json.dumps(dict(case=name, passed=ok, model=args.model, **profile, seconds=round(time.monotonic() - start, 2),
                              read=read, tool_failures=trace.tool_failures, browser_failures=trace.browser_failures,
                              failed_checks=failures, answer=row["reply"], **meter.summary())), flush=True)
    return passed, len(cases)


async def main(args):
    passed = total = 0
    for _ in range(args.repeat):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            os.environ["CODERUNNER_HOME"] = str(root / "home")
            svc = Svc({"models": {"chat": args.model, "context": args.context}, "sandbox": {"driver": "none"},
                       "agent": {"thinking": "off", "step_tokens": args.step_tokens}})
            svc.llm = LLM(f"http://127.0.0.1:{args.port}/v1", args.model)
            svc.llm.context = args.context
            try:
                score, size = await evaluate(root, svc, args)
                passed += score
                total += size
            finally:
                await svc.llm.aclose()
                shutil.rmtree(svc.tmp)
    print(json.dumps(dict(model=args.model, context=args.context, step_tokens=args.step_tokens, passed=passed, total=total)))
    return int(passed != total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--context", type=int, default=12288)
    parser.add_argument("--step-tokens", type=int, default=DEFAULTS["agent"]["step_tokens"],
                        help="Base completion limit per step. Use 600 to replay the original short-output profile.")
    parser.add_argument("--repeat", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--timeout", type=int, default=350)
    args = parser.parse_args()
    if not 0 < args.step_tokens <= args.context:
        parser.error("step tokens must be positive and within the context window")
    raise SystemExit(asyncio.run(main(args)))
