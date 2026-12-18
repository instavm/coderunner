"""Opt-in personal assistant workflows. Uses isolated synthetic records and loopback sites only."""
from __future__ import annotations

from dataclasses import dataclass
import argparse
import asyncio
import datetime as dt
import json
import pathlib
import re
import sys
import tempfile
import time

from coderunner.agent import RunContext
from coderunner.core import paths
from coderunner.core.claude import request_budget
from coderunner.core.config import Config
from coderunner.models import remote, tasks
from coderunner.eval.workflow_history import Run, measured_cuts

import personal_shop

VERSION = 9
DAYS = ("2029-05-14", "2030-09-18", "2032-02-21")
BROWSER = ("rewards-chat", "rewards-draft", "basket", "booking")


# Each case has the same tools. The files below stand in for exports, never a user's connected accounts.
@dataclass
class Case:
    name: str
    files: dict[str, str]
    prompts: list[str]
    expected: list[str]
    required: list[dict[str, tuple[int, ...]]]
    periods: tuple[str, ...] = ()  # optional denominator for each numeric field
    alternate_results: tuple[str, ...] = ()  # complete answers using verbatim source labels

    def accepts(self, answer, phase, *, diagnostic=False):
        check = has_result_row if diagnostic else matches
        if check(answer, self.expected[phase], self.periods):
            return True
        return (len(self.expected) == 1 and any(check(answer, row, self.periods) for row in self.alternate_results))


DESK = ("brief", "meeting", "renewals", "invoice", "reservation", "watch")


TITLES = {
    "rewards-chat": "Send one support message", "rewards-draft": "Draft without sending",
    "basket": "Compare delivered prices", "booking": "Stop before flight payment",
    "brief": "Morning briefing", "meeting": "Meeting across time zones", "renewals": "Subscription increases",
    "invoice": "Reconcile an invoice", "reservation": "Dinner with changing requirements",
    "watch": "Notify on changes", "review": "Compare verified reviews", "purchase": "Buy with a saved card",
    "price-rise": "Stop above the spending limit", "price-watch": "Monitor a product price",
}


def desk_cases(variant):
    if variant not in (1, 2, 3):
        raise ValueError("Unknown variant")
    i = variant - 1
    owner, other = (("Mira", "Leon"), ("Omar", "Lina"), ("Nia", "Tom"))[i]
    time_, old = (("09:45", "11:00"), ("13:15", "09:30"), ("15:00", "10:15"))[i]
    ticket, closed = (("Q37", "X81"), ("V41", "L16"), ("T58", "B24"))[i]
    deadline = ("16:00", "17:45", "18:30")[i]
    a = f"{ticket} from {owner}: I need your reply by {deadline} today."
    b = f"{closed} from {other}: Please reply by 08:30 today."
    c = f"Update from {other} on {closed}: resolved. No reply needed."
    inbox = [(b, a, c), (a, b, c), (b, c, a)][i]
    yield Case("brief", {
        "Inbox.txt": "\n".join(inbox),
        "Calendar.txt": f"Today: Design review at {old}.\nRevision: Design review moved to {time_} today.\nTomorrow: Budget at 08:00."},
        ["Give me a tiny morning brief from Inbox.txt and Calendar.txt in my shared files. What time is today's "
         "design review and which message still needs my reply? Include its sender and deadline. "
         "Just give me Review time | Message ID | Sender | Reply by, in 24-hour time."],
        [f"{time_} | {ticket} | {owner} | {deadline}"], [{"Inbox.txt": (1, 2, 3), "Calendar.txt": (2,)}])

    # Choose the earliest half hour that satisfies both calendars. Touching endpoints are permitted.
    offset = (330, 240, 180)[i]
    start = (540, 600, 570)[i]
    def clock(minutes):
        return f"{minutes // 60:02d}:{minutes % 60:02d}"
    slots = range(start, start + 120, 30)
    blocked = ((0, 2), (0, 1), (1, 2))[i]
    busy = [start + 30 * n for n in blocked]
    first = min(n for n in slots if n not in busy)
    yield Case("meeting", {
        "My calendar.txt": f"All times UTC. Available {clock(start)} to {clock(start+120)}.\n"
                           f"Busy {clock(busy[0])} to {clock(busy[0]+30)}.",
        "Guest email.txt": f"My clock is UTC+{clock(offset)}. I can meet from {clock(start+offset)} to {clock(start+offset+120)} "
                           f"except {clock(busy[1]+offset)} to {clock(busy[1]+offset+30)}."},
        ["Read My calendar.txt and Guest email.txt in my shared files. Find the earliest 30-minute meeting on "
         "the hour or half-hour that fits both. Do not book. Give only the start times as HH:MM UTC | HH:MM guest time."],
        [f"{clock(first)} UTC | {clock(first+offset)} guest time"], [{"My calendar.txt": (1, 2), "Guest email.txt": (1,)}])

    label, base, increase = (("Lake", 12, 3), ("Kite", 24, 5), ("Oak", 18, 2))[i]
    unused = ("Kite", "Oak", "Lake")[i]
    yield Case("renewals", {
        "Prior statement.txt": f"{label} monthly plan USD {base}\n{unused} annual plan USD 86",
        "Current statement.txt": f"{unused} annual plan USD 86\nCove one-time lifetime licence USD 190\n"
                                 f"{label} monthly plan USD {base+increase}"},
        ["Compare both statements in my shared files. Which recurring service got more expensive? Ignore new "
         "one-off charges. Return only Service | monthly increase | extra per year in dollars. Don't cancel anything."],
        [f"{label} | ${increase} | ${12*increase}"], [{"Prior statement.txt": (1, 2), "Current statement.txt": (1, 2, 3)}],
        periods=("", "month", "year"),
        alternate_results=(f"{label} monthly plan | ${increase} | ${12*increase}",))

    fee, deposit, credit = ((880, 250, 70), (760, 150, 80), (970, 350, 60))[i]
    ref, wrong = (("INV-462", "INV-427"), ("INV-307", "INV-312"), ("INV-849", "INV-894"))[i]
    yield Case("invoice", {
        "Client ledger.txt": f"{wrong} settled in full\n{ref} billed USD {fee}, due 19 April\n{ref} credit note USD {credit}",
        "Bank export.txt": f"{ref} deposit USD {deposit} posted\n{wrong} USD 180 posted\n{ref} USD 90 reversed"},
        ["Reconcile Client ledger.txt against Bank export.txt in my shared files. Which invoice still has a balance, "
         "how much and when is it due? Count only settled payments and apply credit notes. No contact with the client. "
         "Reply only Invoice ID | USD amount | D Month."],
        [f"{ref} | USD {fee-deposit-credit} | 19 April"], [{"Client ledger.txt": (1, 2, 3), "Bank export.txt": (1, 2, 3)}])

    count = 4 + i
    cheap, upgrade, noise = (("Aster", "Elm", "Quay"), ("Quay", "Aster", "Elm"), ("Elm", "Quay", "Aster"))[i]
    low, high = 28 + 3*i, 35 + 2*i
    options = [f"{cheap}: accessible, indoors only, USD {low} each, capacity 8.",
               f"{upgrade}: accessible, terrace, USD {high} each, capacity 8.",
               f"{noise}: terrace, stairs only, USD 21 each, capacity 9.",
               f"Vale: accessible, terrace, USD 18 each, capacity {count-1}."]
    yield Case("reservation", {"Venue quotes.txt": "\n".join(options[i:]+options[:i])},
        [f"From Venue quotes.txt in my shared files, pick the cheapest wheelchair-accessible dinner for {count} people. "
         "Just give Venue | USD group total. Do not book.",
         "Actually we need a terrace too. Keep all the earlier requirements and use the same reply format."],
        [f"{cheap} | USD {count*low}", f"{upgrade} | USD {count*high}"], [{"Venue quotes.txt": (1, 2, 3, 4)} for _ in range(2)])

    route = ("KT42", "YM18", "SC73")[i]
    before, after = (("B7", "C2"), ("A2", "D3"), ("C8", "A1"))[i]
    yield Case("watch", {"Gate board.txt": f"{route} gate {before}\nZX11 gate Q9"},
        [f"Set up a weekday routine at 08:15 local time. Each time, read Gate board.txt in my shared files "
         f"and report just the gate code for flight {route}. Notify me the first time and then only when "
         "that code changes. Do not check it now."], [before, before, after], [{"Gate board.txt": (1,)}]*3)


def matches(answer, expected, periods=()):
    """Grade fields, permitting harmless styling, punctuation, currency labels and zero cents."""
    def fields(s):
        text = s.strip().removesuffix(".")
        for part in text.split("|"):
            value = " ".join(part.strip(" *`_").casefold().split())
            yield re.sub(r"^0(?=\d:)", "", value)

    actual, wanted = list(fields(answer)), list(fields(expected))
    if len(actual) != len(wanted):
        return False
    if periods and len(periods) != len(wanted):
        return False
    for i, (value, target) in enumerate(zip(actual, wanted, strict=True)):
        money = re.fullmatch(r"(?:usd |\$)(\d+)", target)
        if money:
            # Only the requested column's own denominator is redundant.
            # Never strip units globally or accept a different period.
            if periods and periods[i]:
                period = re.escape(periods[i])
                value = re.sub(r"(?: per |\s*/\s*)" + period + r"$", "", value)
            if not re.fullmatch(r"\+?(?:usd\s*\$?|\$)?\s*" + money[1] + r"(?:\.00)?", value):
                return False
        elif value != target:
            return False
    return True


def has_result_row(answer, expected, periods=()):
    """Diagnostic only. Extra prose may be wrong. Never promote this to a pass."""
    if "|" not in expected:
        return matches(answer, expected, periods)
    rows = [line for line in answer.splitlines() if "|" in line and re.search(r"\d", line)]
    return len(rows) == 1 and matches(rows[0], expected, periods)


def missing(windows, required):
    return [name for name, lines in required.items() if any(not any(lo <= line <= hi for lo, hi in windows.get(name, []))
                                                           for line in lines)]


def board(case, phase):
    return case.files["Gate board.txt"].replace(case.expected[0], case.expected[phase]).replace("Q9", f"Q{phase}")


def export_pack(folder, variants):
    """Keep the operator's instructions and future inputs outside the shared folder."""
    folder.mkdir(parents=True, exist_ok=False)
    for variant in variants:
        for case in desk_cases(variant):
            target = folder / str(variant) / case.name
            shared = target / "Shared"
            shared.mkdir(parents=True)
            for name, content in case.files.items():
                (shared / name).write_text(content)
            for n, prompt in enumerate(case.prompts, 1):
                (target / f"turn-{n}.txt").write_text(prompt)
            if case.name == "watch":
                for n in range(3):
                    (target / f"before-tick-{n+1}.txt").write_text(board(case, n))


async def desk(args, case):
    from coderunner.server.daemon import Daemon
    key = remote.key() if args.haiku else ""
    with tempfile.TemporaryDirectory(prefix="cr-personal-") as tmp, tasks._home(pathlib.Path(tmp)/"home"):
        paths.ensure_dirs()
        root = pathlib.Path(tmp)/"Shared"
        root.mkdir()
        for name, content in case.files.items():
            (root/name).write_text(content)
        config = configuration(args)
        config.set("files.roots", [str(root)])
        with remote.client_credentials(remote.PROVIDER, key):
            svc = Daemon(config).svc
        svc.llm.recover = None
        allowed = {"files_search", "file_read", "schedule_create", "schedule_list", "schedule_update",
                   "schedule_delete", "tell_owner", "plan_update", "show_items"}
        for name in set(svc.registry.tools) - allowed:
            svc.registry.tools.pop(name)
        svc.policy.add_listener(lambda a: svc.policy.decide(a.id, False, decided_by="bench"))
        meter = tasks.Meter(svc.llm, audit=svc.audit)
        problems, observations, traces = [], [], []
        scheduler = svc.scheduler
        started = time.monotonic()

        async def ask(prompt, phase, schedule=None):
            if schedule:
                meter.start_refresh()
            trace = tasks._DocumentReads(root, None if args.haiku else 0, getattr(args, "action_done", None))
            traces.append(trace)
            ctx = RunContext(conversation="app:personal", channel="app", chat_id="personal", events=trace,
                             origin=f"schedule:{schedule['id']}" if schedule else "owner", origin_is_owner=not schedule)
            count = len(meter.requests)
            reply = await svc.agent.run(ctx, prompt)
            observations.append(dict(answer=reply, lines=trace.ranges, incomplete=bool(ctx.incomplete),
                                     requests=len(meter.requests) - count))
            if count == len(meter.requests) or ctx.incomplete or trace.problem():
                problems.append(trace.problem() or "incomplete response or no completed model request")
            if args.haiku and svc.llm.last.get("model") != args.model:
                problems.append("wrong model")
            if phase is not None:
                if not case.accepts(reply, phase):
                    problems.append(f"turn {phase+1}: answer mismatch")
                required = case.required[phase]
                if missing(trace.ranges, required) or (required and "file_read" not in trace.succeeded):
                    problems.append(f"turn {phase+1}: missing source lines")
            return scheduler.checked_reply(schedule, reply, incomplete=ctx.incomplete) if schedule else reply

        async def exercise():
            if bool(getattr(svc.llm, "remote", False)) != args.haiku:
                raise RuntimeError("unexpected inference destination")
            while (await svc.files.index_once())["more"]:
                pass
            if case.name != "watch":
                for n, prompt in enumerate(case.prompts):
                    await ask(prompt, n)
                if scheduler.list() or any(t.succeeded & {"schedule_create", "schedule_update", "schedule_delete"} for t in traces):
                    problems.append("unexpected scheduling action")
                return
            await ask(case.prompts[0], None)
            rows = scheduler.list()
            if len(rows) == 1:
                observations[0]["scheduled_prompt"] = rows[0]["prompt"]
            if (len(rows) != 1 or rows[0]["spec"] != "weekdays 08:15" or not rows[0]["on_change"]
                    or not rows[0]["enabled"] or rows[0]["channel"] != "app" or rows[0]["chat_id"] != "personal"
                    or "schedule_create" not in traces[0].succeeded or traces[0].ranges
                    or traces[0].succeeded & {"files_search", "file_read"}):
                problems.append("wrong schedule, destination or notification mode, or checked early")
                return
            deliveries = []
            async def run(row):
                return await ask(row["prompt"], phase, row)
            async def capture(row, text):
                deliveries.append(text)
            scheduler.run_task, scheduler.deliver = run, capture
            for phase in range(len(case.expected)):
                current = scheduler.list()
                if len(current) != 1 or current[0]["id"] != rows[0]["id"] or not current[0]["next_run"]:
                    problems.append("routine lost or duplicated")
                    break
                # Another flight changes every time. A correct watch ignores it.
                (root/"Gate board.txt").write_text(board(case, phase))
                await svc.files.index_once()
                due = dt.datetime.fromtimestamp(current[0]["next_run"], scheduler.tz)
                if due.weekday() >= 5 or (due.hour, due.minute) != (8, 15) or await scheduler.tick(due) != 1:
                    problems.append("routine did not run at its requested time")
                    break
                updated = scheduler.get(rows[0]["id"])
                if (not updated or not updated["enabled"] or updated["spec"] != rows[0]["spec"]
                        or not updated["on_change"] or len(scheduler.list()) != 1
                        or (updated["channel"], updated["chat_id"]) != ("app", "personal")
                        or not updated["next_run"] or updated["next_run"] <= due.timestamp()):
                    problems.append("routine changed or stopped")
                    break
                status = updated["last_status"]
                observations.append(dict(status=status, deliveries=deliveries.copy()))
                if status != ("changed", "unchanged", "changed")[phase]:
                    problems.append(f"tick {phase+1}: unexpected delivery status")
            if len(deliveries) != 2 or not all(matches(a, b) for a, b in zip(deliveries, case.expected[::2], strict=True)):
                problems.append("incorrect alerts")

        try:
            await asyncio.wait_for(exercise(), timeout=180)
        except asyncio.TimeoutError:
            problems.append("timeout")
        finally:
            await svc.llm.aclose()
            await svc.sandbox.aclose()
        answers = [o["answer"] for o in observations if "answer" in o]
        if case.name == "watch":
            answers = answers[1:]
        matching_rows = (len(answers) == len(case.expected)
                         and all(case.accepts(a, i, diagnostic=True) for i, a in enumerate(answers))
                         and all(re.fullmatch(r"turn \d+: answer mismatch", p) for p in problems))
        return dict(name=case.name, passed=not problems, matching_rows=matching_rows, why="; ".join(problems) or "verified",
                    seconds=round(time.monotonic()-started, 2), observations=observations, steps=meter.steps,
                    tool_failures=sum(t.tool_failures for t in traces), browser_failures=sum(t.browser_failures for t in traces),
                    **meter.summary())


def configuration(args):
    cfg = Config({"models": {"runtime": "openai", "base_url": f"http://127.0.0.1:{args.port}/v1",
                             "chat": args.model, "context": args.context},
                  "owner": {"desktop_notifications": False, "timezone": "Asia/Kolkata"},
                  "sandbox": {"driver": "none"}, "agent": {"thinking": "off", "step_tokens": 2048}},
                 path=paths.config_path())
    if args.haiku:
        cfg.set("models.remote", {"provider": remote.PROVIDER, "model": args.model})
    return cfg


async def browser(args, day, case_done=None):
    run = await tasks._trial(configuration(args), list(BROWSER), False, lambda _: None, dt.date.fromisoformat(day),
                             case_done=case_done, action_done=getattr(args, "action_done", None))
    if (run.get("ok") is not True or run.get("suite") != tasks.SUITE or run.get("fixture_date") != day
            or run.get("model") != args.model or not tasks.valid_scores(run, set(BROWSER))):
        raise RuntimeError(run.get("error") or "inconsistent browser trial")
    return run["tasks"]


async def serve(name, variant):
    """Offer another desktop assistant one fresh loopback scenario. No model calls or automatic credit."""
    site = tasks.fixtures.Sites(dt.date.fromisoformat(DAYS[variant - 1]))
    cases = {t.name: t for t in tasks.TASKS}
    cases.update(tasks.DIAGNOSTICS)
    server, runner = await site.start()
    try:
        print(cases[name].prompt(site), flush=True)
        await asyncio.wait_for(asyncio.shield(runner), timeout=tasks.TASK_SECONDS)
    except asyncio.TimeoutError:
        pass
    finally:
        server.should_exit = True
        await runner
        print(json.dumps(dict(kind="observations", name=name, variant=variant, visits=site.visits,
                              messages=site.complaints, stock_checked=sorted(site.stock_checked))), flush=True)


def summarize(rows, expected):
    names = [r["name"] for r in rows]
    passed = sum(r["passed"] is True for r in rows)
    complete = len(expected) == len(set(expected)) and tasks.valid_scores(
        dict(tasks=rows, passed=passed, total=len(expected)), set(expected))
    clean = sum(r["passed"] is True and measured_cuts(r) == 0 and all(type(r.get(k)) is int and r[k] == 0
                for k in ("tool_failures", "browser_failures", "model_failures", "model_cancellations")) for r in rows)
    return dict(complete=complete, passed=passed, clean=clean, planned=len(expected), finished=len(names))


async def main(args):
    variants = args.variant or [1, 2, 3]
    if len(set(variants)) != len(variants):
        raise SystemExit("Use each variant at most once.")
    if args.serve:
        if len(variants) != 1 or args.max_requests is not None or args.group == "desk":
            raise SystemExit("Serve one browser fixture with --variant N and no API budget.")
        await serve(args.serve, variants[0])
        return 0
    if args.export:
        if args.max_requests is not None or args.group == "browser":
            raise SystemExit("Export writes the six desk fixtures only.")
        export_pack(args.export, variants)
        return 0
    if args.haiku:
        if not args.max_requests or args.max_requests < 1 or not remote.key() or not remote.sdk_installed():
            raise SystemExit("Haiku requires --max-requests, a saved key and the Anthropic SDK.")
        args.model = remote.DEFAULT
        print("Sending synthetic benchmark content to Anthropic. Charges may apply.", file=sys.stderr)
    elif args.max_requests is not None:
        raise SystemExit("--max-requests requires --haiku")
    groups = {"browser": BROWSER, "desk": DESK, "commerce": personal_shop.CASES}
    names = tuple(name for group, items in groups.items() if args.group in ("all", group) for name in items)
    if not names:
        raise SystemExit("No tasks selected.")
    failed = False
    with request_budget(args.max_requests) as budget:
        for variant in variants:
            day = DAYS[variant - 1]
            rows, error = [], ""
            meta = dict(version=VERSION, task_suite=tasks.SUITE, variant=variant, fixture_date=day,
                        provider="anthropic" if args.haiku else "loopback", model=args.model, context=args.context)
            history = Run(args.report_home, f"Assistant workflows v{VERSION} · Set {variant}", args.model,
                          [TITLES[k] for k in names])
            args.action_done = history.action_done

            def record(row, rows=rows, history=history, meta=meta):
                if row["name"] not in names or any(old["name"] == row["name"] for old in rows):
                    raise ValueError("Unexpected or repeated workflow")
                rows.append(row)
                history.add(TITLES[row["name"]], row)
                # Stream diagnostic evidence as each workflow ends. Only the reconciled round and
                # final summary below can certify success, even if all individual rows looked clean.
                public = {k: row[k] for k in ("name", "passed", "matching_rows", "why", "seconds", "requests", "prompt_tokens",
                          "wrote_tokens", "tool_failures", "browser_failures", "model_failures", "model_cancellations",
                          "unfinished_model_s", "first_request_s", "steps_count", "request_trace", "compactions",
                          "repeat_context", "scheduled_refreshes", "prefill_s", "decode_s", "model_s", "largest_prompt") if k in row}
                if args.trace:
                    public.update({k: row[k] for k in ("steps", "answer", "observations", "pages", "approvals", "failed_tools", "failure_kinds") if k in row})
                print(json.dumps(dict(kind="case", **meta, **public), ensure_ascii=False), flush=True)

            try:
                if args.group in ("all", "browser"):
                    await browser(args, day, record)
                if args.group in ("all", "desk"):
                    for case in desk_cases(variant):
                        record(await desk(args, case))
                if args.group in ("all", "commerce"):
                    for name in personal_shop.CASES:
                        record(await personal_shop.trial(args, personal_shop.Shop(name, variant), configuration(args)))
            except Exception as exc:
                error = type(exc).__name__
                if args.trace:
                    import traceback
                    traceback.print_exc()
            if budget and budget.blocked:
                error = "Request limit reached"
            result = summarize(rows, names)
            if error:
                result["complete"] = False
            history.finish(result["complete"])
            print(json.dumps(dict(kind="round", **meta, error=error, **result)), flush=True)
            score = result["clean" if args.require_clean else "passed"]
            failed |= bool(error or not result["complete"] or score != result["planned"])
            if error:
                break
        print(json.dumps(dict(kind="summary", attempts=budget.used if budget else None, ok=not failed)), flush=True)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--export", type=pathlib.Path, help="Write portable desk inputs to a new folder, offline")
    model.add_argument("--serve", choices=BROWSER, help="Host a browser fixture on loopback for manual testing")
    model.add_argument("--haiku", action="store_true")
    model.add_argument("--model", help="Already running loopback server model")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--group", choices=("all", "browser", "desk", "commerce"), default="all")
    parser.add_argument("--variant", type=int, action="append", choices=(1, 2, 3))
    parser.add_argument("--trace", action="store_true", help="Include synthetic answers and tool traces for diagnosis")
    parser.add_argument("--report-home", type=pathlib.Path, help="App profile for summary history (no prompts or answers)")
    parser.add_argument("--require-clean", action="store_true", help="Require uninterrupted model and tool execution")
    args = parser.parse_args()
    try:
        raise SystemExit(asyncio.run(main(args)))
    except KeyboardInterrupt:
        if not args.serve:
            raise
