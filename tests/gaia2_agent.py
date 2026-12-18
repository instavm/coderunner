"""Run CodeRunner against Gaia2 over a paired, private simulator pipe."""
from __future__ import annotations

import asyncio
import hashlib
import json
import pathlib
import tempfile
from datetime import datetime

from coderunner.agent import Agent, RunContext
from coderunner.core import paths
from coderunner.core.config import Config
from coderunner.core.llm import LLM
from coderunner.eval.simulated_apps import registry
from coderunner.models import tasks
from coderunner.server.daemon import Daemon


class ActionCounts:
    """Count repeated calls by arguments, without exporting the arguments or treating repeats as failures."""

    def __init__(self, tools):
        self.kinds = {t["name"]: ("read" if t.get("read_only") is True else "write"
                                 if t.get("read_only") is False else "unknown") for t in tools}
        self.seen = set()
        self.repeats = dict(read=0, write=0, unknown=0)

    def record(self, name, arguments):
        digest = hashlib.sha256(json.dumps([name, arguments], sort_keys=True).encode()).digest()
        if digest in self.seen:
            self.repeats[self.kinds.get(name, "unknown")] += 1
        self.seen.add(digest)


class SimulatorStartupError(RuntimeError):
    """No scenario was ready for the agent. This is not a task verdict."""

    def __init__(self, code):
        self.code = code
        super().__init__({
            "launch": "The simulator worker could not be started",
            "timeout": "The simulator did not send its catalogue in time",
            "disconnect": "The simulator disconnected before sending its catalogue",
            "authentication": "Check SSH authentication on the simulator host before retrying",
        }[code])


async def exercise(process, scenario, endpoint, model, key, progress, *, context=32768, startup_timeout=None):
    """Keep the model and the production agent on this side of the simulator boundary."""
    async def read():
        line = await process.stdout.readline()
        if not line:
            raise EOFError("The simulation ended before reporting its verdict")
        return json.loads(line)

    async def write(**fields):
        process.stdin.write((json.dumps(fields) + "\n").encode())
        await process.stdin.drain()

    # ARE may finish its clock and validate while the model is still
    # generating. One reader owns the pipe, including during long generations.
    incoming = asyncio.Queue()
    ended = asyncio.Event()

    async def receive():
        try:
            while True:
                item = await read()
                incoming.put_nowait(item)
                if item["kind"] == "verdict":
                    break
        except Exception as exc:
            incoming.put_nowait(exc)
        finally:
            ended.set()

    async def next_event():
        item = await incoming.get()
        if isinstance(item, Exception):
            raise item
        return item

    lock = asyncio.Lock()
    actions = []
    failures = 0
    stopped = False

    async def dispatch(name, arguments):
        from coderunner.agent.tools import REPEATED_WRITE, reserve_write
        nonlocal failures, stopped
        async with lock:
            if stopped or ended.is_set():
                return "Error: the simulation ended."
            reservation = None
            if counts.kinds.get(name) == "write":
                reservation = reserve_write(ctx, name, arguments)
                if not reservation:
                    failures += 1
                    read_metrics["blocked_duplicate_writes"] = read_metrics.get("blocked_duplicate_writes", 0) + 1
                    return REPEATED_WRITE
            await write(kind="call", name=name, arguments=arguments)
            result = await next_event()
            if result["kind"] == "verdict":
                incoming.put_nowait(result)
                stopped = ctx.wrap_now = True
                return "Error: the simulation ended."
            if result["kind"] != "observation":
                raise ValueError("Unpaired simulated tool response")
            if result.get("stopped"):
                stopped = ctx.wrap_now = True
            for message in result.get("users", []):
                ctx.inbox.append({"text": message})
            # A simulator interruption can explicitly prove a write never ran.
            if reservation and result["executed"] is False:
                ctx.dispatched_writes.discard(reservation)
            if result["executed"]:
                counts.record(name, arguments)
                actions.append(name)
                progress("action", name)
            value = result["value"]
            if result.get("notifications") or (isinstance(value, dict) and "notifications" in value):
                ctx.batch_superseded = True
            failed = isinstance(value, str) and value.startswith("Error:")
            if failed:
                failures += 1
                if not result.get("notifications"):
                    return value
            if result.get("notifications"):
                read_metrics["updates"] = read_metrics.get("updates", 0) + len(result["notifications"])
                value = dict(result=value, notifications=result["notifications"])
            payload = json.dumps(dict(clock=result["clock"], result=value), ensure_ascii=False, separators=(",", ":"))
            return "Error: " + payload if failed else payload

    try:
        intro = await asyncio.wait_for(read(), startup_timeout)
    except asyncio.TimeoutError:
        raise SimulatorStartupError("timeout") from None
    except (EOFError, ConnectionError):
        raise SimulatorStartupError("disconnect") from None
    if intro.get("scenario") != scenario or intro["kind"] != "catalogue":
        raise ValueError("Unexpected scenario")
    counts = ActionCounts(intro["tools"])
    progress("catalogue", len(intro["tools"]))
    with tempfile.TemporaryDirectory(prefix="cr-gaia-") as tmp, tasks._home(pathlib.Path(tmp) / "home"):
        paths.ensure_dirs()
        config = Config({"models": {"runtime": "openai", "base_url": endpoint, "chat": model, "context": context},
                         "sandbox": {"driver": "none"}, "owner": {"desktop_notifications": False},
                         "agent": {"thinking": "off", "step_tokens": 2048}}, path=paths.config_path())
        svc = Daemon(config).svc
        await svc.llm.aclose()
        await svc.sandbox.aclose()
        svc.sandbox = None
        svc.llm = LLM(endpoint, model, api_key=key, timeout=240)
        read_metrics = {}
        svc.registry = registry(svc, intro["tools"], dispatch, metrics=read_metrics)
        svc.agent = Agent(svc, svc.llm, svc.registry)
        meter = tasks.Meter(svc.llm, audit=svc.audit)
        meter.read_actions = {name for name, kind in counts.kinds.items() if kind == "read"}
        dispatched_writes = set()
        turns = 0
        closed_during_planning = False
        incomplete = False
        receiver = asyncio.create_task(receive())
        try:
            while True:
                event = await next_event()
                if event["kind"] == "verdict":
                    if (event.get("agent") != "coderunner" or event.get("scenario") != scenario
                            or type(event.get("passed")) is not bool or not turns or not meter.requests):
                        raise ValueError("Missing CodeRunner execution or validation evidence")
                    # Preserve the official verdict separately. A successful side
                    # effect alone cannot certify that we finished the user's task.
                    verdict = dict(event, simulator_passed=event["passed"], incomplete=incomplete)
                    if incomplete and event["passed"]:
                        verdict.update(passed=False, why="incomplete reply")
                    return dict(**verdict, model=model, context=context, turns=turns, actions=actions, tool_failures=failures,
                                repeated_calls=counts.repeats, read_metrics=read_metrics,
                                closed_during_planning=closed_during_planning, browser_failures=0, **meter.summary())
                if event["kind"] != "turn":
                    raise ValueError("Unexpected simulator message")
                text = "\n".join(event["users"])
                # A notification advances the clock, not the owner's permission to
                # repeat a completed action. Only another user request starts a new set.
                if any(message.strip() for message in event["users"]):
                    dispatched_writes.clear()
                ctx = RunContext(dispatched_writes=dispatched_writes, conversation="app:simulation", channel="app", chat_id="simulation", origin="owner",
                                 origin_is_owner=True, request_time=datetime.fromisoformat(event["clock"]))
                if event["notifications"] or event["attachments"]:
                    ctx.taint()
                    data = json.dumps(dict(notifications=event["notifications"], attachments=event["attachments"]))
                    wrapped, _ = await svc.guard.wrap("use_app", data)
                    text += "\n" + wrapped
                previous = len(meter.requests)
                progress("turn", turns + 1)
                planner = asyncio.create_task(svc.agent.run(ctx, text))
                try:
                    await asyncio.wait((planner, receiver), return_when=asyncio.FIRST_COMPLETED)
                    if ended.is_set():
                        # The environment has closed. Preserve its official
                        # verdict and stop inference before attempting any write.
                        closed_during_planning = not planner.done()
                        stopped = True
                        answer = ""
                    else:
                        answer = planner.result()
                finally:
                    planner.cancel()
                    await asyncio.gather(planner, return_exceptions=True)
                incomplete |= bool(ctx.incomplete)
                if (not answer and not stopped) or len(meter.requests) == previous:
                    raise ValueError("No model-backed answer")
                turns += 1
                if not stopped and not ended.is_set():
                    progress("answer", len(meter.requests))
                    await write(kind="answer", text=answer)
                # A stopped simulator has already moved into validation.
                # Do not write to its closed pipe or swallow its verdict.
        finally:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
            await svc.llm.aclose()
            svc.store.close()
