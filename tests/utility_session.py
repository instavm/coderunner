"""Diagnostic utility conversations. One fresh, networkless Apple VM per session.

Only synthetic fixtures are accepted. CodeRunner can inspect and revise in one
workspace. The normal artifact checker runs once, after the agent has stopped.
Keep these results separate from the one-call utility benchmark.
"""
from __future__ import annotations

import asyncio
import ast
import hashlib
import inspect
import json
import re
import secrets
import shutil
import subprocess
import time
from contextlib import contextmanager
from unittest.mock import patch

from coderunner.agent import Agent, RunContext, delivery
from coderunner.agent.tools import Tool, ToolRegistry, sandbox_tools
from coderunner.models import tasks
from coderunner.sandbox.helpers import MODULES, with_helpers
from fakes import Svc
from utilities import runner
from utilities.cases import CASES
from utilities.environment import prepare_guest

# This code is sent to the isolated supervisor. The model has no access to
# the supervisor pipe, its environment or the validation process.
_DIALOGUE = r'''
import contextlib
assert os.geteuid() == 0 and sys.flags.isolated and os.listdir("/sys/class/net") == ["lo"]
task = json.loads(input())
checker = task.pop("checker")
describe_source = task.pop("describe")
probe = task.pop("probe")
inspect_inputs = task.pop("inspect_inputs")
child_execute = execute

def execute(source, work, uid, timeout):
    global execute
    # Return control to the ordinary independent checker after the dialogue.
    execute = child_execute
    # Match files_copy in the app. Only the staged workspace is visible to
    # this unprivileged probe, before any model code has run. No grading data.
    facts = {}
    with contextlib.suppress(subprocess.TimeoutExpired, ValueError):
        rc, raw, _ = child_execute(describe_source + "\n" + inspect_inputs, work, uid, 12)
        if not rc:
            facts = json.loads(raw)
    print(json.dumps(dict(ready=True, inputs=facts, inventory=_capabilities()[:800])), flush=True)
    last = (1, "", "No script executed")
    for i in range(5):
        message = json.loads(input())
        if message == {"finish": True}:
            return last
        if i == 4:
            raise ValueError("Execution budget exhausted")
        try:
            last = child_execute(message["code"], work, uid, timeout)
        except subprocess.TimeoutExpired:
            last = (1, "", "Execution timed out")
        rc, out, err = last
        if rc:
            err = execution_diagnostics("Error: " + err[-900:])
        code, files, _ = child_execute(probe, work, uid, 10)
        inventory = _capabilities() if not rc and message.get("inventory") is True else ""
        print(json.dumps(dict(rc=rc, stdout=out[:2000], stderr=err, inventory=inventory,
                              files={} if code else json.loads(files))), flush=True)

result = trial(task, checker, 14000, describe_source, inspect_after_error=True)
print(json.dumps(result), flush=True)
'''

_INPUTS = r'''
import json
from pathlib import Path
facts = {}
for item in sorted(Path(".").iterdir())[:20]:
    if item.is_symlink():
        continue
    try:
        details = describe(item)
    except Exception:
        details = {}
    facts[item.name] = details
print(json.dumps(facts))
'''

_PROBE = r'''
import json, os, re, shutil, stat
from pathlib import Path
files = {}
for folder in (Path("."), Path("/app/uploads/outputs")):
    for path in folder.iterdir():
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or not info.st_size or len(files) >= 64:
            continue
        if path.suffix.lower() == ".pdf":
            with path.open("rb") as stream:
                if not _pdf_envelope(stream, info.st_size):
                    continue
        files[path.name] = [info.st_ino, info.st_mtime_ns, info.st_size]
print(json.dumps(files))
'''


@contextmanager
def isolated_vm():
    """Boot the existing local image without a mount, network or forwarded credentials."""
    vm = "cr-dialogue-" + secrets.token_hex(8)
    subprocess.run(["container", "image", "inspect", runner.IMAGE], check=True, timeout=30,
                   stdout=subprocess.DEVNULL)
    try:
        subprocess.run(["container", "run", "--rm", "-d", "--network", "none", "--memory", "1G",
                        "--cpus", "2", "--entrypoint", "/bin/sleep", "--name", vm, runner.IMAGE, "1800"],
                       timeout=150, stdout=subprocess.DEVNULL, check=True)
        # Some installations supply offline dependencies separately from the
        # base image. Check the effective environment before staging any data.
        prepare_guest(vm, runner.command)
        runner.command(vm, (runner.ROOT / "fixtures.py").read_text() + """
import os
assert os.listdir('/sys/class/net') == ['lo']
Path('/tmp/reference').mkdir()
os.chdir('/tmp/reference')
inputs()
""")
        yield vm
    finally:
        subprocess.run(["container", "stop", vm], timeout=90, check=False, stdout=subprocess.DEVNULL)


def dependency_failure(stderr):
    """Classify failed imports without recording arbitrary identifiers or exception text."""
    detail = stderr[-1800:]
    for kind, pattern in (
        ("missing_module", r"ModuleNotFoundError: No module named '([\w.]+)'"),
        ("missing_export", r"ImportError: cannot import name '[^'\n]+' from '([\w.]+)'"),
        ("missing_attribute", r"AttributeError: module '([\w.]+)' has no attribute"),
    ):
        if match := re.search(pattern, detail):
            module = match[1].split(".")[0]
            known = {"PIL", "numpy", "scipy", "pypdf", "pikepdf", "pdfplumber", "pypdfium2",
                     "reportlab", "docx", "pptx", "openpyxl", "pymupdf", "soundfile"}
            return {"kind": kind, "module": module if module in known or module in MODULES else "other"}
    return None


class Session:
    def __init__(self, proc, action_done=None):
        self.proc = proc
        self.action_done = action_done
        self.files = {}
        self.calls = []
        self.rejected = 0
        self._observations = set()

    async def exchange(self, message, timeout=65):
        self.proc.stdin.write((json.dumps(message) + "\n").encode())
        await self.proc.stdin.drain()
        raw = await asyncio.wait_for(self.proc.stdout.readline(), timeout)
        if not raw:
            raise ValueError("Missing utility VM response")
        return json.loads(raw)

    async def run(self, args, ctx):
        code = args["code"]
        if not isinstance(code, str) or not 0 < len(code) <= 32000:
            return "Error: invalid script length"
        if len(self.calls) >= 4:
            self.rejected += 1
            ctx.wrap_now = True
            return "Error: execution budget exhausted"
        started = time.monotonic()
        result = await self.exchange({"code": with_helpers(code), "inventory": ctx.request_inventory})
        elapsed = time.monotonic() - started
        ctx.request_inventory = False
        previous, self.files = self.files, result["files"]
        # Record evidence of progress without retaining scripts, passwords, file
        # contents or arbitrary exception messages in the diagnostic report.
        errors = re.findall(r"\b([A-Za-z]{1,40}Error|Exception):", result["stderr"][:1200])
        # Same visible output and same file revisions. This is a diagnostic,
        # never a reason to suppress arbitrary code that may have side effects.
        observation = hashlib.sha256(json.dumps(
            [result["rc"], result["stdout"], result["stderr"], self.files], sort_keys=True
        ).encode()).digest()
        self.calls.append({"error": bool(result["rc"]), "workspace_files": sorted(self.files),
                           "execution_s": round(elapsed, 3),
                           "repeated_observation": observation in self._observations,
                           "exception": errors[-1] if result["rc"] and errors else "",
                           "changed": sorted(k for k, v in self.files.items() if previous.get(k) != v)
                           if self.calls else None, "script_length": len(code)})
        self._observations.add(observation)
        if result["rc"] and (dependency := dependency_failure(result["stderr"])):
            self.calls[-1]["dependency"] = dependency
        for module, source in MODULES.items():
            if f"<coderunner/{module}.py>" not in result["stderr"]:
                continue
            frames = re.findall(rf'File "<coderunner/{module}\.py>", line (\d{{1,5}})', result["stderr"][-2400:])
            if result["rc"] and frames and 0 < int(frames[-1]) <= len(source.read_text().splitlines()):
                self.calls[-1]["helper_frame"] = [module, int(frames[-1])]
        if self.action_done:
            self.action_done()
        parts = [result["stdout"], result["stderr"]]
        text = "\n".join(reversed(parts) if result["rc"] else parts).strip() or "(no output)"
        if result.get("inventory"):
            text = result["inventory"][:800] + "\n" + text
        left = 4 - len(self.calls)
        ctx.executions_remaining = left
        if not left:
            ctx.tools_exhausted = True
        note = (f"{left} of 4 Python calls remaining." if left else
                "No Python calls remain. Report the verified result or say what is incomplete.")
        return f"{text}\nWorkspace budget: {note}"


def server_diagnostics():
    # Keep the same dependency report even on images built before the server change.
    text = (runner.ROOT.parents[1] / "server.py").read_text()
    functions = [ast.get_source_segment(text, f) for f in ast.parse(text).body
                 if isinstance(f, ast.FunctionDef) and f.name in ("_capabilities", "execution_diagnostics")]
    if len(functions) != 2:
        raise ValueError("Missing server diagnostics")
    return "\n".join(functions)


async def diagnose(vm, name, model, *, action_done=None):
    group, brief = CASES[name]
    if not brief or name == "password":
        # This oracle also checks the exact generator source. A dialogue has multiple scripts.
        raise ValueError("Needs a different evaluator")
    task = dict(name=name, group=group, brief=brief, code="", checker=(runner.ROOT / "checks.py").read_text(),
                describe=runner.DESCRIBE.read_text(), inspect_inputs=_INPUTS,
                probe=inspect.getsource(delivery._pdf_envelope) + _PROBE)
    source = "\n".join([(runner.ROOT / "guest.py").read_text(), server_diagnostics(), _DIALOGUE])
    svc = Svc({"agent": {"thinking": "off", "step_tokens": 3600, "max_steps": 4}})
    svc.llm = model
    proc = await asyncio.create_subprocess_exec("container", "exec", "-i", vm, "python3", "-I", "-u", "-c", source,
                                                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                limit=1024 * 1024)
    previous_chat = model.chat
    try:
        session = Session(proc, action_done)
        ready = await session.exchange(task)
        if ready.get("ready") is not True or not isinstance(ready.get("inputs"), dict):
            raise ValueError("Utility workspace did not start")
        original = next(t for t in sandbox_tools(svc) if t.name == "run_python")
        description = original.description + " This workspace allows four Python calls including inspection and verification."
        registry = ToolRegistry(svc, [Tool(original.name, description, original.parameters,
                                           session.run, sandbox_output=True)])
        agent = Agent(svc, model, registry)
        ctx = RunContext("app:utility", origin="owner", origin_is_owner=True)
        ctx.workspace_summary = "\n".join([ready["inventory"], *(
            f"- {json.dumps(name)}: {json.dumps(details)[:400]}" for name, details in ready["inputs"].items()
        )])
        meter = tasks.Meter(model, audit=svc.audit)
        started = time.monotonic()
        with patch.object(delivery, "_stamp", side_effect=lambda key: session.files.get(key)):
            await asyncio.wait_for(agent.run(ctx, brief + "\nUse the offline Python workspace. Inputs are in the current "
                                             "directory. Save files there or under /app/uploads/outputs. "
                                             "Verify the saved result before finishing."), 1200)
        verdict = await session.exchange({"finish": True}, timeout=80)
        if await asyncio.wait_for(proc.wait(), 15):
            raise ValueError("Utility VM stopped before completing verification")
        if name == "qr" and verdict["status"] == "passed":
            verdict = runner.check_qr(verdict.pop("raster"))
        reason = verdict.get("reason", "")
        last_error = bool(session.calls and session.calls[-1]["error"])
        if last_error:
            reason = (reason + ". " if reason else "") + "Final execution failed"
        if session.rejected:
            reason = (reason + ". " if reason else "") + "Execution budget exhausted"
        elif ctx.incomplete and not reason:
            reason = "Agent did not complete the response"
        return dict(name=name, model=model.model, mode="diagnostic-session", version=5,
                    staged_inputs=len(ready["inputs"]), inventory_available=bool(ready["inventory"]),
                    seconds=round(time.monotonic()-started, 2),
                    passed=bool(session.calls and verdict["status"] == "passed" and not last_error
                                and not ctx.incomplete and not session.rejected),
                    artifact=verdict["status"], incomplete=ctx.incomplete, why=reason,
                    attempts=session.calls, over_budget=session.rejected,
                    tool_failures=sum(c["error"] for c in session.calls) + session.rejected,
                    browser_failures=0, **meter.summary())
    finally:
        model.chat = previous_chat
        proc.stdin.close()
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        svc.store.close()
        shutil.rmtree(svc.tmp, ignore_errors=True)
