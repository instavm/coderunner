"""Exercise an already running local sandbox. No inference provider or personal files.

Run with PYTHONPATH=.:tests, CODERUNNER_HOME pointing at the sandbox's installation.
The scripted model uses the production agent loop and the real file, Python and shell tools.
"""

import argparse
import asyncio
import json
import pathlib
import secrets
import shutil
from unittest.mock import AsyncMock

from coderunner.agent import Agent, RunContext, build_registry
from coderunner.core import paths
from coderunner.core.llm import LLM
from coderunner.sandbox.client import SandboxClient
from fakes import FakeOpenAI, Svc, tool_call


class IsolatedClient(SandboxClient):
    """Route the internal file kernel and the task's commands to the same disposable session."""

    def __init__(self, host):
        super().__init__(f"http://{host}:8222", paths.api_token_path().read_text().strip(), timeout=30)
        self.session = "check" + secrets.token_hex(8)

    async def start_session(self, session_id=None):
        return await super().start_session(self.session)

    async def execute(self, code, session_id=None):
        return await super().execute(code, self.session)

    async def shell(self, command, session_id="main", timeout=30, background=False):
        return await super().shell(command, self.session, timeout, background)

    async def cleanup(self):
        try:
            # Only remove the known fixture, even after an interrupted edit.
            path = "/tmp/" + self.session
            result = await self.execute(f"from pathlib import Path\np = Path('{path}')\n"
                                        "if p.exists():\n    (p / 'fare.py').unlink(missing_ok=True)\n    p.rmdir()")
            if result.get("stderr"):
                raise RuntimeError("Could not remove the sandbox test file")
        finally:
            try:
                await self.stop_session(self.session)
            finally:
                reset = await self._client.delete("/v1/shell/sessions/" + self.session)
                reset.raise_for_status()


async def check(client):
    svc = Svc()
    events = []
    svc.sandbox = client
    svc.policy.check = AsyncMock(return_value=True)  # scripted fixture, no request to the owner's app
    folder = "/tmp/" + client.session
    path = folder + "/fare.py"
    code = 'def fare(rides):\n    return 3 * (rides + 1)\n\nassert fare(4) == 12\nprint("Fare check passed")\n'
    try:
        with FakeOpenAI() as model:
            model.script = [
                tool_call("write_file", {"path": path, "content": code}, "write"),
                tool_call("run_shell", {"command": f"cd {folder} && python3 fare.py"}, "fail"),
                tool_call("edit_file", {"path": path, "old": "3 * (rides + 1)", "new": "3 * rides"}, "fix"),
                tool_call("run_shell", {"command": "python3 fare.py"}, "verify"),
                tool_call("run_python", {"code": f'exec(open("{path}").read())'}, "python"),
                {"role": "assistant", "content": "The fare check passed."},
            ]
            svc.llm = LLM(model.base_url, "test")
            svc.registry = build_registry(svc)
            ctx = RunContext(conversation="app:" + client.session, events=events.append)
            await Agent(svc, svc.llm, svc.registry).run(ctx, "Fix the fare calculation and check the result.")
    finally:
        if svc.llm:
            await svc.llm.aclose()
        svc.store.close()
        shutil.rmtree(svc.tmp)
    results = [e for e in events if e["type"] == "tool_done"]
    expected = [("write", True), ("fail", False), ("fix", True), ("verify", True), ("python", True)]
    if [(e["id"], e["ok"]) for e in results] != expected:
        raise RuntimeError(f"Unexpected command outcomes: {[(e['name'], e['ok']) for e in results]}")
    changes = [e for e in events if e["type"] == "file"]
    if [e["op"] for e in changes] != ["created", "edited"] or "3 * rides" not in changes[-1]["body"]:
        raise RuntimeError("Missing or incorrect file update")
    if "AssertionError" not in results[1]["preview"] or any("Fare check passed" not in e["preview"] for e in results[-2:]):
        raise RuntimeError("Unexpected program output")
    return [e for e in events if e["type"] in {"tool", "tool_done", "file"}]


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=["coderunner.local", "127.0.0.1"], default="coderunner.local")
    parser.add_argument("--events", type=pathlib.Path, help="Write a new JSON file for the Electron replay")
    args = parser.parse_args()
    client = IsolatedClient(args.host)
    try:
        if not await client.health():
            raise RuntimeError("Start the local sandbox before running this check.")
        await client.start_session()
        try:
            events = await check(client)
        finally:
            await client.cleanup()
    finally:
        await client.aclose()
    if args.events:
        with args.events.open("x") as out:
            json.dump(events, out)
    print("Passed: write, failing assertion, edit, shell retry, independent Python check and cleanup.")


if __name__ == "__main__":
    asyncio.run(main())
