"""Test the checkout's screen relay on an already running VM without starting a full daemon.

Run on Mac from the repository root with PYTHONPATH=.:tests and the sandbox
installation's CODERUNNER_HOME. The regular Electron check tests the installed
daemon separately. This test uses no model and records no screen contents.
"""

import asyncio
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import tempfile
from types import SimpleNamespace

import uvicorn

from coderunner.server.gateway import admin_app
from fakes import Svc
from live_sandbox_check import IsolatedClient


async def view(home, port, token):
    folder = Path(home) / "assistant"
    folder.mkdir(mode=0o700)
    (folder / "config.json").write_text(json.dumps({"gateway": {"admin_port": port}}))
    (folder / "admin-token").write_text(token)
    process = await asyncio.create_subprocess_exec(
        "app/node_modules/electron/dist/Electron.app/Contents/MacOS/Electron",
        "tests/js/run_hidden.js",
        "tests/js/live_screen_check.js",
        env={**os.environ, "CODERUNNER_HOME": home},
    )
    try:
        if await asyncio.wait_for(process.wait(), 50):
            raise RuntimeError("Electron did not confirm a live desktop")
    finally:
        if process.returncode is None:
            process.terminate()
            await process.wait()


async def run():
    client = IsolatedClient("coderunner.local")
    svc = Svc()
    try:
        if not (await client.desktop(start=False)).get("running"):
            raise RuntimeError("A running sandbox desktop is required")
        svc.sandbox = client
        svc.browser = SimpleNamespace(mode="computer", running=lambda: True)
        token = secrets.token_urlsafe(32)
        svc.admin_token = lambda: token
        app = admin_app(svc, SimpleNamespace(svc=svc))
        # Exercise the real auth middleware and routes. No chats or tools are exposed.
        routes = app.app.router.routes
        routes[:] = [
            route
            for route in routes
            if route.path in ("/api/computer", "/api/computer/screen")
        ]
        if len(routes) != 2:
            raise RuntimeError("Unexpected screen routes")
        with socket.socket() as sock, tempfile.TemporaryDirectory() as home:
            sock.bind(("127.0.0.1", 0))
            config = uvicorn.Config(
                app,
                access_log=False,
                log_level="error",
                lifespan="off",
                timeout_graceful_shutdown=3,
            )
            server = uvicorn.Server(config)
            task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                async with asyncio.timeout(12):
                    while not server.started and not task.done():
                        await asyncio.sleep(0.1)
                if not server.started:
                    raise RuntimeError("Screen relay failed to start")
                await view(home, sock.getsockname()[1], token)
            finally:
                server.should_exit = True
                await task
    finally:
        await client.aclose()
        shutil.rmtree(svc.tmp)


if __name__ == "__main__":
    asyncio.run(run())
