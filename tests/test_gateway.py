import types
import asyncio
import os
import pathlib
import unittest
from unittest import mock

import httpx

from coderunner.agent import build_registry
from coderunner.server.gateway import admin_app, sandbox_app
from coderunner.core.llm import LLM
from fakes import FakeOpenAI, Svc

SANDBOX = "sandbox-token-0123456789abcdefghijklmnop"
ADMIN = "admin-token-0123456789abcdefghijklmnopq"


class FakeDaemon:
    def __init__(self, svc):
        self.svc = svc
        self.messages = []

    async def status(self):
        return {"ok": True}

    async def handle_message(self, channel, chat_id, text, origin=""):
        self.messages.append((channel, chat_id, text, origin))
        return f"echo: {text}"


class SandboxGatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_auth_and_model_proxy(self):
        with FakeOpenAI() as fake:
            fake.script = [{"role": "assistant", "content": "hi there"}]
            svc = Svc()
            svc.llm = LLM(fake.base_url, "qwen-test")
            app = sandbox_app(svc)
            self.addAsyncCleanup(svc.llm.aclose)
            async with (app.app.router.lifespan_context(app.app),
                        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as client):
                self.assertEqual((await client.get("/health")).status_code, 200)
                self.assertEqual((await client.post("/v1/chat/completions", json={})).status_code, 401)
                wrong = {"Authorization": "Bearer " + ADMIN}
                self.assertEqual((await client.post("/v1/chat/completions", json={}, headers=wrong)).status_code, 401)
                ok = {"Authorization": "Bearer " + SANDBOX}
                response = await client.post("/v1/chat/completions", headers=ok, json={
                    "model": "coderunner", "messages": [{"role": "user", "content": "hello"}]})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["choices"][0]["message"]["content"], "hi there")
                self.assertEqual(fake.requests[-1]["model"], "qwen-test")
                fake.script = [{"role": "assistant", "content": "streamed"}]
                async with client.stream("POST", "/v1/chat/completions", headers=ok, json={
                        "stream": True, "messages": [{"role": "user", "content": "x"}]}) as stream:
                    body = b"".join([chunk async for chunk in stream.aiter_raw()])
                self.assertIn(b"streamed", body)
                # The sandbox surface has no owner endpoints.
                self.assertEqual((await client.get("/api/approvals", headers=ok)).status_code, 404)

    async def test_no_fetch_in_none_mode(self):
        svc = Svc({"sandbox": {"network": "none"}})
        svc.llm = LLM("http://127.0.0.1:9/v1", "m")
        app = sandbox_app(svc)
        self.addAsyncCleanup(svc.llm.aclose)
        async with (app.app.router.lifespan_context(app.app),
                    httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as client):
            response = await client.post("/v1/egress/fetch", headers={"Authorization": "Bearer " + SANDBOX},
                                         json={"url": "https://pypi.org/"})
            self.assertEqual(response.status_code, 403)


class AdminGatewayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.svc = Svc()
        self.svc.registry = build_registry(self.svc)
        self.daemon = FakeDaemon(self.svc)
        self.app = admin_app(self.svc, self.daemon)

    def client(self, base="http://127.0.0.1:8224"):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url=base)

    async def test_chat_confirms_destination_before_forwarding_history(self):
        self.svc.llm = LLM("https://inference.example.org/v1", "sample")
        self.addAsyncCleanup(self.svc.llm.aclose)
        async with self.client() as client:
            body = {"message": "Check my itinerary"}
            headers = {"Authorization": "Bearer " + ADMIN}
            review = await client.post("/api/chat", json=body, headers=headers)
            self.assertEqual((review.status_code, review.json()["destination"]), (409, "inference.example.org"))
            self.assertFalse(self.daemon.messages)
            body.update(confirm_remote=True, remote_review=review.json()["remote_review"])
            sent = await client.post("/api/chat", json=body, headers=headers)
            self.assertEqual(sent.json()["reply"], "echo: Check my itinerary")

    def test_cli_does_not_grant_remote_consent_for_piped_input(self):
        from coderunner import cli
        requests = []

        def request(config, method, path, body=None, **kwargs):
            if method == "GET":
                return []
            requests.append(body)
            return {"destination": "server.example", "remote_review": "test"}

        with mock.patch.object(cli, "_admin", request), mock.patch("sys.stdin.isatty", return_value=False):
            self.assertIn("Nothing sent", cli._chat_once(self.svc.config, "Check receipts", "one"))
        self.assertEqual(len(requests), 1)

    async def test_voice_messages_are_transcribed_and_removed(self):
        class FakeVoice:
            def __init__(self):
                self.seen = []

            def available(self):
                return True

            async def transcribe(self, path):
                self.seen.append((str(path), pathlib.Path(path).read_bytes()))
                return "what is on my calendar"

        admin = {"Authorization": "Bearer " + ADMIN}
        async with self.client() as client:
            self.assertEqual((await client.post("/api/voice", content=b"x", headers=admin)).status_code, 503)
            self.svc.voice = FakeVoice()
            self.assertEqual((await client.post("/api/voice", content=b"OggS")).status_code, 401)
            response = await client.post("/api/voice", content=b"OggS audio", headers=admin)
            self.assertEqual(response.json(), {"text": "what is on my calendar"})
            path, data = self.svc.voice.seen[0]
            self.assertEqual(data, b"OggS audio")
            self.assertFalse(os.path.exists(path))
            self.assertEqual((await client.post("/api/voice", content=b"", headers=admin)).status_code, 400)
            with mock.patch("coderunner.server.gateway.VOICE_LIMIT", 4):
                self.assertEqual((await client.post("/api/voice", content=b"12345", headers=admin)).status_code, 413)
            self.assertEqual(len(self.svc.voice.seen), 1)

    async def test_mcp_over_http_offers_the_tools_behind_the_owner_token(self):
        from mcp.client.session import ClientSession
        from mcp.client.streamable_http import streamablehttp_client
        from coderunner.agent.memory import Memory
        self.svc.memory = Memory(self.svc.store, self.svc.audit)      # the fake has no memory of its own
        self.svc.registry = build_registry(self.svc)
        self.app = app = admin_app(self.svc, self.daemon)

        def factory(headers=None, timeout=None, auth=None, **_):
            return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8224",
                                     headers={**(headers or {}), "Authorization": "Bearer " + ADMIN}, timeout=30)

        async def names(path: str) -> set[str]:
            async with streamablehttp_client(f"http://127.0.0.1:8224{path}", httpx_client_factory=factory) as (r, w, _):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    return {t.name for t in (await session.list_tools()).tools}

        async with app.app.router.lifespan_context(app.app):        # OwnerAuth wraps the Starlette app
            everything, search = await names("/mcp"), await names("/mcp/search")
            self.assertTrue(search <= everything)
            self.assertIn("memory_search", search)
            self.assertTrue(everything - search)                          # the full endpoint offers more
            self.assertFalse({n for n in search if n.startswith("browser_") or n.startswith("schedule_")})
            async with streamablehttp_client("http://127.0.0.1:8224/mcp/search", httpx_client_factory=factory) as (r, w, _):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    saved = await session.call_tool("memory_save", {"text": "the owner likes window seats"})
                    self.assertFalse(saved.isError, saved)
                    found = await session.call_tool("memory_search", {"query": "window seats"})
                    self.assertIn("window seats", found.content[0].text)
            # Without the token the endpoint answers nothing.
            async with self.client() as client:
                response = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                                             headers={"Accept": "application/json, text/event-stream"})
                self.assertEqual(response.status_code, 401)

    async def test_requires_admin_token(self):
        async with self.client() as client:
            self.assertEqual((await client.get("/api/approvals")).status_code, 401)
            self.assertEqual((await client.get("/api/approvals",
                                               headers={"Authorization": "Bearer " + SANDBOX})).status_code, 401)
            response = await client.get("/api/approvals", headers={"Authorization": "Bearer " + ADMIN})
            self.assertEqual(response.status_code, 200)
            self.assertEqual((await client.get("/")).status_code, 200)

    async def test_pairing_cookie_and_csrf(self):
        admin = {"Authorization": "Bearer " + ADMIN}
        async with self.client() as client:
            code = (await client.post("/api/pair", headers=admin)).json()["code"]
            # Missing CSRF header and wrong codes are refused.
            self.assertEqual((await client.post("/pair", json={"code": code})).status_code, 400)
            self.assertEqual((await client.post("/pair", json={"code": "WRONG"},
                                                headers={"X-CodeRunner": "1"})).status_code, 403)
            paired = await client.post("/pair", json={"code": code, "name": "phone"}, headers={"X-CodeRunner": "1"})
            self.assertEqual(paired.status_code, 200)
            self.assertIn("cr_device", client.cookies)
            # Single use.
            self.assertEqual((await client.post("/pair", json={"code": code},
                                                headers={"X-CodeRunner": "1"})).status_code, 403)
            self.assertEqual((await client.get("/api/approvals")).status_code, 200)
            # Unsafe methods need the custom header and a same-origin Origin.
            self.assertEqual((await client.post("/api/chat", json={"message": "hi"})).status_code, 401)
            response = await client.post("/api/chat", json={"message": "hi"}, headers={"X-CodeRunner": "1"})
            self.assertEqual(response.json()["reply"], "echo: hi")
            cross = {"X-CodeRunner": "1", "Origin": "https://evil.example"}
            self.assertEqual((await client.post("/api/chat", json={"message": "x"}, headers=cross)).status_code, 401)

    async def test_pair_code_burns_after_failures(self):
        admin = {"Authorization": "Bearer " + ADMIN}
        async with self.client() as client:
            code = (await client.post("/api/pair", headers=admin)).json()["code"]
            for _ in range(5):
                await client.post("/pair", json={"code": "NOPE"}, headers={"X-CodeRunner": "1"})
            response = await client.post("/pair", json={"code": code}, headers={"X-CodeRunner": "1"})
            self.assertEqual(response.status_code, 403)

    async def test_tailscale_owner_restriction(self):
        self.svc.config.set("remote.owners", ["owner@example.com"])
        admin = {"Authorization": "Bearer " + ADMIN}
        async with self.client() as client:
            code = (await client.post("/api/pair", headers=admin)).json()["code"]
            await client.post("/pair", json={"code": code}, headers={"X-CodeRunner": "1"})
            self.assertEqual((await client.get("/api/approvals", headers={
                "Tailscale-User-Login": "owner@example.com"})).status_code, 200)
            self.assertEqual((await client.get("/api/approvals", headers={
                "Tailscale-User-Login": "friend@example.com"})).status_code, 401)

    async def test_mcp_clients_keep_taint(self):
        from coderunner.agent.tools import Tool
        seen = []

        async def read_page(args, ctx):
            return "page text"

        async def act(args, ctx):
            seen.append(ctx.tainted)
            return "done"

        self.svc.registry.tools["read_page"] = Tool("read_page", "", {"type": "object", "properties": {}},
                                                    read_page, untrusted=True)
        self.svc.registry.tools["act"] = Tool("act", "", {"type": "object", "properties": {}}, act)
        admin = {"Authorization": "Bearer " + ADMIN}
        async with self.client() as client:
            await client.post("/api/tools/act", headers=admin, json={"client": "c1"})
            await client.post("/api/tools/read_page", headers=admin, json={"client": "c1"})
            await client.post("/api/tools/act", headers=admin, json={"client": "c1"})
            await client.post("/api/tools/act", headers=admin, json={"client": "c2"})
        self.assertEqual(seen, [False, True, False])

    async def test_a_linked_file_opens_only_from_the_shared_folders_and_what_could_run_is_only_shown(self):
        import os
        import subprocess
        import tempfile
        from unittest import mock
        shared = pathlib.Path(tempfile.mkdtemp()).resolve()
        outside = pathlib.Path(tempfile.mkdtemp()).resolve()
        (shared / "Lease.pdf").write_bytes(b"%PDF")
        (shared / "run.command").write_text("echo hi")
        os.chmod(shared / "run.command", 0o700)
        (shared / "tool.py").write_text("print(1)")
        (outside / "secret.pdf").write_bytes(b"%PDF")
        self.svc.files = types.SimpleNamespace(folders=types.SimpleNamespace(
            inside=lambda path: shared in pathlib.Path(path).parents))
        ran = []

        def run(argv, **kwargs):
            ran.append(argv)
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        admin = {"Authorization": "Bearer " + ADMIN}
        with mock.patch("coderunner.server.gateway.subprocess.run", run), \
                mock.patch("coderunner.server.gateway.sys.platform", "darwin"):
            async with self.client() as client:
                post = lambda path: client.post("/api/files/open", json={"path": str(path)}, headers=admin)  # noqa: E731
                self.assertEqual((await post(shared / "Lease.pdf")).json(), {"opened": True, "shown": False})
                self.assertEqual((await post(shared / "run.command")).json(), {"opened": False, "shown": True})
                self.assertEqual((await post(shared / "tool.py")).json(), {"opened": False, "shown": True})
                self.assertEqual((await post(outside / "secret.pdf")).status_code, 404)
                self.assertEqual((await post(shared / "missing.pdf")).status_code, 404)
                self.assertEqual((await client.post("/api/files/open", json={"path": str(shared / "Lease.pdf")})).status_code, 401)
        self.assertEqual(ran, [["open", str(shared / "Lease.pdf")], ["open", "-R", str(shared / "run.command")],
                               ["open", "-R", str(shared / "tool.py")]])

    async def test_a_file_a_task_made_is_saved_to_downloads_and_opened_there_by_its_path_here_or_in_the_sandbox(self):
        import os
        import subprocess
        import tempfile
        from unittest import mock
        outputs = pathlib.Path(tempfile.mkdtemp()).resolve()
        elsewhere = pathlib.Path(tempfile.mkdtemp()).resolve()
        (outputs / "regional-restaurants-india.pdf").write_bytes(b"%PDF")
        (outputs / "setup.sh").write_text("echo hi")
        os.chmod(outputs / "setup.sh", 0o700)
        (elsewhere / "private.pdf").write_bytes(b"%PDF")
        (outputs / "link.pdf").symlink_to(elsewhere / "private.pdf")
        home = pathlib.Path(tempfile.mkdtemp()).resolve()
        user = pathlib.Path(tempfile.mkdtemp()).resolve()
        downloads = user / "Downloads"
        downloads.mkdir()
        (downloads / "setup.sh").write_text("someone else's")
        self.svc.files = None
        ran = []

        def run(argv, **kwargs):
            ran.append(argv)
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        admin = {"Authorization": "Bearer " + ADMIN}
        with mock.patch("coderunner.server.gateway.subprocess.run", run), \
                mock.patch("coderunner.server.gateway.sys.platform", "darwin"), \
                mock.patch("coderunner.files.attached.outputs_dir", return_value=outputs), \
                mock.patch("coderunner.core.paths.home", return_value=home), \
                mock.patch("pathlib.Path.home", return_value=user):
            async with self.client() as client:
                post = lambda path: client.post("/api/files/open", json={"path": str(path)}, headers=admin)  # noqa: E731
                pdf = str(downloads / "regional-restaurants-india.pdf")
                self.assertEqual((await post("/app/uploads/outputs/regional-restaurants-india.pdf")).json(),
                                 {"opened": True, "shown": False, "saved": pdf})
                # Clicked again, by its path here: the copy saved before, not a second one.
                self.assertEqual((await post(outputs / "regional-restaurants-india.pdf")).json(),
                                 {"opened": True, "shown": False, "saved": pdf})
                # A different file of that name is left alone; what could run is shown in Finder, not run.
                self.assertEqual((await post("/app/uploads/outputs/setup.sh")).json(),
                                 {"opened": False, "shown": True, "saved": str(downloads / "setup (2).sh")})
                # A link the sandbox left there leads nowhere outside it.
                self.assertEqual((await post("/app/uploads/outputs/link.pdf")).status_code, 404)
                self.assertEqual((await post("/app/uploads/outputs/../../../etc/hosts")).status_code, 404)
                gone = await post("/workspace/report.pdf")
                self.assertEqual(gone.status_code, 404)
                self.assertIn("inside the assistant's computer", gone.json()["error"])
        # What was opened is the copy in Downloads, never the file in the folder the sandbox writes.
        self.assertEqual(ran, [["open", pdf], ["open", pdf], ["open", "-R", str(downloads / "setup (2).sh")]])
        self.assertEqual(sorted(p.name for p in downloads.iterdir()),
                         ["regional-restaurants-india.pdf", "setup (2).sh", "setup.sh"])
        # The sandbox made the script executable; the copy in Downloads is not.
        self.assertFalse(os.stat(downloads / "setup (2).sh").st_mode & 0o111)
        self.assertEqual((downloads / "regional-restaurants-india.pdf").read_bytes(), b"%PDF")
        self.assertEqual((downloads / "setup.sh").read_text(), "someone else's")
        self.assertFalse(os.access(downloads / "setup (2).sh", os.X_OK))

    async def test_a_saved_file_is_still_named_when_nothing_here_can_open_it(self):
        import subprocess
        import tempfile
        from unittest import mock
        outputs = pathlib.Path(tempfile.mkdtemp()).resolve()
        (outputs / "report.pdf").write_bytes(b"%PDF")
        user = pathlib.Path(tempfile.mkdtemp()).resolve()
        self.svc.files = None
        admin = {"Authorization": "Bearer " + ADMIN}
        for problem in (FileNotFoundError(2, "No such file or directory: 'xdg-open'"),
                        subprocess.TimeoutExpired(["xdg-open"], 20)):
            with mock.patch("coderunner.server.gateway.subprocess.run", side_effect=problem), \
                    mock.patch("coderunner.server.gateway.sys.platform", "linux"), \
                    mock.patch("coderunner.files.attached.outputs_dir", return_value=outputs), \
                    mock.patch("coderunner.core.paths.home", return_value=pathlib.Path(tempfile.mkdtemp())), \
                    mock.patch("pathlib.Path.home", return_value=user):
                async with self.client() as client:
                    got = await client.post("/api/files/open", json={"path": "/app/uploads/outputs/report.pdf"},
                                            headers=admin)
            self.assertEqual((got.status_code, got.json()),
                             (200, {"opened": False, "shown": False, "saved": str(user / "Downloads" / "report.pdf")}))

    def test_a_copy_is_taken_without_following_a_link_at_any_step(self):
        import os
        import tempfile
        from unittest import mock
        from coderunner.files import attached
        outputs, home = (pathlib.Path(tempfile.mkdtemp()).resolve() for _ in range(2))
        secret = pathlib.Path(tempfile.mkdtemp()).resolve()
        (secret / "key.pdf").write_bytes(b"secret")
        (outputs / "real").mkdir()
        (outputs / "real" / "a.pdf").write_bytes(b"%PDF")
        (outputs / "dir").symlink_to(secret)                  # a folder swapped for a link
        (outputs / "real" / "b.pdf").symlink_to(secret / "key.pdf")
        os.mkfifo(outputs / "pipe")
        with mock.patch.object(attached, "outputs_dir", return_value=outputs), \
                mock.patch("coderunner.core.paths.home", return_value=home):
            self.assertEqual(attached.snapshot_output("real/a.pdf").read_bytes(), b"%PDF")
            for bad in ("dir/key.pdf", "real/b.pdf", "pipe", "../x", "real/../../x", ""):
                self.assertIsNone(attached.snapshot_output(bad), bad)

    async def test_the_search_box_asks_for_the_instant_answer_and_the_typing_search(self):
        asked = []

        class Index:
            async def search(self, query, kind=None, limit=8, typing=False):
                asked.append(("search", query, kind, limit, typing))
                return [{"path": "/d/full.pdf"}]

            async def keywords(self, query, kind=None, limit=8):
                asked.append(("keywords", query, kind, limit))
                return [{"path": "/d/quick.pdf"}]
        self.svc.files = Index()
        admin = {"Authorization": "Bearer " + ADMIN}
        async with self.client() as client:
            get = lambda path: client.get(path, headers=admin)  # noqa: E731
            quick = await get("/api/files?q=flower%20pho&limit=10&instant=1")
            self.assertEqual(quick.json(), [{"path": "/d/quick.pdf"}])
            full = await get("/api/files?q=flower%20pho&limit=10&typing=1")
            self.assertEqual(full.json(), [{"path": "/d/full.pdf"}])
            await get("/api/files?q=flower%20&typing=true&kind=image")
            await get("/api/files?q=flower")                             # the agent's and `coderunner find`'s search
            await get("/api/files?q=flower&typing=0&instant=no")
            self.assertEqual((await client.get("/api/files?q=flower&instant=1")).status_code, 401)
        self.assertEqual(asked, [("keywords", "flower pho", None, 10), ("search", "flower pho", None, 10, True),
                                 ("search", "flower ", "image", 8, True), ("search", "flower", None, 8, False),
                                 ("search", "flower", None, 8, False)])

    async def test_switching_a_source_off_goes_through_the_index(self):
        # The index drops the source's queued work and checks it again before each write; dropping the entries
        # here alone let a batch being embedded write them back.
        removed = []

        class Index:
            sources = types.SimpleNamespace(status=lambda: {"chosen": []})

            def remove_source(self, source):
                removed.append(source)
                return 1
        self.svc.files = Index()
        async with self.client() as client:
            answer = await client.post("/api/files", json={"source_remove": "messages"},
                                       headers={"Authorization": "Bearer " + ADMIN})
        self.assertEqual((answer.json(), removed), ({"chosen": []}, ["messages"]))

    async def test_a_found_folder_is_only_shown_in_finder_even_one_that_is_an_app(self):
        import subprocess
        import tempfile
        from unittest import mock
        shared = pathlib.Path(tempfile.mkdtemp()).resolve()
        outside = pathlib.Path(tempfile.mkdtemp()).resolve()
        (shared / "Taxes 2025").mkdir()
        (shared / "Tool.app" / "Contents").mkdir(parents=True)
        (shared / "Trip.pdf").mkdir()                                    # a folder named like a document
        self.svc.files = types.SimpleNamespace(folders=types.SimpleNamespace(
            inside=lambda path: shared in pathlib.Path(path).parents))
        ran = []

        def run(argv, **kwargs):
            ran.append(argv)
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        admin = {"Authorization": "Bearer " + ADMIN}
        with mock.patch("coderunner.server.gateway.subprocess.run", run), \
                mock.patch("coderunner.server.gateway.sys.platform", "darwin"):
            async with self.client() as client:
                post = lambda path: client.post("/api/files/open", json={"path": str(path)}, headers=admin)  # noqa: E731
                for name in ("Taxes 2025", "Tool.app", "Trip.pdf"):
                    self.assertEqual((await post(shared / name)).json(), {"opened": False, "shown": True})
                self.assertEqual((await post(outside)).status_code, 404)
        self.assertEqual(ran, [["open", "-R", str(shared / name)] for name in ("Taxes 2025", "Tool.app", "Trip.pdf")])

    async def test_the_app_tells_when_the_owner_takes_and_hands_back_the_screen(self):
        class FakeBrowser:
            owner_control = False

            def __init__(self):
                self.told = []

            def set_owner_control(self, on, origin="owner"):
                self.owner_control = on
                self.told.append((on, origin))

        admin = {"Authorization": "Bearer " + ADMIN}
        async with self.client() as client:
            # No browser: the switch is the screen's alone, and nothing fails.
            self.assertEqual((await client.post("/api/control", json={"on": True}, headers=admin)).json(), {"on": False})
            self.svc.browser = FakeBrowser()
            self.assertEqual((await client.post("/api/control", json={"on": True})).status_code, 401)
            # No screen in the sandbox: there is nothing to take, so the tasks do not wait.
            screen = {"available": False}

            async def desktop(start=False):
                return screen

            self.svc.sandbox = types.SimpleNamespace(desktop=desktop)
            self.assertEqual((await client.post("/api/control", json={"on": True}, headers=admin)).json(), {"on": False})
            screen = {"available": True}
            self.assertEqual((await client.post("/api/control", json={"on": True}, headers=admin)).json(), {"on": True})
            self.assertEqual((await client.get("/api/control", headers=admin)).json(), {"on": True})
            self.assertEqual((await client.post("/api/control", json={"on": False}, headers=admin)).json(), {"on": False})
        self.assertEqual(self.svc.browser.told, [(False, "admin-token"), (True, "admin-token"), (False, "admin-token")])

    async def test_decide_approval_over_api(self):
        from coderunner.safety.policy import Action
        admin = {"Authorization": "Bearer " + ADMIN}
        task = asyncio.create_task(self.svc.policy.check(Action("channel.send", "telegram:42", "Send hi"), wait=5))
        await asyncio.sleep(0.05)
        async with self.client() as client:
            pending = (await client.get("/api/approvals", headers=admin)).json()
            self.assertEqual(pending[0]["summary"], "Send hi")
            decided = await client.post(f"/api/approvals/{pending[0]['id']}", headers=admin,
                                        json={"allow": True, "scope": "once"})
            self.assertEqual(decided.json()["status"], "approved")
            self.assertEqual(decided.json()["decided_by"], "admin-token")
        self.assertTrue(await task)


if __name__ == "__main__":
    unittest.main()
