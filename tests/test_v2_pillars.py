"""Tests for v2 assistant pillars: QR pairing, owner profile, diff-aware routines, parallel reader,
ANE distiller, Mac browser login/session vault, quick actions, and partial-update auto-continue."""

from __future__ import annotations

import asyncio
import datetime
import threading
import unittest
from unittest import mock

import httpx

from coderunner.agent import profile, reader
from coderunner.agent.loop import KEEP_TRYING, Agent, RunContext
from coderunner.agent.scheduler import Scheduler
from coderunner.agent.tools import Tool, build_registry
from coderunner.browser import walls
from coderunner.core import qr
from coderunner.core.llm import LLM
from coderunner.core.store import Store
from coderunner.models import ane_llm
from coderunner.server.gateway import admin_app
from fakes import FakeOpenAI, Svc, tool_call
from test_agent import FakeBrowser


class QrAndProfileTests(unittest.TestCase):
    def test_qr_svg_generates_valid_matrix_and_svg(self):
        mat = qr.encode_matrix("https://my-mac.ts.net/pair?code=ABCD1234")
        self.assertEqual(len(mat), len(mat[0]))
        self.assertGreaterEqual(len(mat), 25)
        svg = qr.to_svg("https://my-mac.ts.net/pair?code=ABCD1234")
        self.assertTrue(svg.startswith("<svg "))
        self.assertIn("</svg>", svg)
        self.assertIn("<rect ", svg)

    def test_profile_save_render_and_secret_rejection(self):
        store = Store(":memory:")
        saved = profile.save(store, {"city": "Bengaluru", "home_airport": "BLR", "currency": "INR"})
        self.assertEqual(saved["city"], "Bengaluru")
        ctx = profile.render_context(store)
        self.assertIn("Home city: Bengaluru", ctx)
        self.assertIn("Home airport: BLR", ctx)

        with self.assertRaises(ValueError):
            profile.save(store, {"notes": "my key is sk-ant-api03-1234567890abcdef123456"})

    def test_login_wall_detection(self):
        login_html = "<html><head><title>Sign in - Example</title></head><body><h1>Sign in</h1><form><input type='email'><input type='password'></form></body></html>"
        self.assertTrue(walls.detect_login(walls.probe_from_html(login_html)))
        article_html = "<html><head><title>News</title></head><body>" + ("<p>Long article body text. </p>" * 120) + "</body></html>"
        self.assertFalse(walls.detect_login(walls.probe_from_html(article_html)))


class DiffAwareRoutineTests(unittest.IsolatedAsyncioTestCase):
    def test_price_only_changes_keep_units_conditions_and_precision(self):
        digest = Scheduler._reply_digest
        for pair in (("GBP 46", "46.00 GBP"), ("€45.5", "€ 45.50"), ("CAD 0.00", "0 CAD")):
            self.assertEqual(digest(pair[0]), digest(pair[1]))
        for changed in ("AUD 46", "$46", "CAD 46.01", "CAD 46 per month", "CAD 46 if booked now",
                        "about CAD 46", "CAD 46,00", "CAD 46.001", "-46 CAD"):
            self.assertNotEqual(digest(changed), digest("CAD 46"), changed)


    async def test_on_change_suppresses_unchanged_delivery_and_notifies_on_diff(self):
        store = Store(":memory:")
        audit = Svc().audit
        replies = ["Sony WH-1000XM6 is €329 at 09:00", "Sony WH-1000XM6 is €329 at 10:00", "Sony WH-1000XM6 dropped to €289 at 11:00"]
        delivered = []

        async def run_task(row):
            return replies.pop(0)

        async def deliver(row, text):
            delivered.append(text)

        sched = Scheduler(store, audit, run_task, deliver, tz="UTC")
        base = datetime.datetime(2026, 11, 27, 8, 0, tzinfo=datetime.timezone.utc)
        row = sched.add("Headphone watch", "every 30m", "Check price", on_change=True, now=base)
        self.assertTrue(row["on_change"])

        # Run 1 -> delivered ("changed")
        await sched._run(sched.get(row["id"]), base.timestamp())
        self.assertEqual(len(delivered), 1)
        self.assertEqual(sched.get(row["id"])["last_status"], "changed")

        # Run 2 (same price, different clock) -> suppressed ("unchanged")
        await sched._run(sched.get(row["id"]), base.timestamp() + 1800)
        self.assertEqual(len(delivered), 1)
        self.assertEqual(sched.get(row["id"])["last_status"], "unchanged")

        # Run 3 (price changed to €289) -> delivered!
        await sched._run(sched.get(row["id"]), base.timestamp() + 3600)
        self.assertEqual(len(delivered), 2)
        self.assertIn("€289", delivered[-1])


class ParallelReaderAndAneTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_read_many_extracts_blocks_private_and_flags_walls(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "wiki.example":
                body = (
                    "<html><head><title>Mount Everest</title></head><body>"
                    "<h1>Mount Everest</h1><p>Mount Everest is 8,848.86 metres high in Nepal and China. "
                    "First climbed in 1953 by Edmund Hillary and Tenzing Norgay. Additional geographic details "
                    "about the Mahalangur Himal sub-range of the Himalayas and climbing routes.</p>"
                    "</body></html>"
                )
                return httpx.Response(200, text=body, headers={"content-type": "text/html"})
            if request.url.host == "wall.example":
                return httpx.Response(403, text="<html><head><title>Just a moment...</title></head><body>Checking if the site connection is secure</body></html>",
                                      headers={"content-type": "text/html"})
            return httpx.Response(404, text="Not found", headers={"content-type": "text/html"})

        transport = httpx.MockTransport(handler)
        results = await reader.read_many(
            ["https://wiki.example/everest", "https://wall.example/page", "http://127.0.0.1:8224/secret"],
            focus="height and first climbed year",
            transport=transport,
        )
        self.assertEqual(len(results), 3)
        self.assertTrue(results[0]["ok"])
        self.assertIn("8,848.86", results[0]["content"])
        self.assertFalse(results[1]["ok"])
        self.assertTrue(results[1]["needs_browser"])
        self.assertFalse(results[2]["ok"])
        self.assertIn("Private or local", results[2]["error"])

    async def test_duplicate_addresses_share_one_fetch_but_later_checks_are_fresh(self):
        calls = []
        def site(request):
            calls.append(str(request.url))
            return httpx.Response(200, text="<p>" + "Body " * 150 + "</p>",
                                  headers={"content-type": "text/html"})

        first, second = "https://store.example/?v=1", "https://store.example/?v=2"
        with mock.patch.object(reader, "_fetch_one", wraps=reader._fetch_one) as fetch:
            transport = httpx.MockTransport(site)
            batch = await reader.read_many([first, first, " " + first, first, second], transport=transport)
            self.assertEqual([p["asked"] for p in batch], [first, second])
            await reader.read_many([first], transport=transport)
            self.assertEqual(fetch.await_count, 3)
        self.assertCountEqual(calls, [first, first, second])

    async def test_invalid_or_crashed_helper_is_unavailable(self):
        with mock.patch.object(ane_llm, "foundation_supported", return_value=True), \
                mock.patch.object(ane_llm, "_helper_binary", return_value="probe"), \
                mock.patch.object(ane_llm.subprocess, "run") as invoke:
            for status, output in [(-6, ""), (0, "{}"), (0, '{"available":"yes"}'), (1, '{"available":true}')]:
                invoke.return_value = mock.Mock(returncode=status, stdout=output)
                self.assertFalse(ane_llm.probe_foundation()["available"])

    async def test_incompatible_sdk_does_not_launch_helper(self):
        with mock.patch.object(ane_llm.platform, "mac_ver", return_value=("27.1", "", "")), \
                mock.patch.object(ane_llm.subprocess, "check_output", return_value="26.2"):
            self.assertFalse(ane_llm._compatible_sdk.__wrapped__())

    async def test_slow_optional_probe_does_not_block_readers(self):
        release = threading.Event()
        svc = Svc()
        try:
            with mock.patch.object(ane_llm, "probe_foundation",
                                   side_effect=lambda: {"available": release.wait(5)}) as probe:
                reads = asyncio.gather(*(ane_llm.ready_for_read(svc) for _ in range(3)))
                self.assertEqual(await asyncio.wait_for(reads, 2), [False] * 3)
                release.set()
                await svc._foundation_probe
                self.assertTrue(await ane_llm.ready_for_read(svc))
                probe.assert_called_once()
        finally:
            release.set()

    async def test_ane_distiller_probe_and_candidates(self):
        info = ane_llm.probe_foundation()
        self.assertIn("available", info)
        self.assertGreaterEqual(len(ane_llm.ANE_DISTILLER_CANDIDATES), 3)


class AutoContinueAndApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_premature_giveup_posts_partial_update_and_continues(self):
        with FakeOpenAI() as fake:
            svc = Svc()
            svc.browser = FakeBrowser("A page")
            svc.llm = LLM(fake.base_url, "test")
            svc.registry = build_registry(svc)
            fake.script = [
                tool_call("browser_open", {"url": "https://a.example/1"}),
                tool_call("browser_open", {"url": "https://a.example/2"}),
                tool_call("browser_open", {"url": "https://a.example/3"}),
                tool_call("browser_open", {"url": "https://a.example/4"}),
                {"role": "assistant", "content": "I couldn't finish Oakland because QuickFacts is down. San Jose is $3,325."},
                {"role": "assistant", "content": "Complete table: San Jose $3,325, Oakland $2,400, SF $3,100 ([a](https://a.example/1))."},
            ]
            emitted = []
            ctx = RunContext(conversation="cont-1", events=emitted.append)
            reply = await Agent(svc, svc.llm, svc.registry).run(ctx, "Find Bay Area rents")
            self.assertIn("Oakland $2,400", reply)
            self.assertTrue(any(e.get("type") == "interim" for e in emitted))
            self.assertTrue(any(e["event"] == "agent.auto_continue" for e in svc.audit.tail()))
            await svc.llm.aclose()

    async def added_after(self, name, args, result):
        """The messages the loop adds when a step fails four times and the answer says so, and that answer."""
        said = "I couldn't finish this: the step failed each time."
        with FakeOpenAI() as fake:
            svc = Svc()
            svc.browser, svc.sandbox = FakeBrowser("A page"), object()
            svc.llm = LLM(fake.base_url, "test")
            svc.registry = build_registry(svc)

            async def handler(args, ctx):
                return result
            svc.registry.tools[name] = Tool(name, "A step", {"type": "object", "properties": {"n": {"type": "integer"}}}, handler)
            fake.script = [tool_call(name, {**args, "n": n}) for n in range(4)] + [{"role": "assistant", "content": said}] * 3
            ctx = RunContext(conversation="cont-2")
            reply = await Agent(svc, svc.llm, svc.registry).run(ctx, "Do this for me")
            sent = [m["content"] for m in fake.requests[-1]["messages"] if m["role"] == "user"]
            await svc.llm.aclose()
        self.assertIn(said, reply)
        return [str(text) for text in sent if "Not a new request" in str(text)]

    async def test_an_unavailable_app_is_not_sent_to_the_web(self):
        self.assertEqual(await self.added_after("calendar_create", {}, "Error: not available right now."), [])

    async def test_unfinished_sandbox_work_is_tried_another_way_without_the_web(self):
        added = await self.added_after("run_shell", {}, "Error: no such file.")
        self.assertEqual(set(added), {KEEP_TRYING})
        self.assertNotRegex(KEEP_TRYING, r"site|source|portal|browser")

    async def test_profile_quick_actions_and_qr_pair_routes(self):
        import types
        svc = Svc()
        svc.config.set("gateway.admin_port", 8224)
        svc.admin_token = lambda: "tok-1234567890abcdef"
        svc.registry = types.SimpleNamespace(describe=lambda: [])
        daemon = types.SimpleNamespace(config=svc.config, svc=svc)
        app = admin_app(svc, daemon)
        headers = {"Authorization": "Bearer tok-1234567890abcdef", "X-CodeRunner": "1"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as c:
            rp = await c.patch("/api/profile", headers=headers, json={"city": "Bengaluru", "currency": "INR"})
            self.assertEqual(rp.status_code, 200)
            self.assertEqual(rp.json()["profile"]["city"], "Bengaluru")
            rg = await c.get("/api/profile", headers=headers)
            self.assertEqual(rg.json()["profile"]["currency"], "INR")

            with mock.patch("coderunner.connectors.macos.notes_create", return_value="Created note"):
                rn = await c.post("/api/actions/quick", headers=headers, json={"kind": "note", "title": "Trip", "body": "Day 1..."})
                self.assertEqual(rn.status_code, 200)
                self.assertTrue(rn.json()["ok"])

            with mock.patch("coderunner.server.remote.status", return_value={"serving": True, "url": "https://mac.ts.net/"}):
                rpair = await c.post("/api/pair", headers=headers, json={})
                self.assertEqual(rpair.status_code, 200)
                data = rpair.json()
                self.assertIn("<svg ", data["qr_svg"])
                self.assertTrue(data["url"].startswith("https://mac.ts.net/pair?code="))

            rane = await c.get("/api/ane/distiller", headers=headers)
            self.assertEqual(rane.status_code, 200)
            self.assertIn("candidates", rane.json())


class BrowserIdentityTests(unittest.IsolatedAsyncioTestCase):
    def test_chrome_identity_and_headers_match_running_version(self):
        import pathlib
        from coderunner.browser import identity, launcher
        import desktop

        full, major = identity.parse_chrome_version("Chrome/158.0.8127.88")
        self.assertEqual((full, major), ("158.0.8127.88", "158"))
        full_hl, major_hl = identity.parse_chrome_version("HeadlessChrome/142.0.7444.10")
        self.assertEqual((full_hl, major_hl), ("142.0.7444.10", "142"))

        ident = identity.chrome_identity("Chrome/158.0.8127.88")
        self.assertIn("Macintosh; Intel Mac OS X 10_15_7", ident["userAgent"])
        self.assertIn("Chrome/158.0.0.0", ident["userAgent"])
        self.assertNotIn("Linux", ident["userAgent"])
        self.assertNotIn("Headless", ident["userAgent"])
        self.assertEqual(ident["platform"], "MacIntel")
        meta = ident["userAgentMetadata"]
        self.assertEqual(meta["platform"], "macOS")
        self.assertEqual(meta["fullVersion"], "158.0.8127.88")
        self.assertFalse(meta["mobile"])
        self.assertTrue(any(b["brand"] == "Google Chrome" and b["version"] == "158" for b in meta["brands"]))

        hdrs = identity.chrome_headers("Chrome/158.0.8127.88")
        self.assertEqual(hdrs["Sec-CH-UA-Platform"], '"macOS"')
        self.assertEqual(hdrs["Sec-CH-UA-Mobile"], "?0")
        self.assertIn('"Google Chrome";v="158"', hdrs["Sec-CH-UA"])
        self.assertEqual(hdrs["Sec-Fetch-Mode"], "navigate")

        argv = desktop.chrome_argv(pathlib.Path("/home/box/.config/coderunner-chrome"))
        self.assertIn("--lang=en-US", argv)
        self.assertIn("--disable-blink-features=AutomationControlled", argv)
        self.assertIn("--disable-background-timer-throttling", argv)
        self.assertFalse(any(a.startswith("--user-agent=") for a in argv))

        local_args = launcher.browser_args(pathlib.Path("/tmp/p"), headless=True)
        self.assertIn("--disable-blink-features=AutomationControlled", local_args)
        self.assertIn("--lang=en-US", local_args)
        self.assertIn("--disable-background-timer-throttling", local_args)

    async def test_broker_keeps_honest_browser_identity_and_syncs_vm_locale(self):
        from test_browser import FakeLauncher
        from coderunner.browser.broker import BrowserBroker

        class VersionedLauncher(FakeLauncher):
            async def launch(self, executable, profile_dir, headless):
                proc, cdp = await super().launch(executable, profile_dir, headless)
                orig = self.browser.handle

                def handle(method, params, sid):
                    if method == "Browser.getVersion":
                        return {"product": "Chrome/158.0.8127.88", "userAgent": "Mozilla/5.0 (X11; Linux aarch64) Chrome/158.0.0.0"}
                    return orig(method, params, sid)

                self.browser.handle = handle
                return proc, cdp

        def make_broker(mode: str, headless: bool = False):
            svc = Svc()
            svc.config.set("browser.mode", mode)
            svc.config.set("browser.headless", headless)
            launcher = VersionedLauncher()
            return BrowserBroker(svc.config, svc.policy, svc.audit, launcher=launcher, mode=mode), launcher

        # 1. Sandbox VM browser (mode="computer"): syncs locale/timezone natively without UA spoofing or JS tampering.
        b_vm, l_vm = make_broker("computer")
        await b_vm.start()
        await b_vm.tabs()
        sid = await b_vm._session("P1")
        self.assertTrue(sid)
        self.assertEqual(l_vm.browser.sent("Emulation.setUserAgentOverride"), [])
        self.assertEqual(l_vm.browser.sent("Page.addScriptToEvaluateOnNewDocument"), [])
        self.assertEqual(len(l_vm.browser.sent("Emulation.setLocaleOverride")), 1)
        await b_vm.stop()

        # 2. Built-in Mac browser (mode="mac"): stays completely untouched (native Electron UA & Client Hints).
        b_mac, l_mac = make_broker("mac")
        await b_mac.start()
        await b_mac.tabs()
        await b_mac._session("P1")
        self.assertEqual(l_mac.browser.sent("Emulation.setUserAgentOverride"), [])
        self.assertEqual(l_mac.browser.sent("Emulation.setLocaleOverride"), [])
        self.assertEqual(l_mac.browser.sent("Page.addScriptToEvaluateOnNewDocument"), [])
        await b_mac.stop()

        # 3. Everyday Chrome via extension (mode="chrome"): stays completely untouched.
        b_ext, l_ext = make_broker("chrome")
        await b_ext.start()
        await b_ext.tabs()
        await b_ext._session("P1")
        self.assertEqual(l_ext.browser.sent("Emulation.setUserAgentOverride"), [])
        self.assertEqual(l_ext.browser.sent("Page.addScriptToEvaluateOnNewDocument"), [])
        await b_ext.stop()

    def test_startup_splash_hides_internal_address_and_keeper_detects_local_network_block(self):
        import pathlib
        import sys
        from coderunner.sandbox.keeper import Keeper

        root = pathlib.Path(__file__).resolve().parents[1]
        main_js = (root / "app" / "main.js").read_text()
        self.assertNotIn("Starting the assistant at ${ADDRESS}", main_js)
        self.assertIn('show("CodeRunner is starting", "")', main_js)

        browser_js = (root / "app" / "browser.js").read_text()
        self.assertNotIn("setUserAgent(", browser_js)
        self.assertNotIn("Sec-CH-UA", browser_js)
        self.assertNotIn("Emulation.setUserAgentOverride", browser_js)

        if sys.platform == "darwin":
            from coderunner.core.config import Config
            sb = mock.Mock(base_url="http://coderunner.local:8222", last_error=OSError(65, "No route to host"))
            k = Keeper(Config(), mock.Mock(), sb, mock.Mock())
            self.assertTrue(k._local_network_blocked())


if __name__ == "__main__":
    unittest.main()
