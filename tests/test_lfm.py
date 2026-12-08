import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fakes import Svc
from coderunner.agent import RunContext, build_registry
from coderunner.core.config import Config
from coderunner.models import remote
from coderunner.server.daemon import Daemon


class LFMTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.svc = Svc()
        self.svc.remote = {"provider": remote.SERVER}
        self.svc.browser = SimpleNamespace()
        self.config = Config({"models": {"driver": {"model": "lfm3-vl-2b", "format": "lfm-vl",
                                                     "with_server": True, "base_url": "http://localhost:12345/v1"}}})
        self.daemon = SimpleNamespace(config=self.config)
        self.driver = self.svc.driver = Daemon._driver(self.daemon, self.svc)
        self.addAsyncCleanup(self.driver.llm.aclose)

    def test_opt_in(self):
        self.assertEqual(self.driver.llm.base_url, "http://localhost:12345/v1")
        self.config.set("models.driver.with_server", False)
        self.assertIsNone(Daemon._driver(self.daemon, self.svc))

    async def test_schema_and_invalid_point(self):
        llm = self.driver.llm
        llm.chat = AsyncMock(return_value={"finish_reason": "stop", "content": '{"x":0,"y":1000}'})
        self.assertEqual(await self.driver.point({}, "Continue button", [170, 90]), (0, 89))
        self.assertTrue(llm.chat.call_args.kwargs["response_format"]["json_schema"]["strict"])
        llm.chat.return_value["content"] = '{"x":true,"y":1}'
        with self.assertRaises(ValueError):
            await self.driver.point({}, "Continue button", [170, 90])

    async def test_delegation_clicks_then_reports(self):
        browser = self.svc.browser
        browser.screenshot = AsyncMock(return_value={"ok": True, "viewport": [200, 100], "mime": "image/png",
                                                    "data_b64": "AA==", "url": "https://example.org"})
        browser.click_at = AsyncMock(return_value={"ok": True})
        self.driver.llm.chat = AsyncMock(side_effect=[
            {"finish_reason": "stop", "content": '{"action":"click","value":"Continue button"}'},
            {"finish_reason": "stop", "content": '{"x":500,"y":500}'},
            {"finish_reason": "stop", "content": '{"action":"finish","value":"Confirmation shown"}'},
        ])
        ctx = RunContext(conversation="delegated")
        report = await build_registry(self.svc).tools["browser_task"].handler({"goal": "Open confirmation"}, ctx)
        self.assertEqual(report, "Confirmation shown")
        browser.click_at.assert_awaited_once_with(100, 50, tab=None, tainted=True)

    async def test_direct_tools_and_missed_target(self):
        tools = build_registry(self.svc).tools
        self.assertNotIn("browser_batch", tools)
        self.assertIn("browser_task", tools)
        for name in ("browser_click", "browser_type", "browser_select"):
            self.assertIn("target", tools[name].parameters["required"])
            self.assertNotIn("ref", tools[name].parameters["properties"])
        ctx = RunContext(conversation="visual-test")
        self.svc.browser.screenshot = AsyncMock(return_value={"ok": True, "mime": "image/png", "data_b64": "AA==",
                                                              "tab": "t1", "url": "https://example.org", "viewport": [100, 100]})
        self.driver.point = AsyncMock(return_value=(50, 50))
        self.svc.browser.ref_at = AsyncMock(return_value={"ok": False, "error": "Point missed"})
        self.assertIn("Point missed", await tools["browser_click"].handler({"target": "Continue button"}, ctx))
        self.assertTrue(ctx.tainted)
        self.svc.browser.ref_at.assert_awaited_once_with(50, 50, "t1", "https://example.org", tainted=True)
