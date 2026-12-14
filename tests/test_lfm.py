import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import AsyncMock

from fakes import FakeOpenAI, Svc, free_port
from coderunner.agent import RunContext, build_registry
from coderunner.agent.lfm import LFMDriver
from coderunner.agent.loop import Agent
from coderunner.browser.switch import BrowserSwitch
from coderunner.core.config import Config
from coderunner.core.llm import LLM, LLMError
from coderunner.models import catalog, manager, remote, runtimes
from coderunner.safety.policy import current_run
from coderunner.server.daemon import Daemon


def said(obj):
    return {"finish_reason": "stop", "content": json.dumps(obj)}


def screens(browser, changing=True):
    """Screenshots of example.org that change after every step, or stay the same."""
    count = [0]

    async def screenshot(**kwargs):
        count[0] += changing
        return {"ok": True, "viewport": [200, 100], "mime": "image/png", "data_b64": f"QQ{count[0]}==",
                "url": "https://example.org", "tab": "t1"}
    browser.screenshot = screenshot


class ScreenBroker:
    """One browser's broker as the visual tools use it: its own tabs (t1 or m1), and a lookup that refuses a
    screenshot of another tab or address, as BrowserBroker.ref_at does."""

    def __init__(self, prefix, ref):
        self.prefix, self.ref = prefix, ref
        self.tab, self.url = prefix + "1", f"https://{prefix}.example/form"
        self.acted, self.looked = [], 0
        self.config = Config({})
        self.after_shot = None

    async def screenshot(self, format="png", tainted=False, tab=None):
        shot = {"ok": True, "mime": "image/png", "data_b64": "AA==", "tab": self.tab, "url": self.url,
                "viewport": [100, 100]}
        if self.after_shot:
            self.after_shot()
        return shot

    async def ref_at(self, x, y, tab, url, tainted=False):
        self.looked += 1
        if (tab, url) != (self.tab, self.url):
            return {"ok": False, "error": "The page changed since the screenshot; describe the target again"}
        return {"ok": True, "ref": self.ref}

    async def click(self, ref, tainted=False):
        self.acted.append(("click", ref))
        return {"ok": True, "url": self.url}

    async def type(self, ref, text, submit=False, pick=True, tainted=False):
        self.acted.append(("type", ref, text))
        return {"ok": True, "url": self.url}

    async def select(self, ref, option, tainted=False):
        self.acted.append(("select", ref, option))
        return {"ok": True, "url": self.url}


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

    async def test_operator_failures_are_errors_and_answers_are_not(self):
        tools = build_registry(self.svc).tools
        ctx = RunContext(conversation="visual-failures")
        browser = self.svc.browser
        browser.click = AsyncMock(return_value={"ok": True})
        self.assertTrue((await tools["browser_click"].handler({"target": "[12]"}, ctx)).startswith("Error:"))
        screens(browser)
        self.driver.point = AsyncMock(side_effect=LLMError("Model runtime is unreachable"))
        self.assertTrue((await tools["browser_click"].handler({"target": "Search button"}, ctx)).startswith("Error:"))
        browser.click.assert_not_awaited()
        del self.driver.point
        task = tools["browser_task"].handler
        chat = self.driver.llm.chat = AsyncMock()
        for step, report in (({"action": "finish", "value": "Total 42"}, "Total 42"),
                             ({"action": "ask", "value": "Which date?"}, "Which date?")):
            chat.side_effect = [said(step)]
            self.assertEqual(await task({"goal": "Read the total"}, ctx), report)
        chat.side_effect = [{"finish_reason": "stop", "content": "not json"}]
        self.assertTrue((await task({"goal": "Read the total"}, ctx)).startswith("Error:"))
        # The same scroll on a screen it does not change: stopped as a failure after four.
        browser.wheel = AsyncMock(return_value={"ok": True})
        screens(browser, changing=False)
        chat.side_effect = [said({"action": "scroll_down", "value": ""})] * 10
        stuck = await task({"goal": "Find the footer"}, ctx)
        self.assertTrue(stuck.startswith("Error:") and "4 times" in stuck, stuck)
        self.assertEqual(browser.wheel.await_count, 4)
        # The step limit is a failure too.
        screens(browser)
        self.driver.steps = 3
        chat.side_effect = [said({"action": "scroll_down", "value": ""})] * 3
        self.assertIn("all its steps", await task({"goal": "Find the footer"}, ctx))
        chat.side_effect = [said({"action": "scroll_down", "value": ""})] * 3
        self.assertTrue((await task({"goal": "Find the footer"}, ctx)).startswith("Error:"))

    async def test_scrolling_tabbing_and_paging_through_new_content_go_on(self):
        browser = self.svc.browser
        screens(browser)
        browser.wheel = AsyncMock(return_value={"ok": True})
        browser.press = AsyncMock(return_value={"ok": True})
        browser.click_at = AsyncMock(return_value={"ok": True})
        point = said({"x": 500, "y": 500})
        self.driver.llm.chat = AsyncMock(side_effect=[said({"action": "scroll_down", "value": ""})] * 6
                                         + [said({"action": "tab", "value": ""})] * 5
                                         + [said({"action": "click", "value": "Next button"}), point] * 5
                                         + [said({"action": "finish", "value": "Row 120 found"})])
        report = await self.driver.run("Find row 120", RunContext(conversation="visual-progress"))
        self.assertEqual(report, "Row 120 found")
        self.assertEqual((browser.wheel.await_count, browser.press.await_count, browser.click_at.await_count),
                         (6, 5, 5))

    async def test_an_address_is_opened_only_when_the_goal_goes_there(self):
        browser = self.svc.browser
        screens(browser)
        browser.navigate = AsyncMock(return_value={"ok": True})
        task = build_registry(self.svc).tools["browser_task"]
        self.assertIn("start_url", task.parameters["properties"])
        ctx = RunContext(conversation="visual-start")
        for goal, start, opened in (
                ("Paste https://example.org/invite?code=7 into the Website field and save", "", None),
                ("Type http://example.net. in the homepage box", "", None),
                ("Open https://example.org/form and fill in the name", "", "https://example.org/form"),
                ("Go to the page at https://example.org/pricing, then read the price.", "",
                 "https://example.org/pricing"),
                ("On https://shop.example/, find the cheapest kettle", "", "https://shop.example/"),
                ("Paste https://example.org/invite into the Website field", "https://forms.example/new",
                 "https://forms.example/new")):
            browser.navigate.reset_mock()
            self.driver.llm.chat = AsyncMock(side_effect=[said({"action": "finish", "value": "done"})])
            self.assertEqual(await task.handler({"goal": goal, **({"start_url": start} if start else {})}, ctx), "done")
            if opened is None:
                browser.navigate.assert_not_awaited()
            else:
                browser.navigate.assert_awaited_once_with(opened, tainted=True)

    async def test_the_loop_drops_steps_planned_after_a_failed_visual_step(self):
        browser = self.svc.browser
        screens(browser)
        browser.ref_at = AsyncMock(return_value={"ok": True, "ref": 5})
        browser.click = AsyncMock(return_value={"ok": True, "url": "https://example.org"})
        self.driver.point = AsyncMock(side_effect=[LLMError("Model runtime is unreachable"), (10, 10), (10, 10),
                                                   (10, 10)])
        two = {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{n}", "type": "function", "function": {"name": "browser_click", "arguments": json.dumps(
                {"target": target})}} for n, target in enumerate(("Date field", "Search button"))]}
        one = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_9", "type": "function", "function": {
            "name": "browser_click", "arguments": json.dumps({"target": "Next button"})}}]}
        with FakeOpenAI() as fake:
            self.svc.llm = LLM(fake.base_url, "test")
            self.svc.registry = build_registry(self.svc)
            fake.script = [two, dict(one), dict(one), {"role": "assistant", "content": "done"}]
            await Agent(self.svc, self.svc.llm, self.svc.registry).run(RunContext(conversation="visual-loop"),
                                                                       "search the flights")
            await self.svc.llm.aclose()
        results = [m["content"] for m in fake.requests[-1]["messages"] if m.get("role") == "tool"]
        self.assertIn("\nError: Visual operator error", results[0])        # inside its untrusted wrapping
        self.assertTrue(results[1].startswith("Skipped"), results[1])
        self.assertEqual(browser.click.await_count, 2)          # only the two later single clicks
        # Neither the instructions nor the hint after single steps name a tool the planner does not have.
        self.assertNotIn("browser_batch", fake.requests[0]["messages"][0]["content"])
        self.assertFalse(any("browser_batch" in result for result in results), results)

    async def test_a_failed_step_lets_go_of_the_page_read_before_it(self):
        class Page:
            opened = 0

            async def navigate(self, url, tainted=False):
                Page.opened += 1
                return {"ok": True, "url": url, "title": "Form", "content": "Name field and a Search button"}

            async def click(self, ref, tainted=False):
                return {"ok": False, "error": "The date picker closed"}

        svc = Svc()
        svc.browser = Page()
        with FakeOpenAI() as fake:
            svc.llm = LLM(fake.base_url, "test")
            svc.registry = build_registry(svc)
            fake.script = [{"role": "assistant", "content": "", "tool_calls": [
                {"id": f"call_{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
                for n, (name, args) in enumerate((("browser_open", {"url": "https://example.org/form"}),
                                                  ("browser_click", {"ref": 3}),
                                                  ("browser_open", {"url": "https://example.org/form"})))]
            fake.script.append({"role": "assistant", "content": "done"})
            await Agent(svc, svc.llm, svc.registry).run(RunContext(conversation="failed-read"), "book it")
            await svc.llm.aclose()
        self.assertEqual(Page.opened, 2)            # read afresh, not given back from before the failed click
        self.assertIn("browser_batch", fake.requests[0]["messages"][0]["content"])     # a planner that has it

    async def test_a_claude_task_gets_numbered_tools_and_the_local_planner_keeps_visual_ones(self):
        browser = self.svc.browser
        browser.click = AsyncMock(return_value={"ok": True, "url": "https://example.org"})
        screens(browser)
        self.svc.registry = build_registry(self.svc)
        daemon = SimpleNamespace(svc=self.svc, config=self.config, _claude=None)
        with mock.patch.object(remote, "key", return_value="test-key"), mock.patch.object(remote, "install_sdk"), \
                mock.patch("coderunner.core.claude.Claude", lambda key, model: SimpleNamespace(model=model)):
            claude = await Daemon.claude_agent(daemon)
        tools = claude.registry.tools
        self.assertNotIn("browser_task", tools)
        self.assertIn("browser_batch", tools)
        self.assertIn("ref", tools["browser_click"].parameters["required"])
        self.assertNotIn("target", tools["browser_click"].parameters["properties"])
        self.assertIn("browser_batch", claude._system())
        # The visual endpoint is offline: the local planner's visual click fails as a failure and clicks nothing,
        # while the Claude task's numbered click works.
        self.driver.llm = LLM(f"http://127.0.0.1:{free_port()}/v1", "lfm3-vl-2b", timeout=5)
        self.addAsyncCleanup(self.driver.llm.aclose)
        ctx = RunContext(conversation="override")
        offline = await self.svc.registry.tools["browser_click"].handler({"target": "Search button"}, ctx)
        self.assertTrue(offline.startswith("Error:"), offline)
        browser.click.assert_not_awaited()
        await tools["browser_click"].handler({"ref": 4}, ctx)
        browser.click.assert_awaited_once_with(4, tainted=True)
        # The next local task (back on Inkling) has the visual tools, without browser_batch.
        local = self.svc.registry.tools
        self.assertIn("target", local["browser_click"].parameters["required"])
        self.assertNotIn("browser_batch", local)
        self.assertNotIn("browser_batch", Agent(self.svc, self.svc.llm, self.svc.registry)._system())

    def test_a_catalog_driver_replaces_the_visual_operators_settings(self):
        home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, home, True)
        with mock.patch.dict(os.environ, {"CODERUNNER_HOME": str(home)}):
            config = Config({"models": {"driver": {"model": "lfm3-vl-2b", "format": "lfm-vl", "with_server": True,
                                                   "base_url": "http://127.0.0.1:18976/v1", "steps": 40,
                                                   "binary": "/opt/llama/llama-server"}}}, path=home / "config.json")
            pick = {"id": "fara1.5-4b", "need_gb": 3.0, "exclusive": False, "reason": "fits"}
            with mock.patch.object(manager, "_hardware", return_value=SimpleNamespace()), \
                    mock.patch.object(manager, "_chat_need", return_value=None), \
                    mock.patch.object(manager, "driver_pick", return_value=pick), \
                    mock.patch.object(runtimes.DriverRuntime, "available", return_value=True), \
                    mock.patch.object(runtimes.DriverRuntime, "installed", return_value=True), \
                    mock.patch.object(runtimes.DriverRuntime, "prepare", return_value="coderunner-fara1.5-4b"):
                self.assertTrue(manager.setup_driver(config, progress=lambda m: None)["ok"])
            settings = config.get("models.driver")
            self.assertEqual(settings, {"model": "fara1.5-4b", "with_server": True, "steps": 40, "exclusive": False,
                                        "binary": "/opt/llama/llama-server"})
            driver = Daemon._driver(SimpleNamespace(config=config), self.svc)
        self.addAsyncCleanup(driver.llm.aclose)
        self.assertNotIsInstance(driver, LFMDriver)
        self.assertEqual(driver.format, catalog.get("fara1.5-4b")["driver"]["format"])


class SwitchedBrowserTests(unittest.IsolatedAsyncioTestCase):
    """The visual tools look the point up in the browser the screenshot came from: the sandbox's, or the Mac's
    after a site moved there."""

    def setUp(self):
        self.svc = Svc()
        self.svc.remote = {"provider": remote.SERVER}
        self.vm, self.mac = ScreenBroker("t", 11), ScreenBroker("m", 22)
        self.switch = self.svc.browser = BrowserSwitch(self.vm, self.mac, None, None, config=Config({}))
        config = Config({"models": {"driver": {"model": "lfm3-vl-2b", "format": "lfm-vl", "with_server": True,
                                               "base_url": "http://localhost:12345/v1"}}})
        self.driver = self.svc.driver = Daemon._driver(SimpleNamespace(config=config), self.svc)
        self.addAsyncCleanup(self.driver.llm.aclose)
        self.driver.point = AsyncMock(return_value=(50, 50))
        self.tools = build_registry(self.svc).tools
        self.ctx = RunContext(conversation="c1")

    async def asyncSetUp(self):
        # Set here, not in setUp: on Python 3.10 the tests do not run in setUp's context.
        self._run = current_run.set(RunContext(conversation="c1"))

    async def asyncTearDown(self):
        current_run.reset(self._run)

    async def act_on_all(self):
        await self.tools["browser_click"].handler({"target": "Continue button"}, self.ctx)
        await self.tools["browser_type"].handler({"target": "Name field", "text": "Ada"}, self.ctx)
        await self.tools["browser_select"].handler({"target": "Size list", "option": "M"}, self.ctx)

    async def test_click_type_and_select_act_in_the_browser_of_the_screenshot(self):
        self.switch._lanes["c1"] = "mac"
        await self.act_on_all()
        self.assertEqual(self.mac.acted, [("click", 22), ("type", 22, "Ada"), ("select", 22, "M")])
        self.assertEqual((self.vm.acted, self.vm.looked), ([], 0))
        self.switch._lanes.pop("c1")                # the task went back to the sandbox's browser
        await self.act_on_all()
        self.assertEqual(self.vm.acted, [("click", 11), ("type", 11, "Ada"), ("select", 11, "M")])
        self.assertEqual(len(self.mac.acted), 3)

    async def test_a_switch_or_navigation_after_the_screenshot_acts_nowhere(self):
        lanes = self.switch._lanes

        def to_mac():
            lanes["c1"] = "mac"

        def to_vm():
            lanes.pop("c1", None)

        def navigated():
            self.mac.url = "https://m.example/next"
        for lane, broker, change in ((None, self.vm, to_mac), ("mac", self.mac, to_vm), ("mac", self.mac, navigated)):
            if lane:
                lanes["c1"] = lane
            else:
                lanes.pop("c1", None)
            broker.after_shot = change
            result = await self.tools["browser_click"].handler({"target": "Continue button"}, self.ctx)
            broker.after_shot = None
            self.assertTrue(result.startswith("Error:") and "page changed" in result, result)
        self.assertEqual((self.vm.acted, self.mac.acted), ([], []))
