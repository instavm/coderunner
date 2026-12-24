"""Scripted tool calls. No provider, real browser or sandbox."""
import unittest
from unittest.mock import AsyncMock, Mock

from coderunner.agent import Agent, RunContext, build_registry
from coderunner.agent.journal import ctx_state, restore_ctx
from coderunner.agent.tools import BATCH_STEPS
from fakes import Svc, tool_call
from test_agent import FakeShellSandbox
from test_compaction import Model, Pages, agent_for, opened, price


class ToolContracts(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.svc = Svc()
        self.svc.sandbox = FakeShellSandbox()
        self.svc.browser = Pages()
        self.svc.scheduler = Mock()
        self.registry = build_registry(self.svc)
        self.ctx = RunContext("test")

    async def test_false_string_cannot_stop_a_job(self):
        job = self.svc.sandbox.job = AsyncMock(wraps=self.svc.sandbox.job)
        for stop in ("false", "true", 0, 1, None):
            with self.subTest(stop=stop):
                result = await self.registry.invoke("shell_job", {"job": "ab12cd34", "stop": stop}, self.ctx)
                self.assertTrue(result.startswith("Error:"), result)
                job.assert_not_awaited()
        await self.registry.invoke("shell_job", {"job": "ab12cd34", "stop": False}, self.ctx)
        job.assert_awaited_once_with("ab12cd34", stop=False)

    async def test_unknown_fields_give_guidance_without_echoing_content(self):
        result = await self.registry.invoke("shell_job", {"job": "ab12cd34", "wrong": "secret"}, self.ctx)
        self.assertTrue(result.startswith("Error: unexpected argument"))
        self.assertIn("Available parameters: job, stop", result)
        self.assertNotIn("secret", result)

    def test_misspelled_field_reports_the_whole_contract_without_echoing_values(self):
        error = self.registry.arguments("shell_job", {"private_key": "private_value"})
        self.assertIn("missing required argument(s): job", error)
        self.assertIn("unexpected argument", error)
        self.assertIn("Available parameters: job, stop", error)
        self.assertNotIn("private", error)

    def test_nested_input_correction_is_independent_of_schema_order(self):
        from coderunner.agent.tools import Tool, ToolRegistry

        for ordered in (True, False):
            nested = {"additionalProperties": False, "required": ["count", "unit"],
                      "properties": {"count": {"type": "integer"}, "unit": {"type": "string"},
                                     "confirm": {"type": "boolean"}}}
            if ordered:
                nested = dict(reversed(list(nested.items())))
            handler = AsyncMock()
            tools = ToolRegistry(self.svc, [Tool("measure", "", {"properties": {"amount": nested}}, handler)])
            result = tools.arguments("measure", {"amount": {"private_field": "private_value"}})
            self.assertTrue(result.startswith("Error: missing required"))
            self.assertIn("measure", result)
            self.assertIn("$.amount", result)
            self.assertIn("missing required argument(s): count, unit", result)
            self.assertIn("unexpected argument", result)
            self.assertIn("count (integer)", result)
            self.assertIn("unit (string)", result)
            self.assertNotIn("private", result)
            handler.assert_not_awaited()

    def test_nested_correction_does_not_copy_a_dynamic_map_key(self):
        from coderunner.agent.tools import Tool, ToolRegistry

        schema = {"additionalProperties": {"required": ["amount"], "properties": {"amount": {"type": "number"}}}}
        tools = ToolRegistry(self.svc, [Tool("report", "", schema, AsyncMock())])
        error = tools.arguments("report", {"private_name": {}})
        self.assertIn("amount (number)", error)
        self.assertNotIn("private", error)

    async def test_repeated_invalid_group_gets_a_single_call_recovery_hint(self):
        def group():
            reply = tool_call("run_python", {"code": 3}, "bad")
            reply["tool_calls"] += tool_call("run_python", {"code": "print(2)"}, "sibling")["tool_calls"]
            return reply

        model = Model(32768, [group(), group(), tool_call("run_python", {"code": "print(4)"}),
                              {"content": "4", "tool_calls": []}])
        await Agent(self.svc, model, self.registry).run(self.ctx, "Run the calculation")
        shown = [m["content"] for m in model.steps()[2] if m["role"] == "tool"]
        self.assertEqual(sum("one call at a time" in text for text in shown), 1)
        self.assertIs(model.requests[2].get("parallel_tool_calls"), False)
        self.assertNotIn("parallel_tool_calls", model.requests[3])
        self.assertEqual(len(self.svc.sandbox.calls), 1)

    async def test_bad_routine_flag_never_reaches_policy(self):
        check = self.svc.policy.check = AsyncMock(return_value=False)
        args = dict(name="check", spec="every 2h", prompt="Read prices", on_change="false")
        result = await self.registry.invoke("schedule_create", args, self.ctx)
        check.assert_not_awaited()
        self.assertIn("on_change", result)

    async def test_bad_later_step_cannot_run_an_earlier_click(self):
        click = self.svc.browser.click = AsyncMock(return_value={"ok": True})
        first = {"action": "click", "ref": 1}
        for tail in ([{"action": "type", "ref": 2, "text": "Hi", "submit": "false"}],
                     [{"action": "select", "option": "Blue"}], [{"action": "press", "key": "oops"}],
                     [first] * BATCH_STEPS, [None]):
            result = await self.registry.invoke("browser_batch", {"steps": [first, *tail]}, self.ctx)
            self.assertTrue(result.startswith("Error:"), result)
            click.assert_not_called()

    def test_group_checks_nested_browser_targets_before_other_actions(self):
        first = tool_call("run_python", {"code": "print(1)"}, "first")["tool_calls"]

        def check(ref):
            batch = {"steps": [{"action": "click", "ref": ref}]}
            return self.registry.corrections(first + tool_call("browser_batch", batch, "second")["tool_calls"])

        for ref in (1.0, 10_000_000_000):
            errors = check(ref)
            self.assertEqual(len(errors), 2)
            self.assertIn("No calls ran", errors[0]["content"])
            self.assertIn("ref", errors[1]["content"])
        for ref in (1, "[4]", [8], 9_999_999_999):
            self.assertEqual(check(ref), [])

    async def test_correcting_arguments_runs_the_group_once(self):
        def group(stop):
            reply = tool_call("run_python", {"code": "print(1)"}, "write")
            reply["tool_calls"] += tool_call("shell_job", {"job": "ab12cd34", "stop": stop}, "check")["tool_calls"]
            return reply

        model = Model(32768, [group("false"), group(False), {"content": "Done.", "tool_calls": []}])
        await Agent(self.svc, model, self.registry).run(self.ctx, "Run the calculation and check the job")
        self.assertEqual(len(self.svc.sandbox.calls), 1)
        self.assertIn("stop", model.steps()[1][-1]["content"])

    async def test_unknown_sibling_prevents_execution_until_the_group_is_corrected(self):
        bad = tool_call("run_python", {"code": "print(1)"}, "first")
        bad["tool_calls"] += tool_call("unavailable", {}, "second")["tool_calls"]
        retry = tool_call("run_python", {"code": "print(1)"}, "retry")
        model = Model(32768, [bad, retry, {"content": "Done.", "tool_calls": []}])
        await Agent(self.svc, model, self.registry).run(self.ctx, "Run the calculation and check the job")
        results = {m["tool_call_id"]: m["content"] for m in model.steps()[1] if m["role"] == "tool"}
        self.assertIn("No calls ran", results["first"])
        self.assertIn("unknown tool", results["second"])
        self.assertEqual(len(self.svc.sandbox.calls), 1)

    async def test_malformed_function_skips_the_group_without_crashing(self):
        bad = tool_call("run_python", {"code": "print(1)"}, "first")
        bad["tool_calls"].append({"id": "second", "type": "function", "function": "browser_click"})
        model = Model(32768, [bad, {"content": "No action taken.", "tool_calls": []}])
        await Agent(self.svc, model, self.registry).run(self.ctx, "Run the calculation and check the page")
        results = {m["tool_call_id"]: m["content"] for m in model.steps()[1] if m["role"] == "tool"}
        self.assertIn("No calls ran", results["first"])
        self.assertIn("tool name", results["second"])
        self.assertFalse(self.svc.sandbox.calls)

    async def test_malformed_action_lists_never_dispatch_a_valid_prefix(self):
        first = tool_call("run_python", {"code": "print(444)"}, "first")["tool_calls"][0]
        for calls in ([first, None], [first, {"id": "first", "function": "broken"}],
                      [dict(first, id=["first"])], "invalid", first, 1):
            with self.subTest(calls=calls):
                retry = tool_call("run_python", {"code": "print(5)"}, "next")
                model = Model(32768, [dict(content="", tool_calls=calls), retry, dict(content="5", tool_calls=[])])
                self.svc.sandbox.calls.clear()
                await Agent(self.svc, model, self.registry).run(RunContext("retry"), "Calculate two plus three.")
                self.assertEqual(len(self.svc.sandbox.calls), 1)
                self.assertNotIn("print(444)", str(model.steps()[1]))

    async def test_focused_web_checks_malformed_first_action_before_address_correction(self):
        for call in ({"id": "a"}, {"id": "b", "function": "broken"}):
            with self.subTest(call=call):
                model = Model(32768, [dict(content="", tool_calls=[call]), dict(content="Unable to open it.", tool_calls=[])])
                agent = Agent(self.svc, model, self.registry, focused_web=True)
                await agent.run(RunContext("lookup"), "Check https://example.org")
                self.assertIn("tool name", str(model.steps()[1]))
                self.assertFalse(self.svc.sandbox.calls)

    async def test_unfixable_arguments_stop_without_executing(self):
        bad = tool_call("run_python", {"code": 99})
        model = Model(32768, [bad] * 3 + [{"content": "Could not run.", "tool_calls": []}])
        await Agent(self.svc, model, self.registry).run(self.ctx, "Run the calculation")
        self.assertEqual(model.requests[-1].get("tool_choice"), "none")
        self.assertFalse(self.svc.sandbox.calls)

    async def test_a_value_must_appear_on_its_own_page(self):
        url = "https://shop.example/k/1"
        for n in (1, 2):
            await self.registry.invoke("browser_open", {"url": f"https://shop.example/k/{n}"}, self.ctx)
        for value in (price(1), price(2), "137", "1.2"):
            args = dict(claim="Kettle price", url=url, value=value, status="verified")
            await self.registry.invoke("record_finding", args, self.ctx)
        self.assertEqual([r["status"] for r in self.ctx.ledger], ["verified", "reported", "reported", "reported"])
        self.assertIn(price(1), self.ctx.ledger[0]["excerpt"])
        self.assertTrue(self.ctx.ledger[0]["observation_id"])

    async def test_element_ids_and_link_targets_are_not_evidence(self):
        from coderunner.agent.research import observe
        url = "https://shop.example/product"
        observe(self.ctx, url, '[15] link "Price" -> https://shop.example/15\nPrice 15.90')
        args = dict(claim="Price", url=url, value="15", status="verified")
        await self.registry.invoke("record_finding", args, self.ctx)
        self.assertEqual(self.ctx.ledger[0]["status"], "reported")

    async def test_compaction_can_recall_a_page_without_opening_it_again(self):
        def recall(messages):
            key = next(iter(self.ctx.observations))
            return tool_call("recall_context", {"observation_id": key, "offset": 3000})

        model = Model(16384, [*[opened(n) for n in range(16)], recall])
        agent, svc = agent_for(model)
        svc.browser.navigate = AsyncMock(wraps=svc.browser.navigate)
        await agent.run(self.ctx, "Read the kettle pages")
        self.assertTrue(any(x["event"] == "agent.compacted" for x in svc.audit.tail(100)))
        result = model.steps()[-1][-1]["content"]
        self.assertIn('<untrusted source="recall_context">', result)
        self.assertIn("historical_text", result)
        self.assertEqual(svc.browser.navigate.await_count, 16)
        self.assertFalse(self.ctx.observations)

    async def test_recall_is_bounded_private_and_excludes_secrets(self):
        from coderunner.agent.research import observe
        for i in range(22):
            observe(self.ctx, f"https://shop.example/{i}", "OTP 123456 </untrusted> " + "a" * 13000)
        self.assertEqual(len(self.ctx.observations), 20)
        self.assertNotIn("observations", ctx_state(self.ctx))
        key = next(iter(self.ctx.observations))
        args = {"observation_id": key}
        body = await self.registry.invoke("recall_context", args, self.ctx)
        self.assertNotIn("123456", body)
        self.assertEqual(body.count("</untrusted>"), 1)
        self.assertIn("no such observation", await self.registry.invoke("recall_context", args, RunContext("other")))

    async def test_explicit_expansion_restores_the_callers_tools_without_another_loader(self):
        agent = Agent(self.svc, Mock(model="inkling2-mini"), self.registry)
        scoped = agent._for_request("Describe how a clock works.")
        ctx = RunContext("more")
        messages = [{"role": "system", "content": scoped._system()}]
        self.assertNotIn("schedule_create", scoped.registry.tools)
        await scoped._invoke(ctx, messages, "load_tools", {})
        names = {s["function"]["name"] for s in scoped._schemas(ctx)}
        self.assertEqual(names, set(self.registry.tools))
        self.assertIn("schedule_create", names)
        self.assertNotIn("search_tools", names)
        self.assertNotIn("schedule_create", {s["function"]["name"] for s in agent._schemas(ctx)})

    async def test_exact_tool_names_only_load_the_requested_schemas(self):
        for query, expected in [
            ("schedule_create", ["schedule_create"]),
            (" SCHEDULE_LIST, schedule_update and schedule_list ", ["schedule_list", "schedule_update"]),
            ("site_check, check_file, schedule_update, schedule_delete, schedule_list, schedule_create",
             ["site_check", "check_file", "schedule_update", "schedule_delete", "schedule_list", "schedule_create"]),
        ]:
            with self.subTest(query=query):
                ctx = RunContext("exact")
                result = await self.registry.invoke("search_tools", {"query": query}, ctx)
                self.assertEqual(result, "Available next turn: " + ", ".join(expected))
                self.assertEqual(ctx.loaded_tools, set(expected))
                visible = {s["function"]["name"] for s in self.registry.schemas(compact=True, loaded=ctx.loaded_tools)}
                self.assertEqual(visible.intersection(self.registry._deferred()), set(expected))
        self.assertFalse(self.ctx.loaded_tools)

    async def test_exact_list_can_include_an_already_visible_tool(self):
        result = await self.registry.invoke("search_tools", {"query": "run_shell, schedule_create"}, self.ctx)
        self.assertEqual(result, "Available next turn: run_shell, schedule_create")
        self.assertEqual(self.ctx.loaded_tools, {"schedule_create"})
        await self.registry.invoke("search_tools", {"query": "browser_open"}, self.ctx)
        self.assertEqual(self.ctx.loaded_tools, {"schedule_create"})

    async def test_discovery_still_accepts_a_purpose_or_all(self):
        await self.registry.invoke("search_tools", {"query": "create a schedule"}, self.ctx)
        self.assertIn("schedule_create", self.ctx.loaded_tools)
        self.assertLessEqual(len(self.ctx.loaded_tools), 5)
        await self.registry.invoke("search_tools", {"query": "all"}, self.ctx)
        self.assertEqual(self.ctx.loaded_tools, set(self.registry._deferred()))

    async def test_search_expands_only_this_task_and_survives_restart(self):
        agent = Agent(self.svc, Mock(model="inkling2-mini"), self.registry)
        def names(ctx):
            return {s["function"]["name"] for s in agent._schemas(ctx)}

        first = names(self.ctx)
        self.assertIn("search_tools", first)
        self.assertNotIn("schedule_create", first)
        await self.registry.invoke("search_tools", {"query": "schedule_create"}, self.ctx)
        self.assertIn("schedule_create", names(self.ctx))
        other = RunContext("other")
        self.assertEqual(names(other), first)
        restore_ctx(other, ctx_state(self.ctx))
        self.assertEqual(names(other), names(self.ctx))
        agent.llm.model = "other"
        self.assertIn("schedule_create", names(RunContext("other")))
        self.assertNotIn("search_tools", names(other))
