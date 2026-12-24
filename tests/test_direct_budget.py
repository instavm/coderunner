"""Exercise the client with a server that reasons even when asked for a direct answer."""
import json
import unittest

import httpx

from coderunner.core.llm import LLM, LLMError, hosted_payload


class DirectBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = LLM("http://localhost:1/v1", "local")
        await self.client._client.aclose()
        self.requests = []
        self.reject = False
        self.refusal = None
        self.reasoning = True
        self.timings = {"prompt_n": 24, "predicted_n": 80, "cache_n": 120}

        def respond(request):
            data = json.loads(request.content)
            self.requests.append(data)
            if self.refusal:
                return httpx.Response(400, text=self.refusal)
            if self.reject and "reasoning_budget_tokens" in data:
                return httpx.Response(422, text="unsupported reasoning_budget_tokens")
            message = {"content": "done"}
            if self.reasoning:
                message["reasoning_content"] = "private"
            return httpx.Response(200, json={"choices": [{"message": message}], "timings": self.timings})

        self.client._client = httpx.AsyncClient(base_url=self.client.base_url, transport=httpx.MockTransport(respond))
        self.addAsyncCleanup(self.client.aclose)

    async def test_compaction_reserves_space_for_notes_without_changing_other_replies(self):
        from coderunner.agent import Agent, RunContext, build_registry, compaction
        from fakes import Svc

        svc = Svc()
        self.addCleanup(svc.store.close)
        agent = Agent(svc, self.client, build_registry(svc))
        ctx = RunContext("summary")
        await agent._summary(ctx, [])
        await agent._summary(ctx, [])
        await self.client.chat([], think=False, max_tokens=compaction.SUMMARY_TOKENS, tool_choice="none")
        self.assertEqual([r.get("reasoning_budget_tokens") for r in self.requests], [None, 128, 350])
        self.reject = True
        await agent._summary(ctx, [])
        self.assertEqual([r.get("reasoning_budget_tokens") for r in self.requests[-2:]], [128, None])
        self.assertTrue(all(r["max_tokens"] == compaction.SUMMARY_TOKENS for r in self.requests))
        self.assertTrue(all("_compacting" not in r for r in self.requests))

    async def test_a_task_that_keeps_one_reasoning_setting_keeps_it_for_its_direct_answers(self):
        # Changing the setting changes the start of the prompt, so the whole conversation was read again.
        from coderunner.agent import Agent, RunContext, build_registry
        from fakes import Svc

        svc = Svc()
        self.addCleanup(svc.store.close)
        agent = Agent(svc, self.client, build_registry(svc))
        self.client.think_kwargs = {"reasoning_effort": "low"}
        ctx = RunContext("steady")
        ctx.steady = True
        await agent._turn(ctx, [], None, {"max_tokens": 4096})
        await agent._turn(ctx, [], False, {"max_tokens": 256}, tool_choice="none")
        step, answer = self.requests
        for key in ("reasoning_effort", "chat_template_kwargs", "tools"):
            self.assertEqual(answer.get(key), step.get(key))
        # Its thinking is limited from the first such request and leaves the whole allowance for the answer.
        self.assertEqual((answer["max_tokens"], answer["reasoning_budget_tokens"]), (512, 256))
        self.assertNotIn("reasoning_budget_tokens", step)
        self.assertNotIn("_same_prompt", answer)
        # A task that can switch the setting without cost still turns reasoning off.
        ctx.steady = False
        await agent._turn(ctx, [], False, {"max_tokens": 256}, tool_choice="none")
        self.assertEqual((self.requests[-1]["reasoning_effort"], self.requests[-1]["max_tokens"]), ("none", 256))

    async def test_only_direct_calls_after_evidence_receive_a_reserve(self):
        for direct, limit in ((False, 2048), (False, 700), (None, 2048), (True, 4096), (False, 16), (False, 2048)):
            await self.client.chat([], think=direct, max_tokens=limit, id_slot=1)
        self.assertEqual([r.get("reasoning_budget_tokens") for r in self.requests],
                         [None, 350, None, None, None, 1536])
        self.assertTrue(all(r["id_slot"] == 1 for r in self.requests))

    async def test_single_action_reserve_respects_smaller_and_explicit_limits(self):
        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
        self.client._budget_direct = True
        for cap, opts in [(700, {}), (2048, {}), (2048, {"reasoning_budget_tokens": 840})]:
            await self.client.chat([], tools=tools, think=False, max_tokens=cap, parallel_tool_calls=False, **opts)
        self.assertEqual([r["reasoning_budget_tokens"] for r in self.requests], [350, 512, 840])
        self.assertTrue(all(r["parallel_tool_calls"] is False for r in self.requests))
        self.reject = True
        await self.client.chat([], tools=tools, think=False, max_tokens=2048, parallel_tool_calls=False)
        self.assertEqual(len(self.requests), 5)
        self.assertEqual(self.requests[-1], {k: v for k, v in self.requests[-2].items()
                                             if k != "reasoning_budget_tokens"})

    async def test_extra_direct_tokens_leave_room_for_visible_output(self):
        await self.client.chat([], think=False, max_tokens=2048)
        for limit, expected in ((700, 350), (2048, 1536), (4096, 2048), (8192, 2048)):
            await self.client.chat([], think=False, max_tokens=limit)
            self.assertEqual(self.requests[-1]["reasoning_budget_tokens"], expected)
            self.assertEqual(self.requests[-1]["max_tokens"], limit)
        await self.client.chat([], think=False, max_tokens=8192, reasoning_budget_tokens=5000)
        self.assertEqual(self.requests[-1]["reasoning_budget_tokens"], 5000)

    async def test_direct_scans_limit_reasoning_only_while_making_progress(self):
        def read(name, args, data):
            ref = str(args)
            call = dict(id=ref, type="function", function=dict(name=name, arguments=json.dumps(args)))
            return [dict(role="assistant", tool_calls=[call]),
                    dict(role="tool", tool_call_id=ref, content=f'<untrusted source="{name}">\n{data}\n</untrusted>')]

        def page(start, folder="A", **flags):
            cursor = dict(first_unseen_offset=start + 10, revisited_page=False)
            if flags.get("all_offsets_returned"):
                cursor.pop("first_unseen_offset")
            cursor.update(flags)
            args = dict(action="Notes__list", arguments=dict(folder=folder, offset=start))
            return read("use_app", args, json.dumps(dict(pagination=cursor, result={})))

        def file(start, path="A.txt"):
            return read("file_read", dict(path=path, start_line=start),
                        f"{path} (lines {start}-{start + 9} of 30):\nText")

        async def budget(messages, **kwargs):
            tools = [dict(type="function", function=dict(name="use_app"))]
            await self.client.chat(messages, tools=tools, think=False, max_tokens=2048, **kwargs)
            self.assertEqual(self.requests[-1]["max_tokens"], 2048)
            return self.requests[-1].get("reasoning_budget_tokens")

        from coderunner.core.llm import consecutive_pages

        scan = page(0) + page(10)
        last = page(20, all_offsets_returned=True)
        self.assertTrue(consecutive_pages(scan + last, finished=True))
        self.assertTrue(consecutive_pages(file(1) + file(11) + file(21), finished=True))
        for interrupted in (scan + last + [dict(role="user", content="Correction")],
                            scan + page(20), scan + page(20, all_offsets_returned=1),
                            scan + page(20, all_offsets_returned=True, first_unseen_offset=30),
                            scan + page(20, all_offsets_returned=True, revisited_page=True),
                            scan + page(20, all_offsets_returned=True, previously_returned_positions=1),
                            scan + page(20, "B", all_offsets_returned=True),
                            page(10) + last, page(0) + page(0) + last,
                            file(1) + file(11) + file(21, "B.txt")):
            self.assertFalse(consecutive_pages(interrupted, finished=True))

        self.assertIsNone(await budget(scan))
        self.assertEqual(await budget(scan), 512)
        self.assertEqual(await budget(file(1) + file(11)), 512)
        self.assertEqual(await budget(scan, tool_choice="none"), 1536)
        self.assertEqual(await budget(scan, reasoning_budget_tokens=900), 900)
        for interrupted in (page(0), page(0) + page(0), page(0) + page(20), page(0) + page(10, "B"),
                            page(0) + page(10, revisited_page=True), page(0) + page(10, first_unseen_offset=None),
                            file(1) + file(11, "B.txt"), file(11) + file(21),
                            scan + [dict(role="user", content="Now do something else")],
                            scan[:-1] + [dict(scan[-1], tool_call_id="other")],
                            scan[:-1] + [dict(scan[-1], content="Error: no results")]):
            self.assertEqual(await budget(interrupted), 1536)

    async def test_no_assumption_from_thinking_requests_or_other_servers(self):
        await self.client.chat([], think=True, max_tokens=256)
        self.reasoning = False
        await self.client.chat([], think=False, max_tokens=256)
        self.timings = {}
        self.reasoning = True
        for _ in range(2):
            await self.client.chat([], think=False, max_tokens=256)
        self.assertFalse(any("reasoning_budget_tokens" in r for r in self.requests))
        self.assertEqual(hosted_payload({"reasoning_budget_tokens": 90}), {})

    async def test_unsupported_option_is_removed_once_without_switching_effort(self):
        self.reject = True
        for _ in range(3):
            await self.client.chat([], think=False, max_tokens=256, id_slot=1, tool_choice="none")
        self.assertEqual(len(self.requests), 4)
        attempted = dict(self.requests[1])
        self.assertEqual(attempted.pop("reasoning_budget_tokens"), 128)
        self.assertEqual(self.requests[2:], [attempted, attempted])

    async def test_context_or_model_errors_do_not_disable_direct_answers(self):
        await self.client.chat([], think=False, max_tokens=256)
        for error in ("exceed_context_size_error", "context too long", "model not found",
                      "maximum context length exceeded (including reasoning_budget_tokens)"):
            with self.subTest(error=error):
                self.refusal = error
                before = len(self.requests)
                with self.assertRaises(LLMError):
                    await self.client.chat([], think=False, max_tokens=256)
                self.assertEqual(len(self.requests), before + 1)
                self.refusal = None
                await self.client.chat([], think=False, max_tokens=256)
                self.assertEqual(self.requests[-1]["reasoning_effort"], "none")
                self.assertEqual(self.requests[-1]["reasoning_budget_tokens"], 128)
