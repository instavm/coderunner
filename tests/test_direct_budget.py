"""Exercise the client with a server that reasons even when asked for a direct answer."""
import json
import unittest

import httpx

from coderunner.core.llm import LLM, hosted_payload
from coderunner.models.tasks import Meter


class DirectBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = LLM("http://localhost:1/v1", "local")
        await self.client._client.aclose()
        self.requests = []
        self.reject = False
        self.reasoning = True
        self.timings = {"prompt_n": 24, "predicted_n": 80, "cache_n": 120}

        def respond(request):
            data = json.loads(request.content)
            self.requests.append(data)
            if self.reject and "reasoning_budget_tokens" in data:
                return httpx.Response(422, text="unsupported reasoning_budget_tokens")
            message = {"content": "done"}
            if self.reasoning:
                message["reasoning_content"] = "private"
            return httpx.Response(200, json={"choices": [{"message": message}], "timings": self.timings})

        self.client._client = httpx.AsyncClient(base_url=self.client.base_url, transport=httpx.MockTransport(respond))
        self.addAsyncCleanup(self.client.aclose)
        self.meter = Meter(self.client)
        self.meter.trace = True

    async def test_only_direct_calls_after_evidence_receive_a_reserve(self):
        for direct, limit in ((False, 2048), (False, 700), (None, 2048), (True, 4096), (False, 16), (False, 2048)):
            await self.client.chat([], think=direct, max_tokens=limit, id_slot=1)
        self.assertEqual([r.get("reasoning_budget_tokens") for r in self.requests],
                         [None, 350, None, None, None, 1536])
        self.assertTrue(all(r["id_slot"] == 1 for r in self.requests))
        stats = self.meter.summary()
        self.assertEqual(stats["request_trace"][-1]["reasoning_budget"], 1536)
        self.assertNotIn("private", str(stats))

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
        self.assertEqual(self.meter.summary()["model_failures"], 1)
