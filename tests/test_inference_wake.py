"""Script the two macOS clock readings. No actual machine sleep or model needed."""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from coderunner.core import llm
from coderunner.models.tasks import Meter


class WakeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = llm.LLM("http://127.0.0.1:1/v1", "test")
        self.addAsyncCleanup(self.client.aclose)
        self.meter = Meter(self.client)
        self.reply = httpx.Response(200, json={"choices": [{"message": {"content": "ready"}}]})
        self.delays = patch.object(llm._await_inference, "__kwdefaults__", {"poll": .005, "grace": .02})
        self.delays.start()
        self.addCleanup(self.delays.stop)

    async def test_abandoned_connection_is_cancelled_before_one_replay(self):
        stopped = asyncio.Event()
        calls = []

        async def send(path, json):
            calls.append((path, json))
            if len(calls) == 1:
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            self.assertTrue(stopped.is_set())
            return self.reply

        with patch.object(llm, "_suspended_seconds", side_effect=[100, 158]), \
                patch.object(self.client._client, "post", send):
            reply = await asyncio.wait_for(self.client.chat([dict(role="user", content="check")], id_slot=1), 1)
        self.assertEqual(reply["content"], "ready")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(calls[1][1]["id_slot"], 1)
        stats = self.meter.summary()
        self.assertEqual((stats["requests"], stats["wake_retries"], stats["model_failures"]), (1, 1, 1))

    async def test_reply_available_during_grace_is_not_regenerated(self):
        woke = asyncio.Event()

        def clock():
            woke.set()
            return 82

        async def delayed():
            await woke.wait()
            return self.reply

        with patch.object(llm, "_suspended_seconds", clock):
            self.assertIs(await llm._await_inference(delayed(), 50), self.reply)

    async def test_cancellation_does_not_leave_a_post_or_replay_it(self):
        started, stopped = asyncio.Event(), asyncio.Event()

        async def delayed(*args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        with patch.object(llm, "_suspended_seconds", return_value=3), \
                patch.object(self.client._client, "post", AsyncMock(side_effect=delayed)) as send:
            run = asyncio.create_task(self.client.chat([]))
            await asyncio.wait_for(started.wait(), 1)
            run.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await run
            self.assertTrue(stopped.is_set())
            self.assertEqual(send.await_count, 1)
            self.assertEqual(self.meter.summary()["model_cancellations"], 1)

    async def test_normal_timeout_is_measured_without_replay_or_error_text(self):
        with patch.object(llm, "_suspended_seconds", return_value=30), \
                patch.object(self.client._client, "post", side_effect=httpx.ReadTimeout("private detail")) as send:
            with self.assertRaises(llm.LLMError):
                await self.client.chat([])
        self.assertEqual(send.await_count, 1)
        stats = self.meter.summary()
        self.assertEqual((stats["model_timeouts"], stats["wake_retries"]), (1, 0))
        self.assertNotIn("private detail", str(stats))

    async def test_hosted_call_does_not_use_the_sleep_retry(self):
        self.client.hosted = True
        with patch.object(llm, "_suspended_seconds", side_effect=AssertionError), \
                patch.object(self.client._client, "post", return_value=self.reply) as send:
            await self.client.chat([])
        self.assertEqual(send.await_count, 1)
