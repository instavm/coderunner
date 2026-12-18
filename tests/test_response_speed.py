"""Synthetic streams verify the sampler without model downloads or paid requests."""
import argparse
import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

import httpx

import response_speed as speed


class ResponseSpeedTests(unittest.IsolatedAsyncioTestCase):
    async def test_reports_only_declared_tool_names(self):
        agent = SimpleNamespace(_schemas=lambda: [{"function": {"name": "read"}}], _system=lambda: "Test",
                                skill="text", llm=SimpleNamespace(model="local"))
        def respond(request):
            events = []
            for index, name in [(0, "re"), (0, "ad"), (1, "private")]:
                call = {"index": index, "function": {"name": name, "arguments": "sensitive"}}
                events.append({"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]})
            events.append({"usage": {"completion_tokens": 12}})
            return httpx.Response(200, text="".join("data: " + json.dumps(e) + "\n\n" for e in events))
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(respond)) as client:
            row = await speed.sample(agent, "Choose", client)
        self.assertEqual(row["requested_tools"], ["read", "unknown"])
        self.assertEqual(row["finish_reason"], "tool_calls")
        self.assertFalse(row["complete"])
        self.assertNotIn("sensitive", str(row))
        self.assertNotIn("private", str(row))

    async def test_hidden_tokens_do_not_inflate_speed_or_disqualify_visible_answers(self):
        agent = SimpleNamespace(_schemas=lambda: [], _system=lambda: "Test", skill="",
                                llm=SimpleNamespace(model="local"))
        for extra, valid in [({"reasoning_content": "private"}, True), ({"reasoning": "private"}, True),
                             ({"tool_calls": [{"id": "x"}]}, False)]:
            def respond(request, extra=extra):
                events = [{"choices": [{"delta": delta, "finish_reason": end}]} for delta, end in
                          [(extra, None), ({"content": "O"}, None), ({"content": "K"}, "stop")]]
                events.append({"usage": {"completion_tokens": 109}})
                return httpx.Response(200, text="".join("data: " + json.dumps(e) + "\n\n" for e in events))

            async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(respond)) as client:
                row = await speed.sample(agent, "Choose", client, "OK")
                self.assertEqual(row["passed"], valid)
                self.assertIsNone(row["stream_tok_s"])
                self.assertIsNone(row["effective_tok_s"])
                self.assertNotIn("private", str(row))

    async def test_writing_counts_only_visible_tokens_on_same_server(self):
        agent = SimpleNamespace(_schemas=lambda: [], _system=lambda: "", skill="text",
                                llm=SimpleNamespace(model="local"))
        for tokens, measured in [(list(range(40)), True), (["bad"] * 40, False), ([0] * 102, False), (None, False)]:
            async def respond(request, tokens=tokens):
                if request.url.path == "/tokenize":
                    self.assertEqual(json.loads(request.content), {"content": "hello world", "add_special": False})
                    return httpx.Response(200, json={"tokens": tokens})
                events = [{"choices": [{"delta": {"reasoning_content": "private"}}]},
                          {"choices": [{"delta": {"content": "hello"}}]},
                          {"choices": [{"delta": {"content": " world"}, "finish_reason": "stop"}]},
                          {"usage": {"completion_tokens": 101}}]
                return httpx.Response(200, text="".join("data: " + json.dumps(e) + "\n\n" for e in events))
            async with httpx.AsyncClient(base_url="http://127.0.0.1", transport=httpx.MockTransport(respond)) as client:
                row = await speed.sample(agent, "explain", client)
            self.assertEqual(row["output_tokens"], 101)
            self.assertEqual(row.get("visible_tokens"), 40 if measured else None)
            self.assertEqual(row["stream_tok_s"] is not None, measured)
            self.assertNotIn("private", str(row))

    def test_time_to_first_text_and_decode_are_separate(self):
        value = speed.metrics(0, 2, 5, 6, 61, True)
        self.assertEqual(value["stream_tok_s"], 20)
        self.assertEqual(value["effective_tok_s"], 10.2)
        self.assertEqual(value["first_text_s"], 2)
        for first, last, written, complete in [(2, 2, 61, True), (None, None, 4, True), (2, 5, None, True),
                                               (2, 5, 61, False), (2, 2.001, 15, True)]:
            self.assertIsNone(speed.metrics(0, first, last, 6, written, complete)["stream_tok_s"])

    async def test_loopback_records_server_usage_without_logging_content(self):
        def handler(request):
            self.assertEqual(request.url.host, "127.0.0.1")
            body = json.loads(request.content)
            self.assertTrue(body["stream"])
            self.assertEqual(body["messages"][-1]["content"], "Ask")
            chunks = [{"choices": [{"delta": {"content": "secret"}}]},
                      {"choices": [{"delta": {"content": " contents"}, "finish_reason": "stop"}]},
                      {"choices": [], "usage": {"completion_tokens": 12, "prompt_tokens": 800}, "timings": {"cache_n": 320}}]
            return httpx.Response(200, text="".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n")
        agent = SimpleNamespace(_schemas=lambda: [], _system=lambda: "System", skill="text",
                                llm=SimpleNamespace(model="local"))
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handler)) as client:
            row = await speed.sample(agent, "Ask", client)
        self.assertEqual((row["input_tokens"], row["cached_tokens"], row["output_tokens"]), (800, 320, 12))
        self.assertNotIn("secret", str(row))

    async def test_fixed_paid_limit_and_no_history_or_external_actions(self):
        class Stream:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                pass

            @property
            async def text_stream(self):
                yield "private"
                yield " answer"

            async def get_final_message(self):
                usage = SimpleNamespace(input_tokens=16, cache_read_input_tokens=810, cache_creation_input_tokens=74,
                                        output_tokens=490)
                return SimpleNamespace(model=speed.MODEL, usage=usage, stop_reason="end_turn")

        args = argparse.Namespace(haiku=True, max_requests=2, full=False, everyday=False, decisions=False,
                                  export=False, score=None)
        output = io.StringIO()
        with mock.patch.object(speed.remote, "key", return_value="fixture"), mock.patch.object(speed, "Claude") as factory:
            client = factory.return_value
            client.model, client.remote, client.effort = speed.MODEL, True, "medium"
            client.aclose = mock.AsyncMock()
            stream = client._client.with_options.return_value.messages.stream
            stream.side_effect = lambda **payload: Stream()
            with self.assertRaises(ValueError):
                await speed.main(args)
            factory.assert_not_called()
            args.max_requests = 3
            with redirect_stdout(output):
                self.assertEqual(await speed.main(args), 0)
            self.assertEqual(stream.call_count, 3)
            for entry in stream.call_args_list:
                self.assertEqual(len(entry.kwargs["messages"]), 1)
                self.assertEqual(len(entry.kwargs["tools"]), 2)
            self.assertNotIn("private", output.getvalue())
            self.assertEqual([json.loads(line)["input_tokens"] for line in output.getvalue().splitlines()], [900] * 3)

            args.everyday = True
            with self.assertRaises(ValueError):
                await speed.main(args)
            self.assertEqual(stream.call_count, 3)
            args.max_requests = 6
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(await speed.main(args), 1)
            self.assertEqual(stream.call_count, 9)
            self.assertEqual([json.loads(line)["passed"] for line in output.getvalue().splitlines()], [False] * 6)
            self.assertNotIn("private", output.getvalue())

    async def test_short_answers_may_arrive_in_one_chunk_but_must_match_in_full(self):
        def handler(request):
            event = {"choices": [{"delta": {"content": "Birch"}, "finish_reason": "stop"}]}
            return httpx.Response(200, text="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n")

        agent = SimpleNamespace(_schemas=lambda: [], _system=lambda: "System", skill="",
                                llm=SimpleNamespace(model="local"))
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handler)) as client:
            for expected, passed in [(" Birch ", True), ("Birch or Elm", False), ("Elm", False)]:
                row = await speed.sample(agent, "Choose one", client, expected)
                self.assertEqual(row["passed"], passed)
                self.assertIsNone(row["stream_tok_s"])
                self.assertNotIn("Birch", str(row))

    async def test_offline_comparison_is_blind_and_never_sends_or_prints_answers(self):
        args = argparse.Namespace(haiku=False, max_requests=None, full=False, everyday=False, decisions=True,
                                  export=True, score=None)
        output = io.StringIO()
        with mock.patch.object(speed, "Claude") as remote, mock.patch.object(speed, "Svc") as svc:
            with redirect_stdout(output):
                self.assertEqual(await speed.main(args), 0)
            rows = json.loads(output.getvalue())
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(row["answer"] is None for row in rows))
            for row, (_, _, expected) in zip(rows, speed.DECISIONS, strict=True):
                row["answer"] = expected
            self.assertTrue(all(r["passed"] for r in speed.comparison(speed.DECISIONS, rows)))
            rows[0]["answer"] = "unverified private answer"
            args.export, args.score = False, io.StringIO(json.dumps(rows))
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(await speed.main(args), 1)
            self.assertNotIn("private", output.getvalue())
            self.assertFalse(json.loads(output.getvalue().splitlines()[0])["passed"])
            remote.assert_not_called()
            svc.assert_not_called()

    def test_cannot_score_a_partial_duplicate_or_changed_sheet(self):
        rows = [dict(row, answer="") for row in speed.comparison(speed.EVERYDAY)]
        for invalid in (None, rows[:-1], rows + rows, [rows[1], *rows[1:]],
                        [dict(rows[0], prompt="changed"), *rows[1:]], speed.comparison(speed.EVERYDAY)):
            with self.assertRaises(ValueError):
                speed.comparison(speed.EVERYDAY, invalid)
        self.assertFalse(any(r["passed"] for r in speed.comparison(speed.EVERYDAY, rows)))

    def test_extra_content_and_private_details_fail(self):
        for name, prompt, expected in speed.EVERYDAY + speed.DECISIONS:
            with self.subTest(name=name):
                self.assertTrue(speed.matches(expected, expected))
                self.assertFalse(speed.matches(expected + " Rina", expected))
                self.assertFalse(speed.matches(prompt, expected))
