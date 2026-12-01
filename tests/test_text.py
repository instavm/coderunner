import json
import unittest

import httpx

from coderunner.browser.cdp import _FrameReader
from coderunner.core.llm import LLM
from coderunner.core.text import clean, clean_str, loads_clean

# What a page script's slice(0, n) leaves when it cuts the flag emoji 🇮🇳 after its first UTF-16 unit.
CUT = '{"text": "Visa rules \\ud83c\\uddee\\ud83c"}'


class CleanTextTests(unittest.TestCase):
    def test_a_lone_half_is_replaced_and_whole_emoji_are_kept(self):
        text = json.loads(CUT)["text"]
        with self.assertRaises(UnicodeEncodeError):
            text.encode("utf-8")
        cleaned = clean_str(text)
        self.assertEqual(cleaned, "Visa rules \U0001F1EE�")
        cleaned.encode("utf-8")
        for fine in ("plain", "Café ₹500 🇮🇳 👍🏽", ""):
            self.assertIs(clean_str(fine), fine)

    def test_nested_values_are_cleaned_and_clean_ones_not_copied(self):
        message = {"result": {"value": ["ok", json.loads(CUT)["text"]], "n": 3}, "id": 1}
        out = clean(message)
        self.assertEqual(out["result"]["value"][1], "Visa rules \U0001F1EE�")
        json.dumps(out, ensure_ascii=False).encode("utf-8")
        tidy = {"a": ["b", {"c": "d"}], "e": (1, "f")}
        self.assertIs(clean(tidy), tidy)
        self.assertEqual(clean({json.loads('"\\udc00"'): 1}), {"�": 1})

    def test_frames_are_scanned_only_when_they_carry_an_escaped_surrogate(self):
        self.assertEqual(loads_clean(CUT.encode(), json.loads)["text"], "Visa rules \U0001F1EE�")
        self.assertEqual(loads_clean(CUT, json.loads)["text"], "Visa rules \U0001F1EE�")
        calls = []
        plain = b'{"data": "' + b"A" * 50000 + b'"}'
        loads_clean(plain, lambda f: calls.append(f) or json.loads(f))
        self.assertEqual(len(calls), 1)

    def test_a_cdp_frame_with_half_an_emoji_arrives_cleaned(self):
        got = []
        reader = _FrameReader(got.append, lambda: None)
        reader.data_received(CUT.encode() + b"\0")
        self.assertEqual(got, [{"text": "Visa rules \U0001F1EE�"}])


class ModelRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_request_with_half_an_emoji_is_sent_instead_of_failing(self):
        sent = []

        def answer(request):
            sent.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

        llm = LLM("http://server.test/v1", "model")
        llm._client = httpx.AsyncClient(base_url=llm.base_url, transport=httpx.MockTransport(answer))
        page = json.loads(CUT)["text"]
        reply = await llm.chat([{"role": "user", "content": "Read this"},
                                {"role": "tool", "tool_call_id": "1", "content": page}])
        self.assertEqual(reply["content"], "ok")
        self.assertEqual(sent[0]["messages"][1]["content"], "Visa rules \U0001F1EE�")
        await llm._client.aclose()


if __name__ == "__main__":
    unittest.main()
