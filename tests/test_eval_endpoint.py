import json
import unittest

import httpx

from coderunner.safety.decision import ActionCheck, DecisionModel, describe
from eval_endpoint import route


class EndpointTests(unittest.IsolatedAsyncioTestCase):
    server = httpx.URL("https://model.example:8443/v1")

    async def test_browser_judge_reaches_native_completion_and_never_falls_back_to_a_denial(self):
        paths = []

        def handler(request):
            self.assertTrue(route(request, 19001, self.server, "fixture"))
            self.assertEqual(request.headers["Host"], "model.example:8443")
            self.assertEqual(request.headers["Authorization"], "Bearer fixture")
            self.assertEqual(request.url.scheme, "https")
            paths.append(request.url.path)
            body = json.loads(request.content)
            if request.url.path == "/apply-template":
                tail = body["messages"][-1]
                return httpx.Response(200, json={"prompt": "prompt" + (
                    "answer " + tail["content"] if tail["role"] == "assistant" else "")})
            self.assertEqual(request.url.path, "/completion")
            self.assertEqual(body["n_predict"], 1)
            return httpx.Response(200, json={"content": "A"})

        model = DecisionModel("http://127.0.0.1:19001/v1", "fixture", api="chat",
                              transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(model.aclose)
        check = ActionCheck(model)
        self.assertFalse(await check.commits(describe("example.com", "/", "click", "tab", "Details")))
        self.assertEqual(paths, ["/apply-template", "/apply-template", "/completion"])

    def test_no_credentials_on_other_origins_or_unsupported_operations(self):
        for url in ("http://127.0.0.1:19002/completion", "https://example.com/completion"):
            request = httpx.Request("POST", url)
            self.assertFalse(route(request, 19001, self.server, "fixture"))
            self.assertNotIn("authorization", request.headers)
        for path in ("/slots/0?action=erase", "/completion?extra=1", "/%63ompletion", "/v1/models"):
            request = httpx.Request("POST", "http://127.0.0.1:19001" + path)
            with self.assertRaises(ValueError):
                route(request, 19001, self.server, "fixture")
            self.assertNotIn("authorization", request.headers)
