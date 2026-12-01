"""The model menu's choices: OpenAI's API as a hosted server, every local model the machine can run (smaller ones
with a warning), and a local switch that takes effect while a server was set."""
import json
import tempfile
import pathlib
import unittest

import httpx

from coderunner.core.config import Config
from coderunner.core.llm import hosted_payload
from coderunner.models import manager, profiles, remote
from coderunner.safety.decision import ActionCheck, DecisionModel, describe
from coderunner.server.setup import SetupJob
from test_models import apple
from test_remote import Home


class HostedTests(Home):
    def test_a_hosted_request_carries_none_of_llama_cpps_fields(self):
        sent = hosted_payload({"model": "gpt-5-mini", "messages": [], "id_slot": 0, "cache_prompt": True,
                               "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none",
                               "max_tokens": 2048, "parallel_tool_calls": True})
        self.assertEqual(sent, {"model": "gpt-5-mini", "messages": [], "max_completion_tokens": 2048,
                                "parallel_tool_calls": True})
        self.assertEqual(hosted_payload({"reasoning_effort": "low"})["reasoning_effort"], "low")

    async def test_the_client_for_openai_sends_hosted_requests_and_keeps_no_slots(self):
        cfg = Config({"models": {}}, path=self.home / "c.json")
        remote.use_server(cfg, profiles.OPENAI, "gpt-5-mini", "sk-test")
        chosen = cfg.get("models.remote")
        self.assertTrue(chosen["hosted"])
        llm = remote.server_client(chosen)          # no /props, /slots or /health asked of OpenAI
        self.assertEqual((llm.hosted, llm.slots, llm.keeper, llm.recover), (True, 1, None, None))
        bodies = []

        def openai(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})
        llm._client = httpx.AsyncClient(base_url=llm.base_url, transport=httpx.MockTransport(openai))
        await llm.chat([{"role": "user", "content": "hi"}], think=False, id_slot=0, max_tokens=100)
        self.assertNotIn("id_slot", bodies[0])
        self.assertNotIn("chat_template_kwargs", bodies[0])
        self.assertNotIn("reasoning_effort", bodies[0])
        self.assertEqual(bodies[0]["max_completion_tokens"], 100)
        self.assertIn("Not private", remote.server_warning("api.openai.com", True))

    async def test_a_hosted_judge_asks_with_room_and_no_llama_cpp_fields(self):
        bodies = []

        def openai(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": "A"}}]})
        judge = DecisionModel(profiles.OPENAI, "gpt-5-mini", api="chat", transport=httpx.MockTransport(openai))
        judge.hosted, judge.slot = True, 1
        self.assertFalse(await ActionCheck(judge).commits(describe("shop.example", "/", "type", "combobox", "Search")))
        self.assertEqual(set(bodies[0]), {"model", "max_completion_tokens", "messages"})

    def test_an_openai_profile_needs_its_key_and_is_saved_as_a_hosted_server(self):
        cfg = Config({"models": {"chat": "coderunner-qwen3.5-9b"}}, path=self.home / "c.json")
        with self.assertRaises(ValueError):
            profiles.add(cfg, "openai", "gpt-5-mini")
        added = profiles.add(cfg, "openai", "gpt-5-mini", key="sk-test")
        self.assertEqual((added["kind"], added["base_url"], added["hosted"], added["name"]),
                         ("server", profiles.OPENAI, True, "gpt-5-mini · OpenAI"))
        self.assertEqual(profiles.profile_key(added["id"]), "sk-test")
        profiles.switch(cfg, added["id"])
        self.assertEqual((cfg.get("models.remote")["base_url"], cfg.get("models.remote")["hosted"]),
                         (profiles.OPENAI, True))


class LocalChoiceTests(unittest.TestCase):
    def config(self):
        return Config({"models": {"discover": False}}, path=pathlib.Path(tempfile.mkdtemp()) / "c.json")

    def test_small_models_are_offered_last_with_a_warning_and_never_picked_by_themselves(self):
        cfg = self.config()
        mac = apple(18, "Apple M3 Pro")
        offered = manager.choices(cfg, mac)
        small = [c for c in offered if c["warning"]]
        self.assertIn("lfm3-1.7b", [c["id"] for c in small])
        self.assertTrue(all(c["params_b"] < 4 for c in small))
        self.assertEqual(offered[-len(small):], small)                      # after every 4B-plus model
        self.assertTrue(all(not c["warning"] for c in offered[:-len(small)]))
        self.assertNotEqual(manager.plan(cfg, mac)["model"]["id"], "lfm3-1.7b")
        self.assertTrue(all(isinstance(c["installed"], bool) for c in offered))

    def test_the_recommended_model_is_marked_and_the_one_set_up_stays_in_use(self):
        # A newer default for this kind of Mac is offered in the menu; the model already set up is not replaced.
        cfg = self.config()
        mac = apple(18, "Apple M3 Pro")
        best = manager.plan(cfg, mac)["model"]["id"]
        other = next(c["id"] for c in manager.choices(cfg, mac) if c["id"] != best and not c["warning"])
        cfg.set("models.chat", f"coderunner-{other}")
        offered = manager.choices(cfg, mac)
        self.assertEqual([c["id"] for c in offered if c["recommended"]], [best])
        self.assertEqual([c["id"] for c in offered if c["active"]], [other])


class LocalSwitchTests(Home):
    def test_a_local_switch_turns_the_server_off_and_keeps_it_as_a_profile(self):
        cfg = Config({"models": {"chat": "coderunner-qwen3.5-9b"}}, path=self.home / "c.json")
        remote.use_server(cfg, "http://100.64.0.5:8080/v1", "inkling2-mini", "gpu-key")
        profiles.ensure(cfg)                       # as /api/models does before the switch starts
        done = []
        job = SetupJob(cfg, setup=lambda config, **kw: (config.set("models.chat", kw["model_id"]) or
                                                         {"ok": True, "entry": kw["model_id"]}),
                       voice=False, on_done=done.append)
        job._run("coderunner-qwen3.5-4b", False, local=True)
        self.assertEqual((cfg.get("models.remote"), cfg.get("models.chat")), ({}, "coderunner-qwen3.5-4b"))
        listed = profiles.ensure(cfg)
        server = next(p for p in listed if p["kind"] == "server")
        self.assertEqual(profiles.profile_key(server["id"]), "gpu-key")      # the server is kept, with its key
        self.assertTrue(next(p for p in listed if p["model"] == "coderunner-qwen3.5-4b")["active"])
        self.assertEqual(len(done), 1)


if __name__ == "__main__":
    unittest.main()
