"""Saved model profiles (models/profiles.py, /api/profiles): kept, switched and removed without one setup ever
replacing another's settings or key."""
import unittest
from unittest import mock

import httpx

from coderunner.core.config import Config
from coderunner.models import profiles, remote
from test_remote import Home


def config(home, models: dict) -> Config:
    return Config({"models": models}, path=home / "config.json")


class ProfileTests(Home):
    def test_the_setup_in_use_and_the_local_model_become_profiles_with_the_server_key_kept(self):
        cfg = config(self.home, {"chat": "coderunner-qwen3.5-9b"})
        remote.use_server(cfg, "http://100.64.0.5:8080/v1", "inkling2-mini", "gpu-key")
        listed = profiles.ensure(cfg)
        self.assertEqual([(p["kind"], p["model"], p["active"]) for p in listed],
                         [("local", "coderunner-qwen3.5-9b", False), ("server", "inkling2-mini", True)])
        server = listed[1]
        self.assertEqual(profiles.profile_key(server["id"]), "gpu-key")
        self.assertTrue(server["has_key"])
        self.assertNotIn("gpu-key", str(listed))
        self.assertEqual(profiles.ensure(cfg), listed)            # kept once, not again

    def test_switching_between_servers_keeps_each_ones_address_and_key(self):
        cfg = config(self.home, {"chat": "coderunner-qwen3.5-9b"})
        remote.use_server(cfg, "http://100.64.0.5:8080/v1", "inkling2-mini", "gpu-key")
        gpu = profiles.ensure(cfg)[1]
        bench = profiles.add(cfg, "server", "qwen4b", "http://127.0.0.1:8091/v1", "local", name="Bench")
        profiles.switch(cfg, bench["id"])
        self.assertEqual(cfg.get("models.remote")["base_url"], "http://127.0.0.1:8091/v1")
        self.assertEqual(remote.server_key(), "local")
        self.assertEqual(profiles.profile_key(gpu["id"]), "gpu-key")         # the GPU's key is untouched
        profiles.switch(cfg, gpu["id"])
        self.assertEqual((cfg.get("models.remote")["model"], remote.server_key()), ("inkling2-mini", "gpu-key"))
        local = next(p for p in profiles.ensure(cfg) if p["kind"] == "local")
        profiles.switch(cfg, local["id"])
        self.assertEqual((cfg.get("models.remote"), cfg.get("models.chat")), ({}, "coderunner-qwen3.5-9b"))
        self.assertEqual(len(profiles.ensure(cfg)), 3)
        self.assertEqual([p["active"] for p in profiles.ensure(cfg)], [True, False, False])

    def test_a_setup_changed_another_way_is_kept_beside_the_saved_ones(self):
        cfg = config(self.home, {"chat": "coderunner-qwen3.5-9b"})
        remote.use_server(cfg, "http://100.64.0.5:8080/v1", "inkling2-mini", "gpu-key")
        profiles.ensure(cfg)
        remote.use_server(cfg, "http://127.0.0.1:8091/v1", "qwen4b", "local")   # as /api/remote does
        listed = profiles.ensure(cfg)
        self.assertEqual([p["model"] for p in listed], ["coderunner-qwen3.5-9b", "inkling2-mini", "qwen4b"])
        self.assertEqual(profiles.profile_key(listed[1]["id"]), "gpu-key")
        self.assertTrue(listed[2]["active"])

    def test_only_a_profile_not_in_use_is_removed_with_its_key(self):
        cfg = config(self.home, {"chat": "coderunner-qwen3.5-9b"})
        remote.use_server(cfg, "http://100.64.0.5:8080/v1", "inkling2-mini", "gpu-key")
        gpu = profiles.ensure(cfg)[1]
        bench = profiles.add(cfg, "server", "qwen4b", "http://127.0.0.1:8091/v1", "local")
        with self.assertRaises(ValueError):
            profiles.remove(cfg, gpu["id"])
        profiles.remove(cfg, bench["id"])
        self.assertEqual(profiles.profile_key(bench["id"]), "")
        self.assertEqual([p["model"] for p in profiles.ensure(cfg)], ["coderunner-qwen3.5-9b", "inkling2-mini"])
        with self.assertRaises(ValueError):
            profiles.add(cfg, "server", "inkling2-mini", "http://100.64.0.5:8080/v1/")      # saved already
        with self.assertRaises(ValueError):
            profiles.add(cfg, "server", "m", "not an address")


class RouteTests(Home):
    async def test_reviewed_retry_uses_only_the_selected_profile_and_rechecks_it(self):
        from coderunner.agent import build_registry
        from coderunner.server.daemon import Daemon
        from coderunner.server.gateway import admin_app
        from fakes import Svc
        from test_gateway import ADMIN, FakeDaemon
        svc = Svc({"models": {"chat": "local"}})
        svc.registry = build_registry(svc)
        daemon = FakeDaemon(svc)
        daemon.config = svc.config
        daemon.tasks = mock.Mock(start=mock.Mock(return_value={"id": "retry"}))
        daemon.tasks.model_destination.return_value = {}
        admin = {"Authorization": "Bearer " + ADMIN}
        self.assertFalse(profiles.retry_options(svc.config))
        chosen = profiles.add(svc.config, "openai", "sample", key="isolated-test-key")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=admin_app(svc, daemon)),
                                     base_url="http://127.0.0.1:8224", headers=admin) as client:
            info = await client.get("/api/remote")
            self.assertNotIn("isolated-test-key", info.text)
            option, = info.json()["retry_options"]
            self.assertEqual(option["host"], "api.openai.com")
            body = {"retry_target": option["token"], "message": "edited"}
            self.assertEqual((await client.post("/api/tasks", json=body)).status_code, 409)
            body["confirm_remote"] = True
            for extra in [{"conversation": "app:old"}, {"files_only": True}, {"attachments": ["abc"]}]:
                self.assertEqual((await client.post("/api/tasks", json={**body, **extra})).status_code, 409)
            daemon.tasks.start.assert_not_called()
            self.assertEqual((await client.post("/api/tasks", json=body)).status_code, 200)
            self.assertEqual(daemon.tasks.start.call_args.kwargs["retry_target"], option)
            with mock.patch.object(remote, "server_client", return_value=mock.Mock()) as client_factory:
                await Daemon.retry_agent(daemon, option["token"])
                self.assertEqual(client_factory.call_args.kwargs, {"api_key": "isolated-test-key"})
            self.assertIsNone(remote.active(svc.config))
            profiles.remove(svc.config, chosen["id"])
            with self.assertRaises(ValueError):
                await Daemon.retry_agent(daemon, option["token"])
            self.assertEqual((await client.post("/api/tasks", json=body)).status_code, 409)

    async def test_a_server_profile_is_switched_to_only_when_it_answers(self):
        from coderunner.agent import build_registry
        from coderunner.server.gateway import admin_app
        from fakes import FakeOpenAI, Svc
        from test_gateway import ADMIN, FakeDaemon
        svc = Svc({"models": {"chat": "coderunner-qwen3.5-9b"}})
        svc.registry = build_registry(svc)
        daemon = FakeDaemon(svc)
        daemon.restart_soon = mock.Mock()
        admin = {"Authorization": "Bearer " + ADMIN}
        with FakeOpenAI() as server:
            server.served = ["inkling2-mini"]
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=admin_app(svc, daemon)),
                                         base_url="http://127.0.0.1:8224") as client:
                first = (await client.get("/api/profiles", headers=admin)).json()
                self.assertEqual([(p["kind"], p["active"]) for p in first["profiles"]], [("local", True)])
                added = (await client.post("/api/profiles", headers=admin, json={
                    "action": "add", "kind": "server", "base_url": server.base_url, "model": "inkling2-mini",
                    "key": "gpu-key", "name": "GPU"})).json()
                self.assertNotIn("gpu-key", str(added))
                gpu = added["added"]
                gone = (await client.post("/api/profiles", headers=admin, json={
                    "action": "add", "kind": "server", "base_url": "http://127.0.0.1:9/v1", "model": "x"})).json()
                dead = gone["added"]
                refused = await client.post("/api/profiles", headers=admin, json={"action": "switch", "id": dead})
                self.assertEqual((refused.status_code, refused.json()["error"]),
                                 (400, "No model server answered at http://127.0.0.1:9/v1."))
                self.assertEqual(refused.json()["active"], first["active"])          # still the local model
                daemon.restart_soon.assert_not_called()
                switched = await client.post("/api/profiles", headers=admin, json={"action": "switch", "id": gpu})
                self.assertEqual((switched.status_code, switched.json()["active"]), (200, gpu))
                daemon.restart_soon.assert_called_once()
                self.assertEqual((svc.config.get("models.remote")["model"], remote.server_key()),
                                 ("inkling2-mini", "gpu-key"))
                local = (await client.post("/api/profiles", headers=admin, json={
                    "action": "add", "kind": "local", "model": "anything"})).json()
                self.assertIn("chosen from the menu", local["error"])


if __name__ == "__main__":
    unittest.main()
