"""Tests for owner-only Settings, Models, Benchmark Lab, Connectors, Browser, Routines, Memories & Wrap APIs."""

from __future__ import annotations

import os
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import httpx

from coderunner.agent.memory import Memory
from coderunner.agent.scheduler import Scheduler
from coderunner.core.audit import AuditLog
from coderunner.core.config import Config
from coderunner.core.store import Store
from coderunner.safety.policy import Policy
from coderunner.server.gateway import admin_app
from coderunner.server.tasks import EventBus, Tasks


class _FakeSetup:
    def __init__(self):
        self.started = []

    def public(self):
        return {"configured": True, "state": "idle", "lines": [], "stages": [], "plan": None}

    def start(self, model=None, accept_license=False):
        self.started.append((model, accept_license))
        return True


class _FakeDaemon:
    def __init__(self, svc):
        self.svc = svc
        self.config = svc.config
        self.setup = _FakeSetup()
        self.restarts = 0
        self.bus = EventBus(svc.store)
        self.tasks = Tasks(self, self.bus)

    def restart_soon(self):
        self.restarts += 1

    def status(self):
        return {"ok": True, "models": {"chat": self.config.get("models.chat") or ""}}


class _FakeBrowser:
    async def focus_info(self, scope: str):
        return {"shown": scope == "app:live", "active_conversation": "app:live", "current_url": "https://example.com"}


class SettingsApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = pathlib.Path(self._tmp.name)
        self._env = mock.patch.dict(os.environ, {"CODERUNNER_HOME": str(self.home)})
        self._env.start()
        self.addCleanup(self._env.stop)
        self.addCleanup(self._tmp.cleanup)

        cfg = Config({"models": {"discover": False, "chat": "coderunner-qwen3.5-9b"}}, path=self.home / "config.json")
        store = Store(self.home / "state.db")
        audit = AuditLog(self.home / "audit.jsonl")
        self.token = "test-admin-token-1234567890"
        self.svc = types.SimpleNamespace(
            config=cfg,
            store=store,
            audit=audit,
            policy=Policy(cfg, store, audit),
            memory=Memory(store, audit),
            scheduler=Scheduler(store, audit, lambda *_: None, lambda *_: None),
            browser=_FakeBrowser(),
            admin_token=lambda: self.token,
            registry=types.SimpleNamespace(describe=lambda: []),
            files=None,
            turns=types.SimpleNamespace(focus=""),
            remote=None,
            llm=None,
            vision=True,
        )
        self.daemon = _FakeDaemon(self.svc)
        self.app = admin_app(self.svc, self.daemon)
        self.headers = {"Authorization": f"Bearer {self.token}", "X-CodeRunner": "1"}

    def test_diagnostics_use_the_running_low_memory_model_without_changing_defaults(self):
        from coderunner.server.settings_api import BenchJob, diagnostic_target
        cfg = self.daemon.config
        cfg.run.update({"models.chat": "smaller", "models.context": 8192,
                        "models.base_url": "http://127.0.0.1:9000/v1"})
        target = diagnostic_target(cfg)
        self.assertEqual(target, {"model": "smaller", "host": ""})
        job = BenchJob(self.daemon)
        with mock.patch("coderunner.eval.suites.tier2_combo_tasks", return_value={"ok": False, "error": "stopped"}) as run:
            job._run("diagnostics", {"target": target})
            work = run.call_args.args[0]
            self.assertEqual(work.saved("models.chat"), "smaller")
            self.assertEqual(work.saved("models.context"), 8192)
            self.assertEqual(cfg.saved("models.chat"), "coderunner-qwen3.5-9b")
        cfg.set("models.remote", {"provider": "openai", "model": "other",
                                  "base_url": "https://person:secret@custom.example/v1?key=secret"})
        self.assertEqual(diagnostic_target(cfg), {"model": "other", "host": "custom.example"})

    def test_remote_diagnostics_require_matching_destination_and_save_no_answer(self):
        from coderunner.server.settings_api import BenchJob, diagnostic_target
        from coderunner.models import tasks

        cfg = self.daemon.config
        cfg.set("models.remote", {"provider": "anthropic", "model": "test", "api_key": "not-for-ui"})
        target = diagnostic_target(cfg)
        self.assertEqual(target, {"model": "test", "host": "api.anthropic.com"})
        job = BenchJob(self.daemon)
        result = {"ok": True, "suite": tasks.SUITE, "total": len(tasks.DIAGNOSTICS),
                  "build": "test-r2", "runtime": "anthropic", "runtime_version": "v3",
                  "passed": len(tasks.DIAGNOSTICS) - 1,
                  "tasks": [{"name": name, "passed": name != "basket", "why": "test", "seconds": 1,
                             "answer": "excluded", "browser_failures": 2} for name in tasks.DIAGNOSTICS]}
        with mock.patch("coderunner.eval.suites.tier2_combo_tasks", return_value=result) as run, \
                mock.patch("coderunner.eval.save_run", side_effect=lambda r: r) as save:
            for payload in ({"target": target}, {"target": target, "confirm_remote": "false"},
                            {"target": {**target, "model": "old"}, "confirm_remote": True}):
                job._run("diagnostics", payload)
                self.assertEqual(job.state, "failed")
            run.assert_not_called()
            save.assert_not_called()
            job._run("diagnostics", {"target": target, "confirm_remote": True})
            self.assertEqual(job.state, "done", job.result)
            self.assertEqual(run.call_args.kwargs["names"], list(tasks.DIAGNOSTICS))
            record = job.result["runs"][0]
            self.assertEqual(record["suite"], "diagnostics")
            self.assertEqual((record["build"], record["runtime"], record["runtime_version"]),
                             ("test-r2", "anthropic", "v3"))
            self.assertFalse(record["complete_suite"])
            self.assertEqual(record["tasks"][0]["browser_failures"], 2)
            self.assertNotIn("excluded", str(record))
            self.assertNotIn("not-for-ui", str(record))

    def test_retry_uses_failed_tasks_and_original_day_only_after_fresh_consent(self):
        from coderunner import eval as evaluation
        from coderunner.models import tasks
        from coderunner.server.settings_api import BenchJob, diagnostic_target

        cfg = self.daemon.config
        cfg.set("models.remote", {"provider": "anthropic", "model": "test"})
        target = diagnostic_target(cfg)
        job = BenchJob(self.daemon)
        original = evaluation.save_run({"suite": "diagnostics", "task_suite": tasks.SUITE, "run_id": "original",
            "fixture_date": "2027-01-08", "signature": "diagnostics|test|api.anthropic.com",
            "tasks": [{"name": "basket", "passed": True}, {"name": "pending", "passed": False}]})
        payload = {"target": target, "retry_of": original["run_id"], "confirm_remote": True}
        result = {"ok": True, "suite": tasks.SUITE, "passed": 1, "total": 1, "fixture_date": "2027-01-08",
                  "tasks": [{"name": "pending", "passed": True, "why": "verified", "seconds": 2}]}
        with mock.patch("coderunner.eval.suites.tier2_combo_tasks", return_value=result) as run:
            for changes in ({"confirm_remote": False}, {"retry_of": ""}, {"retry_of": "expired"},
                            {"target": {"model": "other", "host": target["host"]}}):
                job._run("diagnostics", {**payload, **changes})
                self.assertEqual(job.state, "failed")
            run.assert_not_called()
            job._run("diagnostics", {**payload, "names": ["other"], "fixture_date": "2028-01-01"})
            self.assertEqual(job.state, "done", job.result)
            self.assertEqual(run.call_args.kwargs["names"], ["pending"])
            self.assertEqual(run.call_args.kwargs["fixture_date"].isoformat(), "2027-01-08")
            history = evaluation.load_history(suite="diagnostics")
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0], original)
            self.assertEqual(history[1]["retry_of"], "original")
            job._run("diagnostics", {**payload, "retry_of": history[1]["run_id"]})
            self.assertEqual(job.state, "failed")
            self.assertEqual(run.call_count, 1)

    def test_an_infinite_step_time_is_sent_as_null(self):
        import json
        from coderunner.server.settings_api import json_safe
        plan = {"rejected": [{"id": "big", "step_s": float("inf")}, {"id": "ok", "step_s": 12.5}], "nan": float("nan")}
        self.assertEqual(json.loads(json.dumps(json_safe(plan), allow_nan=False)),
                         {"rejected": [{"id": "big", "step_s": None}, {"id": "ok", "step_s": 12.5}], "nan": None})

    async def test_automatic_setup_uses_the_planner_and_requires_owner(self):
        self.daemon.setup.start = mock.Mock(return_value=True)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://127.0.0.1") as c:
            body = dict(action="automatic", model="stale-selection")
            self.assertEqual((await c.post("/api/models", json=body)).status_code, 401)
            self.daemon.setup.start.assert_not_called()
            with mock.patch("coderunner.models.profiles.ensure") as preserve:
                response = await c.post("/api/models", headers=self.headers, json=body)
            self.assertEqual(response.status_code, 200)
            preserve.assert_called_once_with(self.svc.config)
            self.daemon.setup.start.assert_called_once_with(model=None, local=True, accept_license=False)
            self.assertEqual((await c.post("/api/models", headers=self.headers,
                                           json={"action": "switch"})).status_code, 400)

    def test_history_survives_full_disk_without_replaying_results(self):
        import errno
        from unittest.mock import patch
        from coderunner.eval.workflow_history import Run, recent
        live = Run(self.home, "Delivery", "Example", ["One", "Two"])
        result = dict(passed=True, requests=1, seconds=2, browser_failures=0, tool_failures=0)
        with self.assertLogs("coderunner.eval.workflow_history", level="WARNING") as logs:
            with patch("coderunner.eval.workflow_history.os.replace", side_effect=OSError(errno.ENOSPC, "full")):
                live.progress("working", 1)
                live.add("One", result)
                self.assertEqual(recent(self.home)[0]["results"], [])
                self.assertEqual(len(list((self.home / "assistant" / "workflow-runs").iterdir())), 1)
        self.assertEqual(len(logs.output), 1)
        live.add("Two", result)
        live.finish(True)
        record, = recent(self.home)
        self.assertEqual([row["title"] for row in record["results"]], ["One", "Two"])
        self.assertEqual(record["state"], "finished")

    def test_live_actions_accumulate_across_turns_and_reset_between_cases(self):
        from coderunner.eval.workflow_history import Run, recent
        from coderunner.models import tasks
        run = Run(self.home, "Checks", "Example", ["One", "Two"])
        for _ in range(2):
            trace = tasks._TrialEvents(action_done=run.action_done)
            trace(dict(type="tool", id="a", name="private", arguments="private"))
            trace(dict(type="tool_done", id="a", name="private", ok=True, preview="private"))
        summary = recent(self.home)[0]
        self.assertEqual(summary["activity"], dict(stage="working", actions=2))
        self.assertNotIn("private", str(summary))
        run.add("One", dict(requests=2, passed=True, tool_failures=0, browser_failures=0, seconds=1))
        run.action_done()
        self.assertEqual(recent(self.home)[0]["activity"]["actions"], 1)

    def test_live_simulation_history_only_keeps_aggregate_counts(self):
        from coderunner.eval.workflow_history import Run, recent
        live = Run(self.home, "Simulation", "Example", ["One"], source="simulation")
        live.progress("working", 3)
        newer = Run(self.home, "Web", "Example", ["One"], source="public")
        newer.finish(False)
        first, second = recent(self.home)
        self.assertEqual((first["source"], second["source"]), ("simulation", "public"))
        self.assertEqual(first["activity"], {"stage": "working", "actions": 3})
        with self.assertRaises(ValueError):
            live.progress("model response", 1)
        live.add("One", dict(passed=False, requests=1, seconds=8, browser_failures=0, tool_failures=0))
        live.finish(True)
        self.assertTrue(all(r["activity"] is None for r in recent(self.home)))

    def test_history_separates_a_verified_file_from_failed_execution_and_timeout(self):
        from coderunner.eval.workflow_history import Run, recent
        run = Run(self.home, "Report", "Example", ["File", "Scan", "Look up", "Retry"])
        base = dict(mode="diagnostic-session", passed=True, requests=3, seconds=5,
                    tool_failures=1, browser_failures=0)
        failure = dict(error=True, dependency={"module": "private"})
        run.add("File", dict(base, attempts=[failure], artifact="passed"))
        run.add("Scan", dict(base, attempts=[failure], artifact="failed"))
        run.add("Look up", dict(base, passed=False, why="still running after 900 s"))
        run.add("Retry", dict(base, attempts=[failure, dict(error=False)], artifact="passed"))
        run.finish(True)
        report = recent(self.home)[0]
        self.assertEqual([r.get("reason") for r in report["results"]], ["final_check", "dependency", "timeout", None])
        self.assertEqual((report["passed"], report["clean"]), (1, 0))
        self.assertNotIn("private", str(report))

    def test_incomplete_replies_and_repeat_writes_do_not_look_clean(self):
        from coderunner.eval.workflow_history import Run, recent
        run = Run(self.home, "Report", "Example", ["File", "Format", "Output", "Review", "Read"])
        base = dict(passed=True, requests=3, seconds=5, tool_failures=0, browser_failures=0)
        run.add("File", dict(base, incomplete=True, artifact="passed"))
        run.add("Format", dict(base, passed=False, why="values in the requested order"))
        run.add("Output", dict(base, passed=False, feedback="Files after execution: {}\nprivate"))
        run.add("Review", dict(base, repeated_calls={"write": 1}))
        run.add("Read", dict(base, read_metrics={"pages_returned": 11, "pages_revisited": 3, "raw": "private",
                                                 "positions_returned": 70, "positions_overlapping": 16},
                             repeat_context={"visible": 3, "shortened": 1, "raw": "private"}))
        run.finish(True)
        report = recent(self.home)[0]
        self.assertEqual((report["passed"], report["clean"]), (2, 1))
        self.assertEqual([r["reason"] for r in report["results"][:3]], ["incomplete_reply", "answer", "no_output"])
        self.assertEqual(report["results"][-1]["pages_revisited"], 3)
        self.assertEqual(report["results"][-1]["positions_overlapping"], 16)
        self.assertEqual(report["results"][-1]["repeat_visible"], 3)
        self.assertEqual(report["results"][-1]["repeat_shortened"], 1)
        self.assertNotIn("private", str(report))
        from coderunner.eval.workflow_history import public
        for key, value in (("positions_overlapping", 71), ("repeat_visible", True), ("repeat_absent", -1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                public(dict(run.data, results=[*run.data["results"][:-1], dict(run.data["results"][-1], **{key: value})]))

    def test_action_review_is_distinct_from_an_unverified_result(self):
        from coderunner.eval.workflow_history import Run, recent
        run = Run(self.home, "Checks", "Example", ["Rejected", "Unknown"], source="simulation")
        for title, why in (("Rejected", "judge rejected action"), ("Unknown", "private details")):
            run.add(title, dict(passed=False, requests=1, why=why, seconds=3, tool_failures=0, browser_failures=0))
        run.finish(True)
        report = recent(self.home)[0]
        self.assertEqual([row["reason"] for row in report["results"]], ["rejected", "verification"])
        self.assertNotIn("private", str(report))

    def test_recovered_attempts_count_without_masking_the_failed_check(self):
        from coderunner.eval.workflow_history import Run, recent
        titles = ["Timeout", "Reconnected", "Closed", "Disconnected", "Older run"]
        run = Run(self.home, "Checks", "Example", titles, source="simulation")
        row = dict(requests=2, passed=False, tool_failures=0, browser_failures=0, seconds=3,
                   model_failures=2, model_timeouts=1, why="action mismatch")
        run.add(titles[0], dict(row, unanswered_requests=1, unanswered_timeouts=1))
        run.add(titles[1], dict(row, unanswered_requests=0, unanswered_timeouts=0))
        run.add(titles[2], dict(row, unanswered_requests=0, unanswered_timeouts=0, closed_during_planning=True))
        run.add(titles[3], dict(row, unanswered_requests=1, unanswered_timeouts=0))
        run.add(titles[4], row)
        run.finish(True)
        results = recent(self.home)[0]["results"]
        self.assertEqual([r["reason"] for r in results],
                         ["timeout", "actions", "simulation_end", "connection", "timeout"])
        self.assertEqual([r["interruptions"] for r in results], [2] * 5)

    def test_simulator_shutdown_is_not_a_connection_failure(self):
        from coderunner.eval.workflow_history import Run, recent
        run = Run(self.home, "Checks", "Example", ["Closed", "Action", "Network"], source="simulation")
        common = dict(requests=2, passed=False, tool_failures=0, browser_failures=0, seconds=3,
                      model_cancellations=1, why="action mismatch", repeated_calls={"read": 3, "private": "ignored"})
        run.add("Closed", dict(common, closed_during_planning=True))
        run.add("Action", common)
        run.add("Network", dict(common, closed_during_planning=True, model_failures=1))
        run.finish(True)
        report = recent(self.home)[0]
        self.assertEqual([row["reason"] for row in report["results"]], ["simulation_end", "actions", "connection"])
        self.assertEqual(report["results"][0]["repeated_reads"], 3)
        self.assertNotIn("private", str(report))
        with self.assertRaises(ValueError):
            run.add("Extra", dict(common, repeated_calls={"read": -1}))

    def test_a_dead_worker_does_not_appear_live_next_to_its_replacement(self):
        from coderunner.eval.workflow_history import Run, recent
        with mock.patch("coderunner.eval.workflow_history.os.getpid", return_value=10001):
            Run(self.home, "Checks", "Example", ["A"]).progress("connecting", 0)
        Run(self.home, "Checks", "Example", ["A"]).progress("working", 1)

        def alive(pid, signal):
            self.assertEqual(signal, 0)
            if pid == 10001:
                raise ProcessLookupError()

        with mock.patch("coderunner.eval.workflow_history.os.kill", side_effect=alive):
            rows = recent(self.home)
        self.assertEqual([r["state"] for r in rows], ["running", "interrupted"])
        self.assertIsNone(rows[1]["activity"])
        self.assertNotIn("writer_pid", str(rows))

    def test_recovered_generation_cut_is_visible_without_saving_the_trace(self):
        from coderunner.eval.workflow_history import Run, recent
        run = Run(self.home, "Checks", "Example", ["Recovered"])
        run.add("Recovered", dict(requests=2, tool_failures=0, browser_failures=0, seconds=3, passed=True,
                                  request_trace=[dict(truncated=1, prompt="private"), dict(truncated=0)]))
        run.finish(True)
        report = recent(self.home)[0]
        self.assertEqual((report["passed"], report["clean"]), (1, 0))
        self.assertEqual(report["results"][0]["interruptions"], 1)
        self.assertNotIn("private", str(report))
        self.assertNotIn("request_trace", str(run.data))

    async def test_model_interruptions_are_not_clean_or_exposed_as_raw_errors(self):
        from coderunner.eval.workflow_history import Run, recent
        run = Run(self.home, "Checks", "Example", ["Retry", "Failed", "Storage"])
        base = dict(requests=2, tool_failures=0, browser_failures=0, seconds=3)
        run.add("Retry", dict(base, passed=True, model_failures=1, model_cancellations=1))
        run.add("Failed", dict(base, passed=False, model_failures=1, why="private exception"))
        run.add("Storage", dict(base, passed=False, why="No space left on device: private path"))
        run.finish(True)
        report = recent(self.home)[0]
        self.assertEqual((report["passed"], report["clean"]), (1, 0))
        self.assertEqual(report["results"][0]["interruptions"], 2)
        self.assertEqual([r["reason"] for r in report["results"][1:]], ["connection", "storage"])
        self.assertNotIn("private", str(report))
        with self.assertRaises(ValueError):
            run.add("Extra", dict(base, passed=True, model_failures=-1))

    async def test_workflow_history_is_owner_only_and_excludes_raw_content(self):
        import json
        from coderunner.eval.workflow_history import Run, recent
        run = Run(self.home, "Workflow tests", "Example", ["Read", "Write", "Check"])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://127.0.0.1") as c:
            url = "/api/bench?workflows=1"
            self.assertEqual((await c.get(url)).status_code, 401)
            row = dict(passed=True, tool_failures=0, browser_failures=0, seconds=1, requests=2,
                       answer="private text", why="private explanation")
            run.add("Read", row)
            run.add("Write", dict(row, tool_failures=1))
            run.finish(True)
            self.assertEqual(recent(self.home)[0]["state"], "interrupted")
            run.add("Check", dict(row, passed=False))
            run.finish(True)
            response = await c.get(url, headers=self.headers)
            self.assertEqual(response.status_code, 200)
            report = response.json()["workflows"][0]
            self.assertEqual((report["clean"], report["passed"], report["state"]), (1, 2, "finished"))
            self.assertNotIn("private", response.text)
            file = self.home / "assistant" / "workflow-runs" / run.name
            self.assertNotIn("private", file.read_text())
            report["results"][1]["title"] = "Read"
            file.write_text(json.dumps(report))
            self.assertEqual(recent(self.home), [])

    async def test_settings_allowlist_and_restart_flag(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://127.0.0.1") as c:
            # Unauthorized fails closed
            r0 = await c.get("/api/settings")
            self.assertEqual(r0.status_code, 401)

            r1 = await c.get("/api/settings", headers=self.headers)
            self.assertEqual(r1.status_code, 200)
            self.assertIn("settings", r1.json())

            # Live setting does not require restart; unknown/dangerous key is ignored
            r2 = await c.patch("/api/settings", headers=self.headers,
                               json={"owner.name": "Abhishek", "owner.onboarded": True, "gateway.admin_bind": "0.0.0.0"})
            self.assertEqual(r2.status_code, 200)
            body = r2.json()
            self.assertFalse(body["restart_required"])
            self.assertIn("owner.name", body["applied"])
            self.assertNotIn("gateway.admin_bind", body["applied"])
            self.assertEqual(self.svc.config.get("gateway.admin_bind"), "127.0.0.1")

            # Structural setting flags restart_required
            r3 = await c.patch("/api/settings", headers=self.headers, json={"sandbox.network": "proxy"})
            self.assertTrue(r3.json()["restart_required"])

            # Restart endpoint triggers daemon.restart_soon()
            r4 = await c.post("/api/restart", headers=self.headers, json={})
            self.assertEqual(r4.status_code, 200)
            self.assertEqual(self.daemon.restarts, 1)

    async def test_manual_remote_routine_needs_consent_for_this_prompt(self):
        self.svc.remote = {"provider": "anthropic"}
        sid = self.svc.scheduler.add("Brief", "weekdays 08:00", "Read my calendar")["id"]
        path = f"/api/schedules/{sid}/run"
        with mock.patch.object(self.daemon.tasks, "start", return_value={"id": "test"}) as start:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://127.0.0.1") as c:
                check = await c.post(path, headers=self.headers, json={})
                self.assertEqual(check.status_code, 409)
                start.assert_not_called()
                body = {"remote_review": check.json()["remote_review"], "confirm_remote": True}
                self.assertEqual((await c.post(path, headers=self.headers, json=body)).status_code, 200)
                start.assert_called_once()

    async def test_connectors_browser_memories_schedules_and_focus(self):
        self.svc.store.execute("INSERT INTO memories(text, tags, source, created) VALUES (?, ?, ?, ?)",
                               ("Prefers non-stop flights", "", "owner", 1.0))
        self.svc.store.execute("INSERT INTO tasks(id, conversation, prompt, status, reply, created, finished) VALUES (?, ?, ?, ?, ?, ?, ?)",
                               ("t1", "app:old", "check bus", "done", "ok", 1.0, 2.0))
        sid = self.svc.scheduler.add("Morning brief", "weekdays 08:00", "Summarise my day")["id"]

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://127.0.0.1") as c:
            # Connectors
            rc = await c.get("/api/connectors", headers=self.headers)
            self.assertEqual(rc.status_code, 200)
            names = [x["name"] for x in rc.json()["connectors"]]
            self.assertIn("calendar", names)
            rtog = await c.post("/api/connectors", headers=self.headers, json={"action": "toggle", "name": "calendar", "enabled": True})
            self.assertTrue(rtog.json()["ok"])
            self.assertIn("calendar", self.svc.config.get("connectors.enabled"))

            # Browser mode
            rb = await c.post("/api/browser", headers=self.headers, json={"action": "mode", "mode": "computer"})
            self.assertEqual(rb.status_code, 200)
            self.assertEqual(self.svc.config.get("browser.mode"), "computer")

            # Schedule pause/resume
            rs = await c.patch(f"/api/schedules/{sid}", headers=self.headers, json={"enabled": False})
            self.assertTrue(rs.json()["ok"])

            # Memories list + forget
            rm = await c.get("/api/memories", headers=self.headers)
            self.assertEqual(len(rm.json()["memories"]), 1)
            mid = rm.json()["memories"][0]["id"]
            rdel = await c.delete(f"/api/memories/{mid}", headers=self.headers)
            self.assertTrue(rdel.json()["ok"])
            rm2 = await c.get("/api/memories", headers=self.headers)
            self.assertEqual(len(rm2.json()["memories"]), 0)

            # Focus returns ownership metadata
            rf = await c.post("/api/focus", headers=self.headers, json={"conversation": "app:old"})
            self.assertEqual(rf.status_code, 200)
            self.assertFalse(rf.json()["shown"])
            self.assertEqual(rf.json()["current_url"], "https://example.com")

            # Rename + delete conversation
            rren = await c.patch("/api/conversations/app:old", headers=self.headers, json={"title": "Bus tickets"})
            self.assertTrue(rren.json()["ok"])
            rrm = await c.delete("/api/conversations/app:old", headers=self.headers)
            self.assertTrue(rrm.json()["ok"])

            # Bench GET returns persistent history and candidates
            rbench = await c.get("/api/bench", headers=self.headers)
            self.assertEqual(rbench.status_code, 200)
            self.assertIn("candidates", rbench.json())
            self.assertIn("history", rbench.json())
            from coderunner.models import tasks
            self.assertEqual(rbench.json()["diagnostic_suite"], tasks.SUITE)
            self.assertEqual(rbench.json()["diagnostic_tasks"], list(tasks.DIAGNOSTICS))

            # Connector test awaits async macos.check (must return JSON string, not coroutine error)
            from unittest import mock
            async def fake_check(name):
                return f"{name} ok"
            with mock.patch("coderunner.connectors.macos.check", side_effect=fake_check):
                rtest = await c.post("/api/connectors", headers=self.headers, json={"action": "test", "name": "calendar"})
                self.assertEqual(rtest.status_code, 200)
                self.assertEqual(rtest.json(), {"ok": True, "name": "calendar", "detail": "calendar ok"})

            # Tailscale status/enable/disable pass integer admin_port and align remote.provider
            seen_ports = []
            def fake_ts_status(port):
                seen_ports.append(port)
                return {"installed": False, "running": False, "serving": False}
            with mock.patch("coderunner.server.remote.status", side_effect=fake_ts_status):
                rts = await c.get("/api/tailscale", headers=self.headers)
                self.assertEqual(rts.status_code, 200)
                self.assertEqual(seen_ports, [int(self.svc.config.get("gateway.admin_port") or 8224)])
            with mock.patch("coderunner.server.remote.enable", return_value="https://mac.ts.net/"), \
                 mock.patch("coderunner.server.remote.disable", return_value="Remote access disabled."):
                ren = await c.post("/api/tailscale", headers=self.headers, json={"action": "enable", "owner": "me@example.com"})
                self.assertTrue(ren.json()["ok"])
                self.assertEqual(self.svc.config.get("remote.provider"), "tailscale")
                self.assertIn("me@example.com", self.svc.config.get("remote.owners"))
                rdis = await c.post("/api/tailscale", headers=self.headers, json={"action": "disable"})
                self.assertTrue(rdis.json()["ok"])
                self.assertEqual(self.svc.config.get("remote.provider"), "")


if __name__ == "__main__":
    unittest.main()
