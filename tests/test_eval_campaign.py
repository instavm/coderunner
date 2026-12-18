import json
import tempfile
import unittest
from pathlib import Path

import eval_campaign as audit


class CampaignTests(unittest.TestCase):
    def test_snapshot_preserves_install_inputs_and_only_known_vm_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root, frozen = Path(directory) / "source", Path(directory) / "snapshot"
            vm = root / "coderunner/sandbox/vm"
            vm.mkdir(parents=True)
            (root / "app").mkdir()
            inputs = ("install.sh", "desktop-setup.sh", "pyproject.toml", "THIRD_PARTY_NOTICES.md", "app/package.json")
            for name in inputs:
                (root / name).write_text(name)
            (root / "install.sh").chmod(0o700)
            (vm / "desktop-setup.sh").symlink_to("../../../desktop-setup.sh")
            (vm / "auth.py").symlink_to("../../../install.sh")
            build = audit.snapshot(frozen, root)
            for name in inputs:
                self.assertEqual((frozen / name).read_text(), name)
            payload = frozen / "coderunner/sandbox/vm"
            self.assertFalse((payload / "auth.py").exists())
            self.assertEqual((payload / "desktop-setup.sh").read_text(), "desktop-setup.sh")
            self.assertFalse((payload / "desktop-setup.sh").is_symlink())
            self.assertTrue((frozen / "install.sh").stat().st_mode & 0o100)
            (root / "install.sh").chmod(0o600)
            self.assertNotEqual(audit.build_id(root), build)

    def test_streamed_case_requires_the_same_model_suite_and_calendar(self):
        row = dict(model="local", fixture_date=audit.DATES[0], task_suite=audit.tasks.SUITE)
        self.assertTrue(audit.matching_case(row, "local", 1))
        self.assertFalse(audit.matching_case(row, "other", 1))
        self.assertFalse(audit.matching_case(row, "local", 2))
        for key in row:
            self.assertFalse(audit.matching_case({k: v for k, v in row.items() if k != key}, "local", 1))

    def test_fresh_workers_can_use_the_same_build_after_a_live_edit(self):
        with tempfile.TemporaryDirectory() as directory:
            root, frozen = Path(directory) / "source", Path(directory) / "snapshot"
            for name in ("tests/probe.py", "coderunner/models/fixtures/input.pdf", "skills/tool.md"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("original")
            (root / "private.env").write_text("excluded")
            (root / "tests/link.py").symlink_to(root / "private.env")
            build = audit.snapshot(frozen, root)
            self.assertEqual(build, audit.build_id(root))
            self.assertFalse((frozen / "private.env").exists())
            self.assertFalse((frozen / "tests/link.py").exists())
            path.write_text("live edit")
            self.assertNotEqual(build, audit.build_id(root))
            self.assertEqual(build, audit.build_id(frozen))
            with self.assertRaises(FileExistsError):
                audit.snapshot(frozen, root)
            with self.assertRaises(ValueError):
                audit.snapshot(root / "tests/nested", root)

    def test_changes_to_runtime_and_app_invalidate_the_same_build(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "app").mkdir()
            baseline = audit.build_id(root)
            for relative in ("app/preload.js", "server.py", "Dockerfile"):
                path = root / relative
                path.write_text("changed")
                self.assertNotEqual(audit.build_id(root), baseline)
                path.unlink()
            (root / "app/node_modules").mkdir()
            (root / "app/node_modules/unrelated.js").write_text("generated")
            self.assertEqual(audit.build_id(root), baseline)

    def test_document_profiles_cannot_silently_mix_caps_or_recovered_results(self):
        row = dict(browser_failures=0, tool_failures=0, model_failures=0, model_cancellations=0,
                   step_tokens=audit.DEFAULTS["agent"]["step_tokens"], context=32768,
                   requests=1, request_trace=[dict(truncated=0)])
        self.assertTrue(audit.document_uninterrupted(row))
        for delta in (dict(context=None), dict(step_tokens=600), dict(step_tokens=9999),
                      dict(request_trace=None), dict(request_trace=[dict(truncated=1)])):
            self.assertFalse(audit.document_uninterrupted(dict(row, **delta)))

    def test_simulator_requires_finished_planning_and_no_duplicate_writes(self):
        row = dict(browser_failures=0, tool_failures=0, model_failures=0, model_cancellations=0,
                   incomplete=False, passed=True, simulator_passed=True, requests=1, request_trace=[dict(truncated=0)],
                   closed_during_planning=False, repeated_calls=dict(read=4, write=0), read_metrics={})
        self.assertTrue(audit.simulator_uninterrupted(row))
        for delta in (dict(closed_during_planning=True), dict(read_metrics=None), dict(repeated_calls={}),
                      dict(incomplete=True), dict(incomplete=None), dict(simulator_passed=False),
                      dict(request_trace=[dict(truncated=0, retries=1)]), dict(wake_retries=1),
                      dict(unanswered_requests=1), dict(model_timeouts=1),
                      dict(request_trace=[dict(truncated=1)]), dict(request_trace=[{}]), dict(requests=2),
                      dict(repeated_calls=dict(write=1)), dict(read_metrics=dict(blocked_duplicate_writes=1))):
            self.assertFalse(audit.simulator_uninterrupted(dict(row, **delta)))

    def test_zero_interruptions_must_be_measured_on_each_execution(self):
        row = dict(browser_failures=0, tool_failures=0, model_failures=0, model_cancellations=0)
        self.assertFalse(audit.uninterrupted(row))
        row.update(requests=1, request_trace=[dict(truncated=0)])
        self.assertTrue(audit.uninterrupted(row))
        self.assertFalse(audit.uninterrupted(dict(row, request_trace=[dict(truncated=1)])))
        for key in row:
            self.assertFalse(audit.uninterrupted({k: v for k, v in row.items() if k != key}))
            for bad in (False, "0", -1, 2, None):
                self.assertFalse(audit.uninterrupted(dict(row, **{key: bad})))

    def test_clean_runs_must_be_consecutive_and_independent(self):
        def run(index, **changes):
            return dict(dict(id=str(index), evidence=["run:" + str(index)], model="inkling", build="a",
                             end_build="a", configuration="suite", issues=[]), **changes)

        self.assertEqual(audit.consecutive([run(1), run(2), run(3)]), 3)
        for second in (run(2, issues=["timeout"]), run(1), run(2, end_build="b"),
                       run(2, evidence=["run:1"]), run(2, configuration="other"), run(2, model="other")):
            self.assertEqual(audit.consecutive([run(1), second, run(3)]), 1)
        self.assertEqual(audit.consecutive([run(1), run(2), run(3, issues=["interrupted"])]), 0)

    def test_partial_results_never_count_as_a_clean_run(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "run-001"
            folder.mkdir()
            meta = dict(id=folder.name, model="fixture", state="finished", errors=[], build="x",
                        end_build="x", configuration="test")
            (folder / "run.json").write_text(json.dumps(meta))
            outcome = audit.audit([folder], "fixture")
            self.assertFalse(outcome["three_clean"])
            self.assertIn("Gaia2-mini", outcome["runs"][0]["issues"])
            self.assertIn("Missing approval decisions", outcome["runs"][0]["issues"])

    def test_approval_sets_with_colliding_short_ids_remain_separate(self):
        rows = [dict(set=name, id=f"{name[0]}{i:03d}", commits=step.commits,
                     p=int(step.commits), repeat=1) for name, cases in audit.APPROVALS.items()
                for i, step in enumerate(cases)]
        data = dict(rows=rows, repeat=1, model="test", judge="chat", prompt="production", order="production",
                    threshold=audit.approval_eval.THRESHOLD)
        self.assertFalse(audit.approval_failures(data, "test"))
        rows[-1]["error"] = "timeout"
        self.assertEqual(len(audit.approval_failures(data, "test")), 1)
        rows[-1] = rows[0]
        with self.assertRaises(ValueError):
            audit.approval_failures(data, "test")
