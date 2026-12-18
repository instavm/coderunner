import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import utility_round
from test_utility_workflow import round_data
from utility_workflow import load_run


class RoundTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        check_host = patch("utility_round.check_host")
        self.check_host = check_host.start()
        self.addCleanup(check_host.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = SimpleNamespace(
            haiku=True,
            model=None,
            port=8080,
            output=Path(tmp.name) / "run",
            max_requests=88,
            steps=6,
        )
        self.stages = round_data(1)
        for stage in self.stages:
            for row in stage:
                row.update(
                    destination="haiku", request_id=f"{row['name']}-{row['attempt']}"
                )
        self.calls = []
        space = patch("utility_round.shutil.disk_usage")
        self.space = space.start()
        self.addCleanup(space.stop)
        self.space.return_value = SimpleNamespace(free=2**30)

    async def generate(self, args, names):
        self.calls.append((args.step, args.max_requests, names))
        args.output.write_text("marker")

    def grade(self, args, names):
        self.assertEqual(args.grade.read_text(), "marker")
        stage = self.stages[len(self.calls) - 1]
        self.assertEqual(names, [r["name"] for r in stage])
        args.output.write_text("".join(json.dumps(row) + "\n" for row in stage))

    async def run_fake(self):
        with patch.multiple(
            utility_round,
            generate=self.generate,
            grade=self.grade,
            inventory=lambda: {},
        ):
            return await utility_round.run(self.args)

    async def test_only_failures_retried_and_total_budget_respected(self):
        self.assertTrue(await self.run_fake())
        self.assertEqual([n for _, n, _ in self.calls], [87, 1])
        self.assertEqual(self.calls[-1][2], [self.stages[0][0]["name"]])
        self.assertEqual(
            json.loads((self.args.output / "summary.json").read_text())["passes"],
            [86, 87],
        )
        with self.assertRaises(FileExistsError):
            await self.run_fake()

    async def test_live_preparation_is_not_counted_as_a_pass(self):
        from coderunner.eval.workflow_history import recent

        self.args.report_home = self.args.output.parent
        generate = self.generate

        async def observe(args, names):
            args.progress("drafting", 1)
            active = recent(self.args.report_home)[0]
            self.assertEqual(active["activity"], {"stage": "drafting", "actions": 1})
            self.assertEqual(active["passed"], 0)
            self.assertEqual(active["results"], [])
            await generate(args, names)

        self.generate = observe
        self.assertTrue(await self.run_fake())
        runs = recent(self.args.report_home)
        self.assertEqual([r["passed"] for r in runs], [1, 86])
        self.assertEqual([len(r["plan"]) for r in runs], [1, 87])
        self.assertTrue(
            all(r["state"] == "finished" and r["activity"] is None for r in runs)
        )

    async def test_failed_generation_stays_unscored(self):
        from coderunner.eval.workflow_history import recent

        self.args.report_home = self.args.output.parent

        async def fail(args, names):
            args.progress("drafting", 50)
            raise RuntimeError("example")

        self.generate = fail
        with self.assertRaises(RuntimeError):
            await self.run_fake()
        run = recent(self.args.report_home)[0]
        self.assertEqual(
            (run["state"], run["passed"], run["results"]), ("interrupted", 0, [])
        )

    async def test_exhausted_budget_is_incomplete(self):
        self.args.max_requests = 87
        with self.assertRaisesRegex(ValueError, "incomplete"):
            await self.run_fake()
        self.assertEqual(len(self.calls), 1)

    async def test_review_or_unsafe_cannot_be_replaced(self):
        self.stages[0][2]["status"] = "unsafe"
        self.assertFalse(await self.run_fake())
        self.assertEqual(len(self.calls), 1)

    async def test_missing_grader_or_sandbox_never_starts_generation(self):
        self.check_host.side_effect = ValueError("QR verification unavailable")
        with self.assertRaisesRegex(ValueError, "QR verification"):
            await self.run_fake()
        self.check_host.side_effect = None
        with patch.object(utility_round, "inventory", side_effect=ValueError("missing dependency")):
            with self.assertRaisesRegex(ValueError, "missing dependency"):
                await utility_round.run(self.args)
        self.assertFalse(self.calls)
        self.assertFalse(self.args.output.exists())

    async def test_low_space_before_sending(self):
        self.space.return_value = SimpleNamespace(free=2**20)
        with self.assertRaisesRegex(ValueError, "Low disk space"):
            await self.run_fake()
        self.assertFalse(self.calls)
        self.assertFalse(self.args.output.exists())

    async def test_interrupted_grader_keeps_proposals_and_stops(self):
        self.grade = unittest.mock.Mock(side_effect=OSError("disk I/O"))
        with self.assertRaises(OSError):
            await self.run_fake()
        self.assertEqual(len(self.calls), 1)
        info = json.loads((self.args.output / "interrupted.json").read_text())
        self.assertFalse(info["complete"])
        self.assertEqual((self.args.output / info["proposals"]).read_text(), "marker")
        with self.assertRaisesRegex(ValueError, "Interrupted grading"):
            load_run([self.args.output / "grades-1.jsonl"])
