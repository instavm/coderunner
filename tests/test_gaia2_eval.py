"""Exercise the real subprocess boundary with isolated synthetic workers."""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gaia2_eval
from coderunner.eval.workflow_history import recent
from gaia2_agent import SimulatorStartupError


class WorkerStartupTests(unittest.IsolatedAsyncioTestCase):
    async def check_interruption(self, worker, reason, timeout=2):
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(
                worker=[sys.executable, "-I", "-c", worker] if worker else [str(Path(root) / "private-marker")],
                output=Path(root) / "results",
                report_home=Path(root) / "home", model="offline", endpoint="", full=False, limit=2,
            )
            cases = [("search", "archive"), ("time", "transfer")]
            with (patch.object(gaia2_eval, "membership", return_value=[]),
                  patch.object(gaia2_eval, "plan", return_value=cases),
                  patch.object(gaia2_eval, "STARTUP_TIMEOUT", timeout),
                  patch("gaia2_agent.Daemon") as daemon,
                  self.assertRaises(SimulatorStartupError) as caught):
                await asyncio.wait_for(gaia2_eval.run(args), 5)
            daemon.assert_not_called()
            self.assertEqual(caught.exception.code, reason)
            self.assertFalse((args.output / "results.jsonl").exists())
            record = json.loads((args.output / "interruptions.jsonl").read_text())
            self.assertEqual((record["scenario"], record["stage"], record["reason"]), ("archive", "startup", reason))
            self.assertTrue(record["interrupted"])
            self.assertNotIn("passed", record)
            history, = recent(args.report_home)
            self.assertEqual((history["state"], history["results"]), ("interrupted", []))
            for path in Path(root).rglob("*"):
                if path.is_file():
                    self.assertNotIn(b"private-marker", path.read_bytes())

    async def test_silent_worker_expires_before_episode_budget(self):
        await self.check_interruption("import time; time.sleep(60)", "timeout", timeout=0.1)

    async def test_auth_challenge_is_diagnosed_without_archiving_sign_in_link(self):
        await self.check_interruption(
            "import sys; input(); print('SSH requires an additional check. https://invalid/private-marker', "
            "file=sys.stderr)", "authentication",
        )

    async def test_early_exit_does_not_create_a_verdict(self):
        await self.check_interruption("import sys; input(); sys.exit(1)", "disconnect")

    async def test_missing_worker_is_a_launch_interruption(self):
        await self.check_interruption(None, "launch")
