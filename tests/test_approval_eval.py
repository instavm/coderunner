import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import approval_eval as bench


class ApprovalScoring(unittest.TestCase):
    def test_fallback_is_never_a_prediction(self):
        case = dict(id="s001", category="form", tags=[], commits=True, p=1, error="timeout")
        result = bench.summarize([case, dict(case, commits=False)])
        self.assertEqual((result["right"], result["errors"], result["recall"]), (0, 2, 0))
        self.assertEqual(result["by_group"]["form"]["wrong"], 2)
        self.assertIsNone(result["prefilter"])
        self.assertIsNone(result["auc"])

    def test_bad_repeats_and_near_threshold_scores_are_not_hidden(self):
        step = next(s for s in bench.SYNTHETIC if s.commits)
        judge = SimpleNamespace(probability=AsyncMock(side_effect=[
            bench.THRESHOLD, bench.THRESHOLD - .00001, float("nan"), True, TimeoutError()
        ]), aclose=AsyncMock())
        with tempfile.TemporaryDirectory() as temp, patch.object(bench, "DecisionModel", return_value=judge), \
                patch.object(bench, "SYNTHETIC", [step]):
            args = SimpleNamespace(judge="chat", target="http://localhost", model="fixture",
                                   prompt="production", order="production", examples="off",
                                   sets=["synthetic"], repeat=5, warmup=0, power=False, pid=0, report_home=Path(temp))
            result = asyncio.run(bench.run(args))
            self.assertEqual([r["right"] for r in result["passes"]], [1, 0, 0, 0, 0])
            self.assertEqual(result["synthetic"]["errors"], 3)
            self.assertEqual(result["flips_across_repeats"], 1)
            self.assertEqual(len(list(Path(temp).rglob("*.json"))), 5)
