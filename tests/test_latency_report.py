"""Offline latency projections must not drop failed or unmetered checks."""
import unittest

from latency_report import report


class LatencyTests(unittest.TestCase):
    def test_passed_task_review_notes_are_kept_next_to_measurements(self):
        task = {"name": "planning", "passed": True, "review": ["internal tool name"]}
        output = report([{"variant": 4, "checks": [task]}], [30])
        self.assertIn("planning | 1/1", output)
        self.assertIn("Review variant 4, planning — internal tool name", output)

    def test_slow_failures_count_and_missing_telemetry_is_unknown(self):
        task = {"name": "compare", "passed": True, "wrote_tokens": 370, "seconds": 4}
        runs = [{"checks": [task]}, {"checks": [dict(task, passed=False, seconds=16, wrote_tokens=1110)]}]
        self.assertIn("compare | 1/2 | — | — | — | — | 10.0s | 740 | 20.0s | 40.0s", report(runs, [37, 18.5]))
        del task["wrote_tokens"]
        self.assertTrue(report(runs, [37]).endswith("— | —"))

    def test_single_oversized_prompt_is_visible_and_zero_usage_is_unknown(self):
        task = {"name": "review", "passed": True, "requests": 3, "initial_prompt": 800, "largest_prompt": 1200,
                "wrote_tokens": 400}
        runs = [{"checks": [task]}, {"checks": [dict(task, largest_prompt=19000, wrote_tokens=0)]}]
        self.assertIn("review | 2/2 | 3 | 800 | 19000 | — | — | — | —", report(runs, [20]))

    def test_invalid_speeds_and_incomparable_runs(self):
        run = {"model": "a", "checks": [{"name": "task"}]}
        for speed in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                report([run], [speed])
        with self.assertRaises(ValueError):
            report([run, dict(run, model="b")], [37])
