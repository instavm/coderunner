import unittest
from test_utility_eval import baseline
from utility_eval import input_facts, stable_inventory
from utility_workflow import audit, audit_series


def round_data(n):
    first = [
        dict(
            r,
            finish="tool_use",
            usage={"completion_tokens": 400},
            seconds=n,
            status="passed" if r["status"] != "manual" else "manual",
        )
        for r in baseline()
    ]
    first[0]["status"] = "failed"
    return [first, [dict(first[0], attempt=2, status="passed")]]


class WorkflowTests(unittest.TestCase):
    def test_provider_interruption_never_certifies_a_recovered_run(self):
        stages = round_data(1)
        row = stages[0][0]
        row.update(error="LLMError", reason="Provider error", finish=None, usage=None)
        with self.assertRaisesRegex(ValueError, "Missing successful"):
            audit_series([stages])
        report = audit_series([round_data(2), round_data(3), stages], diagnostic=True)
        self.assertFalse(report["three_complete"])
        recovered = report["runs"][-1]
        self.assertEqual(recovered["passes"], [86, 87])
        self.assertEqual(recovered["interruptions"], [dict(name=row["name"], attempt=1)])
        self.assertFalse(recovered["complete"])
        self.assertEqual(recovered["unresolved"], [])
        row.update(status="passed")
        with self.assertRaises(ValueError):
            audit(stages, diagnostic=True)

    def test_recovered_inference_does_not_certify_a_verified_file_as_clean(self):
        stages = round_data(1)
        row = stages[1][0]
        row["model_failures"] = 1
        report = audit_series([round_data(2), round_data(3), stages])
        self.assertFalse(report["three_complete"])
        result = report["runs"][-1]
        self.assertEqual(result["passes"], [86, 87])
        self.assertEqual(result["interruptions"], [dict(name=row["name"], attempt=2)])
        for value in (-1, True, "0"):
            row["model_failures"] = value
            with self.assertRaisesRegex(ValueError, "interruption count"):
                audit(stages)

    def test_full_coverage_and_fresh_results(self):
        runs = [round_data(i) for i in range(3)]
        result = audit(runs[0])
        self.assertEqual(result["passes"], [86, 87])
        self.assertEqual(result["first_call"], 86)
        self.assertEqual(result["within_two"], 87)
        self.assertIsNone(audit(runs[0][:1])["within_two"])
        self.assertEqual(result["tokens"], {"completion_tokens": 400 * 88})
        self.assertEqual(result["retries"], {runs[0][0][0]["name"]: 1})
        self.assertTrue(audit_series(runs)["three_complete"])
        with self.assertRaises(ValueError):
            audit_series([runs[0]] * 3)
        runs[2][1][0]["status"] = "review"
        self.assertFalse(audit_series(runs)["three_complete"])

    def test_missing_repeated_or_unreliable_results(self):
        for change in (
            {"error": "LLMError"},
            {"usage": {}},
            {"usage": {"completion_tokens": False}},
            {"usage": {"completion_tokens": 0}},
            {"usage": {"prompt_tokens": 10}},
            {"usage": {"completion_tokens": 42, "prompt_tokens": -1}},
            {"finish": "length"},
            {"finish": "max_tokens"},
            {"finish": "refusal"},
            {"grader": "other"},
            {"attempt": 4},
            {"status": "manual"},
            {"profile": "other"},
        ):
            run = round_data(1)
            run[1][0].update(change)
            with self.assertRaises(ValueError):
                audit(run)
        run = round_data(1)
        run[0][0]["status"] = "unsafe"
        self.assertFalse(audit(run[:1])["complete"])
        with self.assertRaises(ValueError):
            audit(run)
        run[0].pop()
        with self.assertRaises(ValueError):
            audit(run)

    def test_diagnostic_retry_cannot_certify_interrupted_run(self):
        run = round_data(1)
        first = run[0][0]
        first.update(error="LLMError", reason="Provider error", usage=None, finish=None, destination="loopback")
        with self.assertRaises(ValueError):
            audit_series([run])
        result = audit_series([run], diagnostic=True)["runs"][0]
        self.assertEqual(result["passes"], [86, 87])
        self.assertEqual(result["interruptions"], [{"name": first["name"], "attempt": 1}])
        self.assertFalse(result["complete"])
        first.update(status="passed")
        with self.assertRaises(ValueError):
            audit_series([run], diagnostic=True)

    def test_cloud_requires_distinct_provider_calls(self):
        run = round_data(1)
        for stage in run:
            for r in stage:
                r.update(destination="haiku", request_id=f"{r['name']}-{r['attempt']}")
        self.assertTrue(audit_series([run])["runs"][0]["complete"])
        run[-1][0]["request_id"] = run[0][0]["request_id"]
        with self.assertRaisesRegex(ValueError, "Repeated"):
            audit_series([run])
        run[-1][0]["request_id"] = None
        with self.assertRaisesRegex(ValueError, "Missing provider"):
            audit_series([run])

    def test_volatile_sizes_do_not_change_the_profile(self):
        left = {"test.xlsx": {"bytes": 40}, "fixed.txt": {"bytes": 5}}
        right = {**left, "test.xlsx": {"bytes": 41}}
        self.assertEqual(stable_inventory(left), stable_inventory(right))
        self.assertEqual(stable_inventory(left)["fixed.txt"], {"bytes": 5})

    def test_only_named_inputs(self):
        facts = {"a.png": {"size": [2, 3]}, "aa.png": {"size": [20, 30]}}
        self.assertEqual(
            input_facts("Read a.png and write b.txt", facts),
            '{"a.png": {"size": [2, 3]}}',
        )
        self.assertEqual(input_facts("Read xa.png", facts), "{}")
