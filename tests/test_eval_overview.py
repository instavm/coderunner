import json
import tempfile
import unittest
from pathlib import Path

from eval_overview import markdown, overview, read, simulation_diagnostics, summary, trace_diagnostics


class OverviewTests(unittest.TestCase):
    def test_reasoning_measurement_excludes_old_traces_and_default_requests(self):
        trace = [dict(truncated=0, reasoning_used=1, direct_requested=flag) for flag in (1, 0, None)]
        trace.append(dict(truncated=0, reasoning_used=0, direct_requested=1))
        self.assertEqual(trace_diagnostics([dict(requests=4, request_trace=trace)]),
                         dict(direct_requests=2, reasoning_despite_direct=1))

    def test_large_cold_reads_exclude_first_calls_and_incomplete_telemetry(self):
        cold = dict(truncated=0, prompt=9000, read=9000, cached=0, prefill_ms=11200)
        trace = [cold, dict(cold, cached=1, read=8999), cold, dict(cold, prompt=2000, read=2000),
                 dict(cold, cached=None), dict(cold, cached=False), dict(cold, prefill_ms=float("nan"))]
        stats = trace_diagnostics([dict(requests=len(trace), request_trace=trace),
                                   dict(requests=1, request_trace=[cold]),
                                   dict(requests=4, request_trace=[cold, cold])])
        self.assertEqual(stats, dict(large_followups=2, cold_followups=1, cold_tokens=9000, cold_prefill_s=11.2))

    def test_completed_document_after_a_cut_is_a_recovery(self):
        row = dict(case="a", passed=True, requests=2, request_trace=[dict(truncated=1), dict(truncated=0)])
        report = summary(["a"], [row], "m", key="case")
        self.assertEqual((report["passed"], report["recovered"]), (1, 1))

    def test_timing_and_repeat_totals_require_measured_values(self):
        missing = dict(prefill_s=None, decode_s=99, model_s=100, repeat_context={"visible": 2})
        measured = dict(prefill_s=5.1, decode_s=7.2, model_s=14,
                        repeat_context=dict(visible=2, absent=3, shortened=4, same_batch=1),
                        compactions=[dict(seconds=1.2, fallback=True), dict(seconds=False, fallback=True)])
        self.assertEqual(trace_diagnostics([missing]), {})
        self.assertEqual(trace_diagnostics([missing, measured]),
                         dict(timed=1, prefill_s=5.1, decode_s=7.2, model_s=14, context_tracked=1,
                              repeat_context=measured["repeat_context"], compactions=1, fallbacks=1, compaction_s=1.2))

    def test_simulator_rejects_unattributed_or_mismatched_verdicts(self):
        row = dict(name="a", model="m", agent="coderunner", requests=2, passed=True,
                   kind="verdict", turns=1, tag="cr-a-0123abcd")
        self.assertEqual(summary(["a"], [row], "m", metric="gaia")["passed"], 1)
        retried = dict(row, request_trace=[dict(truncated=1), dict(truncated=0)])
        self.assertEqual(summary(["a"], [retried], "m", metric="gaia")["recovered"], 1)
        for changed in (dict(model=None), dict(kind="observation"), dict(tag="cr-b-0123abcd"),
                        dict(simulator_passed=False), dict(incomplete=True),
                        dict(turns=True), dict(turns=-1), dict(why="action mismatch"),
                        dict(requests=0, passed=False)):
            with self.assertRaises(ValueError):
                summary(["a"], [dict(row, **changed)], "m", metric="gaia")

    def test_trace_has_its_own_profile_and_cannot_replace_baseline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "text-trace.jsonl"
            row = dict(model="m", profile="text", sample=0, complete=True, tool_call=False, stream_tok_s=10)
            path.write_text(json.dumps(row) + "\n")
            groups = overview(root, "m")["groups"]
            self.assertEqual(groups["Writing · automatic · finished"]["passed"], 0)
            self.assertEqual(groups["Diagnostic · Writing · automatic · finished"]["passed"], 1)
            path.write_text(json.dumps(dict(row, profile="all")) + "\n")
            with self.assertRaises(ValueError):
                overview(root, "m")

    def test_simulation_diagnostics_separate_missing_metrics_from_zero(self):
        stats = simulation_diagnostics([
            dict(passed=False, why="action mismatch", actions=[], model_cancellations=1),
            dict(passed=False, why="verification", repeated_calls={"read": 3, "write": 2}, model_cancellations=1,
                 closed_during_planning=True, read_metrics={"unchanged_reads": 2, "blocked_duplicate_writes": 3}),
            dict(passed=True, repeated_calls={"read": 1}, model_failures=1),
            dict(passed=False), dict(passed=False, why="unfinished turns"),
            dict(passed=False, why="judge rejected action", incomplete=True,
                 requests=2, request_trace=[dict(truncated=1), dict(truncated=1)]),
        ])
        self.assertEqual(stats, dict(failed=5, action_mismatch=1, verification=1, no_actions=1, unfinished_turns=1, rejected=1,
                                     traced=1, cut_scenarios=1, cut_replies=2, completion_tracked=1, incomplete_replies=1,
                                     model_errors=1, cancellations=2, closed=1, tracked=2,
                                     repeated=4, measured=1, unchanged=2, repeated_writes=2, blocked_writes=3))

    def test_observed_failure_signals_do_not_replace_the_original_verdict(self):
        stats = simulation_diagnostics([
            dict(passed=False, why="action mismatch", model_timeouts=1, wake_retries=0,
                 failure_signals=["missing_action", "missing_action", "extra_action", "other"]),
            dict(passed=False, why="verification"),  # older build
            dict(passed=True, failure_signals=[], model_timeouts=0, wake_retries=1)])
        self.assertEqual((stats["failed"], stats["signal_rows"], stats["action_mismatch"]), (2, 1, 1))
        self.assertEqual(stats["failure_signals"]["missing_action"], 1)
        self.assertEqual(stats["failure_signals"]["extra_action"], 1)
        self.assertNotIn("other", stats["failure_signals"])
        self.assertEqual((stats["transport_rows"], stats["timed_out"], stats["retried_after_sleep"]), (2, 1, 1))

    def test_unscored_interruptions_get_no_credit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            index = [dict(scenario_id=f"test_{n}") for n in range(160)]
            (root / "gaia-index.json").write_text(json.dumps(index))
            row = dict(scenario="test_3", model="m", interrupted=True)
            path = root / "gaia-attempts.jsonl"
            path.write_text(json.dumps(row) + "\n")
            report = overview(root, "m")
            self.assertEqual(report["groups"]["Gaia2-mini"]["scored"], 0)
            self.assertIn("test_3 (1)", markdown(report))
            path.write_text(json.dumps(dict(row, passed=True)) + "\n")
            with self.assertRaises(ValueError):
                overview(root, "m")

    def test_no_credit_for_missing_duplicate_or_wrong_execution(self):
        row = dict(name="a", model="m", passed=True, requests=1)
        partial = summary(["a", "b"], [row], "m")
        self.assertEqual(
            (partial["passed"], partial["scored"], partial["planned"]), (1, 1, 2)
        )
        self.assertEqual(partial["pending"], ["b"])
        for rows in (
            [row, row],
            [dict(row, name="z")],
            [dict(row, model="other")],
            [dict(row, requests=0)],
            [dict(row, passed=1)],
            [dict(row, errors=["timeout"])],
        ):
            with self.assertRaises(ValueError):
                summary(["a", "b"], rows, "m")
        with self.assertRaises(ValueError):
            summary(["a"], [dict(row, agent="reference", turns=1)], "m", metric="gaia")

    def test_partial_file_does_not_hide_the_rest_of_the_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "suite1.jsonl").write_text('{"name":"unfinished"')
            self.assertFalse(read(root, "suite1"))
            groups = overview(root, "m")["groups"]
            self.assertEqual(groups["Multi-step 1"]["scored"], 0)
            self.assertEqual(groups["Gaia2-mini"]["planned"], 160)
            self.assertEqual(groups["Utilities"]["planned"], 87)
            (root / "suite1.jsonl").write_text('{"name":\n')
            with self.assertRaises(json.JSONDecodeError):
                read(root, "suite1")

    def test_diagnostics_without_provenance_are_not_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "date-retest.jsonl"
            path.write_text(
                json.dumps(dict(name="invoice", passed=True, requests=1)) + "\n"
            )
            result = overview(root, "test")
            self.assertEqual(result["excluded_diagnostics"], ["date-retest"])
            self.assertNotIn("Diagnostic · First date review", result["groups"])
            self.assertIn("date-retest", markdown(result))
            path.write_text(
                json.dumps(
                    dict(
                        name="invoice", model="test", variant=1, passed=True, requests=1
                    )
                )
                + "\n"
            )
            self.assertEqual(
                overview(root, "test")["groups"]["Diagnostic · First date review"][
                    "scored"
                ],
                1,
            )

    def test_first_action_and_reply_are_different_metrics(self):
        row = dict(
            name="sound",
            model="m",
            usage={"prompt_tokens": 3},
            choices=["settings_set"],
        )
        with self.assertRaises(ValueError):
            summary(["sound"], [dict(row, result="matched")], "m", metric="choice")
        with self.assertRaises(ValueError):
            summary(
                ["sound"],
                [dict(row, passed=True, tool_call=True, complete=True)],
                "m",
                metric="reply",
            )

    def test_completed_stream_with_hidden_work_needs_visible_token_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(sample=0, model="m", complete=True, tool_call=False, hidden_reasoning=True,
                       output_tokens=105, stream_tok_s=20)
            for count, measured in [(None, 0), (150, 0), (76, 1)]:
                (root / "stream.jsonl").write_text(json.dumps(dict(row, visible_tokens=count)) + "\n")
                groups = overview(root, "m")["groups"]
                self.assertEqual(groups["Writing · automatic · finished"]["passed"], 1)
                self.assertEqual(groups["Writing · automatic · measured speed"]["passed"], measured)

    def test_native_and_pending_approval_results_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ocr-1.json").write_text(json.dumps(dict(scan_text="passed", image_text="failed")))
            groups = overview(root, "m")["groups"]
            ocr = groups["Mac · ocr 1"]
            self.assertEqual((ocr["passed"], ocr["failures"], ocr["pending"]), (1, ["image_text"], ["text_handoff"]))
            self.assertEqual(sum(g["planned"] for k, g in groups.items() if k.startswith("Action approvals")), 209)
