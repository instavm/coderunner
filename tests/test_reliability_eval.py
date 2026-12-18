"""Offline tests for the first-attempt reliability benchmark. No model or network needed."""

import contextlib
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import reliability_eval as bench
from coderunner.core.claude import _budget
from live_browse_eval import BrowserEvidence, VARIANTS, challenge_cases


class ChallengeTests(unittest.TestCase):
    def test_review_flags_surface_suspicious_successes_without_publishing_text(self):
        item = {"passed": True, "name": "sample", "first_answer": "I used run_python for a private draft.",
                "answer": "Room 27 costs $155.\n\n1. Room 27 costs $155 on Tuesday.\n"
                          "2. The lease implies but does not state this. See my earlier reply."}
        public = bench.public_check(item)
        self.assertTrue(public["passed"])
        self.assertEqual(set(public["review"]), {"internal tool name", "possible repeated introduction",
                                                "check attribution against evidence", "reference to an earlier reply"})
        self.assertNotIn("private", str(public))
        self.assertNotIn("lease", str(public))
        self.assertEqual(bench.review_flags({"answer": "1. Room 27 costs $155.\n2. The deposit is $50."}), [])

    def test_stale_tab_search_and_post_page_hints_cannot_supply_reread_evidence(self):
        evidence = BrowserEvidence(require_open=True)
        url = "https://example.org/weather"

        def capture(source, value):
            evidence.capture([{"role": "tool", "content": f'<untrusted source="{source}">\n'
                               f'tab: t1\nurl: {url}\n\n{value}\n</untrusted>\nEstimate 69 degrees'}])

        capture("browser_find", "Yesterday 72 degrees")
        self.assertFalse(evidence.pages)
        capture("browser_open", "Today's forecast")
        capture("browser_find", "Now 67 degrees")
        self.assertIn("67 degrees", evidence.pages[url])
        self.assertNotIn("72 degrees", evidence.pages[url])
        self.assertNotIn("69 degrees", evidence.pages[url])

    def test_each_variant_keeps_sources_separate_and_recomputes_the_group_price(self):
        self.assertEqual(len(bench.DATES), len(VARIANTS))
        for variant, (planet, url, _, _, people) in enumerate(VARIANTS, 1):
            case, party = challenge_cases(variant)
            self.assertIn(planet, case.follow_up.prompt)
            self.assertEqual(case.follow_up.pages, (url,))
            self.assertIn(f"{people} US resident", party.prompt)
            page, = party.pages
            rates = ("One pass covers both you and your passengers.\n### Private Vehicle $35.00\n"
                     "On foot you need your own entrance pass.\n### Per Person $20.00")
            text = (f"Car total: $35\nWalking rate per adult: $20\nWalking total: ${people * 20}\n"
                    f"Car savings: ${people * 20 - 35}\n{page}")
            self.assertFalse(party.grade(text, [page], {page: rates}))
            self.assertTrue(party.grade(text.replace("savings: $", "savings: $-"), [page], {page: rates}))

    def test_model_and_approval_recovery_are_not_clean(self):
        approval = dict(checks=1, cached=0, errors=0, retries=0)
        row = dict(name="party", browser_failures=0, tool_failures=0, model_failures=0, model_cancellations=0)
        self.assertFalse(bench.clean_execution(row))
        self.assertFalse(bench.clean_execution(dict(row, name="terms")))
        row.update(requests=1, request_trace=[dict(truncated=0)])
        self.assertFalse(bench.clean_execution(dict(row, name="terms", request_trace=[dict(truncated=1)])))
        self.assertTrue(bench.clean_execution(dict(row, name="terms")))
        row["approval_checks"] = approval
        self.assertTrue(bench.clean_execution(row))
        for key in ("model_failures", "model_cancellations"):
            for value in (1, None, False, -1, "0"):
                self.assertFalse(bench.clean_execution(dict(row, **{key: value})))
        for broken in (dict(approval, retries=1), dict(approval, errors=1), dict(approval, checks=False),
                       dict(approval, extra="private")):
            item = dict(row, approval_checks=broken)
            self.assertFalse(bench.clean_execution(item))
            self.assertFalse(bench.public_check(item)["approval_clean"])
            self.assertNotIn("private", str(bench.public_check(item)))

    def test_partial_duplicate_or_inconsistent_checks_never_pass(self):
        rows = [dict(name=name, passed=True, requests=3) for name in bench.CHECKS]
        self.assertTrue(bench.complete(rows))
        for missing in (0, -1, None, True, "1"):
            self.assertFalse(bench.complete([*rows[1:], dict(rows[0], requests=missing)]))
        for broken in (rows[:-1], rows + rows[:1], rows[:-1] + rows[:1],
                       [*rows[1:], dict(rows[0], incomplete=True)], [*rows[1:], dict(rows[0], errors=["no visit"])]):
            self.assertFalse(bench.complete(broken))


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    async def run_fake(self, *, limit=15, failure=None, change=False, strict=False, failures=1, tool_failures=0):
        args = SimpleNamespace(haiku=True, max_requests=limit, context=16384, port=8080, start=3, require_clean=strict)
        def check(name):
            _budget.get().reserve()
            return {"name": name, "passed": name != failure, "model": args.model, "answer": "private draft", "requests": 1,
                    "browser_failures": failures if name == "errands" else 0, "tool_failures": tool_failures,
                    "model_failures": 0, "model_cancellations": 0, "request_trace": [dict(truncated=0)],
                    "approval_checks": dict(errors=0, retries=0, cached=0, checks=1)}

        async def live(case, args):
            return check(case.name)

        async def multi(config, names, visible, progress, day):
            rows = [check(n) for n in names]
            return {"ok": True, "model": args.model, "build": str(day) if change else "test", "suite": bench.tasks.SUITE,
                    "total": len(rows), "passed": sum(r["passed"] for r in rows),
                    "fixture_date": day.isoformat(), "tasks": rows}

        output = io.StringIO()
        with (patch.object(bench.remote, "key", return_value="fixture"),
              patch.object(bench.remote, "sdk_installed", return_value=True),
              patch.object(bench, "trial", live), patch.object(bench.tasks, "_trial", multi),
              contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO())):
            rc = await bench.evaluate(args)
        self.assertNotIn("private draft", output.getvalue())
        return rc, [json.loads(line) for line in output.getvalue().splitlines()]

    async def test_strict_runs_reject_recovery_and_missing_or_invalid_browser_counts(self):
        for failures in (1, None, False, -1, "0"):
            rc, rows = await self.run_fake(strict=True, failures=failures)
            self.assertEqual((rc, len(rows), rows[0]["clean"]), (1, 1, False))
            self.assertTrue(all(item["passed"] for item in rows[0]["checks"]))
        for count in (1, None, False, -1, "0"):
            rc, rows = await self.run_fake(strict=True, failures=0, tool_failures=count)
            self.assertEqual((rc, len(rows), rows[0]["clean"]), (1, 1, False))
        rc, rows = await self.run_fake(strict=True, failures=0)
        self.assertEqual((rc, len(rows)), (0, 3))
        self.assertTrue(all(row["clean"] for row in rows))

    async def test_three_distinct_scenarios_and_one_budget(self):
        rc, rows = await self.run_fake()
        self.assertEqual(rc, 0)
        self.assertEqual([r["attempts_so_far"] for r in rows], [5, 10, 15])
        for row in rows:
            self.assertFalse(row["clean"])
            self.assertEqual(sum(t["browser_failures"] for t in row["checks"]), 1)
        self.assertEqual([r["fixture_date"] for r in rows], list(bench.DATES[2:5]))
        rc, rows = await self.run_fake(limit=13)
        self.assertEqual(rc, 1)
        self.assertEqual(rows[-1]["error"], "Request limit reached")
        self.assertEqual(rows[-1]["attempts_so_far"], 13)

    async def test_failure_and_configuration_drift_stop_without_replacing_results(self):
        for options, expected in [({"failure": "party"}, 1), ({"failure": "units"}, 1), ({"change": True}, 2)]:
            rc, rows = await self.run_fake(**options)
            self.assertEqual((rc, len(rows), rows[-1]["passed"]), (1, expected, False))
