"""Calendar terms are local calculations, never evidence of a document read."""

import json
import unittest
from datetime import date

from coderunner.agent.calendar_math import period, shift
from coderunner.agent.loop import RunContext
from coderunner.agent.verify import boundary_review, calendar_claim, period_review, verified_periods
from coderunner.agent.tools import ToolRegistry, calendar_term_tool
from fakes import Svc


class CalendarMathTests(unittest.TestCase):
    def test_date_rows_must_preserve_calculated_exclusive_boundaries(self):
        messages = []
        for i, start in enumerate(["2031-03-15", "2031-09-30"]):
            args = dict(start=start, lengths=[6], unit="months", timing="consecutive")
            call = dict(id=str(i), function=dict(name="calendar_term", arguments=args))
            messages.extend([dict(role="assistant", tool_calls=[call]),
                             dict(role="tool", tool_call_id=str(i), content=json.dumps(period(**args)))])
        ask = "Give the first day without coverage."
        result = "North | 2031-09-15\nWest | 2032-03-30"
        shifted = result.replace("09-15", "09-16")
        self.assertTrue(boundary_review(ask, shifted, messages))
        self.assertFalse(boundary_review(ask, result, messages))
        self.assertFalse(boundary_review("Give the last day of coverage.", shifted, messages))
        self.assertFalse(boundary_review(ask, shifted + " (estimated)", messages))
        self.assertFalse(boundary_review(ask, shifted, []))
        messages[-1]["content"] = "{}"
        self.assertFalse(boundary_review(ask, shifted, messages))

    def test_concurrent_result_uses_the_longest_period_for_the_full_term(self):
        args = dict(start="2027-06-03", lengths=[15, 9], unit="months", timing="concurrent")
        call = dict(id="c", function=dict(name="calendar_term", arguments=args))
        messages = [dict(role="assistant", tool_calls=[call]),
                    dict(role="tool", tool_call_id="c", content=json.dumps(period(**args)))]
        ask = "Give the first day without coverage after the full term."
        self.assertIn("2028-09-03", boundary_review(ask, "Plan | 2028-03-03", messages))
        self.assertFalse(boundary_review(ask, "Plan | 2028-09-03", messages))
        self.assertFalse(boundary_review(ask, "Plan | 2028-04-03", messages))
        self.assertFalse(boundary_review("Give the exclusive end date of the shorter period.", "2028-03-03", messages))
        messages[-1]["content"] = "{}"
        self.assertFalse(boundary_review(ask, "2028-03-03", messages))

    def test_shorter_boundary_needs_review_only_with_parallel_evidence(self):
        messages = [dict(role="tool", content='<untrusted source="file_read">\nOverlapping terms\n</untrusted>')]
        for months in (9, 15):
            args = dict(start="2027-06-03", lengths=[months], unit="months")
            call = dict(name="calendar_term", arguments=args)
            messages.extend([dict(role="assistant", tool_calls=[dict(id=str(months), function=call)]),
                             dict(role="tool", tool_call_id=str(months), content=json.dumps(period(**args)))])
        ask = "Give the exclusive end date."
        self.assertTrue(boundary_review(ask, "2028-03-03", messages))
        self.assertFalse(boundary_review(ask, "2028-09-03", messages))
        self.assertFalse(boundary_review(ask, "2028-03-03", messages[1:]))
        self.assertFalse(boundary_review(ask, "2028-03-03\n2028-09-03", messages))
        self.assertFalse(boundary_review("List the starts.", "2028-03-03", messages))

    def test_rejected_call_does_not_poison_verified_results(self):
        args = dict(start="2031-01-07", lengths=[5], unit="months")
        failed = dict(name="calendar_term", arguments=dict(args, lengths=[1, 3]))
        ok = dict(name="calendar_term", arguments=args)
        result = period(**args)
        messages = [dict(role="assistant", tool_calls=[dict(id="bad", function=failed), dict(id="ok", function=ok)]),
                    dict(role="tool", tool_call_id="bad", content="Error: missing required argument"),
                    dict(role="tool", tool_call_id="ok", content=json.dumps(result))]
        self.assertIn("2031-06-07", boundary_review("Give the exclusive end date.", "2031-06-08", messages))
        with self.assertRaises(ValueError):
            period("2031-01-07", [5, 6], "months")

    def test_continuous_periods_chain_at_the_exclusive_boundary(self):
        args = dict(start="2028-02-28", lengths=[1], unit="days")
        first = period(**args)
        second = period(first["next_start_if_continuous"], [2], "days")
        combined = period(args["start"], [1, 2], "days", "consecutive")
        self.assertEqual(second["boundary_date"], combined["boundary_date"])
        self.assertEqual(second["boundary_date"], "2028-03-02")
        call = dict(id="term", function=dict(name="calendar_term", arguments=args))
        def check(data):
            return verified_periods([dict(role="assistant", tool_calls=[call]),
                                     dict(role="tool", tool_call_id="term", content=json.dumps(data))])
        self.assertEqual(check(first), [first])
        self.assertFalse(check(dict(first, next_start_if_continuous="2028-03-01")))
        legacy = dict(first)
        del legacy["next_start_if_continuous"]
        self.assertEqual(check(legacy), [first])
        del legacy["boundary_date"]
        self.assertFalse(check(legacy))

    def test_periods_keep_their_own_anchor(self):
        for lengths in ([7, 16], [16, 7]):
            with self.subTest(lengths=lengths):
                together = period("2023-11-12", lengths, "months", "concurrent")
                stacked = period("2023-11-12", lengths, "months", "consecutive")
                self.assertEqual(together["boundary_date"], "2025-03-12")
                self.assertEqual(stacked["boundary_date"], "2025-10-12")
                self.assertEqual(stacked["period_end_dates"][-1], stacked["boundary_date"])
                self.assertEqual(together["period_end_dates"], ["2024-06-12", "2025-03-12"][::1 if lengths[0] == 7 else -1])
                self.assertNotIn("last_covered_date", stacked)

    def test_reapplying_a_period_to_the_calculated_boundary(self):
        args = dict(start="2031-01-09", lengths=[6, 3], unit="months", timing="consecutive")
        result = period(**args)
        self.assertEqual(result["period_end_dates"], ["2031-07-09", "2031-10-09"])
        call = {"id": "term", "function": {"name": "calendar_term", "arguments": args}}
        messages = [{"role": "assistant", "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "term", "content": json.dumps(result)}]
        first = "The calculator gives 9 October 2031 as the end of the initial term."
        wrong = first + " Adding the extension gives 9 January 2032."
        self.assertTrue(calendar_claim(wrong, messages))
        self.assertFalse(calendar_claim(wrong.replace("9 October", "9 July"), messages))
        self.assertFalse(calendar_claim(wrong, messages + messages))
        self.assertFalse(calendar_claim(wrong.replace("January", "February"), messages))
        messages[1]["content"] = json.dumps(dict(result, period_end_dates=["2031-10-09"]))
        self.assertFalse(calendar_claim(wrong, messages))
        result.pop("period_end_dates")
        messages[1]["content"] = json.dumps(result)
        self.assertTrue(calendar_claim(wrong, messages))

    def test_review_detects_an_omitted_concurrent_period_without_deciding_coverage(self):
        text = ('<untrusted source="file_read">\nAccess lasts 9 months.\n'
                'A separate pass runs concurrently for 4 months.\n</untrusted>')
        record = {"role": "tool", "content": text}
        def result(lengths, timing="consecutive"):
            return {"role": "tool", "content": json.dumps(period("2030-09-07", lengths, "months", timing))}
        self.assertTrue(period_review([record, result([4])]))
        self.assertFalse(period_review([record, result([4, 9], "concurrent")]))
        self.assertFalse(period_review([record, result([4]), result([9])]))
        another = dict(record, content=text.replace("9 months", "13 months"))
        self.assertTrue(period_review([record, another, result([4, 9], "concurrent")]))
        self.assertFalse(period_review([dict(record, role="user"), result([4])]))
        self.assertFalse(period_review([dict(record, content=text.replace("concurrently", "later")), result([4])]))
        self.assertFalse(period_review([record, result([4]), result([9, 4], "concurrent")]))

    def test_leap_days_and_backward_shifts(self):
        self.assertEqual(period("2024-02-28", [1, 1], "days", "consecutive")["boundary_date"], "2024-03-01")
        self.assertEqual(period("2024-02-29", [4], "years", "concurrent")["boundary_date"], "2028-02-29")
        self.assertEqual(shift(date(2027, 1, 9), -2, "month"), date(2026, 11, 9))

    def test_ambiguous_intermediate_dates_and_invalid_inputs(self):
        for args in [("2026-01-31", [1, 1], "months", "consecutive"),
                     ("2024-02-29", [1, 4], "years", "concurrent"),
                     ("9999-12-31", [1], "days", "consecutive"),
                     ("2026-W01-1", [2], "days", "consecutive"),
                     ("2026-01-09", [2], "weeks", "consecutive"),
                     ("2026-01-09", [2], "years", "unknown")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                period(*args)
        for lengths in ([], [0], [True], ["5"], [1.5], [-1], [10000], [2] * 13, "2"):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                period("2025-12-30", lengths, "days", "consecutive")


class CalendarToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_replayable_but_never_a_read(self):
        tool = calendar_term_tool()
        self.assertTrue(tool.replay_safe)
        registry = ToolRegistry(Svc(), [tool])
        ctx = RunContext("calculator")
        args = dict(start="2025-01-31", lengths=[1], unit="months", timing="consecutive")
        self.assertIn("No exact calendar date", await registry.invoke(tool.name, args, ctx))
        args["start"] = "2025-01-12"
        reply = await registry.invoke(tool.name, args, ctx)
        self.assertEqual(json.loads(reply)["boundary_date"], "2025-02-12")
        self.assertEqual(await registry.invoke(tool.name, args, ctx), reply)
        del args["timing"]
        self.assertEqual(await registry.invoke(tool.name, args, ctx), reply)
        args["lengths"] = [1, 2]
        self.assertIn("Error:", await registry.invoke(tool.name, args, ctx))
        self.assertFalse(ctx.documents_read)
