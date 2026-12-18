import unittest

from coderunner.agent.verify import day_offset_review, extraneous_amount, missing_value_reply


class PrecisionTests(unittest.TestCase):
    def test_labeled_calendar_results_keep_the_offset_and_direction(self):
        for text in ("7 days before March 5, 2028 → payment due by **February 25, 2028**.",
                     "7 calendar days before 2028-03-05 -> deadline: 2028-02-25.",
                     "7 days before 5 Mar 2028 = due on 25 Feb 2028.",
                     "2 days after Feb. 24, 2028 → report is due 2028-02-25."):
            self.assertIn("2028-02-27" if "before" in text else "2028-02-26", day_offset_review(text), text)
        for text in ("7 days before March 5, 2028 → payment due by February 27, 2028.",
                     "7 days before March 5, 2028 → deadline adjusted to February 25, 2028.",
                     "7 days before March 5, 2028 → payment not due until February 25, 2028.",
                     "7 working days before March 5, 2028 → due on February 25, 2028.",
                     "7 days before March 5, 2028. Payment due by February 25, 2028.",
                     "7 days before March 5, 2028 → meeting moved to February 25, 2028."):
            self.assertFalse(day_offset_review(text), text)

    def test_checks_linked_offsets_in_both_directions(self):
        self.assertIn("2024-02-29", day_offset_review("2 calendar days after 2024-02-27 is 2024-03-01."))
        self.assertIn("2025-12-29", day_offset_review("Window (4 days before January 2, 2026) would start December 23, 2025."))
        for text in ("4 days before January 2, 2026 is 29 December 2025.",
                     "4 working days before January 2, 2026 is 26 December 2025.",
                     "4 days after 2024-01-01. The next booking is 2025-03-01.",
                     "4 days after 2024-01-01 is 2024-01-06 adjusted for holidays.",
                     "4 days after March 32, 2024 is April 5, 2024.",
                     "4 days after 9999-12-31 is 2026-03-01."):
            self.assertFalse(day_offset_review(text), text)

    def test_missing_amount_must_not_quote_a_different_price(self):
        ask = "Give only the price from the document. If not listed say so."
        self.assertTrue(extraneous_amount(ask, "**Not listed**. Other items are €60."))
        self.assertFalse(extraneous_amount(ask, "€60."))
        self.assertFalse(extraneous_amount(ask, "Not listed. See section 4."))
        self.assertFalse(extraneous_amount("Compare two prices.", "Not listed for X. Y is €12."))
        self.assertFalse(extraneous_amount(ask, "The stated price is USD 18. Delivery is unknown."))
        self.assertTrue(extraneous_amount(ask, "The contract does not specify a fee. The rent is $2200."))
        self.assertTrue(extraneous_amount(ask, "The fee is not listed. Other items are £40."))
        self.assertFalse(extraneous_amount(ask, "The price is not listed as $30. It is $20."))
        self.assertFalse(extraneous_amount(ask, "The fee is $20. Delivery is not specified."))

    def test_a_negative_finding_needs_a_complete_read(self):
        draft = "The contract does not specify a fee. The monthly rent is $2200."
        full = '<untrusted source="file_read">\n/shared/terms.txt (lines 1-1 of 1):\nRent $2200.\n</untrusted>'
        def reply(text=full, answer=draft, paths=("/shared/terms.txt",)):
            return missing_value_reply(answer, [dict(role="tool", content=text)], set(paths))
        self.assertEqual(reply(), "The contract does not specify a fee.")
        for partial in (full.replace("of 1", "of 3"), full.replace("1-1", "2-2"),
                        full.replace("Rent", "…[truncated 40 characters] Rent"),
                        full.replace("file_read", "files_search"), full.replace("terms", "draft")):
            self.assertIn("couldn’t", reply(partial))
        self.assertIn("couldn’t", reply(paths=("/shared/terms.txt", "/shared/other.txt")))
        self.assertIn("couldn’t", reply(answer="Not stated, but it might be $20."))
