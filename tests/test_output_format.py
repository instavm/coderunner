"""Presentation may remove redundant prose, never an uncertainty or missing check."""
import unittest
from coderunner.agent import output_format as fmt


class FormatTests(unittest.TestCase):
    def test_explicit_order_separates_the_instructions_from_the_first_column(self):
        for phrase in ("Give just", "Show me just", "Reply with just", "Return only"):
            request = f"{phrase} two measurements in this order: Height | Width."
            self.assertEqual(fmt.fields(request), ("Height", "Width"))
            self.assertEqual(fmt.requested(request, []), request)
            self.assertFalse(fmt.requested(request + " Explain your calculation.", []))
        self.assertFalse(fmt.fields("I just checked the list. What does Height | Width mean?"))

    def test_format_each_as_applies_to_each_requested_row(self):
        request = ("Compare the cheapest routes. Reply with exactly two lines, no explanation. "
                   "Format each as Day | Train number | £total.")
        for phrase in ("Format each as", "Format each as:", "Format as", "Format as:\n"):
            self.assertEqual(fmt.fields(request.replace("Format each as", phrase)),
                             ("Day", "Train number", "£total"), phrase)
        self.assertEqual(fmt.requested(request, []), request)
        guidance = fmt.guidance(request)
        self.assertIn("3 values", guidance)
        self.assertNotIn("Train number", guidance)
        self.assertFalse(fmt.requested(request + " Include links.", []))
        self.assertFalse(fmt.requested("Describe the format each as Day | Train number | £total.", []))

    def test_delimited_list_with_a_conditional_alternative_has_no_fixed_column_count(self):
        request = "Find expired passes. Return just their numbers separated by |, or EMPTY if all are current."
        tools = [dict(role="tool", content="Pass 717 current")]
        self.assertEqual(fmt.requested(request, []), request)
        self.assertEqual(fmt.fields(request), ())
        self.assertEqual(fmt.requested("Same format please.", [dict(role="user", content=request)]), request)
        guidance = fmt.guidance(request)
        self.assertNotIn("EMPTY", guidance)
        self.assertNotIn("unit once", guidance)
        self.assertNotIn("2 values", guidance)
        verbose = "EMPTY\n\nAll passes are current."
        self.assertTrue(fmt.check_draft(request, verbose, 1, tools))
        self.assertEqual(fmt.compact(request, verbose, tools), verbose)
        for sep in (" — ", ": ", ". ", " - "):
            draft = "**EMPTY**" + sep + "All passes are current."
            self.assertTrue(fmt.check_draft(request, draft, 1, tools), draft)
            self.assertEqual(fmt.compact(request, draft, tools), draft)
            self.assertFalse(fmt.check_draft(request, draft + " One record is missing.", 1, tools))
        for draft in ("EMPTY-123", "EMPTY — 717 | 615", "NO — all current", "EMPTY."):
            self.assertFalse(fmt.check_draft(request, draft, 1, tools), draft)
        self.assertFalse(fmt.check_draft(request, verbose, 0, []))
        for draft in ("EMPTY", "717 | 615 | 238", "EMPTY\n\nThe second record is missing.",
                      "717\nSeparate note.", "EMPTY\n717 | 615"):
            self.assertFalse(fmt.check_draft(request, draft, 1, tools), draft)
        self.assertFalse(fmt.requested(request + " Explain your reasoning.", []))
        self.assertFalse(fmt.requested("Are these separated by |, or EMPTY if all are current?", []))

    def test_only_remove_exact_headers_and_matching_numeric_labels(self):
        request = "Give just two measurements in this order: Height | Width."
        for draft in ("Height | Width: **12.50 | 20**", "height: 12.50 | Width 20"):
            self.assertEqual(fmt.compact(request, draft, []), "12.50 | 20")
        for draft in ("Width 20 | Height 12", "Height 12 | 20", "Height 12 | Width 20 or 30",
                      "Height 12 | Width 20 estimated", "Height | Width: 12 | 20 | 21",
                      "Height | Width: 12 | 20\nWidth | Height: 20 | 12"):
            self.assertEqual(fmt.compact(request, draft, []), draft)
        request = "Return only three amounts in this order: East | West | Total."
        self.assertEqual(fmt.compact(request, "East $12.05 | West $20 | Total $32.05 (USD)", []),
                         "$12.05 | $20 | $32.05 (USD)")

    def test_multiple_candidates_still_get_the_same_availability_check(self):
        request = "Find the latest 45-minute slot. Reply only HH:MM UTC | HH:MM local time."
        draft = "07:00 UTC | 10:00 local time\n08:00 UTC | 11:00 local time"
        sources = [dict(role="tool", content=f'<untrusted source="file_read">\n{text}\n</untrusted>')
                   for text in ("UTC. Open hours. Available 06:30 to 09:00.",
                                "UTC+03:00. Free 10:00 to 12:00 except 10:45 to 11:00.")]
        review = fmt.check_draft(request, draft, 2, sources)
        self.assertIn("07:00–07:45, 08:00–09:00", review)
        self.assertEqual(review, fmt.check_draft(request, draft.splitlines()[0], 2, sources))
        for plural in ("latest two slots", "latest 3 slots", "latest slot for each location"):
            self.assertEqual(fmt.check_draft(request.replace("latest 45-minute slot", plural), draft, 2, sources), "")
        self.assertEqual(fmt.compact(request, draft, sources), draft)

    def test_date_review_checks_the_row_before_unrelated_prose(self):
        contract = "Reply only Event ID | D Month."
        draft = "EX-72 | June\n\nThe year is unconfirmed."
        def review(record):
            source = dict(role="tool", content='<untrusted source="file_read">\n' + record + '\n</untrusted>')
            self.assertEqual(fmt.compact(contract, draft, [source]), draft)
            return fmt.check_draft(contract, draft, 1, [source])
        self.assertIn("15 June", review("EX-72 opens June 15, 2027"))
        for record in ("EX-72 on 15 June or June 18", "EX-72 June 2028", "EX-71 on 15 June"):
            self.assertNotIn("same identifier", review(record))

    def test_partial_date_with_unrequested_caveat_needs_matching_evidence(self):
        contract = "Return only Ticket code | Month DD."
        row = "EX-36 | July (July 12, no year specified)"
        def review(text):
            source = dict(role="tool", content='<untrusted source="file_read">\n' + text + '\n</untrusted>')
            self.assertEqual(fmt.compact(contract, row, [source]), row)
            return fmt.check_draft(contract, row, 1, [source])
        self.assertIn("12 July", review("EX-36 on 12 July"))
        self.assertFalse(review("EX-37 on 12 July"))
        self.assertFalse(review("EX-36 on 12 July or 13 July"))

    def test_date_review_uses_only_an_unambiguous_matching_file_record(self):
        def review(text, role="tool"):
            message = dict(role=role, content='<untrusted source="file_read">\n' + text + '\n</untrusted>')
            return fmt.check_draft("Reply only Event ID | D Month.", "EX-30 | June", 1, [message])
        self.assertIn("15 June", review("EX-31 on 4 June\nEX-30 on 15 June"))
        for text in ("EX-300 on 15 June", "EX-30 on 31 June", "EX-30 on 15 May",
                     "EX-30 on 15 June\nEX-30 on 16 June", "EX-30 on 15 June or 8 July"):
            self.assertNotIn("same identifier", review(text))
        self.assertNotIn("same identifier", review("EX-30 on 15 June", "assistant"))

    def test_code_change_compares_verified_values_only(self):
        contract = "Report only the zone code for train R5."
        def reduce(answer, rows="R5 zone C4\nS2 zone A3"):
            body = '<untrusted source="file_read">\nlist.txt (lines 1-2 of 2):\n' + rows + '\n</untrusted>'
            return fmt.compact(contract, answer, [dict(role="tool", content=body)])
        for answer in ("R5 zone code: **C4**. (First report.)", "R5 → C4", "R5 is at zone C4.",
                       "Initial check — the zone code for train R5 is **C4**."):
            self.assertEqual(reduce(answer), "C4")
        for answer in ("R5 → A3", "R5 → C4. Except Sundays.", "S2 → C4", "R5 → C4. Actually A3.",
                       "R5 → C4. First report, may change."):
            self.assertEqual(reduce(answer), answer)
        for rows in ("R5 zone C4", "R5 zone C4\nR5 zone C5", "R5 zone C4 if open\nS2 zone A3"):
            self.assertEqual(reduce("R5 → C4", rows), "R5 → C4")

    def test_initial_delivery_is_distinct_from_a_change_or_a_caveat(self):
        contract = "Report only the zone code for train RT47."
        doc = dict(role="tool", content='<untrusted source="file_read">\n/trains (lines 1-1 of 1):\nRT47 zone Z9\n</untrusted>')
        notice = "RT47 zone: **Z9**. This is the first run, so I’m notifying you now; after this I’ll only report when the code changes."
        self.assertEqual(fmt.compact(contract, notice, [doc]), "Z9")
        for extra in (" Except on weekends.", " This may change.", " Now Z8."):
            self.assertEqual(fmt.compact(contract, notice + extra, [doc]), notice + extra)
        self.assertIn("month name", fmt.check_draft("Reply only Event | D Month.", "Picnic | 6", 1))

    def test_change_only_delivery_policy_is_separate_from_a_verified_value(self):
        request = "Report only the bin code for item DP15."
        doc = dict(role="tool", content='<untrusted source="file_read">\n/stock (lines 1-2 of 2):\n'
                   'DP15 bin F6\nXP20 bin D2\n</untrusted>')
        for reply in ("DP15 bin code: **F6** (initial check — will only notify again if it changes).",
                      "Bin code for item DP15: F6. This is the first report, so I'm reporting it now; "
                      "I'll only message again if it changes."):
            self.assertEqual(fmt.compact(request, reply, [doc]), "F6")
            for changed in (reply.replace("F6", "D2"), reply.replace("changes", "changes before noon"),
                            reply.replace("changes", "changes to H8"), reply + " Pending review."):
                self.assertEqual(fmt.compact(request, changed, [doc]), changed)
            self.assertEqual(fmt.compact(request, reply, []), reply)

    def test_watch_rejects_a_value_from_a_different_row_even_when_it_is_unlabelled(self):
        request = "Report only the bin code for item DP15."
        doc = dict(role="tool", content='<untrusted source="file_read">\n/stock (lines 1-2 of 2):\n'
                   'DP15 bin F6\nXP20 bin D2\n</untrusted>')
        for draft in ("D2", "DP15 bin code: D2", "XP20 bin code: F6", "F6 unless delayed"):
            self.assertTrue(fmt.watch_identifier_conflict(request, draft, [doc]))
            self.assertEqual(fmt.compact(request, draft, [doc]), draft)
        for draft in ("F6", "**F6**.", "DP15 bin F6", "Bin code: F6", "F6. First check."):
            self.assertFalse(fmt.watch_identifier_conflict(request, draft, [doc]))
            self.assertEqual(fmt.compact(request, draft, [doc]), "F6")

    def test_recheck_only_for_a_routine_with_a_unique_current_record(self):
        request = "Report only the bin code for item DP15."
        doc = dict(role="tool", content='<untrusted source="file_read">\n/stock (lines 1-2 of 2):\n'
                   'DP15 bin F6\nXP20 bin D2\n</untrusted>')
        self.assertFalse(fmt.check_draft(request, "D2", 1, [doc]))
        self.assertTrue(fmt.check_draft(request, "D2", 1, [doc], scheduled=True))
        for draft in ("F6", "Bin code: F6", "Unverified, the second file is missing."):
            self.assertFalse(fmt.check_draft(request, draft, 1, [doc], scheduled=True))
        for change in (("XP20", "DP15"), ("of 2", "of 3"), ("F6", "F6 if approved")):
            altered = dict(doc, content=doc["content"].replace(*change))
            self.assertFalse(fmt.check_draft(request, "D2", 1, [altered], scheduled=True))

    def test_change_check_preserves_source_and_subject_when_normalizing(self):
        contract = 'Read "Guide.txt" for shipment MB62. Report just its bay code.'
        body = '<untrusted source="file_read">\n/docs/Guide.txt (lines 1-2 of 2):\nMB62 bay X7\nAB10 bay V5\n</untrusted>'
        tools = [dict(role="tool", content=body)]
        for answer in ("MB62: X7. (First run. I'll only notify you if it changes.)",
                       "Initial report — reporting the current bay code for shipment MB62: **X7**. I’ll only report again if it changes.",
                       "First check — MB62 bay code is **X7**. I will notify you only when it changes.",
                       "MB62: bay X7. This was the first check of the current bay code.",
                       "MB62 · Bay X7", 'Bay code for shipment MB62: X7 (from "Guide.txt").',
                       "First report — notifying you now. Shipment MB62 is at bay **X7**. "
                       "I’ll only message you again if that code changes.",
                       "First run — notifying you now. Shipment MB62 is at bay **X7**.",
                       "MB62 — bay **X7**. First check. I'll stay silent unless it changes.",
                       "Bay code for MB62: X7. First check. If the value is unchanged I'll stay silent.",
                       "First report: shipment **MB62** is at bay **X7**. This is the baseline; I'll only report again if it changes.",
                       "Bay code for shipment MB62: X7 (from Guide.txt). First report — I'll only flag changes from now on.",
                       "Bay code for MB62: **X7**. (First run — baseline established; I'll notify you again only if it changes.)"):
            self.assertEqual(fmt.compact(contract, answer, tools), "X7", answer)
        for answer in ("MB62 — bay X7. First check unless the code is X2.",
                       "First check — MB62 bay code is X7. I'll only report again if it changes before Friday.",
                       "First check — MB62 bay code is X7. I'll only report again if it changes. The other bay is closed.",
                       "First check — MB62 bay code is V5. I'll only report again if it changes.",
                       "MB62 — bay X7. First check. Only if available.",
                       "MB62 — bay X7. First check. Stay silent unless the code is unchanged.",
                       "Bay code for AB10: X7.", "Bay code for MB62: X7 (from Elsewhere.txt).",
                       "Bay code for MB62: X7. This is the baseline; arrival is tomorrow.",
                       "First report. Shipment MB62 is at bay X7. I'll only report if it changes before noon.",
                       "First report. Shipment MB62 is at bay X7. Actually it is P3.",
                       "Initial check. Shipment MB62 is at bay X7. I'll only report if that code changes. Delay likely.",
                       "First report. Shipment MB62 is at bay P3. I'll only message you again if that code changes.",
                       "First check of last week's file. Shipment MB62 is at bay X7.",
                       "First report. Shipment MB62 is at bay X7. Check again tomorrow.",
                       "First check. Shipment MB62 is at bay Y1.",
                       "Bay code for MB62: X7. This may be outdated."):
            self.assertEqual(fmt.compact(contract, answer, tools), answer)

    def test_balance_check_rejects_a_reversed_payment_even_if_the_sum_is_possible(self):
        contract = "What is the remaining balance? Reply only Account ID | GBP amount."
        def doc(name, rows):
            n = len(rows)
            text = f'<untrusted source="file_read">\n{name} (lines 1-{n} of {n}):\n' + '\n'.join(rows)
            return dict(role="tool", content=text + '\n</untrusted>')
        charge = doc("statement", ["AB-2 charged GBP 187.32", "AB-2 credit GBP 10.45", "AB-20 billed GBP 900"])
        paid = doc("receipts", ["AB-2 payment GBP 20 posted", "AB-2 GBP 15 reversed", "AB-2 GBP 8 pending"])
        tools = [charge, paid, paid]
        wrong = "AB-2 | GBP 171.87"
        self.assertIn("GBP 156.87", fmt.check_draft(contract, wrong, 2, tools))
        self.assertIn("GBP 156.87", fmt.balance_mismatch(contract, "AB-2 | 171.87", tools))
        self.assertFalse(fmt.balance_mismatch(contract, "AB-2 | 156.87", tools))
        for other in ("€171.87", "$171.87", "USD 171.87", "171.87?", "171.87 EUR", "171.871"):
            self.assertFalse(fmt.balance_mismatch(contract, f"AB-2 | {other}", tools))
        bare = "AB-2 | 171.87"
        self.assertFalse(fmt.balance_mismatch(contract.replace("GBP amount", "amount"), bare, tools))
        self.assertFalse(fmt.balance_mismatch(contract, bare, tools + [doc("extra", ["AB-2 credit USD 3"])]))
        self.assertFalse(fmt.balance_mismatch(contract, "AB-2 | GBP 156.87", tools))
        good = "AB-2 | GBP 156.87"
        note = "\n\nThe GBP 15 reversal was excluded."
        self.assertEqual(fmt.compact(contract, good + note, tools), good)
        self.assertEqual(fmt.compact(contract, wrong + note, tools), wrong + note)
        for extra in ("The result is GBP 100.", "The deposit is unconfirmed.", "There is a conflict."):
            draft = good + "\n" + extra
            self.assertEqual(fmt.compact(contract, draft, tools), draft)
        for extra in ("AB-2 credit EUR 4", "AB-2 adjustment GBP 4", "AB-2 charged GBP 100", "AB-2 credit GBP 10.45",
                      "AB-2 payment GBP 1 disputed", "AB-2 payment GBP 10 refunded"):
            self.assertFalse(fmt.balance_mismatch(contract, wrong, tools + [doc("other", [extra])]), extra)
        self.assertFalse(fmt.balance_mismatch(contract, wrong, [dict(charge, role="assistant"), paid]))
        self.assertFalse(fmt.balance_mismatch(contract, wrong, [charge, dict(paid, content=paid["content"].replace("1-3", "2-3"))]))
        self.assertFalse(fmt.balance_mismatch(contract, wrong, tools + [doc("receipts", ["AB-2 payment GBP 22 settled"])]))

    def test_review_keeps_credits_and_payments_separate_without_counting_ambiguous_transfers(self):
        contract = "Which balance is due? Reply only Account ID | EUR balance | D Month."
        draft = "A-78 | EUR 100 | 7 October"

        def records(*extra):
            lines = ["A-78 billed EUR 200.05, due 7 October", "A-78 credit EUR 4.55",
                     "A-78 credit note EUR 5.5", "A-78 payment EUR 20 posted",
                     "A-78 deposit EUR 3.25 settled", "A-78 EUR 7 failed", "A-78 EUR 11.3 reversed",
                     "A-780 credit EUR 180", *extra]
            body = f'<untrusted source="file_read">\nexport (lines 1-{len(lines)} of {len(lines)}):\n'
            return [dict(role="tool", content=body + "\n".join(lines) + "\n</untrusted>")]

        review = fmt.check_draft(contract, draft, 1, records())
        self.assertIn("200.05 charged − 10.05 credited − 23.25 paid = EUR 166.75", review)
        self.assertIn("Excluded entries: 2", review)
        self.assertNotIn("180", review)
        self.assertFalse(fmt.check_draft(contract, draft.replace("100", "166.75"), 1, records()))
        for entry in ("A-78 payment EUR 20.00 settled", "A-78 credit EUR 5.50", "A-78 EUR 20.0 reversed"):
            tools = records(entry)
            self.assertFalse(fmt.balance_mismatch(contract, draft, tools))
            partial = "A-78 | EUR 166.75 | October"
            self.assertEqual(fmt.complete_due_date(contract, partial, tools), partial)

    def test_missing_date_component_requires_the_exact_reconciled_charge(self):
        request = "What balance is due? Give just Reference ID | Month D | EUR amount."
        text = ('<untrusted source="file_read">\ncharges (lines 1-3 of 3):\n'
                'X-1 billed EUR 170, due 6 August\nX-1 credit EUR 21\nY-2 charged EUR 5, due 7 August\n</untrusted>')
        draft = "X-1 | August | EUR 149"
        def complete(row=draft, body=text, contract=request):
            return fmt.complete_due_date(contract, row, [dict(role="tool", content=body)])

        self.assertEqual(complete(), "X-1 | August 6 | EUR 149")
        self.assertEqual(complete(draft.replace("August", "6"), contract=request.replace("Month D", "D Month")),
                         "X-1 | 6 August | EUR 149")
        for wrong in ("September", "7", "5 August", "August?", "unknown"):
            row = draft.replace("August", wrong)
            self.assertEqual(complete(row), row)
        for old, value in (("EUR 170", "EUR 171"), ("Y-2", "X-1"), ("6 August", "32 August"),
                           ("6 August", "6 August 2027"), ("1-3", "2-3"), ("X-1 credit", "X-1 disputed")):
            self.assertEqual(complete(body=text.replace(old, value)), draft)
        self.assertEqual(complete(contract=request.replace("due", "outstanding")), draft)
        self.assertEqual(complete(draft + "\nPayment unverified"), draft + "\nPayment unverified")

    def test_zero_padded_source_day_follows_the_requested_format(self):
        source = '<untrusted source="file_read">\nitems (lines 1-2 of 2):\n' \
                 'RF-1 billed CAD 200, due 09 October\nRF-1 credit CAD 11\n</untrusted>'
        draft = "RF-1 | October | CAD 189"
        for label, expected in (("D Month", "9 October"), ("Month DD", "October 09")):
            request = f"What is due on the balance? Reply only Reference ID | {label} | CAD amount."
            for day, answer in (("09", f"RF-1 | {expected} | CAD 189"), ("00", draft), ("32", draft)):
                messages = [dict(role="tool", content=source.replace("09", day))]
                self.assertEqual(fmt.complete_due_date(request, draft, messages), answer)

    def test_partial_template_uses_only_the_verified_day_or_month(self):
        tools = [dict(role="tool", content='<untrusted source="file_read">\nitems (lines 1-2 of 2):\n'
                      'RF-1 billed CAD 200, due 9 October\nRF-1 credit CAD 11\n</untrusted>')]
        for label, partial, expected in [
            ("D Month", "D October", "9 October"),
            ("D Month", "9 Month", "9 October"),
            ("Month DD", "October DD", "October 09"),
            ("Month DD", "Month 09", "October 09"),
            ("DD Month", "October", "09 October"),
            ("Month D", "October D", "October 9"),
        ]:
            request = f"What is due on the balance? Reply only Reference ID | {label} | CAD amount."
            row = f"RF-1 | {partial} | CAD 189"
            self.assertEqual(fmt.complete_due_date(request, row, tools), f"RF-1 | {expected} | CAD 189")
            for mismatch in (label, "10 Month", "D September", "D October?", "October 8", "9 October 2028"):
                draft = row.replace(partial, mismatch)
                self.assertEqual(fmt.complete_due_date(request, draft, tools), draft)
            for draft in (row.replace("189", "199"), row.replace("RF-1", "RF-2")):
                self.assertEqual(fmt.complete_due_date(request, draft, tools), draft)
            self.assertEqual(fmt.complete_due_date(request, row, []), row)

    def test_reorder_due_date_only_when_both_parts_and_the_balance_match(self):
        contract = "Check the balance and due date. Give just Account ID | GBP amount | D Month."
        tools = [dict(role="tool", content='<untrusted source="file_read">\ncharges (lines 1-2 of 2):\n'
                      'T-41 charged GBP 101.50, due 7 November\nT-41 payment GBP 12 posted\n</untrusted>')]
        row = "T-41 | GBP 89.50 | November 7"
        ordered = "T-41 | GBP 89.50 | 7 November"
        self.assertEqual(fmt.complete_due_date(contract, row, tools), ordered)
        self.assertEqual(fmt.complete_due_date(contract.replace("D Month", "Month D"), ordered, tools), row)
        for bad in ("November 8", "October 7", "November 7 2026", "November 7?", "07/11"):
            value = row.replace("November 7", bad)
            self.assertEqual(fmt.complete_due_date(contract, value, tools), value)
        for value in (row.replace("89.50", "90"), row.replace("T-41", "T-42")):
            self.assertEqual(fmt.complete_due_date(contract, value, tools), value)

    def test_day_month_balance_can_omit_a_missing_year_only_after_verification(self):
        contract = "Find the balance. Reply only Account ID | GBP amount | D Month."
        source = ('<untrusted source="file_read">\naccounts (lines 1-2 of 2):\n'
                  'AB-2 charged GBP 24, due 3 June\nAB-2 payment GBP 3 settled\n</untrusted>')
        tools = [dict(role="tool", content=source)]
        row = "AB-2 | GBP 21.00 | 3 June"
        draft = row + "\n\nGBP 24 minus GBP 3. Note: no year was provided in the records."
        self.assertEqual(fmt.compact(contract, draft, tools), row)
        for bad in (draft.replace("21.00", "20.00"), draft.replace("3 June", "5 June"),
                    draft.replace("no year", "no month"), draft.replace("GBP 24", "Estimated GBP 24"),
                    draft + " The amount is unverified.", draft.replace("Note:", "The date is missing."),
                    draft.replace("records.", 'records, so the due date is "4 June".')):
            self.assertEqual(fmt.compact(contract, bad, tools), bad)
        for text in (source.replace("settled", "pending"), source.replace("3 June", "3 June 2030"),
                     source.replace("1-2", "2-2")):
            self.assertEqual(fmt.compact(contract, draft, [dict(role="tool", content=text)]), draft)

    def test_omitted_year_note_before_working_needs_a_verified_row(self):
        contract = "Find the remaining balance. Reply only Account ID | EUR amount | D Month."
        source = ('<untrusted source="file_read">\nrecords (lines 1-2 of 2):\n'
                  'BG-2 billed EUR 105, due 9 May\nBG-2 credit EUR 4\n</untrusted>')
        tools = [dict(role="tool", content=source)]
        row = "BG-2 | EUR 101 | 9 May"
        answer = (row + '\n\nNote: the file lists the date as "9 May" without a year; '
                  'the 2027 year is an assumption. EUR 105 minus EUR 4.')
        self.assertEqual(fmt.compact(contract, answer, tools), row)
        self.assertEqual(fmt.check_draft(contract, answer, 1, tools), "")
        for bad in (answer.replace("101", "109"), answer.replace('"9 May"', '"8 May"'),
                    answer + " Due 10 July.", answer + " Due 2029-04-20.",
                    answer.replace("the 2027 year", "the payment"), answer + " Unless fees apply.",
                    answer + " The amount is uncertain.", answer.replace("EUR 4.", "EUR 4 if credited.")):
            self.assertEqual(fmt.compact(contract, bad, tools), bad)
            self.assertTrue(fmt.check_draft(contract, bad, 1, tools))
        self.assertEqual(fmt.compact(contract, answer, []), answer)

    def test_sum_review_never_selects_the_entries_or_modifies_an_amount(self):
        request = "What is the net total? Reply only Project ID | EUR amount."
        data = "PR-33 EUR 132.25\nPR-33 EUR 10\nPR-33 EUR 20.50\nPR-38 EUR 5"
        tool = dict(role="tool", content='<untrusted source="file_read">\nfile:\n' + data + '\n</untrusted>')
        for total in ("101.75", "162.75", "122.25", "30.50"):
            self.assertFalse(fmt.check_draft(request, "PR-33 | EUR " + total, 1, [tool]))
        self.assertIn("arithmetic", fmt.check_draft(request, "PR-33 | 106.75 EUR", 1, [tool]))
        self.assertFalse(fmt.check_draft(request, "PR-38 | EUR 106.75", 1, [tool]))
        self.assertFalse(fmt.check_draft(request, "PR-33 | EUR 106.75", 1, [dict(tool, role="user")]))
        self.assertEqual(fmt.compact(request, "PR-33 | 101.75 EUR", [tool]), "PR-33 | EUR 101.75")
        for cell in ("101 GBP", "100 EUR per item", "101 EUR plus tax", "USD 101 EUR"):
            row = "PR-33 | " + cell
            self.assertEqual(fmt.compact(request, row, [tool]), row)

    def test_single_code_watch_requires_an_exact_unique_source_row(self):
        request = "Report just the zone code for route R5."
        row = "R5 zone C4"
        def compact(evidence, contract=request):
            return fmt.compact(contract, row, [dict(role="tool", content=evidence)])
        self.assertEqual(compact("R6 zone D2\n" + row), "C4")
        for data in ("R5 zone Z1", row + "\nR5 zone C2", row + " if open", "old " + row):
            self.assertEqual(compact(data), row)
        self.assertEqual(compact(row, "Report just the route code for R5."), row)
        self.assertEqual(compact(row, request.replace("R5", "R55")), row)


    def test_exactly_one_line_recognizes_the_whole_date_template(self):
        request = "Reply with exactly one line: Event | D Month YYYY | Room."
        self.assertEqual(fmt.fields(request), ("Event", "D Month YYYY", "Room"))
        self.assertEqual(fmt.requested(request, []), request)
        self.assertFalse(fmt.requested(request + " Include citations.", []))

    def test_missing_date_or_time_components_get_a_recheck_without_guessing(self):
        for label, incomplete, complete in (
            ("D Month", "March", "7 March"),
            ("Month DD", "March", "March 07"),
            ("D Month YYYY", "March 2028", "7 March 2028"),
            ("Month DD YYYY", "March 07", "March 07 2028"),
            ("YYYY-MM-DD", "2024-10", "2024-10-25"),
            ("HH:MM", "09", "09:30"),
            ("HH:MM:SS", "08:14", "08:14:12"),
        ):
            request = f"Reply only Event | {label}."
            self.assertIn("numeric component", fmt.check_draft(request, f"Call | {incomplete}", 1))
            self.assertFalse(fmt.check_draft(request, f"Call | {complete}", 1))
            self.assertFalse(fmt.check_draft(request, "Call | unknown", 1))
        self.assertFalse(fmt.check_draft("Reply only Person | Month.", "Alex | May", 1))

    def test_review_extra_candidates_without_silently_selecting_one(self):
        request = "Which available rental fits? Return only Rental | area."
        draft = "Pine | 32\nFern | 24"
        self.assertIn("multiple rows", fmt.check_draft(request, draft, 2))
        self.assertEqual(fmt.compact(request, draft, []), draft)
        for other in ("Which rentals fit? Return only Rental | area.",
                      "Which rental fits? List all matches. Return only Rental | area."):
            self.assertFalse(fmt.check_draft(other, draft, 2))

    def test_source_names_are_not_normalized_by_guessing(self):
        contract = "Return only Publisher | Count."
        self.assertIn("Copy names and identifiers exactly", fmt.guidance(contract))
        for name in ("Horizon", "Horizon Publisher"):
            row = name + " | 12"
            evidence = [dict(role="tool", content="Horizon Publisher and Horizon listed separately")]
            self.assertEqual(fmt.compact(contract, row, evidence), row)

    def test_review_a_repeated_column_name_only_against_files_actually_read(self):
        request = "Return only Publisher | Count."
        draft = "Horizon Publisher | 12"
        def read(text):
            return dict(role="tool", content='<untrusted source="file_read">\n' + text + '\n</untrusted>')
        read_short = read("Horizon released 12 titles")
        note = fmt.check_draft(request, draft, 1, [read_short])
        self.assertIn("column heading", note)
        self.assertNotIn("Horizon", note)
        for messages in ([read_short, read("Horizon Publisher")], [read("Horizons")],
                         [dict(read_short, role="user")], [read("Horizon-2")], []):
            self.assertFalse(fmt.check_draft(request, draft, 1, messages))
        self.assertFalse(fmt.check_draft(request, "Horizon | 12", 1, [read_short]))
        self.assertEqual(fmt.compact(request, draft, [read_short]), draft)

    def test_a_blank_or_unchanged_heading_needs_a_recheck(self):
        ask = "Return only Start time | Owner | Duration."
        for row in ("Start time | Sam | 30", "10:45 | | 30", "10:45 | Sam | DURATION"):
            self.assertIn("heading", fmt.check_draft(ask, row, 1))
        self.assertFalse(fmt.check_draft(ask, "10:45 | Sam | 30", 1))
        uncertain = "Result: 40 minutes.\n10:45 | Sam | 30"
        self.assertIn("extra text", fmt.check_draft(ask, uncertain, 1, [dict(role="tool", content="Sam")]))

    def test_change_condition_does_not_override_the_requested_value(self):
        request = "Create a daily watch. Report just the zone code for train R5."
        for condition in ("when", "if", "after", "once"):
            prompt = f"Check train R5. Report only {condition} the zone code for R5 changes."
            self.assertFalse(fmt.scalar(prompt))
            saved = fmt.scheduled_prompt(request, prompt, True)
            self.assertTrue(fmt.scalar(saved))
            self.assertEqual(fmt.scheduled_prompt(request, saved, True), saved)
            self.assertEqual(fmt.scheduled_prompt("Watch this train.", prompt, True), prompt)
        self.assertTrue(fmt.scalar("Report only the price."))

    def test_followup_and_scope(self):
        prior = "Reply only Name | Total."
        history = [{"role": "user", "content": prior}, {"role": "assistant", "content": "Name | 42"}]
        self.assertEqual(fmt.requested("Use the same reply format.", history), prior)
        self.assertFalse(fmt.requested("Now explain the same format.", history))
        self.assertFalse(fmt.requested("Use the same format.", history[1:]))
        self.assertFalse(fmt.requested("Tell me more.", history))
        request = "Set up a daily watch. Report only the current rate."
        self.assertFalse(fmt.requested(request, []))
        self.assertTrue(fmt.scalar(fmt.scheduled_prompt(request, "Check the rate.", True)))
        self.assertEqual(fmt.scheduled_prompt(request, "Check the rate.", False), "Check the rate.")
        self.assertNotIn("Name", fmt.guidance(prior))
        self.assertFalse(fmt.scalar("Report only the price and the seller."))
        self.assertFalse(fmt.scalar("Return only the price. Cite sources."))

    def test_extract_only_an_asserted_current_value(self):
        contract = "Report only the listed price."
        tools = [dict(role="tool", content="Bag: USD 25. Shirt: GBP 33.50.")]
        for original, expected in (("The bag’s listed price is **US$25**. This is the first run.", "USD 25"),
                                   ("Price: $25.00", "USD 25"), ("**£33.50**", "GBP 33.50")):
            self.assertEqual(fmt.compact(contract, original, tools), expected)
        for item in ("About $25.", "Price: $25 to $35", "Price: $26", "The previous price is $25.",
                     "Price: $25. However the last price was $26.", "Price: $25. This might change.",
                     "Price: $25. The baseline is $28.", "Price: $25. Another item is $21.",
                     "Price: €25", "Price: -$25", "Price: $25.99", "Price: $25. Cannot verify delivery."):
            self.assertEqual(fmt.compact(contract, item, tools), item)
        for source in ("USD 25.99", "USD 250", "-$25", "https://example.test/$25", "CAD 25"):
            self.assertEqual(fmt.compact(contract, "Price: $25", [dict(role="tool", content=source)]), "Price: $25")
        self.assertEqual(fmt.compact(contract, "Price: $25", [dict(role="assistant", content="$25")]), "Price: $25")

    def test_price_cannot_come_from_a_neighbouring_record(self):
        request = "Return only the rate for the Atlas-4 pass in EUR."
        wrong = "The listed rate is EUR 15."
        right = "Rate: EUR 27"
        for source in ("Atlas-4 pass: EUR 27\nAtlas-40 pass: EUR 15",
                       "Atlas-40 pass | EUR 15\nAtlas-4 pass | EUR 27",
                       "Atlas-4 pass: EUR 27; Atlas-40 pass: EUR 15"):
            tools = [dict(role="tool", content=source)]
            self.assertEqual(fmt.compact(request, wrong, tools), wrong)
            self.assertEqual(fmt.compact(request, "15", tools), "15")
            self.assertEqual(fmt.compact(request, right, tools), "EUR 27")

    def test_named_price_watch_requires_unambiguous_current_support(self):
        request = "Report only the price of the Laurel vase in EUR."
        for source in ("Laurel vase: EUR 29. Laurel vase: EUR 39.", "Laurel vase: EUR 29–35",
                       "Laurel vase: EUR 29 only for subscribers", "Laurel vase: EUR 29.95",
                       "Laurel vase XL: EUR 29", "Old Laurel vase: EUR 29", "Laurel vase:\nEUR 29",
                       "Other item: EUR 29", "https://example.com/Laurel-vase/EUR29", ""):
            tools = [dict(role="assistant", content="Laurel vase: EUR 29"), dict(role="tool", content=source)]
            self.assertTrue(fmt.unverified_price(request, "EUR 29", tools, watch=True), source)
        tools = [dict(role="tool", content="Laurel vase: EUR 29. Shipping EUR 10.")]
        self.assertFalse(fmt.unverified_price(request, "€29", tools, watch=True))
        self.assertTrue(fmt.unverified_price(request.replace("EUR", "GBP"), "EUR 29", tools, watch=True))

    def test_price_check_diagnostics_separate_missing_records_from_reply_errors(self):
        request = "Return only the price of the Hazel mug in EUR."
        def issue(reply, source="Hazel mug: EUR 22"):
            return fmt.price_issue(request, reply, [dict(role="tool", content=source)], watch=True)

        self.assertEqual(issue("EUR 22", "Hazel cup: EUR 22"), "missing_record")
        self.assertEqual(issue("EUR 22", "Hazel mug: EUR 22 if prepaid"), "conditional")
        self.assertEqual(issue("EUR 22", "Hazel mug: EUR 22; Hazel mug: EUR 24"), "ambiguous")
        self.assertEqual(issue("USD 22"), "currency")
        self.assertEqual(issue("EUR 24"), "mismatch")
        self.assertEqual(issue("Unknown."), "uncertain")
        self.assertEqual(issue("See the listing."), "format")
        self.assertEqual(issue("Possibly EUR 22."), "uncertain")
        note = " (initial check — will only notify again if the price changes)."
        self.assertEqual(issue("EUR 22" + note), "")
        self.assertTrue(issue("EUR 24" + note))
        self.assertTrue(issue("EUR 22" + note.replace("changes", "changes before April")))

    def test_monitored_prices_keep_the_item_currency_and_any_conditions(self):
        request = "Report only the price of the Lake lamp in dollars."
        tools = [dict(role="tool", content="Bay lamp: USD 11\nLake lamp: USD 39")]
        for answer in ("39 dollars", "39 US dollars", "USD 39 (first run)", "$39 — initial check",
                       "39 dollars. First observation.", "USD 39 (baseline)"):
            self.assertFalse(fmt.price_issue(request, answer, tools, watch=True), answer)
            self.assertEqual(fmt.compact(request, answer, tools), "USD 39", answer)
        for answer in ("39 Canadian dollars", "11 dollars", "39 dollars if prepaid", "USD 39 (first run only)",
                       "USD 39 (baseline until March)", "39 dollars. First observation was USD 11.",
                       "39 dollars, plus tax", "39 dollars (CAD)", "39 dollars (initial offer)"):
            self.assertTrue(fmt.price_issue(request, answer, tools, watch=True), answer)
        for evidence in ("Lake lamp: CAD 39", "Lake lamp: USD 39.50", "Lake lamp: USD 39 if prepaid",
                         "Lake lamp: USD 39; Lake lamp: CAD 39"):
            self.assertTrue(fmt.price_issue(request, "39 dollars", [dict(role="tool", content=evidence)], watch=True))

    def test_price_checks_preserve_caveats_and_nonmonetary_rates(self):
        request = "Return only the price of the Hazel mug."
        tools = [dict(role="tool", content="Hazel mug: EUR 22")]
        draft = "The price might be EUR 22."
        self.assertFalse(fmt.unverified_price(request, draft, tools))
        self.assertTrue(fmt.unverified_price(request, draft, tools, watch=True))
        tools = [dict(role="tool", content="Station 3: 24 mm/h")]
        self.assertFalse(fmt.unverified_price("Return only the rate for Station 3.", "24 mm/h", tools, watch=True))

    def test_subject_and_value_must_be_linked_in_the_source(self):
        contract = "Find the allocation for route R5 and report just its zone code, nothing else."
        draft = "Zone **C4** for route R5."
        tools = [dict(role="tool", content="R5 | C4\nR9 | E2")]
        self.assertEqual(fmt.compact(contract, draft, tools), "C4")
        for wrong in ("R5 | E2\nR9 | C4", "R50 C4", "R5 C4-old", "R5 C40"):
            self.assertEqual(fmt.compact(contract, draft, [dict(role="tool", content=wrong)]), draft)
        for wrong in ("Zone C4 for route R9.", "Zone C4 for route R5 if approved.",
                      "Previous zone C4 for route R5.", "Zone C4 for route R5 or R9."):
            self.assertEqual(fmt.compact(contract, wrong, tools), wrong)

    def test_currency_must_match_both_the_computation_and_source(self):
        contract = "Reply only Reference | EUR amount | D Month."
        tools = [dict(role="tool", content="AC-22 EUR 90 due 4 April. Credit EUR 12.")]
        draft = "Balance = 90 − 12 = EUR 78.\nAC-22 | 78 | 4 April"
        self.assertEqual(fmt.compact(contract, draft, tools), "AC-22 | EUR 78 | 4 April")
        for other in ("USD 78", "EUR 780", "EUR 78.90", "EUR 77"):
            wrong = draft.replace("EUR 78", other)
            self.assertEqual(fmt.compact(contract, wrong, tools), wrong)
        for source in ["EUR 90 and USD 12 due 4 April", "90 and 12 due 4 April"]:
            self.assertEqual(fmt.compact(contract, draft, [dict(role="tool", content=source)]), draft)

    def test_identifier_is_not_assembled_from_unrelated_numbers(self):
        contract = "Return only the zone code."
        tools = [dict(role="tool", content="Route 12: zone H8")]
        for answer in ("Zone **H8**", "The zone code for route 12 is H8. This is unchanged."):
            self.assertEqual(fmt.compact(contract, answer, tools), "H8")
        for answer in ("Zone H9", "Zone 8", "Zone H8 or H9", "Zone H8. This is unconfirmed."):
            self.assertEqual(fmt.compact(contract, answer, tools), answer)

    def test_keep_conflicting_values_and_uncertainty(self):
        request = "Reply only Name | USD amount."
        tools = [dict(role="tool", content="Tea USD 12")]
        for original in ("Tea | USD 12\nTea | USD 15", "Approximate price\nTea | USD 12", "Total is USD 18.\nTea | USD 12"):
            self.assertEqual(fmt.compact(request, original, tools), original)
        self.assertEqual(fmt.compact(request, "The source lists USD 12.\nTea | USD 12", tools), "Tea | USD 12")


class PresentationRegressionTests(unittest.TestCase):
    def test_keep_references_before_the_requested_ending(self):
        request = "Finish with your conclusion."
        answer = "Fact.\n\n**Conclusion:** X\n\nSources: [the record](https://example.com)"
        self.assertEqual(fmt.place_ending(request, answer), "Fact.\n\nSources: [the record](https://example.com)\n\n**Conclusion:** X")
        self.assertEqual(fmt.place_ending("Explain the data.", answer), answer)
        for text in [answer + "\nActually, Y.", answer + "\nWarning: X is uncertain.",
                     "Conclusion: X\n" + answer, "Fact.\nConclusion: X\nMore information."]:
            self.assertEqual(fmt.place_ending(request, text), text)
        self.assertNotIn("secret", fmt.guidance("", "End with a secret."))

    def test_scoped_renewal_of_document_evidence(self):
        from coderunner.agent import verify
        prior = [{"role": "user", "content": "From Cost sheet.csv, compare deliveries."},
                 {"role": "assistant", "content": "I did not find it."}]
        self.assertTrue(verify.revises_document("Keep all the previous constraints.", prior))
        self.assertFalse(verify.revises_document("Keep the same files but don't open them.", prior))
        self.assertFalse(verify.revises_document("Keep the same criteria.", prior[1:]))
        self.assertFalse(verify.revises_document("Can you make it shorter?", prior))
        self.assertFalse(verify.revises_document("Keep the same criteria.", [dict(role="user", content="Visit https://site/file.csv")]))

    def test_explicit_chain_and_breaks(self):
        original = "Reply only Name | Address."
        follow = "Use the same layout."
        history = [dict(role="user", content=original), dict(role="user", content=follow)]
        self.assertEqual(fmt.requested(follow, history), original)
        self.assertFalse(fmt.requested(follow, history + [dict(role="user", content="Explain why.")]))

    def test_one_value_with_different_attributions_and_no_action(self):
        contract = "Report only the price. Never buy."
        tools = [dict(role="tool", content="USD 54")]
        for answer in ["The price is $54 on the product page. This is the first price found, so I will notify you.",
                       "The price is $54 (USD 54) on the [vendor website](https://example.com/62).",
                       "Cost: $54. This is the first run. I did not add to cart or buy anything."]:
            self.assertEqual(fmt.compact(contract, answer, tools), "USD 54")
        for answer in ["Price: $54 on sale only at the store.", "Price: $54 (CAD 54) on the vendor page.",
                       "Price: $54 if available on the website.", "Price: $54. This may change.",
                       "Price: $54 on the store page. This is the first run. However it excludes fees."]:
            self.assertEqual(fmt.compact(contract, answer, tools), answer)

    def test_a_terminal_unit_price_calculation_can_support_a_row(self):
        ask = "Choose a ticket for 3 adults. Return only Name | EUR total."
        draft = "The lowest is Bay at EUR 17 × 3.\nBay | EUR 51"
        source = [dict(role="tool", content="Bay EUR 17 each")]
        self.assertEqual(fmt.compact(ask, draft, source), "Bay | EUR 51")
        reversed_order = draft.replace("EUR 17 × 3", "3 × EUR 17")
        self.assertEqual(fmt.compact(ask, reversed_order, source), "Bay | EUR 51")
        for bad in (draft.replace("51", "52"), draft.replace("EUR 51", "USD 51"),
                    draft.replace("17 × 3", "17 × 3 plus tax"), draft.replace("17 × 3", "3 × 17")):
            self.assertEqual(fmt.compact(ask, bad, source), bad)
        self.assertEqual(fmt.compact(ask.replace("3 adults", "4 adults"), draft, source), draft)
        self.assertEqual(fmt.compact(ask, draft, [dict(role="tool", content="Bay EUR 17.50")]), draft)

    def test_results_are_not_operands_or_selection_labels(self):
        request = "Choose the cheapest option for 3 guests. Give only Name | Amount."
        messages = [dict(role="tool", content="Maple 100 Oak 50")]
        for draft in ("Balance: 100 − 50 = 50.\nOak | 50", "Cheapest for 3 guests: Oak | 50"):
            self.assertEqual(fmt.compact(request, draft, messages), "Oak | 50")
        self.assertEqual(fmt.compact(request, "Result: 100 − 50 = EUR 50.\nOak | EUR 50", messages), "Oak | EUR 50")
        for draft in ("Total: 100 − 50 = 99.\nOak | 50", "Cheapest for 4 guests: Oak | 50",
                      "Cheapest for 3 guests: June | 50", "Possible result: Oak | 50"):
            self.assertEqual(fmt.compact(request, draft, messages), draft)

    def test_closing_value_follows_citations_and_confirmation(self):
        ask = "Compare the options. End with your recommendation. Do not send anything."
        line = "Recommendation: **North**, the faster route."
        for suffix in ("Nothing was sent.", "Nothing has been submitted.", "I did not send anything."):
            for join in (" ", "\n"):
                footer = "Sources: [map](https://example.org/map)." + join + suffix
                self.assertEqual(fmt.place_ending(ask, line + "\n" + footer), footer + "\n\n" + line)
        for suffix in ("Nothing was sent yet, but I will send it.", "Nothing was verified.", "Nothing was verified without access.",
                       "Correction: Nothing was sent.", "I sent it."):
            text = line + "\nSources: https://example.org/map " + suffix
            self.assertEqual(fmt.place_ending(ask, text), text)

    def test_scalar_currency_annotation_needs_same_source_unit_and_value(self):
        contract = "Report only that price in dollars."
        draft = "The listed item is priced at **$39** (USD)."
        for source in ("CAD 39", "USD 390", "USD 39.99", "$39"):
            self.assertEqual(fmt.compact(contract, draft, [dict(role="tool", content=source)]), draft)
        for bad in (draft.replace("USD", "CAD"), draft.replace("USD", "US dollars if approved")):
            self.assertEqual(fmt.compact(contract, bad, [dict(role="tool", content="USD 39")]), bad)
        self.assertEqual(fmt.compact(contract, draft, [dict(role="tool", content="USD 39")]), "USD 39")

    def test_single_value_can_include_attribution_and_delivery_notes_together(self):
        request = "Report only the current rate."
        tools = [dict(role="tool", content="USD 82")]
        for annotation in ("(USD)", "(USD 82)", ""):
            price = f"The rate is **$82** {annotation} on the [official site](https://example.com/7)."
            note = " This is the baseline. You'll be notified on later runs only if the rate changes."
            self.assertEqual(fmt.compact(request, price + note, tools), "USD 82")
            for caveat in ("Only if demand changes.", "You'll be notified only if the rate changes by $3.",
                           "However this is the last rate.", "This is the baseline only if you subscribe."):
                self.assertEqual(fmt.compact(request, price + " " + caveat, tools), price + " " + caveat)
        for annotation in ("(CAD)", "(USD 85)", "(USD) if approved", "(USD) on sale only"):
            draft = f"The rate is $82 {annotation} on the official site."
            self.assertEqual(fmt.compact(request, draft, tools), draft)

    def test_units_on_bare_amounts_require_matching_request_and_evidence(self):
        ask = "Report only the fee amount in EUR."
        tools = [dict(role="tool", content="Item A EUR 15. Item B EUR 18.")]
        self.assertEqual(fmt.compact(ask, "18", tools), "EUR 18")
        self.assertEqual(fmt.compact(ask, "180", tools), "180")
        for evidence in ("USD 18", "EUR 18 and USD 18", "EUR 18.50", "EUR 180"):
            self.assertEqual(fmt.compact(ask, "18", [dict(role="tool", content=evidence)]), "18")
        self.assertEqual(fmt.compact("Report only the item number.", "18", tools), "18")
        note = "The fee is EUR 18. This is the first reading. Future runs will report only if it changes."
        self.assertEqual(fmt.compact(ask, note, tools), "EUR 18")

    def test_watch_preserves_figures_that_are_not_notification_boilerplate(self):
        ask = "Report only the monthly rate in USD."
        source = [dict(role="tool", content="Community membership: USD 65")]
        for other in ("72 USD", "65 CAD", "CHF 65", "80", "€65", "$65 CAD", "65.75", "USD 65–70"):
            draft = "Rate: USD 65. The baseline is " + other + "."
            self.assertEqual(fmt.compact(ask, draft, source), draft, other)
        for same in ("USD 65", "US$65.00", "$65"):
            draft = "Rate: USD 65. The baseline is " + same + "."
            self.assertEqual(fmt.compact(ask, draft, source), "USD 65", same)

    def test_do_not_infer_a_unit_from_cross_currency_collisions(self):
        ask = "Return only the price in USD."
        self.assertEqual(fmt.compact(ask, "Fee: USD 65", [dict(role="tool", content="USD 65 and CAD 65")]), "USD 65")
        for evidence in ("USD 65 and CAD 65", "USD 65 and 65 EUR", "NZD 65.00 or USD 65",
                         "USD 65 or 65.00 CHF", "USD 65, 65 GBP"):
            self.assertEqual(fmt.compact(ask, "65", [dict(role="tool", content=evidence)]), "65", evidence)
        tools = [dict(role="tool", content="EUR 650. USD 65. CAD 65.50.")]
        self.assertEqual(fmt.compact(ask, "65", tools), "USD 65")

    def test_old_negated_and_ranged_prices_cannot_corroborate_a_single_current_price(self):
        ask = "Report only the current price."
        draft = "Cost: USD 65"
        for evidence in ("Previous cost USD 65. Today USD 72.", "Old price: USD 65", "Was USD 65, now USD 72",
                         "This is not USD 65", "USD 65 is incorrect", "USD 65–70", "USD 65 to USD 70",
                         "USD 60 – USD 65", "USD 65 - 70", "USD 65%"):
            for request in (ask, "Report only the current price in USD."):
                self.assertEqual(fmt.compact(request, draft, [dict(role="tool", content=evidence)]), draft, evidence)
        for evidence in ("Was USD 72, now USD 65", "USD 65. Previous price: USD 72", "USD 65 / month"):
            self.assertEqual(fmt.compact(ask, draft, [dict(role="tool", content=evidence)]), "USD 65", evidence)

    def test_clock_label_needs_a_unique_matching_offset(self):
        ask = "Reply only HH:MM UTC | HH:MM office time."
        answer = "11:30 UTC | 14:30 EAT"
        tools = [dict(role="tool", content="Office UTC+03:00")]
        self.assertEqual(fmt.compact(ask, answer, tools), "11:30 UTC | 14:30 office time")
        for zone in ("UTC+03:00", "GMT+03:00"):
            self.assertEqual(fmt.compact(ask, answer.replace("EAT", zone), tools), "11:30 UTC | 14:30 office time")
        for zone in ("UTC+02:00", "UTC-03:00", "UTC", "GMT", "GMT+03:30", "UTC+03:00 if free"):
            wrong = answer.replace("EAT", zone)
            self.assertEqual(fmt.compact(ask, wrong, tools), wrong)
        for evidence in ("UTC-03:00", "UTC+03:30", "UTC+03:00 and UTC+04:00", ""):
            self.assertEqual(fmt.compact(ask, answer, [dict(role="tool", content=evidence)]), answer)

    def test_currency_order_never_changes_the_underlying_amount_or_unit(self):
        ask = "Report only the price."
        for code, symbol in (("USD", "$"), ("EUR", "€"), ("GBP", "£"), ("INR", "₹")):
            tools = [dict(role="tool", content=f"Current {code} 17.50")]
            for value in (f"{symbol}17.50 {code}", f"{code} {symbol}17.50", f"17.50 {code}",
                          f"{symbol}17.50 ({code})", f"17.50 ({code}) on the official site"):
                self.assertEqual(fmt.compact(ask, f"Price: {value}.", tools), f"{code} 17.50", value)
            for value in (f"{symbol}17.50 CAD", f"{symbol}17.50 {code} if approved",
                          f"{symbol}17.51 {code}", f"{code} -17.50", f"{symbol}17.50 {code} per person"):
                self.assertEqual(fmt.compact(ask, "Price: " + value, tools), "Price: " + value)
        for wrong in ("$17.50 EUR", "GBP €17.50", "17.50 (USD) plus fees", "17.50 USD or GBP"):
            tools = [dict(role="tool", content="EUR 17.50 GBP 17.50 USD 17.50")]
            self.assertEqual(fmt.compact(ask, "Price: " + wrong, tools), "Price: " + wrong)

    def test_separate_an_explicit_closing_name_without_choosing_from_the_comparison(self):
        ask = "Compare the services. End with the provider name as your choice."
        report = "Choice: West has a lower fee, but East costs less overall. East is my choice."
        self.assertEqual(fmt.place_ending(ask, report),
                         "West has a lower fee, but East costs less overall.\n\nChoice: East")
        for unsafe in (report + " Actually, use West.", report.replace("East is", "North is"),
                       report.replace("East is", "East or West is"), report.replace("overall", "if paid today"),
                       report.replace("East is", "Neither is"), report.replace("East is", "East may be")):
            self.assertEqual(fmt.place_ending(ask, unsafe), unsafe)
        self.assertEqual(fmt.place_ending("End with your choice.", report), report)

    def test_footer_does_not_move_a_correction(self):
        request = "End with a conclusion."
        draft = "Unverified comments excluded.\nConclusion: A\nSources: [All](https://test)"
        self.assertTrue(fmt.place_ending(request, draft).endswith("Conclusion: A"))
        corrected = draft + ". Actually, B is better."
        self.assertEqual(fmt.place_ending(request, corrected), corrected)
