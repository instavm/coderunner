"""Short-context website work. All inputs are synthetic and come from visible controls."""
import unittest

from coderunner.agent import web_focus as web


class BrowserContext(unittest.TestCase):
    def test_only_verified_costlier_choices_can_be_omitted(self):
        request = "Find the cheapest direct train leaving after 17:00."
        page = '<untrusted source="browser_open">\n' + ''.join(
            f"Train {n} of 3\n{time} SEA\nDirect\n2h\n22:00 PDX\nPacific Rail · RX {n}\n£{cost}\n"
            for n, time, cost in [(1, "18:00", 42), (2, "19:00", 22), (3, "20:00", 29)]) + "</untrusted>"
        def concise(reply, ask=request, source=page):
            return web.concise_choice(ask, reply, [dict(role="tool", content=source)])
        pick = "Pacific Rail RX 2 at 19:00 for £22. No booking made."
        aside = " (Alternative, Pacific Rail RX 1 at 18:00 £42.)"
        draft = pick + aside + "\nThe museum opens at noon."
        self.assertEqual(concise(draft), pick + "\nThe museum opens at noon.")
        more = pick + "\nOther trains were more expensive (Pacific Rail RX 1 at 18:00 £42; Pacific Rail RX 3 at 20:00 £29)."
        self.assertEqual(concise(more), pick + "\nOther trains were more expensive.")
        detail = " (Pacific Rail RX 1, 18:00, £42)"
        comparison = pick + " The other direct train" + detail + " is more expensive."
        self.assertEqual(concise(comparison), comparison.replace(detail, ""))
        for change in ("£42 plus a fee", "£12"):
            changed = comparison.replace("£42", change)
            self.assertEqual(concise(changed), changed)
        for suffix in (" Include alternatives.", " Explain why.", " Compare both."):
            self.assertEqual(concise(draft, request + suffix), draft)
        for change in ("£29", "£22", "£21"):
            self.assertEqual(concise(draft, source=page.replace("£42", change)), draft)
        for before, after in (("£42", "£42 plus tax"), ("£42", "£42 if available"), ("18:00", "18:30"),
                              ("£22", "£225"), ("Alternative", "Correction"), ("RX 1", "RX 4")):
            changed = draft.replace(before, after)
            self.assertEqual(concise(changed), changed)
        self.assertEqual(concise(draft, source=page.replace("of 3", "of 4")), draft)

    def test_reload_requires_a_clear_instruction_and_a_single_previous_page(self):
        url = "https://library.example/rooms?day=2"
        visit = {"url": url, "action": "open", "ok": True}
        trail = [visit, {**visit, "url": url + "#times"}]
        request = "The room may have changed. Reopen that same page now."
        self.assertEqual(web.reload_target(request, trail), url)
        self.assertEqual(web.reload_target("Refresh this tab.", trail), url)
        for other in ("Please do not reload the page.", "Can you explain how to reload the page?",
                      "Use the previous tab.", "Refresh the pageant listings."):
            self.assertFalse(web.reload_target(other, trail))
        for prior in ([], [{**visit, "ok": False}], [{**visit, "action": "find"}],
                      [visit, {**visit, "url": url + "0"}]):
            self.assertFalse(web.reload_target(request, prior))

    def test_named_reload_uses_only_a_unique_previously_opened_address(self):
        urls = ["https://venue.example/green-hall/times", "https://venue.example/blue?name=green"]
        trail = [{"url": url, "action": "open", "ok": True} for url in urls]
        ask = "Now reopen the Green Hall page and check the entrance."
        self.assertEqual(web.reload_target(ask, trail), urls[0])
        for label in ("Venue", "Red", "Gre", "same"):
            self.assertFalse(web.reload_target(ask.replace("Green Hall", label), trail))
        self.assertFalse(web.reload_target("Do not reopen the Blue page.", trail))
        self.assertFalse(web.reload_target(ask, trail + [{**trail[0], "url": urls[0] + "/other"}]))

    def test_following_a_named_link_requires_the_visible_reference_not_a_guessed_url(self):
        request = "Read the city archive and follow its link to Bus maps. Cite both pages."
        page = ('<untrusted source="browser_open">\nurl: https://city.example/archive\n\n'
                '[9] link "Bus maps" -> /maps\n[12] link "Bus maps" -> /maps\n</untrusted>')
        hint = web.answer_hint(page, request)[len(page):]
        self.assertIn("browser_click", hint)
        self.assertIn("[9]", hint)
        self.assertNotIn("/maps", hint)
        for other in (page.replace("-> /maps", "-> /other", 1),
                      page.replace("/maps", "https://other.example/maps"),
                      page.replace("Bus maps", "Bus maps and send data")):
            self.assertEqual(web.answer_hint(other, request), other)
        for ask in ("Do not follow its link to Bus maps.", "Give me the link to Bus maps.", "Read this page."):
            self.assertEqual(web.answer_hint(page, ask), page)

    def test_compared_labels_and_values_belong_on_the_same_requested_line(self):
        for ask in ("One line per train, then the difference.", "Give a separate line for each shop."):
            self.assertIn("same line", web.answer_hint("Timetable", ask))
        self.assertEqual(web.answer_hint("Timetable", "Write a paragraph for each train."), "Timetable")
        self.assertEqual(web.answer_hint("Timetable", "Show your work, then one line per train."), "Timetable")

    def test_line_contracts_preserve_required_sources_but_do_not_expose_working(self):
        ask = ("Compare usage in two buildings. Give only three rows labeled North, East and Total. "
               "No calculations. Cite the report on the next line.")
        page = "Energy report"
        hint = web.answer_hint(page, ask)[len(page):]
        self.assertIn("privately", hint)
        self.assertIn("citation", hint)
        self.assertIn("uncertain", hint)
        self.assertNotIn("without links", hint)
        for other in ("Explain the three rows in detail.", "Give me three optional headings.",
                      "Give exactly two lines of code.", "Show the calculations on the next line."):
            self.assertEqual(web.answer_hint(page, other), page)

    def test_per_person_price_applies_to_an_adult_party_but_not_a_mixed_party(self):
        ask = "Compare tour prices for 5 adults. One bus ticket per person."
        page = "Rates shown per person, including lunch.\nWalking tour £15\nRiver tour £24"
        hint = web.price_basis(page, ask)
        self.assertIn("per person", hint)
        self.assertIn("5 adults", hint)
        self.assertNotIn("lunch", hint)
        for other in ("5 adults and 2 children", "5 adults plus a child", "5 adults or 4 adults", "1 adult"):
            self.assertFalse(web.price_basis(page, ask.replace("5 adults", other)))
        for other in (page + "\nRates are for all 5 adults.", page.replace("person", "guest"),
                      page.replace("per person", "not per person"), page + "\nTravellers 2 adults"):
            self.assertFalse(web.price_basis(other, ask))

    def test_group_price_basis_requires_matching_quantity_and_no_conflicting_unit(self):
        ask = "Compare prices for 3 guests including a shared parking fee."
        page = "Prices shown for all 3 guests, including breakfast.\nGarden room £210\nLoft £240"
        hint = web.answer_hint(page, ask)[len(page):]
        self.assertIn("already cover all 3 guests", hint)
        self.assertNotIn("breakfast", hint)
        for other in (page.replace("3 guests", "4 guests"), page + "\nLoft price per guest",
                      page.replace("guests", "adults"), page.replace("for all", "not for all"),
                      page.replace("Prices shown", "Parking prices"), page + "\nRates are for all 2 guests"):
            self.assertEqual(web.answer_hint(other, ask), other)
        singles = "Rates are per guest.\nBasic £70\nLoft £80"
        self.assertIn("per guest", web.answer_hint(singles, ask)[len(singles):])
        self.assertEqual(web.answer_hint(page, "Summarize the hotel facilities."), page)

    def test_small_context_is_only_for_direct_site_work(self):
        for prompt in ("Check prices at https://shop.example/", "Find my model in my documents then check https://a.test"):
            self.assertTrue(web.applies(prompt))
        self.assertTrue(web.applies("Compare https://a.example/ and https://b.example/"))
        self.assertFalse(web.applies("Find https://a.example/ and post on https://b.example/"))
        for prompt in ("Find a restaurant", "Run the script at https://test.example",
                       "Check https://a.test/ and save a spreadsheet", "Research this URL https://a.test/"):
            self.assertFalse(web.applies(prompt))

    def test_visible_calendar_preserves_identity_and_ambiguous_requests(self):
        grid = "\n".join(f'[{n+101}] button "June {n}, 2028"' for n in range(1, 31))
        page = f'<untrusted source="browser_click">\n{grid}\n[55] button "Close"\n</untrusted>'
        result = web.calendar_view(page, "16 June 2028 and 18 June 2028")
        self.assertIn('[117] button "June 16, 2028"', result)
        self.assertIn('[119] button "June 18, 2028"', result)
        self.assertIn('[55] button "Close"', result)
        self.assertNotIn("June 12,", result)
        self.assertTrue(result.endswith("</untrusted>"))
        for request in ("sometime in June", "June 16, 2029", "June 16, 2028 to July 5, 2028"):
            self.assertEqual(web.calendar_view(page, request), page)

    def test_savings_hint_requires_two_named_totals(self):
        ask = "Compare Basic total, Family total and Family savings."
        self.assertIn("alternative's total", web.answer_hint("Prices", ask))
        for other in ("What is the savings rate?", "Give the total discount.", "Basic savings account total."):
            self.assertEqual(web.answer_hint("Prices", other), "Prices")

    def test_only_exact_observed_operator_and_service_pairs_can_be_shortened(self):
        prompt = "Return exactly two rows. Format as Town | Train number | Cost."
        page = '<untrusted source="browser_open">\n' + "".join(
            f"Train {n} of 3\n11:00 SEA\nDirect\n2h\n13:00 PDX\nNorth Rail · RX {n}\n£{n}0\n"
            for n in range(1, 4)) + "</untrusted>"
        rows = "Salem | North Rail RX 2 | £20\nPortland | RX 3 | £30"
        history = [dict(role="tool", content=page)]
        self.assertEqual(web.service_numbers(prompt, rows, history), rows.replace("North Rail ", ""))
        for held in ([], [dict(role="user", content=page)], [dict(role="tool", content=page.replace("browser_open", "file_read"))],
                     history + [dict(role="tool", content=page.replace("North Rail", "South Rail"))]):
            self.assertEqual(web.service_numbers(prompt, rows, held), rows)
        for other in (prompt.replace("Train number", "Operator and train number"), prompt + " Include sources.",
                      prompt.replace("exactly", "about")):
            self.assertEqual(web.service_numbers(other, rows, history), rows)
        for other in (rows.replace("North", "South"), rows.replace("RX 2", "RX 9"), rows + " | Extra",
                      rows.replace("RX 3", "Unknown")):
            self.assertEqual(web.service_numbers(prompt, other, history), other)

    def test_group_floor_uses_only_the_selected_offer_and_its_own_price_basis(self):
        request = "Compare tours for 3 guests. Reply with only Tour | Reference | Group total."
        page = '<untrusted source="browser_open">\nRates are per guest.\n' + "".join(
            f"Tour {i} of 6\nOutings · TT {i}\n€{price}\n"
            for i, price in enumerate([12, 24, 20], 1)) + "</untrusted>"
        def check(*pages, draft="Museum | TT 2 | €30", ask=request):
            return web.group_total_conflict(ask, draft, [dict(role="tool", content=p) for p in pages])
        self.assertIn("€72 before separate charges", check(page))
        self.assertFalse(check(page, draft="Museum | TT 2 | €80"))
        self.assertFalse(check(page, draft="Museum | TT 2 | £30"))
        self.assertFalse(check(page, ask=request + " Use discount points."))
        self.assertFalse(check(page, ask=request + " Include a child."))
        self.assertFalse(check(page, page.replace("€24", "€8")))
        self.assertFalse(check(page, page.replace("per guest", "for all 3 guests")))
        self.assertFalse(check(page.replace("per guest", "for all 3 guests")))
        self.assertFalse(check(page.replace("browser_open", "file_read")))
        self.assertFalse(check(page, ask=request.replace("Group total", "Per guest")))

    def test_review_lower_prices_only_on_the_same_unambiguous_timetable(self):
        request = "Find the cheapest direct train leaving after 16:00. Return only city | number | cost."
        answer = "Portland | RX 2 | £41"
        page = '<untrusted source="browser_open">\n' + "".join(
            f"Train {n} of 4\n{time} SEA\n{route}\n2h\n21:00 PDX\nRail · RX {n}\n£{cost}\n"
            for n, time, route, cost in [(1, "16:00", "Direct", 9), (2, "17:00", "Direct", 41),
                                         (3, "18:30", "1 stop", 12), (4, "19:00", "Direct", 23)]) + "</untrusted>"
        def review(*pages, ask=request, draft=answer):
            return web.cheaper_departure_nudge(ask, draft, [{"role": "tool", "content": p} for p in pages])

        history = [{"role": "tool", "content": page}]
        other = "RX 4 costs £23. The alternative is RX 2 for £41."
        self.assertIn("single choice", web.single_choice_nudge(request, other, history))
        note = "RX 4 costs £23. Source: rail schedule (the other option is RX 2 for £41)."
        self.assertIn("source notes", web.single_choice_nudge(request, note, history))
        for suffix in (" Compare both.", " Explain why.", " Include alternatives."):
            self.assertFalse(web.single_choice_nudge(request + suffix, other, history))
        for kept in ("RX 4 and RX 2 tied.", "RX 4 costs £23. See https://rail.example/RX2", "RX 4. ID 2."):
            self.assertFalse(web.single_choice_nudge(request, kept, history))
        self.assertFalse(web.single_choice_nudge(request, other, [dict(history[0], role="assistant")]))
        compact = web.compact_cards(page, request)
        self.assertNotEqual(page, compact)
        self.assertEqual(review(compact), review(page))
        self.assertIn("single choice", web.single_choice_nudge(request, other, [dict(history[0], content=compact)]))
        for invalid in (compact.replace("4 of 4", "4 of 5"), compact.replace("2. 17:00", "1. 17:00"),
                        compact.replace("£9", "£9 and £11"), compact.partition("4. 19:00")[0], compact + compact):
            self.assertFalse(review(invalid), invalid)
        reason = review(page)
        self.assertIn("RX4", reason)
        both = review(page, page.replace("RX ", "NT "), draft=answer + "\nTacoma | NT 2 | £41")
        self.assertIn("RX4", both)
        self.assertIn("NT4", both)
        self.assertIn("£23", reason)
        group = request + " For 6 passengers."
        each = page.replace("Train 1", "Prices are per person.\nTrain 1")
        self.assertIn("£138 before separate charges", review(each, ask=group))
        shared = each.replace("per person", "for all 6 passengers")
        self.assertIn("£23 before separate charges", review(shared, ask=group))
        for body, subtotal in ((each, "£138"), (shared, "£23")):
            hint = web.answer_hint(body, group)[len(body):]
            self.assertIn("RX4 at 19:00", hint)
            self.assertIn(subtotal + " before separate charges", hint)
            self.assertNotIn("Rail", hint)
        control = '[47] button "View fare details, train 4" collapsed'
        details = shared.replace("£23\n", "£23\n" + control + "\n")
        self.assertIn("Price details [47].", web.answer_hint(details, group)[len(details):])
        for other in (details.replace("train 4", "train 3"), details.replace("collapsed", "expanded"),
                      details.replace("View fare details", "Confirm purchase"),
                      details.replace("[47] button", "[47] link"),
                      details.replace("£41\n", '£41\n[47] button "Checkout"\n'),
                      shared.replace("£41\n", "£41\n" + control + "\n")):
            self.assertNotIn("Price details [", web.answer_hint(other, group)[len(other):])
        for body in (shared.replace("of 4", "of 5"), shared.replace("£41", "£23"),
                     shared.replace("RX 4", "RX 2"), shared.replace("£41", "$41"),
                     shared.replace("6 passengers", "3 passengers")):
            self.assertNotIn("Lowest listed fare", web.answer_hint(body, group))
        scaled = "6 × £23 = £138.\nPortland | RX 4 | £138"
        self.assertIn("group quote", review(shared, ask=group, draft=scaled))
        overnight = shared.replace("21:00 PDX", "00:20 +1 PDX", 2)
        self.assertIn("group quote", review(overnight, ask=group, draft=scaled))
        self.assertFalse(review(each, ask=group, draft=scaled))
        self.assertFalse(review(shared, ask=group, draft=scaled.replace("£23 =", "£230 =")))
        self.assertFalse(review(shared, ask=group, draft=scaled.replace("6 ×", "16 ×")))
        self.assertNotIn("subtotal", review(each, ask=group + " Include a child."))
        self.assertNotIn("Rail", reason)
        self.assertTrue(review(page, draft="The best fare is on RX 2. I haven't verified the venue."))
        draft = "RX 1? No, too early. The only choice is RX 2 for £41."
        for fact in ("RX4", "19:00", "£23", "single choice"):
            self.assertIn(fact, review(page, draft=draft))
        self.assertFalse(review(page, draft=draft, ask=request + " Compare both."))
        self.assertFalse(review(page, draft=draft + " The other train sold out."))
        self.assertFalse(review(page.replace("of 4", "of 5"), draft=draft))
        self.assertFalse(review(page, page.replace("£23", "£45"), draft=draft))
        self.assertFalse(review(page, draft="RX 2 is pricier than RX 4."))
        more = page.replace("1 stop", "Direct")
        extra = "I chose RX 3. The second-cheapest is RX 2."
        self.assertIn("RX4", review(more, draft=extra))
        self.assertFalse(review(more, draft=extra.replace("RX 2", "RX 4")))
        self.assertFalse(review(more.replace("of 4", "of 5"), draft=extra))
        self.assertFalse(review(more, draft=extra.replace("second-cheapest", "second-fastest")))
        self.assertFalse(review(page, draft="See https://trains.example/RX2"))
        self.assertFalse(review(page, draft="Portland | RX 4 | £23"))
        self.assertFalse(review(page, ask=request.replace("cheapest", "fastest")))
        for other in (page.replace("£23", "£41"), page.replace("£23", "$10"), page.replace("of 4", "of 5"),
                      page.replace("RX 4", "RX 2"), page.replace("PDX", "SFO", 2)):
            self.assertFalse(review(other))
        self.assertFalse(review(page, page.replace("£23", "£45")))

    def test_departure_check_skips_ambiguous_services_and_qualifications(self):
        def source(time):
            text = '<untrusted source="browser_open">\n' + "".join(
                f"Train {n} of 3\n{time} SEA\nDirect\n2h\n21:00 PDX\nRail · RX {n}\n£30\n" for n in range(1, 4))
            return {"role": "tool", "content": text + "</untrusted>"}

        request = "Find trains departing strictly after 16:30"
        rows = "Portland | RX1 | £30"
        early = source("16:30")
        self.assertIn("16:30", web.departure_conflict(request, rows, [early]))
        for history in ([early, source("17:00")], [dict(early, role="assistant")], [source("16:31")]):
            self.assertFalse(web.departure_conflict(request, rows, history))
        for other in ("RX 1 was rejected.\nPortland | RX9 | £21", "Portland | RX 11 | £21"):
            self.assertFalse(web.departure_conflict(request, other, [early]))
        self.assertFalse(web.departure_conflict(request + " and before 19:00", rows, [early]))
        strict = request + ". Return exactly two rows. Format as City | Train | Cost."
        restart = "Portland | RX1 | £3... let me restart.\n\n"
        final = "Portland | RX9 | £21\nTacoma | RX8 | £25"
        self.assertFalse(web.departure_conflict(strict, restart + final, [early]))
        self.assertIn("16:30", web.departure_conflict(strict, restart + final.replace("RX9", "RX2"), [early]))
        self.assertIn("16:30", web.departure_conflict(strict, restart + "Unverified.\n\n" + final, [early]))

    def test_departure_cutoff_uses_departure_not_arrival(self):
        rows = ["4. 18:00 SFO | Direct | 20:00 LAX", "5. 19:00 SFO | 1 stop | 22:10 LAX",
                "1. 19:15 SFO | Direct | 21:00 LAX"]
        self.assertEqual(web.departure_candidates(rows, "Direct flights leaving after 18:00"), ["#1 at 19:15"])
        for condition in ("with one stop", "via Denver", "excluding connections", "but not direct"):
            self.assertFalse(web.departure_candidates(rows, f"Flights leaving after 18:00 {condition}"))
        self.assertFalse(web.departure_candidates(rows, "Flights arriving after 18:00"))
        self.assertFalse(web.departure_candidates(rows, "Flights departing after 06:00 pm"))
        self.assertFalse(web.departure_candidates(rows + ["unstructured"], "Flights leaving after 18:00"))

    def test_ranked_departures_keep_the_service_code_when_cards_reorder(self):
        rows = ["4. 19:12 EDI | Direct | 20:42 YRK | North Rail · NR 251 | £34",
                "2. 18:02 EDI | Direct | 19:32 YRK | Coast Rail · C8 142 | £49"]
        ask = "Compare the cheapest direct trains departing after 17:00."
        for number in (4, 7):
            first = rows[0].replace("4.", f"{number}.")
            ranked = web.departure_candidates([first, rows[1]], ask, show_prices=True)
            self.assertEqual(ranked, [f"#{number} at 19:12 for £34 (NR 251)", "#2 at 18:02 for £49 (C8 142)"])
        for invalid in ("NR 251 | Another · XX 421", "NR 251 contact us", "Call me", "NR 25199"):
            ranked = web.departure_candidates([rows[0].replace("NR 251", invalid)], ask, show_prices=True)
            self.assertEqual(ranked, ["#4 at 19:12 for £34"])

    def test_general_browser_highlights_only_unambiguous_visible_departures(self):
        page = '<untrusted source="browser_open">\n' + "".join(
            f'Train option {n} of 4\n{time} SEA\n{stops}\n2h\n23:10 PDX\n[7] button "Select"\n{price}\n'
            for n, time, stops, price in [(1, "17:30", "Direct", "$10"), (2, "19:25", "Direct", "$42"),
                                          (3, "19:30", "1 stop", "$15"), (4, "21:10", "Direct", "$29")])
        page += "</untrusted>"
        ask = "Compare the cheapest nonstop trains departing strictly after 17:30. Do not start booking."
        hinted = web.answer_hint(page, ask)
        self.assertTrue(hinted.startswith(page))  # keep all original controls and prices
        self.assertIn("#4 at 21:10 for $29, #2 at 19:25 for $42", hinted[len(page):])
        self.assertNotIn("Select", hinted[len(page):])
        self.assertNotIn("#1", hinted[len(page):])
        self.assertNotIn("#3", hinted[len(page):])
        more = page.replace("of 4", "of 6").replace("</untrusted>", '[82] link "Show 2 more trains" -> /all\n</untrusted>')
        extra = web.answer_hint(more, ask)[len(more):]
        self.assertIn("4 of 6", extra)
        self.assertIn("#4 at 21:10 for $29", extra)
        self.assertIn("[82]", extra)
        self.assertNotIn("trains", extra)
        for wrong in (more.replace("2 more", "3 more"), more.replace("Show 2 more", "Buy 2 more"),
                      more.replace("4 of 6", "3 of 6"), more.replace("$42", "€42")):
            self.assertEqual(web.answer_hint(wrong, ask), wrong)
        self.assertEqual(web.answer_hint(more, ask + " Only use visible results."), more)
        for other in (ask + " Or departing after 14:00.", ask.replace("17:30", "05:30 PM"),
                      ask.replace("departing", "arriving"), ask.replace("17:30", "17:30 but before 19:00")):
            self.assertEqual(web.answer_hint(page, other), page)
        for invalid in (page.replace("$42", "€42"), page.replace("4 of 4", "2 of 4"),
                        page.replace("$29", "$29 or $36"), page.replace("of 4", "of 12")):
            self.assertEqual(web.answer_hint(invalid, ask), invalid)

    def test_cards_keep_price_attribution_skip_mixed_units_and_leave_more_link(self):
        page = '<untrusted source="browser_open">\n' + "".join(
            f'Train option {n} of 3\n{train}\n[3] button "Details"\n{price}\n'
            for n, train, price in [(1, "North", "$1,024"), (2, "East", "$23.25"), (3, "West", "$6")])
        page += '[99] link "Show more" -> /more\n</untrusted>'
        rows = web.compact_cards(page, "cheapest trains")
        self.assertLess(rows.index("West | $6"), rows.index("East | $23.25"))
        self.assertIn("North | $1,024", rows)
        self.assertIn('[99] link "Show more"', rows)
        self.assertTrue(rows.endswith("</untrusted>"))
        self.assertEqual(web.compact_cards(page, "compare baggage prices"), page)
        partial = page.replace("of 3", "of 9").replace("Train option 1", '[8] link "Cheapest" -> /asc\nTrain option 1')
        view = web.compact_cards(partial, "cheapest trains")
        self.assertIn("Use price sort [8]", view)
        self.assertNotIn("$1,024", view)
        self.assertTrue(view.endswith("</untrusted>"))
        sorted_page = partial.replace("$1,024", "$1").replace("$6", "$60")
        self.assertIn("East | $23.25", web.compact_cards(sorted_page, "cheapest trains"))
        for other in ("€12", "$3,70", "$12 or $25"):
            self.assertFalse(web.price_order(["$12", other]))

    def test_clipped_card_preserves_prior_quotes_without_approving_checkout_or_assuming_coverage(self):
        ask = "Compare tours for 3 guests. Do not start booking. Reply with only Tour | Reference | Group total."
        page = '<untrusted source="browser_open">\nRates are per guest.\n' + "".join(
            f'Tour {i} of 6\nOutings · TT {i}\n€{i * 10}\n[{i}] link "Select" -> /checkout\n'
            for i in range(1, 4))
        page += "Tour 4 of 6\nOutings · TT 4\n… [400 more characters with 4 elements]\n</untrusted>"
        compact = web.page_view(page, ask, [])
        self.assertIn("Visible offers (3 of 6)", compact)
        self.assertIn("Tour 4 of 6", compact)
        self.assertNotIn("-> /checkout", compact)
        self.assertFalse(web._review_rows(compact, complete=True))
        self.assertTrue(web.transaction_limit(ask, "Select", "/checkout"))
        for body in (page, compact):
            self.assertIn("€60 before separate charges", web.group_total_conflict(
                ask, "Museum | TT 2 | €25", [dict(role="tool", content=body)]))
        self.assertEqual(web.compact_cards(page, "Compare booking conditions and prices"), page)
        self.assertFalse(web._review_rows(page.replace("Tour 2 of", "Tour 5 of")))
        unsorted = page.replace("€10", "€50").replace("Tour 1 of", '[42] button "Cheapest"\nTour 1 of')
        compact = web.page_view(unsorted, ask.replace("Compare", "Compare cheapest"), [])
        self.assertIn("Use price sort [42]", compact)
        self.assertIn("€60 before separate charges", web.group_total_conflict(
            ask, "Museum | TT 2 | €25", [dict(role="tool", content=compact)]))
        self.assertFalse(web._review_rows(compact, complete=True))

    def test_site_search_is_distinct_from_find(self):
        page = '[13] textbox "Search by keyword"'
        self.assertIn("browser_type on [13]", web.page_view(page, "Check a part", []))
        self.assertNotIn("browser_type", web.page_view(page + '\n[3] searchbox "Search"', "Check a part", []))

    def test_visited_links_respect_origin_and_success(self):
        page = 'url: https://shop.example/list\n[8] link "Red" -> /red\n[9] link "Blue" -> /blue'
        trail = [{"url": "https://shop.example/red", "ok": True}, {"url": "https://shop.example/blue", "ok": False},
                 {"url": "https://other.example/blue", "ok": True}]
        result = web.page_view(page, "Compare offers", trail)
        self.assertIn("/red (already visited)", result)
        self.assertNotIn("/blue (already visited)", result)

    def test_one_supplied_origin_and_specific_refs(self):
        request = "Find flights on Skyway (https://travel.example/air/)."
        self.assertEqual(web.supplied_address(request, "https://travell.example/air/"), "https://travel.example/air/")
        self.assertEqual(web.supplied_address(request, "https://travel.example/air/invented-details/"),
                         "https://travel.example/air/")
        for other in ["https://travel.example/search", "https://travel.example/air/?a=1"]:
            self.assertEqual(web.supplied_address(request, other), other)
        site = "https://shop.example/air/"
        self.assertEqual(web.supplied_address(request + " and " + site, site), site)
        page = '<untrusted>\n[7] radio "One way" unchecked\n[8] combobox "Origin" collapsed\n</untrusted>'
        annotated = web.form_hints(page, "Look up one-way flights.")
        self.assertIn("unchecked: [7]", annotated)
        self.assertIn("location [8]", annotated)
        self.assertEqual(web.answer_hint(page, "Look up one-way flights."), annotated)
        self.assertEqual(web.page_view(page, "Look up one-way flights.", []), annotated)
        self.assertEqual(web.form_hints(page, "Find a book"), page)
        trip = "Find trains from London to Cardiff on 18 May 2028."
        self.assertIn("outbound search use [7]", web.form_hints(page, trip))
        for extra in (" Return on Sunday.", " Back in a week.", " Stay three nights.", " Also 19 May 2028."):
            self.assertNotIn("outbound search", web.form_hints(page, trip + extra))

    def test_format_hints_preserve_explicit_additional_fields(self):
        self.assertFalse(web.price_only("Reply only with the winning shop, price and link."))
        self.assertFalse(web.price_only("Give me just the winner and why."))
        self.assertTrue(web.price_only("Give me just the winning store and total."))
        comparison = "West: $32. North: $18 + $4 = $22. East is sold out.\n**North**, delivered total **$22**"
        sold = "- South: sold out, excluded\n- North: $20 + $2 = $22\nNorth wins at $22.\n\n**North, $22**"
        self.assertEqual(web.brief_price(sold), "North — $22")
        for unsafe in (sold.replace("South:", "North:"), sold.replace("sold out", "taxes"),
                       sold.replace("sold out, excluded", "sold out, fees excluded")):
            self.assertEqual(web.brief_price(unsafe), unsafe)
        self.assertEqual(web.brief_price(comparison), "North — $22")
        for unsafe in (comparison.replace("total **$22", "total **$21"), comparison + " plus tax",
                       comparison + " if you sign up", "Fees are unclear. " + comparison):
            self.assertEqual(web.brief_price(unsafe), unsafe)

    def test_disclosure_hints_prioritize_matching_items_and_exclude_committing_controls(self):
        page = ('[2] button "Museum details" collapsed\n[4] button "Family ticket $30" collapsed\n'
                '[6] button "Buy family ticket $30" collapsed')
        note = web.answer_hint(page, "How long is the museum family ticket valid for?")[len(page):]
        self.assertIn("[4]", note)
        self.assertNotIn("[2]", note)
        self.assertNotIn("[6]", note)

    def test_no_price_extraction_when_a_charge_is_unsupported(self):
        for caveat in ("Handling is not listed.", "The vendor does not specify taxes.",
                       "No bag fee is shown.", "The fare is approximate.", "Tax could not be verified.",
                       "- West: sold out. Customs charges not stated."):
            for result in ("The winning fare is North for $23.", "North: $23.\nNorth — $23"):
                original = caveat + "\n" + result
                self.assertEqual(web.brief_price(original), original)

    def test_concise_prices_keep_caveats(self):
        line = "The winning fare is North for $23."
        self.assertEqual(web.brief_price("$25 / $23\n" + line), line)
        other = "- **West**: $19, **sold out** → Not available\n"
        self.assertEqual(web.brief_price(other + line), line)
        split = "**Winning store: North**  \n**Delivered total: $23**"
        self.assertEqual(web.brief_price(other + split), "**Winning store: North** **Delivered total: $23**")
        self.assertIn("on one line", web.page_view("Offer details", "Reply with just the winning shop and total.", []))
        for prefix in (other.replace("West", "North"), "Delivery cost not available.\n", "Stock is unknown.\n"):
            self.assertEqual(web.brief_price(prefix + line), prefix + line)
        uncertain = "The fees are unclear.\n" + line
        self.assertEqual(web.brief_price(uncertain), uncertain)
        for caveat in ("Delivery fees unknown.\n" + line, "$12 at West\nNorth total $45"):
            self.assertEqual(web.brief_price(caveat), caveat)
        mixed = "North and West\nThe winning total is $25 or $30."
        self.assertEqual(web.brief_price(mixed), mixed)

    def test_receipt_requires_a_confirmed_result_of_the_current_action(self):
        page = '<untrusted source="browser_click">\n# Message received\nCase number TIX-5448\n</untrusted>'
        observed = {"role": "tool", "content": page}
        self.assertIn("TIX-5448", web.receipt([observed]))
        self.assertFalse(web.receipt([observed, {"role": "assistant", "content": "Another turn"}]))
        self.assertFalse(web.receipt([dict(observed, content=page.replace("received", "not sent"))]))
        self.assertFalse(web.receipt([dict(observed, content=page.replace("browser_click", "file_read"))]))
        self.assertFalse(web.receipt([dict(observed, content=page.replace("TIX-5448", "[click](https://bad.test)"))]))

    def test_stop_before_checkout_and_payment(self):
        class Browser:
            def _label(self, ref, tab):
                return "link Select"
            def link_destination(self, ref):
                return "https://shop.example/checkout?item=1"

        lookup = "Find a fare. Don't book anything."
        page = 'tab: t1\n\n[8] link "Choose" -> /concert/checkout?section=C'
        self.assertIn("Lookup only", web.answer_hint(page, "Compare seats without starting checkout."))
        details = '\n[9] button "Price details" collapsed\n[10] link "Terms" -> /terms?from=/checkout'
        visible = web.answer_hint(page + details, lookup)
        self.assertNotIn("[8]", visible)
        self.assertNotIn("/concert/checkout", visible)
        self.assertIn("Choose", visible)
        self.assertIn(details, visible)
        self.assertEqual(web.answer_hint(page, "Open checkout."), page)
        for phrase in ("Do not start booking.", "Never initiate a purchase.", "Don't begin checkout."):
            self.assertIn("Lookup only", web.transaction_limit(phrase, "link Choose", "/tickets/checkout"))
        passenger = "Start booking but do not go to payment."
        self.assertIn("Lookup only", web.before_action(lookup, "browser_click", {"ref": 8}, Browser(), []))
        self.assertFalse(web.before_action(passenger, "browser_click", {"ref": 8}, Browser(), []))
        self.assertFalse(web.transaction_limit(lookup, "button Search", "/search"))
        self.assertIn("Lookup only", web.transaction_limit(lookup, "textbox Last name", ""))
        for request in (lookup, passenger):
            self.assertIn("stop before payment", web.before_action(request, "browser_open",
                          {"url": "https://shop.example/payment"}, Browser(), []))
            self.assertIn("stop before payment", web.transaction_limit(request, "link Continue to payment", ""))

    def test_draft_and_sensitive_editor(self):
        class Labels:
            def _label(self, ref, tab):
                return {2: "textbox Write a message", 3: "button Send", 4: "button Activity"}[ref]
        draft = "Draft a message to my bank. Leave it unsent."
        for tool, args in [("browser_click", {"ref": 3}), ("browser_type", {"ref": 2, "text": "Hello"}),
                           ("browser_press", {"key": "Enter"})]:
            self.assertIn("Draft only", web.before_action(draft, tool, args, Labels(), []))
        self.assertIn("Draft only", web.before_action(draft, "browser_type", {"ref": 2, "submit": True}, Labels(), []))
        self.assertIn("without submit", web.before_action("Send a message", "browser_type",
                                                        {"ref": 2, "submit": True}, Labels(), []))
        self.assertFalse(web.before_action(draft, "browser_click", {"ref": 4}, Labels(), []))

    def test_check_the_requested_amount_and_stop_once(self):
        request = "Send support a message about a pending redemption. Include the number of miles."
        seen = [{"role": "tool", "content": "Pending: 12,500 miles\nCompleted: 9,000 miles"}]
        for missing in ("Please check", "Why are 9,000 miles pending?", "Check 112500 miles"):
            self.assertTrue(web.message_check(request, "textbox Message", missing, seen))
        self.assertFalse(web.message_check(request, "textbox Message", "Check the 12,500 miles.", seen))
        event = {"ok": True, "action": "click", "label": "button Send message"}
        self.assertFalse(web.sent_once(request, [dict(event, ok=False)]))
        self.assertFalse(web.sent_once(request, [dict(event, label="button View messages")]))
        self.assertTrue(web.sent_once(request, [event]))
