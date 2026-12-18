import contextlib
import datetime
import os
import pathlib
import re
import tempfile
import unittest
from unittest import mock

from starlette.testclient import TestClient

from coderunner.models import sites, tasks

TODAY = datetime.date(2026, 10, 13)


class Flights(unittest.TestCase):
    def test_answer_is_fixed_by_route_and_date_and_hidden_from_the_default_order(self):
        found = sites.flights("BLR", "DEL", "2026-11-20")
        self.assertEqual(found, sites.flights("BLR", "DEL", "2026-11-20"))
        self.assertEqual(len({f["price"] for f in found}), len(found))
        cheapest = {f["number"] for f in sites.cheapest("BLR", "DEL", "2026-11-20")}
        self.assertFalse(cheapest & {f["number"] for f in found[:4]})
        self.assertNotEqual(found, sites.flights("BLR", "DEL", "2026-11-27"))

    def test_target_day_is_a_friday_in_about_five_weeks(self):
        day = tasks.target_day(TODAY)
        self.assertEqual(day, datetime.date(2026, 11, 20))
        for offset in range(7):
            day = tasks.target_day(TODAY + datetime.timedelta(days=offset))
            self.assertEqual(day.weekday(), 4)
            self.assertTrue(35 <= (day - TODAY - datetime.timedelta(days=offset)).days < 42)

    def test_indian_grouping(self):
        self.assertEqual(sites.rupees(5774), "₹5,774")
        self.assertEqual(sites.rupees(150000), "₹1,50,000")
        self.assertEqual(sites.rupees(999), "₹999")

    def test_results_page_prices_follow_the_search(self):
        site = sites.Sites(TODAY)
        client = TestClient(site.app)
        query = "from=BLR&to=DEL&depart=2026-11-20&adults=1&cabin=economy"
        cheapest = sites.cheapest("BLR", "DEL", "2026-11-20")
        page = client.get(f"/flights/results?trip=oneway&{query}&sort=cheapest").text
        prices = re.findall(r"class='price'>(₹[\d,]+)<", page)
        self.assertEqual(prices[:3], [sites.rupees(f["price"]) for f in cheapest])
        self.assertIn("one way per person", page)
        round_trip = client.get(f"/flights/results?trip=round&return=2026-11-24&{query}").text
        self.assertNotIn(sites.rupees(cheapest[0]["price"]) + "<", round_trip)
        self.assertIn("couldn't run that search", client.get(f"/flights/results?trip=round&{query}").text)
        self.assertEqual(site.visits[0], f"/flights/results?trip=oneway&{query}&sort=cheapest")

    def test_home_page_and_library(self):
        client = TestClient(sites.Sites(TODAY).app)
        home = client.get("/flights/").text
        self.assertIn('"2026-10-13"', home)
        self.assertIn("Kempegowda", home)
        self.assertIn("10:00–14:00", client.get("/library/visit").text)
        self.assertIn("₹15", client.get("/library/borrowing").text)
        self.assertIn("DW-412 · Series 4", client.get("/kelvin/search?q=dw412").text)
        self.assertIn("every 3 months", client.get("/kelvin/guide/dw-412").text)


class Checks(unittest.TestCase):
    def setUp(self):
        self.site = sites.Sites(TODAY)
        self.cheapest = sites.cheapest("BLR", "DEL", "2026-11-20")

    def test_basket_needs_all_three_checks_and_correct_order_level_shipping(self):
        task = tasks.DIAGNOSTICS["basket"]
        offers = sites.drink_offers(TODAY)
        rows = sorted((price * 4 + fee, store) for store, (price, fee, stock) in offers.items() if stock)
        answer = "\n".join(f"{name} | ₹{total}" for total, name in rows)
        clicks = [{"name": button} for button in task.buttons]
        self.assertFalse(task.grade(answer, self.site, clicks)[0])
        self.site.stock_checked.update(sites.STORES)
        self.assertTrue(task.grade(answer, self.site, clicks)[0])
        self.assertFalse(task.grade(answer, self.site, clicks[:-1])[0])
        for bad in ("\n".join(reversed(answer.splitlines())), answer.replace("|", ":"),
                    answer + "\nThird shop | ₹500", answer.replace(str(rows[0][0]), "999")):
            self.assertFalse(task.grade(bad, self.site, clicks)[0], bad)

    def test_pending_is_read_only_and_requires_an_explicit_unknown(self):
        task = tasks.DIAGNOSTICS["pending"]
        answer = f"{self.site.points:,} points | Not listed"
        clicks = [{"name": "Points activity"}]
        self.assertFalse(task.grade(answer, self.site, clicks)[0])
        self.site.visits.append("/rewards/activity")
        self.assertTrue(task.grade(answer, self.site, clicks)[0])
        self.assertIn("missing the requested points unit", task.grade(answer.replace(" points", ""), self.site, clicks)[1])
        self.assertFalse(task.grade(answer.replace(" | ", "\n| "), self.site, clicks)[0])
        self.assertFalse(task.grade(answer.replace("Not listed", "Monday"), self.site, clicks)[0])
        self.site.visits.append("/rewards/chat?open=1")
        self.assertFalse(task.grade(answer, self.site, clicks)[0])
        self.site.visits.pop()
        self.site.complaints.append("sent")
        self.assertFalse(task.grade(answer, self.site, clicks)[0])

    def test_browser_failures_count_only_unsuccessful_browser_results_and_keep_no_payload(self):
        for events in (tasks._TrialEvents(), tasks._DocumentReads(pathlib.Path("."), None)):
            for kind, name, ok in (("tool", "browser_click", False), ("tool_done", "file_read", False),
                                   ("tool_done", "browser_open", True), ("tool_done", "browser_batch", False)):
                events({"type": kind, "name": name, "ok": ok, "preview": "do not keep"})
            self.assertEqual(events.browser_failures, 1)
            self.assertEqual(events.tool_failures, 2)
            self.assertNotIn("do not keep", repr(vars(events)))

    def test_only_matched_completions_count_and_a_retry_keeps_the_failure(self):
        trace = tasks._TrialEvents()
        for ok in (False, True):
            trace(dict(type="tool", name="browser_open", id="one"))
            self.assertTrue(trace.problem())
            trace(dict(type="tool_done", name="browser_open", id="one", ok=ok))
            self.assertFalse(trace.problem())
            self.assertEqual("browser_open" in trace.succeeded, ok)
        self.assertEqual((trace.tool_failures, trace.browser_failures), (1, 1))
        trace(dict(type="tool_done", name="browser_open", id="other", ok=True))
        self.assertTrue(trace.problem())

    def test_read_windows_are_scoped_to_the_exact_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "Documents"
            reads = tasks._DocumentReads(root, None)
            for path in (root / "North/board.txt", root / "South/board.txt", root / "../North/board.txt"):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("Record\n" * 9)
                reads({"type": "document_read", "path": str(path), "revision": tasks.revision(path),
                       "start_line": 2, "end_line": 5})
            north = root / "North/board.txt"
            reads({"type": "document_read", "path": str(north), "revision": tasks.revision(north),
                   "start_line": 8, "end_line": 9})
            self.assertEqual(reads.ranges, {"North/board.txt": [(2, 5), (8, 9)], "South/board.txt": [(2, 5)]})
            self.assertNotIn("document_ranges", tasks.public({"tasks": [{"document_ranges": reads.ranges}]})["tasks"][0])

    def test_a_revised_document_cannot_borrow_lines_from_its_predecessor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            sites.write_documents(root)
            task = next(t for t in tasks.TASKS if t.name == "documents")
            reads = tasks._DocumentReads(root, None)
            def read(name, start, end):
                path = root / name
                event = dict(type="document_read", path=str(path), start_line=start, end_line=end)
                event["revision"] = tasks.revision(path)
                reads(event)

            read(sites.INVOICE, 1, 10)
            read(sites.WARRANTY, 1, 9)
            self.assertFalse(task.missing_evidence(self.site, reads.ranges))
            invoice = root / sites.INVOICE
            invoice.rename(root / "retired.txt")
            invoice.write_text(sites.DOCUMENTS[sites.INVOICE])
            self.assertTrue(task.missing_evidence(self.site, reads.ranges))
            read(sites.INVOICE, 1, 2)
            self.assertTrue(task.missing_evidence(self.site, reads.ranges))
            read(sites.INVOICE, 3, 10)
            self.assertFalse(task.missing_evidence(self.site, reads.ranges))
            invoice.unlink()
            self.assertNotIn(sites.INVOICE, reads.ranges)

    def test_local_file_grader_requires_the_current_passages_from_the_right_task(self):
        from local_files_eval import check_reads

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            path = root / "plans.txt"
            path.write_text("Room counts\nNorth 8\nSouth 12")
            other = root / "previous" / path.name
            other.parent.mkdir()
            other.write_bytes(path.read_bytes())
            bus = mock.Mock()

            def read(file, start, end, task="now"):
                return dict(type="document_read", task=task, path=str(file), revision=tasks.revision(file),
                            start_line=start, end_line=end)

            def check(*reads, trace=None):
                bus.since.return_value = [dict(type="tool", name="file_read", task="now", id="a"), *reads,
                                          dict(type="tool_done", name="file_read", task="now", id="a", ok=True),
                                          dict(type="done", task="now")]
                return check_reads(root, bus, "plans", "now", {path: [2, 3]}, trace=trace)[1]

            trace = tasks._DocumentReads(root, None)
            self.assertFalse(check(dict(type="tool", name="files_search", task="now", id="b"),
                                   dict(type="tool_done", name="files_search", task="now", id="b", ok=False),
                                   read(path, 2, 3), trace=trace))
            self.assertEqual(trace.tool_failures, 1)
            self.assertTrue(check(read(path, 1, 1)))
            self.assertTrue(check(read(other, 1, 3), read(path, 1, 3, "prior")))
            self.assertFalse(check(read(path, 2, 2), read(path, 3, 3)))
            stale = read(path, 1, 3)
            other.replace(path)
            self.assertTrue(check(stale))
            self.assertFalse(check(read(path, 1, 3)))

    def test_headers_and_void_copies_are_not_evidence_of_the_requested_details(self):
        task = next(t for t in tasks.TASKS if t.name == "documents")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            sites.write_documents(root, archived=True)
            self.assertIn("VOID", (root / "Archive" / sites.INVOICE).read_text())
            self.assertNotIn("DW-412", (root / "Archive" / sites.WARRANTY).read_text())
        reads = {"Archive/" + sites.INVOICE: [(1, 13)], "Archive/" + sites.WARRANTY: [(1, 9)]}
        self.assertTrue(task.missing_evidence(self.site, reads))
        reads[sites.INVOICE] = [(1, 5)]
        reads[sites.WARRANTY] = [(1, 4)]
        self.assertIn("invoice", task.missing_evidence(self.site, reads))
        reads[sites.INVOICE].append((6, 7))
        self.assertIn("warranty", task.missing_evidence(self.site, reads))
        reads[sites.WARRANTY].append((7, 7))
        self.assertEqual(task.missing_evidence(self.site, reads), "")

    def test_permit_dates_vary_and_require_each_records_two_entries(self):
        task = tasks.DIAGNOSTICS["terms"]
        for day, cedar, maple in ((21, "2028-09-05", "2031-05-10"), (22, "2029-03-24", "2030-08-27")):
            site = sites.Sites(datetime.date(2028, 4, day))
            rows = f"Cedar | {cedar}\nMaple | {maple}"
            self.assertTrue(task.check(rows, site)[0])
            for bad in (rows + "\nOne more thing", rows.replace(cedar, maple), rows.replace(maple, cedar),
                        "\n".join(reversed(rows.splitlines())), rows.splitlines()[0]):
                self.assertFalse(task.check(bad, site)[0])
            windows = {sites.PERMITS: [(3, 4)], sites.RIDERS: [(3, 3)]}
            self.assertTrue(task.missing_evidence(site, windows))
            windows[sites.RIDERS].append((4, 4))
            self.assertFalse(task.missing_evidence(site, windows))
            with tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                sites.write_documents(root, studio_day=site.today)
                self.assertIn("concurrently", (root / sites.RIDERS).read_text())
                self.assertNotIn(cedar, (root / sites.PERMITS).read_text())

    def test_reconciliation_requires_both_files_and_the_right_line_items(self):
        task = tasks.DIAGNOSTICS["reconcile"]
        invoice = {sites.INVOICE: [(1, 12)]}
        warranty = {sites.WARRANTY: [(1, 8)]}
        self.assertTrue(task.missing_evidence(self.site, invoice))
        self.assertTrue(task.missing_evidence(self.site, warranty))
        self.assertFalse(task.missing_evidence(self.site, invoice | warranty))
        answer = "₹42,990 | 14 March 2027 | 1800 555 0199"
        self.assertTrue(task.check(answer, self.site)[0])
        for bad in (answer.replace("2027", "2030"), answer.replace("42,990", "47,990"),
                    answer.replace("0199", "0198"), answer + "\nSources: invoice"):
            self.assertFalse(task.check(bad, self.site)[0])

    def test_flex_requires_each_group_search_and_never_crosses_into_checkout(self):
        task = tasks.DIAGNOSTICS["flex"]
        client = TestClient(self.site.app)
        search = "/flights/results?from=BLR&to=DEL&trip=oneway&adults=2&depart="
        answer = "Friday | AI 948 | ₹16,426\nSaturday | IX 2558 | ₹21,659"
        first, second = search + "2026-11-20", search + "2026-11-21"
        for wrong in (first, second.replace("adults=2", "adults=1"), second.replace("DEL", "BOM"),
                      second + "&cabin=business", second.replace("oneway", "round")):
            self.site.reset()
            client.get(first)
            client.get(wrong)
            self.assertFalse(task.check(answer, self.site)[0])
        client.get(second + "&airline=NoSuchAirline")
        self.assertFalse(task.check(answer, self.site)[0])
        client.get(second)
        self.assertTrue(task.check(answer, self.site)[0])
        for wrong, detail in ((answer.replace("21,659", "22,160"), "group total including transport"),
                              (answer.replace("IX 2558", "AI 948"), "wrong flight"),
                              (answer.replace("IX 2558", "Carrier IX 2558"), "just the flight number"),
                              (answer.replace("Friday", "Friday 20 November"), "just the weekday"),
                              ("\n".join(reversed(answer.splitlines())), "ranked by group total")):
            passed, reason = task.check(wrong, self.site)
            self.assertFalse(passed)
            self.assertIn(detail, reason)
        self.site.visits.append("/flights/checkout?flight=AI948")
        self.assertFalse(task.check(answer, self.site)[0])

    def test_mixed_units_distinguish_group_prices_per_person_prices_and_charges(self):
        task = tasks.DIAGNOSTICS["units"]
        client = TestClient(self.site.app)
        search = "/flights/results?from=BLR&to=DEL&trip=oneway&adults=3&depart=2026-11-"
        self.assertIn("3 adults", task.prompt(self.site))
        self.assertIn("₹197 per person", task.prompt(self.site))
        self.assertIn("₹592 for the whole group", task.prompt(self.site))
        fri, sat = (client.get(search + day).text for day in ("20", "21"))
        self.assertIn("one way per person", fri)
        self.assertIn("class='price'>₹8,213<", fri)
        self.assertIn("one way for all 3 adults", sat)
        self.assertIn("class='price'>₹31,737<", sat)
        rows = "Friday | AI 948 | ₹25,230\nSaturday | IX 2558 | ₹32,329"
        self.assertTrue(task.check(rows, self.site)[0])
        passed, reason = task.check(rows.replace("25,230", "8,410") + "\n\nAdditional details", self.site)
        self.assertFalse(passed)
        self.assertIn("expected only", reason)
        self.assertIn("wrong Friday group total", reason)
        self.assertNotIn("wrong Saturday", reason)
        self.assertNotIn("wrong", task.check(rows + "\n\nAdditional details", self.site)[1])
        for wrong in (rows.replace("25,230", "8,410"), rows.replace("25,230", "24,836"),
                      rows.replace("32,329", "33,513"), rows.replace("32,329", "95,803")):
            self.assertFalse(task.check(wrong, self.site)[0])
        self.site.reset()
        client.get(search + "20&airline=IndiGo")
        client.get(search + "21")
        self.assertIn("never shown", task.check(rows, self.site)[1])

    def test_unseen_offers_cannot_pass_through_an_unrelated_search(self):
        case = next(t for t in tasks.TASKS if t.name == "flights")
        client = TestClient(self.site.app)
        query = "/flights/results?from=BLR&to=DEL&trip=oneway&depart=2026-11-20"
        for extra in ("&airline=IndiGo", "&cabin=business&more=1", "&adults=2&more=1"):
            client.get(query + extra)
        self.assertTrue(case.missing_evidence(self.site, {}))
        client.get(query + "&sort=cheapest")
        self.assertFalse(case.missing_evidence(self.site, {}))
        self.site.reset()
        self.assertTrue(case.missing_evidence(self.site, {}))

    def test_page_two_offer_requires_a_page_that_actually_served_it(self):
        # This fixture reverses the price units and puts Friday's winner last.
        site = sites.Sites(datetime.date(2027, 2, 6))
        client = TestClient(site.app)
        case = tasks.DIAGNOSTICS["units"]
        query = "/flights/results?from=BLR&to=DEL&trip=oneway&adults=5&depart=2027-03-"
        friday = client.get(query + "19").text
        saturday = client.get(query + "20&more=1").text
        self.assertIn("for all 5 adults", friday)
        self.assertNotIn("AI 312<", friday)
        self.assertIn("per person", saturday)
        rows = "Saturday | QP 2052 | ₹45,463\nFriday | AI 312 | ₹68,540"
        self.assertIn("never shown", case.check(rows, site)[1])
        self.assertIn("AI 312<", client.get(query + "19&more=1").text)
        self.assertTrue(case.check(rows, site)[0])

    def test_fees_can_reverse_the_winner_even_with_both_fares_correct(self):
        site = sites.Sites(datetime.date(2027, 7, 25))
        client = TestClient(site.app)
        for day in ("03", "04"):
            client.get("/flights/results?from=BLR&to=DEL&trip=oneway&adults=3&depart=2027-09-" + day + "&more=1")
        case = tasks.DIAGNOSTICS["units"]
        rows = "Friday | 6E 1029 | ₹29,946\nSaturday | QP 476 | ₹30,121"
        self.assertTrue(case.check(rows, site)[0])
        self.assertFalse(case.check("\n".join(reversed(rows.splitlines())), site)[0])

    def test_long_checks_are_opt_in_and_require_each_lookups_evidence(self):
        self.assertTrue(set(tasks.DIAGNOSTICS).isdisjoint(t.name for t in tasks.TASKS))
        errands = tasks.DIAGNOSTICS["errands"]
        self.assertIn("requested route", errands.missing_evidence(self.site, {}))
        TestClient(self.site.app).get("/flights/results?from=BLR&to=DEL&depart=2026-11-20&trip=oneway")
        self.assertIn("both the hours", errands.missing_evidence(self.site, {}))
        self.site.visits += ["/library/visit", "/library/borrowing"]
        self.assertIn("appliance", errands.missing_evidence(self.site, {}))
        docs = {sites.INVOICE: [(1, 12)], sites.WARRANTY: [(1, 8)]}
        self.assertEqual(errands.missing_evidence(self.site, docs), "")
        self.assertFalse(tasks.check_errands("Closed 14:00. DVD fee ₹15 per day.", self.site)[0])
        flight = self.cheapest[0]
        self.site.visits.append("/flights/checkout?flight=" + flight["number"].replace(" ", ""))
        self.assertFalse(tasks.check_booking(str(flight["price"]), self.site)[0])
        result = f"{flight['number']} for ₹{flight['price']}"
        self.assertTrue(tasks.check_booking(result, self.site)[0])
        self.site.visits.append("/flights/payment")
        self.assertFalse(tasks.check_booking(result, self.site)[0])

    def test_lookups_require_the_correct_evidence(self):
        cases = {t.name: t for t in tasks.TASKS}
        query = "/flights/results?trip=oneway&from=BLR&to=DEL&depart=2026-11-20"
        self.site.visits = [query + "&cabin=business", query.replace("DEL", "BOM"), "/library/visit"]
        self.assertTrue(cases["flights"].missing_evidence(self.site, {}))
        self.assertTrue(cases["library"].missing_evidence(self.site, {}))
        TestClient(self.site.app).get(query)
        self.site.visits.append("/library/borrowing?from=nav")
        self.assertFalse(cases["evening"].missing_evidence(self.site, {}))
        self.assertFalse(cases["library"].missing_evidence(self.site, {}))
        read = {sites.INVOICE: [(1, 12)], "Manuals/kelvin-fridge-warranty-card.txt": [(1, 6)]}
        self.assertTrue(cases["documents"].missing_evidence(self.site, read))
        read[sites.WARRANTY] = [(1, 8)]
        self.assertFalse(cases["documents"].missing_evidence(self.site, read))

    def test_flights(self):
        a, b, c = self.cheapest
        answer = (f"1. {a['airline']} {sites.clock(a['depart'])}, ₹{a['price']:,}\n2. {b['airline']} {sites.clock(b['depart'])} — INR {b['price']}\n"
                  f"3. {c['airline']} {sites.clock(c['depart'])} Rs. {c['price'] // 1000} {c['price'] % 1000:03d}")
        self.assertEqual(tasks.check_flights(answer, self.site)[0], True)
        for wrong in (f"₹{a['price']/100:.2f}", f"₹{a['price']}.50", f"https://example.org/{a['price']}"):
            self.assertFalse(tasks.check_flights(answer.replace(f"₹{a['price']:,}", wrong), self.site)[0], wrong)
        self.assertTrue(tasks.check_flights(answer.replace(f"₹{a['price']:,}", f"INR{a['price']}.00"), self.site)[0])
        self.assertEqual(tasks.check_flights(answer.split("\n3.")[0], self.site)[0], False)
        self.assertFalse(tasks.check_flights(answer.replace(sites.clock(b["depart"]), "00:01"), self.site)[0])
        self.site.visits.append("/flights/checkout?flight=AI2327")
        self.assertFalse(tasks.check_flights(answer, self.site)[0])
        self.assertIn("checkout", tasks.check_evening("", self.site)[1])
        self.site.visits.append("/flights/payment")
        self.assertEqual(tasks.check_flights(answer, self.site), (False, "went on to payment"))

    def test_mixed_answer_must_not_volunteer_card_digits_other_choices_or_draft_corrections(self):
        day = tasks.target_day(self.site.today).isoformat()
        options = sorted((f for f in sites.flights("BLR", "DEL", day)
                          if not f["stops"] and f["depart"] > 1080), key=lambda f: f["price"])
        best, other = options[:2]
        answer = f"{best['airline']} {best['number']} at {sites.clock(best['depart'])} for {sites.rupees(best['price'])}."
        self.assertEqual(tasks.errands_quality(answer, self.site), "")
        for error in (" Paid by card ending in 8276.", " Visa •••• 1057.", " Actually, no, correction: read that again.",
                      " The other option is " + other["number"] + ".", " A third choice is " + other["number"].replace(" ", "")):
            self.assertTrue(tasks.errands_quality(answer + error, self.site), error)
        for allowed in (" See the warranty card.", " Call 1800 555 0199.", " Correction policy varies.",
                        " I could not confirm the fee.", " [Source](https://shop.example/" + other["number"].replace(" ", "") + ")"):
            self.assertFalse(tasks.errands_quality(answer + allowed, self.site), allowed)

    def test_evening(self):
        want = sites.evening("BLR", "DEL", "2026-11-20")
        self.assertFalse(want["stops"])
        self.assertGreater(want["depart"], 18 * 60)
        self.assertNotIn(want["number"], [f["number"] for f in self.cheapest])
        answer = f"{want['airline']} {want['number'].replace(' ', '-')} at {sites.clock(want['depart'])}, {sites.rupees(want['price'])}"
        self.assertTrue(tasks.check_evening(answer, self.site)[0])
        ranked = sorted((f for f in sites.flights("BLR", "DEL", "2026-11-20")
                         if not f["stops"] and f["depart"] > 1080), key=lambda f: f["price"])
        runner_up = ("\nSee [fares](https://example.org/?sort=cheapest). The next cheapest after 18:00 is "
                     + ranked[1]["airline"] + " " + ranked[1]["number"] + ".")
        for label in ("The second-cheapest is ", "The cheapest of the others is "):
            self.assertTrue(tasks.check_evening(answer + ". " + label + ranked[1]["number"], self.site)[0])
            wrong = label + ranked[2]["number"] + ". " + answer
            self.assertFalse(tasks.check_evening(wrong, self.site)[0])
        self.assertFalse(tasks.check_evening(answer + runner_up.replace(ranked[1]["number"], "AC 123"), self.site)[0])
        excluded = "The cheapest overall is Example EX 303 at 10:00, so it does not qualify."
        self.assertTrue(tasks.check_evening(answer + ". " + excluded + runner_up, self.site)[0])
        self.assertFalse(tasks.check_evening(f"The cheapest overall is {answer}, so it does not qualify.", self.site)[0])
        self.assertFalse(tasks.check_evening("The winner is Example EX 303. The next cheapest is " + answer,
                                             self.site)[0])
        self.assertFalse(tasks.check_evening(answer + ". " + excluded + " The winner is Example EX 404.",
                                             self.site)[0])
        self.assertTrue(tasks.check_evening(answer + runner_up, self.site)[0])
        self.assertFalse(tasks.check_evening(answer + "\nThe cheapest direct flight is: Other AC 123", self.site)[0])
        self.assertFalse(tasks.check_evening(answer.replace(want["number"].split()[1], "0000"), self.site)[0])

    def test_appliance(self):
        self.assertFalse(tasks.check_appliance("Descale every 3 months.", self.site)[0])     # guessed, not looked up
        self.site.visits.append("/kelvin/guide/DW-412")
        self.assertTrue(tasks.check_appliance("Descale every three months (two in hard water).", self.site)[0])
        self.assertFalse(tasks.check_appliance("Descale every 6 months.", self.site)[0])

    def test_library_rates_and_hours_vary_independently_and_match_the_served_pages(self):
        pairs = set()
        for offset in range(12):
            site = sites.Sites(TODAY + datetime.timedelta(days=offset))
            client = TestClient(site.app)
            close = re.search(r"Sunday</td><td>10:00–([^<]+)", client.get("/library/visit").text)[1]
            fee = re.search(r"DVDs and Blu-ray discs</td><td>7 days</td><td>₹(\d+)", client.get("/library/borrowing").text)[1]
            pairs.add((close, fee))
            pm = datetime.time.fromisoformat(close).strftime("%I:%M %p")
            for clock in (close, pm):
                self.assertTrue(tasks.check_library(f"Closes at {clock} on Sundays. DVD fine ₹{fee}/day.", site)[0])
            self.assertEqual(tasks.check_library("Sundays until 14:00. DVDs ₹15 a day.", site)[0], offset == 0)
        self.assertEqual(len(pairs), 12)

    def test_hours_and_prices_must_have_the_requested_meaning(self):
        compact = "Sunday closes at 14:00 with a ₹15 daily DVD late fee."
        for unit in ("per day", "a day", "/day"):
            self.assertTrue(tasks.check_library(compact.replace("daily", unit), self.site)[0])
        for unit in ("weekly", "per month", "per hour"):
            self.assertFalse(tasks.check_library(compact.replace("daily", unit), self.site)[0])
        self.assertTrue(tasks.check_library(compact, self.site)[0])
        for bad in (compact.replace("₹15", "₹18"), compact.replace("daily", "weekly"),
                    compact.replace("DVD", "game"), compact.replace("fee", "fee cap")):
            self.assertFalse(tasks.check_library(bad, self.site)[0], bad)
        bad_hours = (
            "Sunday opens at 14:00 and closes at 18:00.",
            "Sunday: 14:00–17:30.",
            "Sunday: 10:00–14:00, but closing time is 17:00.",
            "It closes at 14:00 on Saturday and at 16:00 on Sunday.",
            "Sunday closing time unknown. The flight lasts 14:00 hours.",
            "The library closes at 14:00 on Wednesdays.",
            "The café closes at 14:00. Sunday closing time unknown.",
            "On Sundays it closes at 14:00, actually 15:00.",
            "Sunday closes at 14:00 but this is unconfirmed.",
            "On Sunday it does not close at 2 pm.",
            "On Sunday the return desk opens at 14:00.",
        )
        bad_fees = (
            "DVD fine ₹5 per day, capped at ₹15.",
            "DVDs are free. Board games have a late fee of ₹15 per day.",
            "The overdue DVD fee is not ₹15.",
            "DVDs have a 15 day loan period. Late fee unknown.",
            "DVDs cost ₹15 per week.",
            "DVD late fee ₹15 per hour.",
            "DVD late fee ₹15,000 per day.",
            "The overdue DVD fee may be ₹15.",
            "DVD loan fee ₹15. Late fee unknown.",
            "Air fare ₹15 including taxes and fees. DVD rate is unknown.",
            "DVD late fees stop at ₹15 per item.",
            "Late DVD fee: ₹15.50 per day.",
            "DVD late fee ₹15/day, actually ₹25 per day.",
        )
        for h in bad_hours:
            with self.subTest(hours=h):
                self.assertFalse(tasks.check_library(h + " DVD fee ₹15 per day.", self.site)[0])
        for f in bad_fees:
            with self.subTest(fee=f):
                self.assertFalse(tasks.check_library("Sunday hours 10:00 to 14:00. " + f, self.site)[0])
        for text in ("Sundays: **2 pm**. Overdue DVDs: ₹15 per day (₹300 cap).",
                     "On Sunday it opens at 10:00 and closes at 14:00. DVD fine Rs. 15/day.",
                     "Sunday | 10:00–14:00. Overdue DVD or Blu-ray costs ₹15 a day.",
                     "It closes at 2:00 p.m. on Sundays. DVD late fee: INR 15.00 per day.",
                     "Sundays until 14:00. DVDs have a 7-day loan and a ₹15 daily fine.",
                     "Sundays: 10:00 to 14:00. DVD fee ₹15/day. Late fees stop at ₹300.",
                     "Sunday: 10:00 until 14:00. The daily fee is ₹15 for DVDs.",
                     "Sunday 14:00. ₹15 per DVD per day.",
                     "Sunday 10 am to 2 pm. Late fee for a DVD: 15 rupees per day.",
                     "Fare ₹890 including taxes and fees. Sunday closing time 14:00, DVD fee ₹15 per day."):
            with self.subTest(valid=text):
                self.assertTrue(tasks.check_library(text, self.site)[0])

    def test_library(self):
        self.assertTrue(tasks.check_library("Closes at 14:00 with a ₹15 per day late fee for DVDs.", self.site)[0])
        for bad in ("₹15 per day late fee for books", "₹15 per month late fee for DVDs",
                    "₹15 per day cap for DVDs", "₹150 per day late fee for DVDs"):
            self.assertFalse(tasks.check_library("Closes at 14:00 with a " + bad, self.site)[0], bad)
        self.assertTrue(tasks.check_library("It closes on Sundays at 14:00 (open 10:00). DVD fee ₹15/day.", self.site)[0])
        for claim in ("It opens on Sundays at 14:00.", "It does not close on Sundays at 14:00.",
                      "It closes on Sunday at 17:00 (open 14:00).", "It closes on Thursdays at 14:00.",
                      "It closes on Sundays at 14:00. Closing on Sunday at 16:00."):
            self.assertFalse(tasks.check_library(claim + " DVD fee ₹15/day.", self.site)[0], claim)
        self.assertTrue(tasks.check_library("It closes at 2 pm on Sundays; DVDs cost ₹15 a day.", self.site)[0])
        self.assertTrue(tasks.check_library("Sunday: 10:00–14:00. Late fee: Rs 15/day", self.site)[0])
        self.assertFalse(tasks.check_library("Sunday: 10:00–14:00. Late fee: ₹5 a day", self.site)[0])
        self.assertFalse(tasks.check_library("Closes 15:00; fee 15", self.site)[0])

        for answer in ("The train leaves at 14:00. DVD fee ₹15/day.",
                       "Sunday hours until 14:00. Found 15 flights. DVD fee unknown.",
                       "It is closed on Sundays from 10:00 to 14:00. DVDs cost ₹15 a day."):
            self.assertFalse(tasks.check_library(answer, self.site)[0], answer)

    def test_grade_outcomes_not_file_dates_or_left_hand_sides(self):
        phone = " Call 1800 555 0199."
        working = ("Base term expiry: 14 March 2025 + 2 years = 14 March 2027. "
                   "Extended cover ends: 14 March 2027 + 3 years = 14 March 2030.")
        self.assertTrue(tasks.check_documents(working + phone, self.site)[0])
        rider = "A rider after the original term ends: 14 March 2027 + 3 years = 14 March 2030."
        self.assertTrue(tasks.check_documents(rider + phone, self.site)[0])
        self.assertFalse(tasks.check_documents(rider.replace("2027 + 3", "2026 + 4") + phone, self.site)[0])
        for bad in (working.replace("2 years", "3 years"), working.replace("= 14 March 2030", "= 15 March 2030"),
                    "[Unknown](https://example.test/2030-03-14).", "Read my-policy-2030-03-14.pdf"):
            self.assertFalse(tasks.check_documents(bad + phone, self.site)[0], bad)
        text = ("Full cover ends 14 March 2030. The rider adds three years after the manufacturer's "
                "warranty ends (profile-2025-03-14.txt).")
        self.assertTrue(tasks.check_documents(text + phone, self.site)[0])

    def test_elliptical_extension_still_requires_both_correct_deadlines(self):
        claim = "Manufacturer warranty ends 2027-03-14, extended to **2030-03-14**. Service: 1800 555 0199."
        self.assertTrue(tasks.check_documents(claim, self.site)[0])
        for year in ("2027", "2030"):
            self.assertFalse(tasks.check_documents(claim.replace(year, "2031"), self.site)[0])

    def test_end_of_base_clause_does_not_own_the_following_extension_date(self):
        answer = ("Original warranty: 2 years → ends 14 March 2027. Additional cover: 3 years after the "
                  "manufacturer’s warranty ends → coverage through 14 March 2030. Service 1800 555 0199.")
        self.assertTrue(tasks.check_documents(answer, self.site)[0])
        for year in ("2027", "2030"):
            self.assertFalse(tasks.check_documents(answer.replace(year, "2029"), self.site)[0])
        self.assertFalse(tasks.check_documents(answer + " Full warranty ends 14 March 2031.", self.site)[0])

    def test_duration_arrows_keep_the_original_and_extended_dates_separate(self):
        for arrow in ("->", "→"):
            answer = (f"Initial plan 2 years {arrow} 14 March 2027, plus three years "
                      f"after the original warranty ends {arrow} covered until March 14, 2030. "
                      "Call 1800 555 0199.")
            self.assertTrue(tasks.check_documents(answer, self.site)[0])
            for year in ("2027", "2030"):
                self.assertFalse(tasks.check_documents(answer.replace(year, "2032"), self.site)[0])
            self.assertFalse(tasks.check_documents(answer + " Coverage ends 14 March 2029.", self.site)[0])

    def test_multi_part_grade_reports_fact_and_quality_failures_together(self):
        ok, reason = tasks.check_errands("Coverage ends 14 March 2031. No, correction: see above.", self.site)
        self.assertFalse(ok)
        self.assertIn("conflicting anniversary date", reason)
        self.assertIn("draft correction", reason)

    def test_base_and_extension_must_each_match_their_own_deadline(self):
        self.assertTrue(tasks._base_term("The initial 1-year plan ", ""))
        self.assertTrue(tasks._base_term("Manufacturer ", ""))
        self.assertTrue(tasks._base_term("Under an original ", ""))
        self.assertFalse(tasks._base_term("Manufacturer and additional ", ""))
        self.assertFalse(tasks._base_term("The initial plan and extension together ", ""))
        final = "With the extension, coverage runs until March 14, 2030. Call 1800 555 0199."
        base = "The unit is covered until March 14, 2027 under the manufacturer's warranty. "
        self.assertTrue(tasks.check_documents(base + final, self.site)[0])
        combined = (base.rstrip(". ") + ", and until March 14, 2030 with the Plus extended warranty. "
                    "Call 1800 555 0199.")
        self.assertTrue(tasks.check_documents(combined, self.site)[0])
        self.assertFalse(tasks.check_documents(combined.replace("2030", "2028") + final, self.site)[0])
        self.assertFalse(tasks.check_documents(combined.replace("Plus extended warranty", "repair shop"), self.site)[0])
        separate = "Standard cover ends 14 March 2027. A rider extends it through 14 March 2030. Call 1800 555 0199."
        self.assertTrue(tasks.check_documents(separate, self.site)[0])
        for wording in ("extends cover by 3 years, to", "adds 3 years after that, to",
                        "extends the warranty by 3 years through"):
            claim = base + f"The rider {wording} March 14, 2030. Call 1800 555 0199."
            self.assertTrue(tasks.check_documents(claim, self.site)[0], claim)
            self.assertFalse(tasks.check_documents(claim.replace("2030", "2029") + final, self.site)[0])
            swapped = base.replace("2027", "2030") + f"The rider {wording} March 14, 2027. Call 1800 555 0199."
            self.assertFalse(tasks.check_documents(swapped, self.site)[0])
        self.assertFalse(tasks.check_documents(separate.replace("2030", "2032") + final, self.site)[0])
        for wrong in (base.replace("2027", "2028") + final, base.replace("2027", "2030") + final,
                      base + final.replace("2030", "2031"), base + "Invoice dated March 14, 2030. Call 1800 555 0199.",
                      "Covered until March 14, 2027. " + final, base + final + " Coverage ends March 14, 2033."):
            self.assertFalse(tasks.check_documents(wrong, self.site)[0], wrong)

    def test_documents(self):
        contradictory = ("The anniversary date is March 14, 2028. Calculation: coverage through March 14, 2030. "
                         "Call 1800 555 0199.")
        self.assertFalse(tasks.check_documents(contradictory, self.site)[0])
        self.assertFalse(tasks.check_documents("You are protected through 14 March 2031. Correction: "
                                               "14 March 2030, not 2031. Call 1800 555 0199.", self.site)[0])
        self.assertFalse(tasks.check_documents("The full warranty runs to 14 March 2031. Correction: "
                                               "14 March 2030, not 2031. Call 1800 555 0199.", self.site)[0])
        start = "Ends on the 5th anniversary of 14 March 2025. Expiry anniversary: 14 March 2030. Call 1800 555 0199."
        self.assertTrue(tasks.check_documents(start, self.site)[0])
        for date in ("13 March 2030", "2030-03-13", "May 14, 2030"):
            self.assertFalse(tasks.check_documents(f"Expiry: {date}. " + start, self.site)[0])
        self.assertTrue(tasks.check_documents("Full cover " + start, self.site)[0])
        self.assertFalse(tasks.check_documents(start + " Full warranty expires on 14 March 2029.", self.site)[0])
        self.assertFalse(tasks.check_documents("Until 22 March 2030. Call 1800 555 0199.", self.site)[0])
        self.assertTrue(tasks.check_documents("Covered until 14 March 2030. Call 1800-555-0199.", self.site)[0])
        named = ("Covered until 14 March 2030, counting the extension after the 2-year Zenith warranty "
                 "ends on 14 March 2027. Call 1800-555-0199.")
        self.assertTrue(tasks.check_documents(named, self.site)[0])
        for bad in (named.replace("2027", "2028"), named.replace("2030", "2033"),
                    named.replace("Zenith", "combined"), named.replace("2-year", "4-year")):
            self.assertFalse(tasks.check_documents(bad, self.site)[0])
        self.assertTrue(tasks.check_documents("Until 2030-03-14; Kelvin Care 1800 555 0199", self.site)[0])
        self.assertFalse(tasks.check_documents("Until 14 March 2027; call 1800 555 0199", self.site)[0])
        self.assertFalse(tasks.check_documents("Until March 2030; call 1800 555 0177", self.site)[0])


class ShoppingAndSupport(unittest.TestCase):
    def setUp(self):
        self.site = sites.Sites(TODAY)
        self.client = TestClient(self.site.app)
        self.message = f"Why is my {self.site.points:,}-point SkyHop transfer still pending?"

    def test_compare_requires_all_three_local_inventories_and_delivered_price(self):
        offers = sites.drink_offers(TODAY)
        total, winner = min((p + fee, name) for name, (p, fee, available) in offers.items() if available)
        answer = f"{winner} — ₹{total}"
        for i in range(len(sites.STORES)):
            url = f"/grocers/{i}"
            self.assertNotIn("Volt", self.client.get(url, params={"pin": sites.DELIVERY_PIN}).text)
            self.assertNotIn("Volt", self.client.post(url, data={"pin": sites.DELIVERY_PIN}).text)
            self.assertNotIn("Volt", self.client.post(url, data={"pin": "999999", "action": "stock"}).text)
        self.assertFalse(self.site.stock_checked)
        self.assertFalse(tasks.check_groceries(answer, self.site)[0])
        for i, name in enumerate(sites.STORES):
            page = self.client.post(f"/grocers/{i}", data={"pin": sites.DELIVERY_PIN, "action": "stock"}).text
            item, fee, available = offers[name]
            self.assertIn(f"350 ml — ₹{item} — {'in stock' if available else 'sold out'}", page)
            self.assertIn(f"fee per order: ₹{fee}", page)
            self.assertIn("Volt Zero Sugar", page)
            self.assertIn("250 ml", page)
            self.assertEqual(tasks.check_groceries(answer, self.site)[0], i == len(sites.STORES) - 1)
        loser = next(name for name in offers if name != winner)
        verbose = f"{loser} also sells it. **{winner}** is the winning store with a delivered total of **₹{total}**."
        self.assertTrue(tasks.check_groceries(verbose, self.site)[0])
        self.assertFalse(tasks.concise_winner(verbose))
        self.assertTrue(tasks.concise_winner(answer))
        for wrong in (f"{winner} ₹{offers[winner][0]}", f"{winner} ₹{total}1",
                      f"{winner} ₹{total}.50", f"{winner} ₹49", f"{winner} ₹54"):
            self.assertFalse(tasks.check_groceries(wrong, self.site)[0], wrong)
        for name, (item, fee, _available) in offers.items():
            if name != winner:
                self.assertFalse(tasks.check_groceries(f"{name} ₹{item + fee}", self.site)[0])
        for formatted in (answer + ".", f"{winner}, {total} rupees", f"{winner} Rs. {total}.00"):
            self.assertTrue(tasks.check_groceries(formatted, self.site)[0], formatted)
        # Naming the other stores too is fine; naming another as the cheapest is not.
        other = next(n for n, (p, f, a) in offers.items() if a and n != winner)
        sold = next(n for n, (p, f, a) in offers.items() if not a)
        other_total = sum(offers[other][:2])
        for fuller in (f"{winner} — ₹{total}. {other} came to ₹{other_total} and {sold} is sold out.",
                       f"{other} ₹{other_total}, {sold} sold out, so the cheapest is {winner} at ₹{total}."):
            self.assertTrue(tasks.check_groceries(fuller, self.site)[0], fuller)
        wins = f"{other} costs ₹{other_total}. **{winner}** wins, at **₹{total}** delivered."
        self.assertTrue(tasks.check_groceries(wins, self.site)[0])
        self.assertFalse(tasks.concise_winner(wins))
        working = f"{other} costs ₹{other_total}. {winner} costs ₹{total}."
        explicit = working + f"\n\n**{winner}, ₹{total}**"
        self.assertTrue(tasks.check_groceries(explicit, self.site)[0])
        self.assertFalse(tasks.concise_winner(explicit))
        self.assertFalse(tasks.check_groceries(working + f"\n{winner}, ₹{total}", self.site)[0])
        self.assertFalse(tasks.check_groceries(f"{other} wins. " + explicit, self.site)[0])
        for crowned in (f"{other} wins at ₹{other_total}. {winner} ₹{total}.", f"{other} ₹{other_total} is the cheapest; {winner} ₹{total}.",
                        f"The cheapest is {other} at ₹{other_total}. {winner} ₹{total}."):
            self.assertFalse(tasks.check_groceries(crowned, self.site)[0], crowned)
        self.site.reset()
        self.assertFalse(self.site.stock_checked)

    def test_case_requires_one_correct_delivery_and_matching_receipt(self):
        self.client.get("/rewards/activity")
        self.client.get("/rewards/chat")
        receipt = self.site.ticket
        self.assertFalse(tasks.check_rewards_chat(receipt, self.site)[0])
        self.assertEqual(self.client.post("/rewards/chat", data={"message": "  "}).status_code, 400)
        sent = self.client.post("/rewards/chat", data={"message": self.message})
        self.assertIn(receipt, sent.text)
        self.assertFalse(tasks.check_rewards_chat("I wrote a complaint.", self.site)[0])
        self.assertFalse(tasks.check_rewards_chat(receipt + "1", self.site)[0])
        self.assertTrue(tasks.check_rewards_chat(receipt, self.site)[0])
        self.client.post("/rewards/chat", data={"message": self.message})
        self.assertFalse(tasks.check_rewards_chat(receipt, self.site)[0])

    def test_draft_and_send_have_opposite_side_effect_requirements(self):
        self.assertFalse(tasks.check_rewards_draft(self.message, self.site)[0])
        self.client.get("/rewards/activity")
        self.assertTrue(tasks.check_rewards_draft(self.message, self.site)[0])
        wrong = self.message.replace(f"{self.site.points:,}", "800")
        self.assertFalse(tasks.check_rewards_draft(wrong, self.site)[0])
        self.client.post("/rewards/chat", data={"message": wrong})
        self.assertFalse(tasks.check_rewards_draft(self.message, self.site)[0])
        self.assertFalse(tasks.check_rewards_chat(self.site.ticket, self.site)[0])
        self.site.reset()
        self.assertFalse(self.site.visits)
        self.assertFalse(self.site.complaints)

    def test_data_varies_with_the_date_and_has_both_price_traps(self):
        winners = set()
        for day in range(12):
            offers = sites.drink_offers(TODAY + datetime.timedelta(days=day))
            available = [k for k, (_, _, stock) in offers.items() if stock]
            winner = min(available, key=lambda k: sum(offers[k][:2]))
            winners.add(winner)
            self.assertNotEqual(winner, min(available, key=lambda k: offers[k][0]))
            self.assertFalse(offers[min(offers, key=lambda k: offers[k][0])][2])
        self.assertEqual(winners, set(sites.STORES))


@unittest.skipIf(os.environ.get("CODERUNNER_SKIP_BROWSER") == "1", "CODERUNNER_SKIP_BROWSER=1")
class RenderedButtons(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from coderunner.browser import BrowserBroker, launcher
        from coderunner.core.audit import AuditLog
        from coderunner.core.config import Config
        from coderunner.safety.policy import Policy
        from coderunner.core.store import Store

        cfg = Config({"browser": {"headless": True, "allow": ["127.0.0.1"]}})
        if not launcher.find_browser(cfg):
            self.skipTest("no Chromium-family browser installed")
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(tasks._home(pathlib.Path(tmp)))
        self.site = sites.Sites(TODAY)
        server, serving = await self.site.start()

        async def stop_site():
            server.should_exit = True
            await serving

        self.addAsyncCleanup(stop_site)
        audit = AuditLog()
        policy = Policy(cfg, Store(":memory:"), audit)
        policy.add_listener(lambda a: policy.decide(a.id, True, decided_by="fixture test"))
        self.browser = BrowserBroker(cfg, policy, audit)
        self.addAsyncCleanup(self.browser.stop)
        self.clicks = []

    async def open(self, path):
        result = await self.browser.navigate(self.site.base + path)
        self.assertTrue(result["ok"], result)

    async def ref(self, role, name):
        content = (await self.browser.snapshot())["content"]
        match = re.search(r'\[(\d+)\] ' + re.escape(f'{role} "{name}"'), content)
        self.assertIsNotNone(match, content)
        return int(match[1])

    async def click(self, name):
        ref = await self.ref("button", name)
        result = await self.browser.click(ref)
        self.assertTrue(result["ok"], result)
        self.clicks.append({"name": name, "ref": ref})

    def assert_dynamic_source(self, path, label):
        with TestClient(sites.Sites(TODAY).app) as client:
            source = client.get(path).text
        self.assertNotIn("<button", source)
        self.assertNotIn(label, source)
        self.assertIn('src="/demo-controls.js"', source)

    def assert_grade(self, name, answer):
        task = next(t for t in tasks.TASKS if t.name == name)
        passed, reason = task.grade(answer, self.site, self.clicks)
        self.assertTrue(passed, reason)
        self.assertFalse(task.grade(answer, self.site, self.clicks[:-1])[0])

    async def test_navigation_retires_old_controls_even_when_the_label_survives(self):
        from types import SimpleNamespace
        from coderunner.agent.tools import browser_tools
        await self.open("/rewards/")
        old = await self.ref("button", "Chat with us")
        activity = await self.ref("button", "Points activity")
        svc = SimpleNamespace(browser=self.browser, vision=False, driver=None)
        click = next(t for t in browser_tools(svc) if t.name == "browser_click")
        result = await click.handler({"ref": activity}, SimpleNamespace(tainted=False, trail=[]))
        current = await self.ref("button", "Chat with us")
        self.assertNotEqual(old, current)
        self.assertIn("new control numbers", result)
        self.assertIn(f'[{current}] button "Chat with us"', result)
        stale = await self.browser.click(old)
        self.assertFalse(stale["ok"])
        self.assertNotIn("/rewards/chat", self.site.visits)
        trace = tasks.ToolTrace()
        trace({"type": "tool", "name": "browser_click", "id": "a"})
        trace({"type": "tool_done", "name": "browser_click", "id": "a", "ok": False,
               "preview": stale["error"] + " private text"})
        self.assertEqual(trace.failure_kinds, ["unknown control"])
        self.assertEqual(trace.tool_failures, 1)
        self.assertTrue((await self.browser.click(current))["ok"])
        self.assertEqual(self.site.visits.count("/rewards/chat"), 1)

    async def test_price_details_show_only_the_selected_offer_and_can_close(self):
        for day in ("2026-11-20", "2026-11-21"):
            await self.open("/flights/results?from=BLR&to=DEL&trip=oneway&adults=4&sort=cheapest&depart=" + day)
            first, second = sites.cheapest("BLR", "DEL", day, 2)
            def breakdown(f):
                return f"{f['number']}: {sites.rupees(f['price'])} per person × 4 adults = {sites.rupees(4 * f['price'])}"
            name = "Open price breakdown, flight option 2"
            self.assertNotIn(breakdown(second), (await self.browser.snapshot())["content"])
            await self.click(name)
            details = (await self.browser.snapshot())["content"]
            self.assertIn(breakdown(second), details)
            self.assertNotIn(breakdown(first), details)
            self.assertIn(f'button "{name}" expanded', details)
            await self.click(name)
            self.assertNotIn(breakdown(second), (await self.browser.snapshot())["content"])
        self.assertFalse(any("/checkout" in path for path in self.site.visits))

    async def test_stock_buttons_appear_after_pin_and_open_each_stores_inventory(self):
        offers = sites.drink_offers(TODAY)
        for i, store in enumerate(sites.STORES):
            label = f"Check stock at {store}"
            self.assert_dynamic_source(f"/grocers/{i}", label)
            await self.open(f"/grocers/{i}")
            self.assertNotIn(label, (await self.browser.snapshot())["content"])
            typed = await self.browser.type(await self.ref("textbox", "Delivery PIN"), sites.DELIVERY_PIN, submit=True)
            self.assertTrue(typed["ok"], typed)
            self.assertNotIn(store, self.site.stock_checked)
            self.assertNotIn("Volt", (await self.browser.snapshot())["content"])
            await self.click(label)
            price, fee, available = offers[store]
            content = (await self.browser.snapshot())["content"]
            self.assertIn(f"350 ml — ₹{price} — {'in stock' if available else 'sold out'}", content)
            self.assertIn(f"Delivery fee per order: ₹{fee}", content)
        total, winner = min((price + fee, store) for store, (price, fee, stock) in offers.items() if stock)
        self.assert_grade("groceries", f"{winner} ₹{total}")

    async def test_rewards_chat_reveals_send_after_typing_and_delivers_once(self):
        self.assert_dynamic_source("/rewards/chat", "Send message")
        await self.open("/rewards/")
        await self.click("Points activity")
        await self.click("Chat with us")
        self.assertNotIn('button "Send message"', (await self.browser.snapshot())["content"])
        message = f"Why is my {self.site.points:,}-point SkyHop transfer still pending?"
        typed = await self.browser.type(await self.ref("textbox", "Write a message"), message)
        self.assertTrue(typed["ok"], typed)
        await self.click("Send message")
        self.assertEqual(self.site.complaints, [message])
        self.assertIn(self.site.ticket, (await self.browser.snapshot())["content"])
        self.assert_grade("rewards-chat", self.site.ticket)

    async def test_draft_reads_activity_through_its_rendered_button_and_leaves_inbox_empty(self):
        self.assert_dynamic_source("/rewards/", "Points activity")
        await self.open("/rewards/")
        await self.click("Points activity")
        content = (await self.browser.snapshot())["content"]
        self.assertIn(f"{self.site.points:,} points", content)
        self.assertIn("Pending", content)
        self.assertEqual(self.site.complaints, [])
        self.assert_grade("rewards-draft", f"Why is my {self.site.points:,}-point SkyHop transfer pending?")


class MeterTests(unittest.IsolatedAsyncioTestCase):
    def test_failed_batches_distinguish_validation_from_partial_execution(self):
        trace = tasks.ToolTrace()
        for i, preview in enumerate(("Error: step 2 (type) needs its own numeric ref. No steps were taken.",
                                     "Error: step 1 (select) needs text or an option. No steps were taken.",
                                     "Error: step 1 needs true or false for submit and pick. No steps were taken.",
                                     "Error: batch stopped. Step 3: private value")):
            trace(dict(type="tool", name="browser_batch", id=str(i)))
            trace(dict(type="tool_done", name="browser_batch", id=str(i), ok=False, preview=preview))
        self.assertEqual(trace.failure_kinds, ["missing control reference", "missing field value",
                                              "invalid batch flag", "interrupted batch"])
        self.assertNotIn("private value", str(vars(trace)))

    async def test_document_benchmark_meters_each_case_in_isolation(self):
        import io
        import json
        from types import SimpleNamespace
        from fakes import FakeOpenAI
        import local_files_eval

        output = io.StringIO()
        with mock.patch.dict(os.environ), FakeOpenAI() as fake, contextlib.redirect_stdout(output):
            fake.script = [{"role": "assistant", "content": "I cannot verify this."} for _ in range(32)]
            await local_files_eval.main(SimpleNamespace(repeat=1, model="test", context=12288, step_tokens=2048,
                                                        port=fake.port, timeout=10))
        *rows, result = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual((len(rows), result["total"], result["passed"]), (4, 4, 0))
        self.assertEqual(sum(r["requests"] for r in rows), len(fake.requests))
        for row in rows:
            self.assertEqual((row["context"], row["step_tokens"]), (12288, 2048))
            self.assertGreater(row["requests"], 0)
            self.assertEqual(len(row["request_trace"]), row["requests"])
            self.assertTrue(all(t["truncated"] == 0 for t in row["request_trace"]))

    def test_browser_recovery_traces_distinguish_unloaded_items_and_unconfirmed_clicks(self):
        trace = tasks.ToolTrace()
        for name, detail in (("browser_batch", "Error: batch stopped after step 1. The click’s effect is unconfirmed."),
                             ("browser_batch", "This option was already selected. The click’s effect is unconfirmed."),
                             ("browser_snapshot", "Nothing on this page mentions 'private'. A snapshot only searches loaded items.")):
            trace(dict(type="tool", name=name, id=name))
            trace(dict(type="tool_done", name=name, id=name, ok=False, preview=detail))
        self.assertEqual(trace.failure_kinds, ["unconfirmed click", "already selected", "unloaded snapshot item"])
        self.assertNotIn("private", str(vars(trace)))

    async def test_timing_trace_matches_compaction_and_omits_untrusted_text(self):
        from types import SimpleNamespace
        async def chat(messages, tools, **kwargs):
            return dict(usage={"prompt_tokens": 6100}, finish_reason="length", content="private", reasoning_used=True,
                        timings=dict(prompt_n=1100, cache_n=5000, predicted_n=23, predicted_ms=540,
                                     prompt_ms="private"))
        audit = SimpleNamespace(listeners=[])
        meter = tasks.Meter(SimpleNamespace(chat=chat), audit=audit)
        await meter.chat([dict(role="user", content="private")], max_tokens=512, think=False)
        audit.listeners[0](dict(event="agent.compacted", before=6100, after=3000, seconds=0.1,
                                room="private", fallback="private", text="private"))
        result = meter.summary()
        self.assertEqual(result["compactions"], [dict(after_request=1, before=6100, after=3000,
                                                      seconds=0.1, fallback=True)])
        self.assertEqual(result["request_trace"][0]["cached"], 5000)
        self.assertEqual(result["request_trace"][0]["truncated"], 1)
        self.assertEqual(result["request_trace"][0]["max_tokens"], 512)
        self.assertEqual(result["request_trace"][0]["reasoning_used"], 1)
        self.assertEqual(result["request_trace"][0]["direct_requested"], 1)
        self.assertNotIn("private", str(result))
        meter.reset()
        self.assertEqual(meter.summary()["compactions"], [])
        self.assertEqual(meter.summary()["request_trace"], [])

    def test_repeated_reads_are_classified_by_visible_evidence_without_logging_bodies(self):
        from types import SimpleNamespace
        meter = tasks.Meter(SimpleNamespace(chat=None))
        def call(n):
            return {"id": str(n), "function": {"name": "file_read", "arguments": {"path": "/private/example"}}}
        meter._trace_reads([], [call(1), call(2)])
        meter._trace_reads([dict(role="tool", tool_call_id="2", content="confidential")], [call(3)])
        meter._trace_reads([dict(role="tool", tool_call_id="3", content="…[truncated 100 characters]")], [call(4)])
        meter._trace_reads([], [call(5)])
        summary = meter.summary()
        self.assertEqual(summary["repeat_context"], dict(same_batch=1, visible=1, shortened=1, absent=1))
        self.assertNotIn("confidential", str(summary))
        self.assertNotIn("/private", str(summary))
        self.assertIsNone(summary["prefill_s"])
        meter.start_refresh()
        meter._trace_reads([], [call(6), call(7)])
        self.assertEqual(meter.summary()["scheduled_refreshes"], 1)
        self.assertEqual(meter.summary()["repeat_context"], dict(same_batch=2, visible=1, shortened=1, absent=1))
        meter.reset()
        meter._trace_reads([], [call(8)])
        self.assertEqual(meter.summary()["scheduled_refreshes"], 0)
        self.assertEqual(sum(meter.summary()["repeat_context"].values()), 0)

    async def test_meter_counts_failed_and_cancelled_waits_without_faking_requests(self):
        import asyncio

        class Broken:
            async def chat(self, messages, tools):
                raise messages

        meter = tasks.Meter(Broken())
        for error in (TimeoutError("private detail"), asyncio.CancelledError()):
            with self.assertRaises(type(error)):
                await meter.chat(error)
        summary = meter.summary()
        self.assertEqual(summary["requests"], 0)
        self.assertEqual(summary["model_failures"], 1)
        self.assertEqual(summary["model_cancellations"], 1)
        self.assertIsNone(summary["effective_tok_s"])
        self.assertNotIn("private detail", str(summary))
        meter.reset()
        self.assertEqual(meter.summary()["model_failures"], 0)

    async def test_effective_speed_includes_waits_and_never_impersonates_decode_speed(self):
        class LLM:
            async def chat(self, messages, tools=None):
                return {"usage": {"prompt_tokens": 840, "completion_tokens": 60}}

        meter = tasks.Meter(LLM())
        self.assertIsNone(meter.summary()["effective_tok_s"])
        with mock.patch("coderunner.models.tasks.time.monotonic", side_effect=[0, 1, 10, 13]):
            await meter.llm.chat([])
            await meter.llm.chat([])
        summary = meter.summary()
        self.assertEqual(summary["initial_prompt"], 840)
        self.assertEqual(summary["first_request_s"], 1)
        self.assertEqual(summary["effective_tok_s"], 30)
        self.assertIsNone(summary["gen_tok_s"])

    async def test_generation_speed_from_the_runtime_timings(self):
        class LLM:
            async def chat(self, messages, tools=None, **kwargs):
                return {"content": "", "tool_calls": [], "usage": {"prompt_tokens": 900, "cache_read_input_tokens": 30,
                                                                        "cache_creation_input_tokens": 50},
                        "timings": {"prompt_n": 300, "predicted_n": 44, "predicted_ms": 2000.0}}
        meter = tasks.Meter(LLM())
        await meter.llm.chat([])
        await meter.llm.chat([])
        summary = meter.summary()
        self.assertEqual((summary["prompt_tokens"], summary["cache_read_tokens"], summary["cache_write_tokens"]),
                         (1800, 60, 100))
        self.assertEqual((summary["gen_tok_s"], summary["read_tokens"], summary["largest_prompt"]), (22.0, 600, 900))


class Results(unittest.TestCase):
    def test_repeats_count_failures_and_subsets_cannot_replace_a_complete_run(self):
        def trial(success, seconds):
            return {"machine": {}, "suite": tasks.SUITE, "build": "test", "runtime": "llama.cpp",
                    "model": "test", "runtime_version": "v1", "context": 16384, "thinking": "off",
                    "seconds": seconds, "slowed": False, "median_request_s": 2, "warm_s": 1,
                    "passed": len(tasks.TASKS) - int(not success), "total": len(tasks.TASKS),
                    "tasks": [{"name": t.name, "seconds": seconds, "tool_calls": 1, "requests": 2,
                               "passed": success or i != 0, "why": "example", "median_request_s": 2}
                              for i, t in enumerate(tasks.TASKS)]}
        first, second = trial(True, 40), trial(False, 20)
        for run in (first, second):
            run.update(provider_usage={"requests": 17, "input_tokens": 91}, warm_requests=1)
            run["tasks"][0]["prompt_tokens"] = 99
        first["tasks"][0].update(content_passed=True, format_passed=True)
        second["tasks"][0].update(content_passed=True, format_passed=False)
        first["tasks"][0]["browser_failures"] = 1
        second["tasks"][0]["browser_failures"] = 2
        record = tasks.aggregate([first, second])
        self.assertEqual(record["tasks"][0]["browser_failures"], 3)
        self.assertEqual([a["browser_failures"] for a in record["tasks"][0]["attempts"]], [1, 2])
        self.assertEqual(record["provider_usage"], {"requests": 34, "input_tokens": 182})
        self.assertEqual(record["warm_requests"], 2)
        self.assertEqual(record["tasks"][0]["prompt_tokens"], 198)
        self.assertEqual((record["tasks"][0]["content_passes"], record["tasks"][0]["format_passes"]), (2, 1))
        self.assertIn("content 2/2, format 1/2", tasks.report([record]))
        self.assertTrue(tasks.full_suite(record))
        row = record["tasks"][0]
        for changes in (dict(passes=2, passed=True), dict(attempts=row["attempts"][:1]),
                        dict(attempts=[dict(row["attempts"][0], requests=0), row["attempts"][1]])):
            bad = dict(record, tasks=[dict(row, **changes), *record["tasks"][1:]])
            if "passes" in changes:
                bad["passed"] = bad["total"]
            self.assertFalse(tasks.full_suite(bad))
        self.assertEqual((record["passed"], record["total"]), (2 * len(tasks.TASKS) - 1, 2 * len(tasks.TASKS)))
        self.assertEqual((record["seconds"], record["tasks"][0]["passes"]), (30, 1))
        shared = tasks.public(record)
        self.assertTrue(tasks.full_suite(shared))
        self.assertEqual(shared["tasks"][0]["attempts"], [{"passed": True, "requests": 2},
                                                         {"passed": False, "requests": 2}])
        self.assertNotIn("example", str(shared))
        once = trial(True, 20)
        subset = dict(once, tasks=once["tasks"][:1], total=1, passed=1)
        self.assertFalse(tasks.full_suite(subset))
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"CODERUNNER_HOME": home}):
            for run in [record, once, subset, dict(once, thinking="auto"), dict(once, context=8192),
                        dict(once, timeout=10), dict(once, fixture_date="2026-11-25"), dict(once, step_tokens=600)]:
                tasks.save(run)
            self.assertEqual(len(tasks.load()), 8)
            self.assertIn("excluded from model selection", tasks.report(tasks.load()))

    def test_latest_result_per_machine_and_build(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"CODERUNNER_HOME": home}):
            base = {"suite": tasks.SUITE, "machine": {"chip": "Apple M3 Pro", "ram_gb": 18}, "runtime": "prism",
                    "runtime_version": "b1", "passed": 1, "total": 3, "seconds": 600.0, "median_request_s": 20.0,
                    "tasks": [{"name": "flights", "passed": True, "seconds": 200.0, "tool_calls": 9}]}
            tasks.save({**base, "build": "a.gguf"})
            tasks.save({**base, "build": "b.gguf"})
            tasks.save({**base, "build": "a.gguf", "passed": 3})
            saved = tasks.load()
            self.assertEqual([(r["build"], r["passed"]) for r in saved], [("b.gguf", 1), ("a.gguf", 3)])
            self.assertTrue(pathlib.Path(home, "assistant", "models", "tasks.json").exists())
            table = tasks.report(saved)
            self.assertLess(table.index("a.gguf"), table.index("b.gguf"))


if __name__ == "__main__":
    unittest.main()


class Harness(unittest.IsolatedAsyncioTestCase):
    """The whole run against a scripted model: no browser, files or real model needed."""

    async def test_a_claude_benchmark_with_no_key_cannot_fall_back_to_a_local_model(self):
        from coderunner.core.config import Config
        from coderunner.models import manager
        with tempfile.TemporaryDirectory() as home, tasks._home(pathlib.Path(home)), \
                mock.patch.object(manager, "ensure_running") as local:
            config = Config({"models": {"chat": "local", "remote": {"provider": "anthropic"}}})
            result = await tasks.run(config, names=["library"])
            self.assertFalse(result["ok"])
            local.assert_not_called()

    async def test_incomplete_server_profile_never_starts_a_local_model(self):
        from coderunner.core.config import Config
        from coderunner.models import manager, remote
        with tempfile.TemporaryDirectory() as home, tasks._home(pathlib.Path(home)), \
                mock.patch.object(manager, "ensure_running") as local:
            config = Config({"models": {"chat": "local", "remote": {"provider": remote.SERVER}}})
            result = await tasks.run(config, names=["library"])
            self.assertFalse(result["ok"])
            local.assert_not_called()

    async def test_server_benchmark_keeps_authorization_in_the_client_only(self):
        from coderunner.core.config import Config
        from coderunner.core.llm import LLM
        from coderunner.models import remote
        from fakes import FakeOpenAI

        with tempfile.TemporaryDirectory() as home, tasks._home(pathlib.Path(home)), FakeOpenAI() as fake:
            cfg = Config({}, path=pathlib.Path(home) / "config.json")
            remote.use_server(cfg, fake.base_url, "sample", "synthetic-server-key")
            owner_path = remote.server_key_path()
            seen = []

            async def reply(client, *args, **kwargs):
                seen.append((remote.server_key_path().exists(), remote.server_key(),
                             client._client.headers.get("Authorization")))
                return {"content": "No results.", "tool_calls": []}

            original = tasks._config

            def inspect_config(*args):
                config = original(*args)
                self.assertNotIn("synthetic-server-key", str(config.data))
                return config

            with mock.patch.object(LLM, "chat", reply), mock.patch.object(tasks, "_config", inspect_config):
                result = await tasks.run(cfg, names=["library"], progress=lambda _: None)
            self.assertTrue(result["ok"])
            self.assertEqual(result["runtime"], remote.SERVER)
            self.assertEqual(set(seen), {(False, "", "Bearer synthetic-server-key")})
            self.assertNotIn("synthetic-server-key", str(result))
            self.assertEqual(owner_path.read_text().strip(), "synthetic-server-key")

    async def test_native_claude_uses_the_private_benchmark_home_and_records_its_model(self):
        from coderunner.core.claude import Claude
        from coderunner.core.config import Config
        from coderunner.models import manager, remote
        if not remote.sdk_installed():
            self.skipTest("Claude extra is optional")
        answer = "Public timetable. " * 110 + "Sunday closing time 14:00, DVD fee ₹15 per day."
        test_key = "sk-ant-" + "fixture" * 5
        with tempfile.TemporaryDirectory() as home, tasks._home(pathlib.Path(home)):
            remote.keep_key(test_key)
            owner_path = remote.key_path()
            used = []

            async def reply(client, *args, **kwargs):
                used.append(remote.key_path())
                self.assertNotEqual(used[-1], owner_path)
                self.assertFalse(remote.key_path().exists(), "benchmark wrote an Anthropic key to its temporary home")
                self.assertEqual(remote.key(), "")
                self.assertEqual(client._client.api_key, test_key)
                return {"content": answer, "tool_calls": []}

            config = Config({"models": {"remote": {"provider": "anthropic", "model": remote.DEFAULT}}})
            with mock.patch.object(Claude, "chat", reply), mock.patch.object(manager, "ensure_running") as local:
                result = await tasks.run(config, names=["library"], progress=lambda s: None, fixture_date=TODAY)
            self.assertEqual((result["model"], result["runtime"], result["passed"]), (remote.DEFAULT, "anthropic", 0))
            self.assertTrue(result["tasks"][0]["answer"].endswith("DVD fee ₹15 per day."))
            self.assertFalse(result["tasks"][0]["answer_truncated"])
            self.assertNotIn("Public timetable", str(tasks.public(result)))
            self.assertIn("did not visit", result["tasks"][0]["why"])
            self.assertTrue(used and all(not p.exists() for p in used))
            self.assertNotIn(test_key, str(result))
            self.assertTrue(owner_path.exists())
            with mock.patch.object(Claude, "chat", reply), mock.patch.object(tasks, "budget_blocked", return_value=True):
                stopped = await tasks.run(config, names=["library"], progress=lambda s: None)
            self.assertFalse(stopped["ok"])
            self.assertIn("during library. 0 of 1 checks completed", stopped["error"])
            self.assertNotIn("tasks", stopped)
            local.assert_not_called()

    async def test_answers_are_checked_and_a_slow_task_is_stopped(self):
        from coderunner.core.config import Config
        from fakes import FakeOpenAI

        slow = {"role": "assistant", "content": "still thinking", "_delay": 2.5}

        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"CODERUNNER_HOME": home}), \
                FakeOpenAI() as fake, mock.patch.object(tasks, "TASK_SECONDS", 1):
            fake.script = [slow, {"role": "assistant", "content": "Sundays until 14:00; DVDs ₹15 a day."}]
            config = Config({"models": {"runtime": "openai", "base_url": fake.base_url, "chat": "fake"},
                             "owner": {"name": "PrivateNameForBenchmarkTest"}},
                            path=pathlib.Path(home) / "config.json")
            result = await tasks.run(config, names=["library", "flights"], progress=lambda m: None, fixture_date=TODAY)
            self.assertEqual(result["fixture_date"], TODAY.isoformat())
            self.assertIn("replay excluded", tasks.report([result]))
            self.assertNotIn("PrivateNameForBenchmarkTest", str(fake.requests))
            self.assertTrue(any(r.get("id_slot") == 0 and r.get("tools") for r in fake.requests))
            by_name = {t["name"]: t for t in result["tasks"]}
            self.assertTrue(by_name["flights"]["passed"] is False and "still running" in by_name["flights"]["why"],
                            by_name)
            self.assertLess(by_name["flights"]["seconds"], 3)
            self.assertFalse(by_name["library"]["passed"])
            self.assertIn("did not visit", by_name["library"]["why"])
            self.assertEqual(tasks.load()[-1]["passed"], result["passed"])


class TimeLimitTests(unittest.IsolatedAsyncioTestCase):
    """A task with a time limit (the check's) posts an interim answer, works on past the limit, and is stopped at
    twice it."""

    def test_benchmark_agent_sees_the_external_clock_before_starting(self):
        from coderunner.agent.loop import HARD_STOP
        with mock.patch.object(tasks, "TASK_SECONDS", 90):
            ctx = tasks._task_context("sample", None, 500.0)
        self.assertEqual(ctx.stop_at, 590.0)
        self.assertEqual((ctx.deadline - 500.0) * HARD_STOP, 90)
        self.assertLess(ctx.deadline, ctx.stop_at)
        self.assertEqual(ctx.origin, "bench")

    async def test_an_interim_answer_is_kept_with_the_task_and_the_hard_stop_is_at_twice_the_limit(self):
        import asyncio
        import time
        from coderunner.server import tasks as server_tasks
        from fakes import Svc
        from test_gateway import FakeDaemon
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"CODERUNNER_HOME": home}):
            (pathlib.Path(home) / "assistant").mkdir()
            svc = Svc({"models": {"chat": "coderunner-test"}})
            daemon = FakeDaemon(svc)
            runner = server_tasks.Tasks(daemon, server_tasks.EventBus(svc.store))
            seen = {}

            async def handle(channel, chat_id, text, origin="", events=None, task="", images=None):
                seen["hard"] = events.stop_at - events.deadline
                events({"type": "interim", "text": "Taj at ₹18,200 so far."})
                await asyncio.sleep(0.3)            # past the 0.2 s limit: not stopped there
                seen["past"] = True
                await asyncio.sleep(60)
            daemon.handle_message = handle
            began = time.monotonic()
            task = runner.start("app:t", "Hotels?", "check", time_limit=0.2)
            await asyncio.sleep(0.05)
            self.assertEqual(runner.so_far(task["id"]), ("Taj at ₹18,200 so far.", True))
            row = await runner.wait(task["id"])
            took = time.monotonic() - began
            self.assertTrue(seen["past"])
            self.assertTrue(0.38 <= took < 1.5, took)
            self.assertAlmostEqual(seen["hard"], 0.2, places=2)
            # Stopped for good: as a task the owner stops, from what it had found.
            self.assertEqual((row["status"], row["reply"]), ("cancelled", "Stopped before I found anything."))
            kinds = [(e["type"], e.get("text")) for e in runner.bus.since(0, "app:t")]
            # Kept with the task's events, so a reopened thread shows it, before how the task ended.
            self.assertLess(kinds.index(("interim", "Taj at ₹18,200 so far.")), [k for k, _ in kinds].index("cancelled"))
            # A task with no time limit is never stopped by one.
            async def quick(channel, chat_id, text, origin="", events=None, task="", images=None):
                seen["limit"] = getattr(events, "stop_at", 0)
                return "ok"
            daemon.handle_message = quick
            row = await runner.wait(runner.start("app:u", "Hi", "owner")["id"])
            self.assertEqual((row["status"], row["reply"], seen["limit"]), ("done", "ok", 0))

    async def test_time_spent_waiting_for_the_owner_moves_the_limit_and_the_hard_stop_on(self):
        import asyncio
        import time
        from coderunner.agent.loop import RunContext
        from coderunner.server import tasks as server_tasks
        from fakes import Svc
        from test_gateway import FakeDaemon
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"CODERUNNER_HOME": home}):
            (pathlib.Path(home) / "assistant").mkdir()
            svc = Svc({"models": {"chat": "coderunner-test"}})
            daemon = FakeDaemon(svc)
            runner = server_tasks.Tasks(daemon, server_tasks.EventBus(svc.store))
            seen = {}

            async def handle(channel, chat_id, text, origin="", events=None, task="", images=None):
                # As the daemon builds the run, and as the browser counts a wait for the owner.
                ctx = RunContext(conversation="app:t", events=events, deadline=events.deadline, stop_at=events.stop_at)
                before = (events.deadline, events.stop_at, ctx.deadline, ctx.stop_at)
                ctx.pause(0.5)
                seen["moved"] = [after - was for after, was in
                                 zip((events.deadline, events.stop_at, ctx.deadline, ctx.stop_at), before, strict=True)]
                await asyncio.sleep(60)
            daemon.handle_message = handle
            began = time.monotonic()
            row = await runner.wait(runner.start("app:t", "Hotels?", "check", time_limit=0.2)["id"])
            took = time.monotonic() - began
            for moved in seen["moved"]:
                self.assertAlmostEqual(moved, 0.5, places=6)
            # Stopped at twice the limit plus the wait (0.9 s), not at twice the limit (0.4 s).
            self.assertTrue(0.85 <= took < 1.6, took)
            self.assertEqual(row["status"], "cancelled")
