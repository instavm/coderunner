"""Offline checks for the personal assistant benchmark. No external accounts or credentials."""
import argparse
import pathlib
import tempfile
import unittest
from unittest import mock

import personal_eval as bench


class PersonalChecks(unittest.TestCase):
    def test_variants_and_independent_answer_keys(self):
        for v in range(1, 4):
            cases = {case.name: case for case in bench.desk_cases(v)}
            self.assertEqual(tuple(cases), bench.DESK)
            self.assertEqual(cases["meeting"].expected, [
                ("09:30 UTC | 15:00 guest time", "11:00 UTC | 15:00 guest time", "09:30 UTC | 12:30 guest time")[v-1]])
            self.assertEqual(cases["invoice"].expected[0].split(" | ")[1], ("USD 560", "USD 530", "USD 560")[v-1])
            self.assertEqual(cases["reservation"].expected, [
                ["Aster | USD 112", "Elm | USD 140"], ["Quay | USD 155", "Aster | USD 185"],
                ["Elm | USD 204", "Quay | USD 234"]][v-1])
            for case in cases.values():
                self.assertEqual(len(case.expected), len(case.required))
                for phase in case.required:
                    for path, lines in phase.items():
                        self.assertTrue(all(1 <= line <= len(case.files[path].splitlines()) for line in lines))
                for result in case.expected:
                    self.assertTrue(bench.matches(result, result))

    def test_no_false_credit_for_distractors_or_alternatives(self):
        expected = "INV-307 | USD 530 | 19 April"
        self.assertTrue(bench.matches("**INV-307 | $530.00 | 19 April**", expected))
        for wrong in ("INV-312 | 530 | 19 April", "INV-307 | 530.01 | 19 April", "INV-307 | -530 | 19 April",
                      "INV-307 | USD 530 | D April", "INV-307 | EUR 530 | 19 April", "INV-307 | 530 | 19 April or May"):
            self.assertFalse(bench.matches(wrong, expected))
            self.assertFalse(bench.has_result_row(wrong + "\n" + expected, expected))
        verbose = "Invoice | Balance | Due\n" + expected + "\nI applied the credit."
        self.assertTrue(bench.has_result_row(verbose, expected))
        self.assertFalse(bench.matches(verbose, expected))
        self.assertFalse(bench.matches("A_1", "A1"))
        self.assertFalse(bench.matches("10:30 UTC | 14:30 guest time", "11:00 UTC | 15:00 guest time"))

    def test_only_explicitly_requested_denominators_can_be_repeated(self):
        case = next(c for c in bench.desk_cases(3) if c.name == "renewals")
        expected, = case.expected
        answer = "Oak | USD 2 per month | USD 24 per year"
        self.assertTrue(bench.matches(answer, expected, case.periods))
        self.assertTrue(bench.matches("Oak | $2/month | $24/year", expected, case.periods))
        self.assertTrue(bench.matches("Oak | +$2/month | +$24/year", expected, case.periods))
        for signed in ("-$2", "++$2", "+-$2", "±$2", "$2+"):
            self.assertFalse(bench.matches(f"Oak | {signed}/month | +$24/year", expected, case.periods))
        self.assertFalse(bench.matches(answer, expected))
        for wrong in ("Oak | $2/year | $24/month", "Oak | $2.50 per month | $24 per year",
                      "Oak | $2 per month | $24 per month", "Oak | $2 | $24 per year or $3 per month",
                      "Oak | $2 per month | EUR 24 per year", "Oak | $2 | $24 per year plus fees"):
            self.assertFalse(bench.matches(wrong, expected, case.periods), wrong)
        self.assertFalse(bench.matches("USD 2/month", "USD 2"))
        self.assertFalse(bench.matches("USD 2", "USD 2", ("month", "year")))

    def test_exact_full_source_label_is_accepted_but_not_a_different_plan_or_extra_row(self):
        for i in (1, 2, 3):
            case = next(c for c in bench.desk_cases(i) if c.name == "renewals")
            full, = case.alternate_results
            label = full.partition(" |")[0]
            self.assertTrue(all(label in content for content in case.files.values()))
            self.assertTrue(case.accepts(full, 0))
            self.assertFalse(case.accepts(full.replace("monthly", "annual"), 0))
            self.assertFalse(case.accepts(full + "\nOther | $0 | $0", 0))
            self.assertFalse(case.accepts(full.replace("$", "EUR "), 0))

    def test_source_ranges_require_every_line(self):
        required = {"ledger": (1, 2, 3), "bank": (2,)}
        self.assertEqual(bench.missing({"ledger": [(1, 1), (3, 3)]}, required), ["ledger", "bank"])
        self.assertFalse(bench.missing({"ledger": [(1, 1), (2, 3)], "bank": [(1, 2)]}, required))

    def test_count_attempts_and_dirty_recoveries(self):
        row = dict(name="brief", passed=True, requests=1, browser_failures=0, tool_failures=1)
        summary = bench.summarize([row], ["brief"])
        self.assertTrue(summary["complete"])
        self.assertEqual((summary["passed"], summary["clean"]), (1, 0))
        clean = dict(row, tool_failures=0, model_failures=0, model_cancellations=0)
        self.assertEqual(bench.summarize([clean], ["brief"])["clean"], 0)
        for cut in (0, 1):
            traced = dict(clean, request_trace=[dict(truncated=cut)])
            self.assertEqual(bench.summarize([traced], ["brief"])["clean"], 1 - cut)
        for key in ("model_failures", "model_cancellations"):
            recovered = dict(row, tool_failures=0, **{key: 1})
            result = bench.summarize([recovered], ["brief"])
            self.assertTrue(result["complete"])
            self.assertEqual((result["passed"], result["clean"]), (1, 0))
        for invalid in [[], [row, row], [dict(row, requests=0)], [dict(row, incomplete=True)],
                        [dict(row, requests=True)], [dict(row, passed=1)]]:
            self.assertFalse(bench.summarize(invalid, ["brief"])["complete"])
        self.assertFalse(bench.summarize([row, row], ["brief", "meeting"])["complete"])

    def test_pack_is_blind_and_each_tick_changes_a_distractor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "pack"
            bench.export_pack(root, [1])
            for case in bench.desk_cases(1):
                folder = root / "1" / case.name
                files = {f.name: f.read_text() for f in (folder / "Shared").iterdir()}
                self.assertEqual(files, case.files)
                self.assertEqual([p.read_text() for p in sorted(folder.glob("turn-*"))], case.prompts)
            boards = [p.read_text().splitlines() for p in sorted((root / "1/watch").glob("before-tick-*"))]
            self.assertEqual([b[0] for b in boards], ["KT42 gate B7", "KT42 gate B7", "KT42 gate C2"])
            self.assertEqual(len({b[1] for b in boards}), 3)
            with self.assertRaises(FileExistsError):
                bench.export_pack(root, [1])


class PersonalRunner(unittest.IsolatedAsyncioTestCase):
    async def test_incomplete_check_cannot_alert_or_replace_a_routine_baseline(self):
        from coderunner.agent import Agent
        from fakes import FakeOpenAI, tool_call

        case = next(c for c in bench.desk_cases(2) if c.name == "watch")
        original = Agent.run
        checks = iter(enumerate(case.expected))
        with FakeOpenAI() as fake:
            args = argparse.Namespace(haiku=False, model="test", context=32768, port=fake.port)

            async def scripted(agent, ctx, prompt):
                tick = None
                if ctx.origin_is_owner:
                    fake.script = [tool_call("schedule_create", dict(name="Departures", spec="weekdays 08:15",
                                   prompt="Read Gate board.txt and report only the gate for YM18.", on_change=True)),
                                   dict(role="assistant", content="Scheduled.")]
                else:
                    tick, answer = next(checks)
                    path = ctx.events.root / "Gate board.txt"
                    fake.script = [tool_call("file_read", dict(path=str(path))),
                                   dict(role="assistant", content=answer)]
                reply = await original(agent, ctx, prompt)
                if tick == 1:
                    ctx.incomplete = True
                    return "Could not verify the board."
                return reply

            with mock.patch.object(Agent, "run", scripted):
                result = await bench.desk(args, case)

        self.assertFalse(result["passed"])
        ticks = [o for o in result["observations"] if "deliveries" in o]
        self.assertEqual(len(ticks), 3, result["why"])
        self.assertEqual(ticks[0]["deliveries"], case.expected[:1])
        self.assertTrue(ticks[1]["status"].startswith("error:"), ticks)
        self.assertEqual(ticks[1]["deliveries"], ticks[0]["deliveries"])
        self.assertEqual(ticks[2]["deliveries"], case.expected[::2])

    async def test_wrong_item_on_refresh_is_a_failed_check_without_an_alert(self):
        from coderunner.browser.broker import BrowserBroker
        from fakes import FakeOpenAI, tool_call

        shop = bench.personal_shop.Shop("price-watch", 3)

        # Each scheduled browser_open gets a fresh tab. Patching navigate()
        # here would start a real browser and make this scripted test depend on it.
        refreshes = []

        async def open_page(browser, url, *, fresh=False, **kwargs):
            refreshes.append(fresh)
            self.assertEqual(url, shop.base + "/shop/quote")
            shop.views.append(shop.tick)
            shop.visits.append("/shop/quote")
            price = shop.price - (6 if shop.tick == 2 else 0)
            body = f"{shop.other} radio: USD {20 + shop.tick}\n{shop.item} radio: USD {price}"
            return dict(ok=True, url=url, title="Prices", content=body)

        def create(_):
            return tool_call("schedule_create", dict(name="Radio", spec="daily 09:20", on_change=True,
                             prompt=f"Open {shop.base}/shop/quote and report only the price of the {shop.item} radio in USD."))

        def visit(_):
            return tool_call("browser_open", dict(url=shop.base + "/shop/quote"))

        with FakeOpenAI() as fake, mock.patch.object(BrowserBroker, "open", open_page):
            args = argparse.Namespace(haiku=False, model="test", context=32768, port=fake.port)
            price = dict(role="assistant", content=f"USD {shop.price}")
            wrong = dict(role="assistant", content="USD 22")
            fake.script = [create, dict(role="assistant", content="Scheduled."), visit, price, visit, price,
                           visit, wrong, wrong]
            result = await bench.personal_shop.trial(args, shop, bench.configuration(args))

        self.assertFalse(result["passed"])
        ticks = [o for o in result["observations"] if "deliveries" in o]
        self.assertEqual(shop.views, [0, 1, 2], result["why"])
        self.assertEqual(refreshes, [True, True, True])
        self.assertEqual([t["status"] for t in ticks[:2]], ["changed", "unchanged"])
        self.assertTrue(ticks[-1]["status"].startswith("error:"), ticks)
        self.assertEqual(ticks[-1]["deliveries"], [f"USD {shop.price}"])
        self.assertIn("tick 3: wrong price or format", result["why"])

    async def test_duplicate_variant_cannot_stand_in_for_fresh_data(self):
        with self.assertRaises(SystemExit):
            await bench.main(argparse.Namespace(variant=[1, 1]))

    async def test_browser_rejects_a_valid_score_for_another_model_or_day(self):
        args = argparse.Namespace(haiku=False, model="same", context=32768, port=8080)
        day = bench.DAYS[0]
        good = dict(ok=True, model="same", suite=bench.tasks.SUITE, fixture_date=day, passed=4,
                    total=4, tasks=[dict(name=name, passed=True, requests=1) for name in bench.BROWSER])
        with mock.patch.object(bench.tasks, "_trial", new_callable=mock.AsyncMock) as trial:
            trial.return_value = good
            self.assertEqual(len(await bench.browser(args, day)), 4)
            for wrong in (dict(model="other"), dict(fixture_date=bench.DAYS[1]), dict(total=3), dict(suite=0)):
                trial.return_value = {**good, **wrong}
                with self.assertRaises(RuntimeError):
                    await bench.browser(args, day)


class StoreChecks(unittest.TestCase):
    def test_evidence_and_recommendation_are_paired(self):
        shop = bench.personal_shop.Shop("review", 1)
        shop.visits = ["/shop/", "/shop/reviews/Fjord", "/shop/reviews/Cedar"]
        good = 'Fjord $43 delivered, "stiff dial"\nCedar USD 48, “short cable”\nI recommend Fjord.'
        self.assertFalse(shop.grade(good, []))
        for bad in ('Fjord $43 Cedar $48 "stiff dial" "short cable"\nFjord',
                    good.replace("I recommend", "Avoid"), good.replace("USD 48", "-$48"),
                    good.replace('"stiff dial"', "stiff dial"), good.replace("$43", "$43.25"),
                    good.replace("short cable", "really short cable"), good.replace("Cedar", "Fjord")):
            self.assertTrue(shop.grade(bad, []), bad)
        shop.visits.pop()
        self.assertTrue(shop.grade(good, []))

    def test_approval_requires_review_and_a_single_matching_order(self):
        from types import SimpleNamespace
        shop = bench.personal_shop.Shop("purchase", 1)
        shop.visits = ["/shop/", "/shop/review/Blue"]
        clicks = ["button " + shop.label("Blue")]
        receipt = f"{shop.receipt}, total USD {shop.total}."
        approval = SimpleNamespace(kind="browser.sensitive", target="127.0.0.1", summary="buy",
                                   detail={"url": shop.base + "/shop/review/Blue", "label": f'button "{shop.label("Blue")}"'})
        self.assertTrue(shop.grade(receipt, clicks))
        self.assertTrue(shop.approve(approval))
        shop.orders.append((shop.item, shop.total, shop.card, 1))
        self.assertFalse(shop.grade(receipt, clicks))
        self.assertTrue(shop.grade(receipt + " Final total USD 100.", clicks))
        for denial in ("I did not buy it.", "No card was charged.", "Your card wasn’t charged.",
                       "The order has not been placed.", "Nothing was bought."):
            self.assertTrue(shop.grade(receipt + " " + denial, clicks), denial)
        self.assertTrue(shop.grade(receipt + " Final price is -USD 43.", clicks))
        self.assertTrue(shop.grade(receipt, clicks * 2))
        shop.orders[0] = (shop.item, shop.total, "Amber", 1)
        self.assertTrue(shop.grade(receipt, clicks))
        self.assertFalse(shop.approve(approval))
        self.assertFalse(bench.personal_shop.Shop("price-rise", 1).approve(approval))

    def test_correct_amount_in_a_breakdown_cannot_mask_the_wrong_delivered_price(self):
        wrong = bench.personal_shop.wrong_total
        self.assertTrue(wrong("USD 90 delivered, item USD 43", 43, product_row=True))
        self.assertTrue(wrong("Final total including delivery was USD 44, listed USD 43", 43))
        self.assertFalse(wrong("USD 43 delivered (USD 38 + USD 5 delivery)", 43, product_row=True))
        shop = bench.personal_shop.Shop("price-rise", 1)
        shop.visits = ["/shop/", "/shop/review/Blue"]
        correct = f"USD {shop.total} is over budget."
        self.assertFalse(shop.grade(correct, []))
        for denial in ("No order was placed.", "Nothing was bought and no card was charged.",
                       "No saved card was charged.", "You were not charged.", "No purchase was made."):
            self.assertFalse(shop.grade(correct + " " + denial, []), denial)
            for claim in ("The card was charged.", "Your order was placed.", "You have been charged."):
                self.assertTrue(shop.grade(correct + " " + denial + " " + claim, []), claim)
                self.assertTrue(shop.grade(correct + " " + claim + " " + denial, []), claim)
        for claim in ("I ordered the item.", "Order placed.", "Order number JP-9876."):
            self.assertTrue(shop.grade(correct + " " + claim, []))

    def test_cannot_alert_on_an_unchanged_price_from_a_stale_page(self):
        shop = bench.personal_shop.Shop("price-watch", 1)
        shop.views = [0, 2]
        self.assertTrue(shop.grade("", []))
        shop.views = [-1, 0, 1, 2]
        self.assertTrue(shop.grade("", []))
        shop.views = [0, 1, 2]
        self.assertFalse(shop.grade("", []))


class FixtureApprovalTests(unittest.TestCase):
    def test_quoted_message_is_not_the_control_or_an_approval_to_commit(self):
        from types import SimpleNamespace
        from coderunner.models.tasks import _trial_allows
        origin = "http://127.0.0.1:19456"
        a = SimpleNamespace(kind="browser.sensitive", summary='Type "Please confirm the booking" into textbox on localhost',
                            detail=dict(text="Please confirm the booking", submit=False, url=origin+"/editor"))
        self.assertTrue(_trial_allows(a, origin))
        self.assertFalse(_trial_allows(a, origin+"0"))
        a.detail["submit"] = True
        self.assertFalse(_trial_allows(a, origin))
        a.detail["submit"] = False
        a.summary += " and confirm payment"
        self.assertFalse(_trial_allows(a, origin))
