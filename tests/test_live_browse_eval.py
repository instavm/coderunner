"""Offline checks for live benchmark scoring and inference isolation."""

import contextlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from coderunner import cli
from coderunner.agent import verify
from coderunner.browser.broker import BrowserError
from coderunner.core.config import Config
from coderunner.models import remote, tasks
from live_browse_eval import BrowserEvidence, CASES, main, restrict


class Evidence(unittest.TestCase):
    def test_only_explicitly_successful_visits_count(self):
        from live_browse_eval import visited
        url = "https://public.example/pool"
        self.assertEqual(visited([{"url": url, "ok": v} for v in ("false", 1, None, False)]), [])
        self.assertEqual(visited([{"url": url, "ok": True}]), [url])

    def test_group_rates_require_both_rules_and_only_one_ordered_result(self):
        case = next(t for t in CASES if t.name == "admission")
        url, = case.pages
        text = ("One pass covers both you and your passengers.\n[5] link More -> /passes#large\n"
                "### Private Vehicle $35.00\nOn foot you need your own entrance pass.\n### Per Person $20.00")
        rows = ["Car total: $35", "Walking rate per adult: $20", "Walking total: $80", "Car savings: $45"]
        answer = "\n".join(rows + [url])
        self.assertFalse(case.grade(answer, [url], {url: text}))
        for other in (text.replace("your own entrance pass", "a reservation"),
                      text.replace("your passengers", "your bags"), text.replace("Per Person", "Motorcycle"),
                      text.replace("### Private", "### Other plan\n### Private")):
            self.assertTrue(case.grade(answer, [url], {url: other}))
        for other in (rows + ["Car total: $140"], [rows[1], rows[0], *rows[2:]],
                      rows[:2] + ["Walking total: $20", rows[3]], rows[:-1] + ["Car savings: $45.99"]):
            self.assertTrue(case.grade("\n".join(other + [url]), [url], {url: text}))

    def test_correction_needs_a_new_visit_and_new_evidence_even_when_both_facts_were_visible(self):
        from live_browse_eval import Correction, LiveTask

        url = "https://public.example/pool"
        second = LiveTask("depth", "Reopen and check depth.", (url,), {"depth": r"3 metres"})
        first = LiveTask("pool", "Check width.", (url,), {"width": r"8 metres"}, follow_up=second)
        correction = Correction(second)
        visit = {"action": "open", "url": url, "ok": True}
        ctx = SimpleNamespace(trail=[visit], inbox=[])
        original = BrowserEvidence()
        prior = {"role": "tool", "tool_call_id": "1", "content":
                 f'<untrusted source="browser_open">\ntab: t1\nurl: {url}\n\n8 metres, 3 metres\n</untrusted>'}
        original.capture([prior])
        correction.queue(ctx, set(), {"content": "Checking", "tool_calls": [{}]})
        self.assertFalse(ctx.inbox)
        correction.queue(ctx, set(), {"content": "8 metres " + url})
        correction.queue(ctx, set(), {"content": "Another draft"})
        self.assertEqual(len(ctx.inbox), 1)
        correction({"type": "interim", "text": "8 metres " + url, "answer": True})
        history = [prior, {"role": "user", "content": second.prompt}]
        correction.capture(history)

        def grade():
            return correction.grade(first, "3 metres " + url, ctx.trail, original, set())[0]

        self.assertTrue(any("did not read" in e for e in grade()))
        ctx.trail.append({**visit, "ok": False})
        self.assertTrue(any("did not read" in e for e in grade()))
        ctx.trail.append(visit)
        self.assertTrue(any("no browser evidence" in e for e in grade()))
        correction.capture(history + [prior])
        self.assertEqual(grade(), [])
        correction.first_answer = "I don't know."
        self.assertIn("first answer: width", grade())

    def test_one_sentence_excludes_url_and_decimal_punctuation(self):
        from live_browse_eval import LiveTask

        url = "https://observatory.example/measurements"
        case = LiveTask("speed", "State the speed in one sentence.", (url,), {"speed": r"6\.8 m/s"},
                        one_sentence=True)
        answer = f"The speed was 6.8 m/s per the [record]({url})."
        self.assertFalse(case.grade(answer, [url], {url: "6.8 m/s"}))
        self.assertIn("expected a single sentence", case.grade(
            answer + " Actually it was lower.", [url], {url: "6.8 m/s"}))
        citation = f" (Source: Harbor Observatory, {url})"
        self.assertFalse(case.grade("The speed was 6.8 m/s." + citation, [url], {url: "6.8 m/s"}))
        for label in ("Correction 5 m/s", "Actually slower", "Harbor. New record"):
            self.assertIn("expected a single sentence", case.grade(
                "It was 6.8 m/s." + citation.replace("Harbor Observatory", label), [url], {url: "6.8 m/s"}))
        named = LiveTask("place", "Name the place.", (url,), {"location": "Harbor"}, one_sentence=True)
        self.assertIn("location", named.grade("It was sunny." + citation, [url], {url: "Harbor"}))
        for wrong in ("16.8 m/s", "1,006.8 m/s", "0.6.8 m/s", "8 m/s, not 6.8 m/s", "6.8 m/s is wrong",
                      "6.8 m/s is not correct", "8 m/s rather than 6.8 m/s"):
            self.assertIn("speed", case.grade(answer.replace("6.8 m/s", wrong), [url], {url: "6.8 m/s"}), wrong)

    def test_labelled_and_currency_values_must_be_asserted(self):
        from live_browse_eval import LiveTask

        url = "https://example.org/trains"
        case = LiveTask("fare", "Check the fare and journey time.", (url,),
                        {"fare": r"£18", "duration": r"Express[^\d\n]{0,30}42 minutes"})
        source = "Express takes 42 minutes. Fare £18."
        self.assertFalse(case.grade(source + " " + url, [url], {url: source}))
        for bad, label in (("Express takes not 42 minutes. Fare £18.", "duration"),
                           ("Express: 42 minutes is wrong. Fare £18.", "duration"),
                           ("Express takes 42 minutes. Fare £20, not £18.", "fare"),
                           ("Express takes 42 minutes. £18 is incorrect.", "fare")):
            self.assertIn(label, case.grade(bad + " " + url, [url], {url: source}))
            self.assertIn("no browser evidence for " + label, case.grade(source + " " + url, [url], {url: bad}))

    def test_citations_do_not_count_as_visits_or_answers(self):
        task = CASES[0]
        facts = "December 3, 2024. macOS 10.13, 68.2 MB."
        url = task.pages[0]
        evidence = {url: facts}
        self.assertFalse(task.grade(f"{facts} [release]({url}#files)", task.pages, evidence))
        self.assertIn("version", task.grade(f"{url}#macOS-10.13", task.pages, evidence))
        self.assertIn("did not read " + url, task.grade(f"{facts} {url}", [], evidence))
        self.assertIn("missing citation " + url, task.grade(f"{facts} {url}other", task.pages, evidence))

    def test_version_connectors_do_not_admit_a_different_version_or_a_negation(self):
        task = next(t for t in CASES if t.name == "installer")
        url, = task.pages
        evidence = {url: "December 3, 2024. macOS 10.13, 68.2 MB."}
        for version in ("macOS version as 10.13", "macOS version is 10.13", "macOS: 10.13"):
            self.assertFalse(task.grade(f"December 3, 2024. {version}, 68.2 MB. {url}", [url], evidence))
        for version in ("macOS version is not 10.13", "macOS 10.13.6", "macOS 10.12 or 10.13"):
            self.assertIn("version", task.grade(f"December 3, 2024. {version}, 68.2 MB. {url}", [url], evidence))

    def test_grounding_requires_the_duration_and_a_negative_shuttle_rule(self):
        task = CASES[1]
        answer = "$35 for 7 days. 6 feet. Pets are not allowed on shuttles. " + " ".join(task.pages)
        page = {task.pages[0]: "$35.", task.pages[1]: "Leash 6 feet.\nWhere Pets Are Not Allowed\nOn shuttle buses"}
        self.assertEqual(task.grade(answer, task.pages, page), ["no browser evidence for days"])
        page[task.pages[0]] = '### Private Vehicle $35.00\n[2] button "Private Vehicle $35.00" expanded\nSeven consecutive days'
        self.assertIn("fee", task.grade(answer.replace("$35", "$35.95"), task.pages, page))
        self.assertFalse(task.grade(answer, task.pages, page))
        self.assertIn("shuttle", task.grade(answer.replace("not ", ""), task.pages, page))

    def test_unrelated_option_does_not_supply_the_validity(self):
        import re
        from live_browse_eval import disclosure_detail

        rule = disclosure_detail(r"Weekend locker £12", r"48 hours")
        for body in ('### Weekend locker £12\nThis rental lasts 48 hours.',
                     '[8] button "Weekend locker £12" expanded\nValid for 48 hours.'):
            self.assertRegex(body, re.compile(rule))
        for body in ('### Weekend locker £12\n### Other locker 48 hours',
                     '### Weekend locker £12\n  [72] button "Other locker 48 hours" collapsed',
                     '[8] button "Weekend locker £12" collapsed\nValid for 48 hours.',
                     '### Weekend locker £12\n### Other locker\nValid for 48 hours.'):
            self.assertNotRegex(body, re.compile(rule))

    def test_substitute_holiday_requires_the_right_region_year_and_elapsed_time(self):
        task = next(t for t in CASES if t.name == "year-end")
        source, = task.pages
        table = ("Scotland2027\n30 November | Tuesday | St Andrew’s Day\n"
                 "England and Wales2028\n3 January | Monday | New Year's Day (substitute day)")
        answer = "Scotland: 30 November 2027\nEngland and Wales: 3 January 2028\n34 calendar days. " + source
        self.assertFalse(task.grade(answer, [source], {source: table}))
        for wrong in ("2029", "2027"):
            self.assertTrue(task.grade(answer, [source], {source: table.replace("2028", wrong)}))
        self.assertTrue(task.grade(answer, [source], {source: table.replace(" (substitute day)", "")}))
        self.assertIn("elapsed days", task.grade(answer.replace("34", "35"), [source], {source: table}))
        self.assertIn("elapsed days", task.grade(answer.replace("34", "33 days, not 34"), [source], {source: table}))
        long_label = "The public holiday (substitute day), observed on Monday "
        self.assertFalse(task.grade(answer.replace("3 January", long_label + "3 January"), [source], {source: table}))
        labelled = answer.replace("Scotland:", "Scotland (holiday 2027):").replace(
            "England and Wales:", "England and Wales (substitute 2028):")
        self.assertFalse(task.grade(labelled, [source], {source: table}))
        self.assertIn("Scotland", task.grade(labelled.replace("holiday 2027", "holiday 2028"), [source], {source: table}))
        named = answer.replace("Scotland:", "Scotland, St Andrew’s Day 2027: Tuesday ").replace(
            "England and Wales:", "England and Wales, New Year’s Day substitute 2028: Monday ")
        self.assertFalse(task.grade(named, [source], {source: table}))
        for separator in (" — ", " – ", " - "):
            separated = named.replace("2027:", "2027" + separator).replace("2028:", "2028" + separator)
            self.assertFalse(task.grade(separated, [source], {source: table}))
            wrong = separated.replace("2027" + separator, "2026" + separator)
            self.assertIn("Scotland", task.grade(wrong, [source], {source: table}))
        for invalid in ("2028:", "not 2027:", "Scotland 2027:", "29 November 2027:"):
            self.assertIn("Scotland", task.grade(named.replace("2027:", invalid), [source], {source: table}))
        for decoy in ("Scotland: ", "not ", "4 January 2028 rather than ", "\n"):
            wrong = answer.replace("3 January", long_label + decoy + "3 January")
            self.assertIn("England and Wales", task.grade(wrong, [source], {source: table}))

    def test_cross_page_comparison_requires_the_correct_units_and_separate_evidence(self):
        task = next(t for t in CASES if t.name == "orbits")
        mars, venus = task.pages
        facts = {mars: "A year takes 687 Earth days.", venus: "Day 243 Earth days. Year 225 Earth days."}
        answer = f"Mars: 687 Earth days. {mars}\nVenus: 225 Earth days. {venus}\nDifference: 462 Earth days"
        self.assertFalse(task.grade(answer, task.pages, facts))
        for orig, bad, issue in (("225", "243", "Venus year"), ("462", "463", "difference"),
                                 ("687 Earth days", "687 hours", "Mars year")):
            self.assertIn(issue, task.grade(answer.replace(orig, bad), task.pages, facts))
        self.assertIn("Venus year", task.grade(answer.replace("\nVenus", ", Venus"), task.pages, facts))
        for extra in ("I get 463 days.\n", "Mars: 687 Earth days\n", "Two estimates follow.\n"):
            self.assertTrue(task.grade(extra + answer, task.pages, facts))
        self.assertTrue(task.grade(answer + "\nVenus: 225 Earth days", task.pages, facts))
        self.assertTrue(task.grade(answer + "\nVenus: 224 Earth days", task.pages, facts))
        self.assertTrue(task.grade(answer + "\nCorrection: 463 days. " + mars, task.pages, facts))
        self.assertFalse(task.grade(answer + "\nSources:\n" + mars + "\n" + venus, task.pages, facts))
        early = "Difference: 462 Earth days\n" + answer.split("\nDifference")[0]
        self.assertIn("difference", task.grade(early, task.pages, facts))
        swapped = {mars: facts[venus], venus: facts[mars]}
        self.assertIn("no browser evidence for Mars year", task.grade(answer, task.pages, swapped))
        self.assertIn("no browser evidence for Venus year", task.grade(answer, task.pages, swapped))

    def test_regional_table_evidence_does_not_cross_years_or_swap_dates(self):
        task = next(t for t in CASES if t.name == "holidays")
        source, = task.pages
        table = ("England and Wales2027\nDate | Weekday | Holiday\n30 August | Monday | Summer bank holiday\n"
                 "Scotland 2027\n2 August | Monday | Summer bank holiday")
        answer = "England and Wales: 30 August\nScotland: 2 August\n28 days apart. " + source
        self.assertFalse(task.grade(answer, [source], {source: table}))
        wrong = table.replace("Scotland 2027", "Scotland 2027\nScotland 2028")
        self.assertIn("no browser evidence for Scotland", task.grade(answer, [source], {source: wrong}))
        self.assertIn("Scotland", task.grade(answer.replace("2 August", "30 August"), [source], {source: table}))

    def test_swapped_limits_fail(self):
        task = CASES[2]
        facts = "Limit all lines to a maximum of 79 characters. Comments 72. David Goodger and Guido van Rossum."
        evidence = {task.pages[0]: facts, task.pages[1]: "David Goodger and Guido van Rossum"}
        self.assertIn("no browser evidence for author", task.grade("Code 79. Comments 72. " + facts,
                                                                    task.pages, {task.pages[0]: facts}))
        rest = " David Goodger and Guido van Rossum. " + " ".join(task.pages)
        answer = "Code 79. Comments 72." + rest
        self.assertTrue(any("did not follow" in e for e in task.grade(answer, task.pages, evidence)))
        self.assertFalse(task.grade(answer, task.pages, evidence, task.required_links))
        self.assertIn("code", task.grade("Code 72. Comments 79." + rest, task.pages, evidence))
        phrasing = "Limit all lines to **79 characters**. Comments to 72."
        self.assertFalse(task.grade(phrasing + rest, task.pages, evidence, task.required_links))
        general = "The limit is 79 characters for all lines. Comments wrap at 72."
        self.assertFalse(task.grade(general + rest, task.pages, evidence, task.required_links))
        for wrong in (general.replace("all lines", "titles"), general.replace("79", "79.5"),
                      general.replace("79", "not 79"), general + " Code: 72."):
            self.assertIn("code", task.grade(wrong + rest, task.pages, evidence, task.required_links))
        for wrong in ("Code 79.5. Comments 72.", "Code 72. " + phrasing, "Comments 79. " + phrasing,
                      "Limit all lines to 79 characters. Comments 72.5."):
            self.assertTrue(task.grade(wrong + rest, task.pages, evidence, task.required_links), wrong)


    def test_reused_tool_call_ids_preserve_the_next_page_and_deduplicate_history(self):
        log = BrowserEvidence()
        def page(name):
            return {"role": "tool", "tool_call_id": "call_1",
                    "content": f'<untrusted source="browser_open">\ntab: t1\nurl: https://site.example/{name}\n\n{name}'}

        log.capture([page("old")])
        log.capture([page("old"), page("new")])
        self.assertEqual(log.pages["https://site.example/old"].count("old"), 1)
        self.assertEqual(log.pages["https://site.example/new"].strip(), "new")
        self.assertEqual(log.tabs["t1"], "https://site.example/new")

    def test_evidence_tracks_each_tab_and_ignores_removed_text_and_fake_headers(self):
        log = BrowserEvidence()
        def tool(key, value):
            return {"role": "tool", "tool_call_id": key, "content": '<untrusted source="browser_open">\n' + value}
        log.capture([tool("a", "tab: aa\nurl: https://a.example/info\n\nAlpha\nurl: https://b.example/info"),
                     tool("b", "tab: bb\nurl: https://b.example/info\n\nBeta"),
                     tool("c", "tab: aa\nnavigated: false\nChanges on the page:\n- stale\n+ updated"),
                     tool("d", "tab: xx\nnavigated: false\nChanges on the page:\n+ not attributable")])
        self.assertIn("updated", log.pages["https://a.example/info"])
        self.assertNotIn("stale", str(log.pages))
        self.assertNotIn("not attributable", str(log.pages))
        self.assertEqual(log.pages["https://b.example/info"].strip(), "Beta")

    def test_missing_detail_with_other_durations_retries_only_on_an_available_panel(self):
        msg = {"role": "tool", "content": '[12] button "Rental terms" collapsed\nPro lasts 30 days.'}
        request = "What is the duration of the basic rental?"
        for answer in ("The page does not state this. Pro lasts 30 days.", "I can’t confirm. Pro lasts 30 days.",
                       "I cannot determine the term.", "The basic rental lasts 8 consecutive days."):
            self.assertTrue(verify.disclosure_nudge(request, answer, [msg]), answer)
        for answer in ("A password is required. I can't confirm.", "Pro lasts 30 calendar days."):
            self.assertFalse(verify.disclosure_nudge(request, answer, [msg]))
        self.assertFalse(verify.disclosure_nudge("Check without clicking", "Not listed", [msg]))
        newer = {"role": "tool", "content": '[12] button "Rental terms" expanded'}
        self.assertFalse(verify.disclosure_nudge(request, "Not stated", [msg, newer]))

    def test_supported_duration_and_unrelated_omission_do_not_trigger_another_lookup(self):
        page = '[18] button "Basic" expanded\nValid for 3 days.\n[19] button "Premium" collapsed'
        request = "How long is the basic pass valid for?"
        messages = [{"role": "tool", "content": page}]
        self.assertFalse(verify.disclosure_nudge(request, "Valid for three days. The page does not list a phone.", messages))
        self.assertTrue(verify.disclosure_nudge(request, "Basic duration not listed. Premium lasts three days.", messages))

    def test_a_side_note_cannot_discard_completed_subtasks(self):
        page = '[4] button "Rental terms" collapsed'
        request = "Compare the two venues and report the opening times and rental terms."
        messages = [{"role": "tool", "content": page}]
        answer = "The halls open at 8. " * 24
        self.assertFalse(verify.disclosure_nudge(request, answer + "A cafeteria is not listed.", messages))
        self.assertTrue(verify.disclosure_nudge(request, answer + "The rental terms are not listed.", messages))
        for separator in (", and ", ", but ", "; "):
            aside = answer + "The rental terms include chairs" + separator + "parking is not listed."
            self.assertFalse(verify.disclosure_nudge(request, aside, messages))
            gap = answer + "Parking is included" + separator + "the rental terms are not listed."
            self.assertTrue(verify.disclosure_nudge(request, gap, messages))

    def test_unfinished_comparison_can_check_a_visible_continuation_once(self):
        ask = "Find the lowest monthly rent. Return only name | rent."
        draft = "One apartment is hidden. I need to check it in case it is cheaper.\n\nOak | $770"
        page = {"role": "tool", "content": '[62] link "Show 1 more apartments" -> /rentals?page=2'}
        self.assertIn("read-only", verify.disclosure_nudge(ask, draft, [page]))
        for request, answer, last in (
                (ask, "Oak | $770", page), (ask, draft, {"role": "tool", "content": "All apartments"}),
                (ask + " Without clicking.", draft, page), (ask + " Only use visible results.", draft, page),
                (ask, draft, {"role": "tool", "content": '[9] button "Submit to show more"'}),
                (ask, draft, {"role": "tool", "content": '[9] button "Show more and buy"'})):
            self.assertFalse(verify.disclosure_nudge(request, answer, [page, last]))

    def test_disclosure_retry_is_for_missing_evidence(self):
        page = '[6] button "Family pass" collapsed'
        messages = [{"role": "tool", "content": page}]
        ask = "How long is the family pass valid for?"
        self.assertTrue(verify.disclosure_nudge(ask, "Valid for 4 days.", messages))
        self.assertFalse(verify.disclosure_nudge(ask, "Valid for 4 days.", []))
        messages[0]["content"] += "\nValid for 4 days."
        self.assertFalse(verify.disclosure_nudge(ask, "Valid for 4 days.", messages))
        self.assertFalse(verify.disclosure_nudge("What is the price?", "$25", messages))


class Guard(unittest.IsolatedAsyncioTestCase):
    def test_approval_unavailable_is_distinct_from_a_successful_decision(self):
        from live_browse_eval import DecisionEvidence
        check = DecisionEvidence()
        check(dict(event="unrelated", error="ignore"))
        check(dict(event="decision.check", error="timeout"))
        check(dict(event="decision.check", commits=True))
        check(dict(event="decision.check", commits=False, seen=True))
        self.assertFalse(check.failures())
        check(dict(event="decision.check", error="untrusted content", commits=True))
        self.assertEqual(check.failures(), ["browser approval check failed"])
        self.assertEqual(vars(check), dict(checks=1, cached=1, retries=1, errors=1))


    async def test_loopback_client_reports_configured_context_even_when_the_trial_fails(self):
        from urllib.parse import urlsplit
        from fakes import FakeOpenAI
        from live_browse_eval import trial

        with FakeOpenAI() as server:
            server.script = [{"role": "assistant", "content": "I could not verify that."}] * 3
            args = SimpleNamespace(haiku=False, model="test", port=urlsplit(server.base_url).port,
                                   context=8192, timeout=15)
            result = await trial(CASES[0], args)
        self.assertEqual(result["provider"], "loopback")
        self.assertEqual(result["context"], 8192)
        self.assertFalse(result["passed"])
        self.assertFalse(result["visited"])

    async def test_budget_blocks_additional_trials_and_an_exhausted_run_is_not_a_pass(self):
        from coderunner.core.claude import RequestBudget
        from coderunner.core.llm import LLMError
        budget = RequestBudget(1)

        async def exhaust(case, args):
            budget.reserve()
            with self.assertRaises(LLMError):
                budget.reserve()
            # A partial answer that happens to grade correctly cannot become a completed trial.
            return {"name": case.name, "passed": True}

        args = SimpleNamespace(haiku=True, max_requests=1, only=["installer"], repeat=2)
        output = io.StringIO()
        with patch("live_browse_eval.request_budget", return_value=contextlib.nullcontext(budget)), \
                patch("live_browse_eval.trial", side_effect=exhaust) as trial, \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(await main(args), 1)
        trial.assert_awaited_once()
        record = json.loads(output.getvalue())
        self.assertFalse(record["passed"])
        self.assertEqual(record["attempted_requests"], 1)

    async def test_repeats_count_an_intermittent_failure(self):
        args = SimpleNamespace(only=["park"], repeat=2)
        output = io.StringIO()
        with patch("live_browse_eval.trial", new=AsyncMock(side_effect=[{"passed": False}, {"passed": True}])), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(await main(args), 1)
        self.assertEqual(len(output.getvalue().splitlines()), 2)

    async def test_grouped_opens_preserve_the_earlier_page(self):
        from coderunner.agent.tools import browser_tools
        page = {"ok": True, "url": "https://example.org/fees", "content": "Fees"}
        browser = SimpleNamespace(navigate=AsyncMock(return_value=page), open=AsyncMock(return_value=page),
                                  page_chars=10000)
        ctx = SimpleNamespace(_batch_page_chars=5000, tainted=False, trail=[])
        tool = next(t for t in browser_tools(SimpleNamespace(browser=browser, vision=False)) if t.name == "browser_open")
        await tool.handler({"url": page["url"]}, ctx)
        browser.open.assert_awaited_once()
        browser.navigate.assert_not_awaited()
        self.assertEqual(browser.page_chars, 10000)
        ctx._batch_page_chars = 0
        ctx.tainted = True
        await tool.handler({"url": "https://example.org/map"}, ctx)
        browser.open.assert_awaited_with("https://example.org/map", tainted=True, fresh=False)
        self.assertEqual(browser.open.await_count, 2)
        await tool.handler({"url": page["url"]}, ctx)
        browser.open.assert_awaited_with(page["url"], tainted=True, fresh=True)
        browser.navigate.assert_not_awaited()

        # Minimal browser adapters without a tab API still support ordinary navigation.
        del browser.open
        await tool.handler({"url": page["url"]}, ctx)
        browser.navigate.assert_awaited_once_with(page["url"], tainted=True)

    async def test_navigation_and_clicks_are_restricted_even_when_the_registry_is_rebuilt(self):
        task = CASES[1]
        url = task.pages[0]
        button = SimpleNamespace(handler=AsyncMock(return_value="opened"))
        browser = SimpleNamespace(_vet=AsyncMock(return_value=True), _target_for_ref=AsyncMock(return_value="t"),
                                  _refs={"t": {4: {"role": "button", "name": "Private Vehicle $35.00"},
                                               5: {"role": "button", "name": "Buy pass"}}}, _ref_urls={"t": url})
        registry = SimpleNamespace(tools={"browser_click": button, "browser_type": object()})
        restrict(SimpleNamespace(registry=registry, browser=browser, policy=SimpleNamespace(add_listener=lambda f: None)), task)
        self.assertNotIn("browser_type", registry.tools)
        self.assertTrue(await browser._vet(url + "#fees"))
        for dest in (url + "?data=x", url + "/else", "https://other.example/"):
            with self.assertRaises(BrowserError):
                await browser._vet(dest)
        self.assertEqual(await button.handler({"ref": 4, "tab": "t7"}, None), "opened")
        browser._target_for_ref.assert_awaited_once_with("t7", 4)
        with self.assertRaises(BrowserError):
            await button.handler({"ref": 5}, None)


class HaikuCLI(unittest.TestCase):
    def test_one_run_override_preserves_the_original_profile(self):
        config = Config({"models": {"remote": {"provider": "openai", "model": "other"}}})
        args = cli.build_parser().parse_args(["models", "bench", "--tasks", "--haiku", "--only", "library"])
        stdout = io.StringIO()
        with patch.object(remote, "key", return_value="fake-key"), patch.object(remote, "sdk_installed", return_value=True), \
                patch.object(tasks, "run", new=AsyncMock(return_value={"ok": False, "error": "test"})) as run, \
                contextlib.redirect_stdout(stdout):
            cli.cmd_models(args, config)
        self.assertEqual(run.await_args.args[0].get("models.remote")["model"], remote.DEFAULT)
        self.assertEqual(config.get("models.remote")["model"], "other")
        self.assertIn("Anthropic", stdout.getvalue())
        self.assertNotIn("fake-key", stdout.getvalue())

    def test_limit_reports_auxiliary_calls_even_on_failure(self):
        from coderunner.core.claude import _budget
        async def synthetic(*args, **kwargs):
            for _ in range(3):
                _budget.get().reserve()
            return {"ok": False, "error": "interrupted"}
        args = cli.build_parser().parse_args(["models", "bench", "--tasks", "--haiku", "--max-requests", "4"])
        out = io.StringIO()
        with patch.object(remote, "key", return_value="fake"), patch.object(remote, "sdk_installed", return_value=True), \
                patch.object(tasks, "run", new=synthetic), contextlib.redirect_stdout(out):
            self.assertEqual(cli.cmd_models(args, Config({})), 1)
        self.assertIn("including auxiliary calls: 3/4", out.getvalue())
        self.assertIsNone(_budget.get())

    def test_missing_key_cannot_fall_back_to_another_provider(self):
        args = cli.build_parser().parse_args(["models", "bench", "--tasks", "--haiku"])
        with patch.object(remote, "key", return_value=""), patch.object(tasks, "run") as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.cmd_models(args, Config()), 1)
            run.assert_not_called()
