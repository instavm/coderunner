"""A long task's conversation compacted by a summary the model writes (agent.compaction): when, where it is cut, what
is always kept as it was, the summary carried forward, the extractive trim when the summary fails, one retry when
the runtime says it is full, and what the audit and the trace show."""

import asyncio
import copy
import json
import re
import unittest
from functools import partial
from unittest.mock import patch

from coderunner.agent import Agent, RunContext, build_registry
from coderunner.agent import compaction
from coderunner.agent import loop as loop_module
from coderunner.agent.digest import is_cut
from coderunner.core.llm import LLMError
from coderunner.server import trace
from fakes import Svc

REQUEST = "Find the price of each of these thirty kettles and tell me the cheapest"
FILLER = ("Brushed steel body with a soft-close lid and a hidden element.", '[{r}] link "Customer questions"',
          "Free returns within thirty days of delivery.", '[{r}] button "Add to Wish List"',
          "Customers who viewed this also viewed similar items.")


def price(n: int) -> str:
    return f"₹{1000 + 137 * n:,}"


def page_text(n: int, chars: int = 3500) -> str:
    lines = [f"# Kettle model K{n}", f"Price {price(n)}", "4.2 out of 5 stars"]
    r = 40
    while sum(len(line) + 1 for line in lines) < chars:
        lines.append(FILLER[r % len(FILLER)].format(r=r))
        r += 1
    return "\n".join(lines)



def setUpModule():
    # These tests use small rooms to keep the fakes short; summaries are tested as on a large room or a fast model.
    from coderunner.agent import compaction as _compaction
    global _SUMMARY_MIN_ROOM
    _SUMMARY_MIN_ROOM, _compaction.SUMMARY_MIN_ROOM = _compaction.SUMMARY_MIN_ROOM, 0


def tearDownModule():
    from coderunner.agent import compaction as _compaction
    _compaction.SUMMARY_MIN_ROOM = _SUMMARY_MIN_ROOM

class Pages:
    async def navigate(self, url, tainted=False):
        n = int(url.rsplit("/", 1)[1])
        return {"ok": True, "url": url, "title": f"Kettle K{n}", "content": page_text(n)}


def opened(n: int) -> dict:
    return {"content": "", "tool_calls": [{"id": f"c{n}", "type": "function", "function": {
        "name": "browser_open", "arguments": json.dumps({"url": f"https://shop.example/k/{n}"})}}]}


def faithful(messages: list[dict], number: int) -> str:
    """A summary as a model that does its job writes it: the prices it can see, the earlier summary's included."""
    seen = []
    for m in messages:
        for found in re.findall(r"₹[\d,]+", str(m.get("content") or "")):
            if found not in seen:
                seen.append(found)
    return (f"## Goal\nThe cheapest kettle (summary {number}).\n## Constraints & Preferences\n(none)\n## Progress\n"
            f"### Done\n- Opened kettle pages.\n### In progress\n- More pages.\n### Blocked\n(none)\n"
            f"## Key Decisions\n(none)\n## Key facts found\n" + "\n".join(f"- {p}" for p in seen)
            + "\n## Next Steps\n- Open the rest.")


class Model:
    """The model, in process. Step requests take their reply from `script` (a reply, or a callable(messages) ->
    reply, which may raise); summary requests are answered by `summary(messages, number)` (text, or raise)."""
    remote, provider = False, ""

    def __init__(self, context: int, script: list, summary=faithful):
        self.context, self.script, self.summary = context, script, summary
        self.requests: list[dict] = []          # every request: {"messages", "summary": bool, **options}

    async def chat(self, messages, tools=None, think=None, **options):
        tokens = int(sum(len(m["content"]) for m in messages if isinstance(m.get("content"), str)) / 3.5)
        is_summary = messages[-1].get("content") == compaction.SUMMARIZE
        self.requests.append({"messages": copy.deepcopy(messages), "summary": is_summary, "think": think,
                              "tools": bool(tools), **options})
        if is_summary:
            number = sum(r["summary"] for r in self.requests)
            text = self.summary(messages, number)
            if asyncio.iscoroutine(text):
                text = await text
            if isinstance(text, dict):
                return text
            return {"content": text, "tool_calls": [], "finish_reason": "stop",
                    "usage": {"prompt_tokens": tokens, "completion_tokens": len(text) // 4}}
        item = self.script.pop(0) if self.script else {"content": "K0 is the cheapest.", "tool_calls": []}
        reply = item(messages) if callable(item) else item
        return {"finish_reason": "stop", "usage": {"prompt_tokens": tokens, "completion_tokens": 30}, **reply}

    def steps(self) -> list[list[dict]]:
        return [r["messages"] for r in self.requests if not r["summary"]]

    def summaries(self) -> list[dict]:
        return [r for r in self.requests if r["summary"]]


def agent_for(model: Model, config: dict | None = None) -> tuple[Agent, Svc]:
    svc = Svc(config or {})
    svc.browser = Pages()
    svc.llm = model
    svc.registry = build_registry(svc)
    return Agent(svc, model, svc.registry), svc


def compacted(svc) -> list[dict]:
    return [e for e in svc.audit.tail(1000) if e["event"] == "agent.compacted"]


def paired(messages: list[dict]) -> bool:
    """Every tool result follows the call that asked for it."""
    asked: set[str] = set()
    for m in messages:
        for call in m.get("tool_calls") or []:
            asked.add(call["id"])
        if m.get("role") == "tool" and m.get("tool_call_id") not in asked:
            return False
    return True


class CutPointTests(unittest.TestCase):
    def conversation(self) -> list[dict]:
        messages = [{"role": "system", "content": "s" * 3000}, {"role": "user", "content": REQUEST}]
        for n in range(10):
            messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": f"a{n}", "type": "function", "function": {"name": "browser_open", "arguments": "{}"}},
                {"id": f"b{n}", "type": "function", "function": {"name": "browser_open", "arguments": "{}"}}]})
            messages += [{"role": "tool", "tool_call_id": f"a{n}", "content": "x" * 3500},
                         {"role": "tool", "tool_call_id": f"b{n}", "content": "y" * 3500}]
            if n == 4:
                messages.append({"role": "user", "content": loop_module.PLAN_REMINDER + "1. [doing] Prices"})
        return messages

    def test_matching_record_survives_more_pages_than_fit_in_memory(self):
        from coderunner.agent.digest import digest, request_words

        words = request_words("Check the name and status for Juniper Hollow")
        blocks = []
        for page in range(25):
            rows = [dict(asset_id=page * 10 + i, name="Juniper Hollow" if (page, i) == (4, 6) else "Oak Ridge",
                         status="open", detail="x" * 400) for i in range(10)]
            data = dict(result=rows, pagination=dict(first_unseen_offset=(page + 1) * 10))
            raw = '<untrusted source="use_app">\n' + json.dumps(data) + '\n</untrusted>'
            blocks.append(digest(raw, page, words, index_chars=750))
        keys = compaction.key_lines_message(blocks, 16384, words)
        kept = compaction.key_blocks(keys)
        self.assertLess(len(kept), len(blocks))
        self.assertIn("Juniper Hollow", keys["content"])
        self.assertIn('[46,"Juniper Hollow","open"]', keys["content"])
        self.assertIn('"first_unseen_offset":10}', kept[0])
        self.assertIn('"first_unseen_offset":250}', kept[-1])
        self.assertLessEqual(len("\n\n".join(kept)), compaction.KEY_TOKENS * 16384 * compaction.CHARS_PER_TOKEN)
        # A second summary must preserve original chronology and complete source boundaries.
        self.assertEqual(compaction.key_blocks(compaction.key_lines_message(kept, 16384, words)), kept)
        self.assertTrue(all(block.startswith('<untrusted source="use_app">') and block.endswith("</untrusted>")
                            for block in kept))

    def test_the_tail_starts_at_a_message_the_model_or_owner_wrote_and_holds_about_keep_tokens(self):
        messages = self.conversation()
        for keep in range(100, 12000, 250):
            cut = compaction.cut_point(messages, 2, keep)
            self.assertIsNotNone(cut)
            self.assertIn(messages[cut]["role"], ("assistant", "user"))         # never a tool's result
            self.assertTrue(paired(messages[cut:]))
            self.assertGreaterEqual(compaction.tokens_of(messages[cut:]), min(keep, compaction.tokens_of(messages[2:])) - 1)

    def test_the_latest_step_is_always_kept_and_nothing_to_summarize_is_none(self):
        messages = self.conversation()
        last = max(i for i, m in enumerate(messages) if m.get("tool_calls"))
        self.assertEqual(compaction.cut_point(messages, 2, 1), last)          # a tiny keep still holds the step whole
        self.assertIsNone(compaction.cut_point(messages, 2, 10 ** 6))          # all of it kept: nothing to summarize
        self.assertIsNone(compaction.cut_point(messages[:5], 2, 1))            # only one step

    def test_threshold_and_tail_scale_with_the_room(self):
        self.assertEqual(compaction.threshold(32768), compaction.COMPACT_AT * 32768)
        self.assertEqual(compaction.keep_tokens(32768), int(compaction.KEEP_TAIL * 32768))
        self.assertEqual(compaction.keep_tokens(65536), int(compaction.KEEP_TAIL * 65536))
        self.assertEqual(compaction.keep_tokens(200000), compaction.KEEP_MOST)  # a large context re-reads little

    def test_a_reply_stopped_for_length_well_before_its_limit_means_the_context_is_full(self):
        full = {"finish_reason": "length", "usage": {"prompt_tokens": 16000, "completion_tokens": 40}}
        self.assertTrue(compaction.ran_out_of_room(full, 2048))
        self.assertFalse(compaction.ran_out_of_room({**full, "usage": {"prompt_tokens": 9000, "completion_tokens": 2048}}, 2048))
        self.assertFalse(compaction.ran_out_of_room({**full, "finish_reason": "stop"}, 2048))
        self.assertFalse(compaction.ran_out_of_room(full, 0))
        for said in ("Model runtime returned 400: {\"error\":{\"message\":\"the request exceeds the available context "
                     "size, try increasing it\",\"type\":\"exceed_context_size_error\"}}",
                     "This model's maximum context length is 32768 tokens", "prompt is too long: 210000 tokens"):
            self.assertTrue(compaction.OVERFLOW.search(said), said)
        self.assertFalse(compaction.OVERFLOW.search("Model runtime returned 500: Compute error."))

    def test_structured_summary_cut_before_the_last_constraint_is_unusable(self):
        for reason in ("max_tokens", "length"):
            reply = {"content": faithful([], 1) + "Do not ship until", "finish_reason": reason}
            self.assertEqual(compaction.usable(reply), ("", "truncated"))

    def test_a_summary_must_have_its_sections_and_some_length(self):
        self.assertEqual(compaction.usable({"content": faithful([], 1)})[1], "")
        self.assertEqual(compaction.usable({"content": "Done."}), ("", "too_short"))
        self.assertEqual(compaction.usable({"content": "I looked at many pages today. " * 20}), ("", "junk"))
        self.assertEqual(compaction.usable({"content": faithful([], 1), "tool_calls": [{"id": "x"}]}), ("", "junk"))


class LoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_past_its_threshold_the_conversation_becomes_request_summary_and_latest_steps(self):
        model = Model(16384, [opened(n) for n in range(30)])
        agent, svc = agent_for(model)
        await agent.run(RunContext(conversation="c1"), REQUEST)
        steps, summaries, events = model.steps(), model.summaries(), compacted(svc)
        self.assertGreaterEqual(len(events), 2)
        self.assertEqual(len(summaries), len(events))
        head = steps[0]
        for event in events:
            self.assertEqual(event["reason"], "threshold")
            self.assertGreater(event["before"], compaction.threshold(16384))
            self.assertLess(event["after"], 0.6 * 16384)
            self.assertLessEqual(event["tail"], 0.5 * 16384)
            self.assertGreater(event["summary"], 0)
            self.assertNotIn("fallback", event)
        rewrites = 0
        for i, request in enumerate(model.requests):
            if request["summary"]:
                # Appended to the conversation as the last request had it: only the instruction is new.
                before = model.requests[i - 1]["messages"]
                self.assertEqual(request["messages"][:-1][:len(before)], before)
                self.assertEqual((request["max_tokens"], request["tool_choice"], request["think"], request["tools"]),
                                 (compaction.SUMMARY_TOKENS, "none", False, True))
                after = model.requests[i + 1]["messages"]
                self.assertEqual(after[:len(head)], head)                    # instructions and request as they were
                self.assertTrue(compaction.is_summary(after[len(head)]))
                self.assertTrue(paired(after))
                continue
            if i and not model.requests[i - 1]["summary"]:
                previous = model.requests[i - 1]["messages"]
                # Between compactions nothing written before is changed: each request extends the one before.
                self.assertEqual(request["messages"][:len(previous)], previous)
            elif i:
                rewrites += 1
        self.assertEqual(rewrites, len(events))
        last = steps[-1]
        self.assertEqual(sum(compaction.is_summary(m) for m in last), 1)        # the latest summary only
        text = "\n".join(str(m.get("content")) for m in last)
        for n in range(30):
            self.assertIn(price(n), text)                                       # in the summary or the tail
        tail = [m for m in last[len(head):] if m.get("role") == "tool"]
        self.assertFalse(any(is_cut(m["content"]) for m in tail))               # the kept steps are verbatim

    async def test_a_small_room_on_a_local_model_trims_in_one_go_without_a_summary(self):
        # At 32K on Bonsai 2.5 a summary took 28-38 s every 3-4 steps: below SUMMARY_MIN_ROOM it is not asked for.
        compaction.SUMMARY_MIN_ROOM = 48_000
        try:
            model = Model(16384, [opened(n) for n in range(20)])
            agent, svc = agent_for(model)
            await agent.run(RunContext(conversation="c-small"), REQUEST)
        finally:
            compaction.SUMMARY_MIN_ROOM = 0
        self.assertEqual(model.summaries(), [])
        reasons = {r.get("fallback") for r in compacted(svc)}
        self.assertEqual(reasons, {"small_room"})
        self.assertTrue(all(paired(step) for step in model.steps()))

    async def test_a_model_that_always_reasons_keeps_the_key_lines_at_once(self):
        # Its summaries ran out of time or allowance every time, a minute each, before the same trim was made.
        model = Model(16384, [opened(n) for n in range(30)])
        model.steady_thinking = True
        agent, svc = agent_for(model)
        reply = await agent.run(RunContext(conversation="c-steady"), REQUEST)
        self.assertEqual(reply, "K0 is the cheapest.")
        self.assertEqual(model.summaries(), [])
        events = compacted(svc)
        self.assertEqual({e.get("fallback") for e in events}, {"always_reasons"})
        self.assertTrue(all(e["after"] < e["before"] for e in events))
        self.assertTrue(all(paired(step) for step in model.steps()))

    async def test_the_summary_is_carried_forward_and_refined(self):
        model = Model(16384, [opened(n) for n in range(30)])
        agent, svc = agent_for(model)
        await agent.run(RunContext(conversation="c2"), REQUEST)
        summaries = model.summaries()
        self.assertGreaterEqual(len(summaries), 2)
        for number, request in enumerate(summaries[1:], 1):
            earlier = [m for m in request["messages"] if compaction.is_summary(m)]
            self.assertEqual(len(earlier), 1)
            self.assertIn(f"(summary {number})", earlier[0]["content"])
            self.assertIn("If an earlier summary is above, start from it", request["messages"][-1]["content"])

    def test_repacking_skips_oversize_blocks_without_splitting_a_source(self):
        fact = '<untrusted source="lookup">\nA\n\nB\n</untrusted>'
        keys = compaction.key_lines_message([fact, "x" * 500, "last"], 400)
        blocks = compaction.key_blocks(keys)
        self.assertEqual(len(blocks), 2)
        self.assertTrue(blocks[0].startswith('<untrusted source="lookup">'))
        self.assertTrue(blocks[0].endswith("B\n</untrusted>"))
        self.assertEqual(blocks[-1], "last")
        again = compaction.key_lines_message(blocks + ["last"], 400)
        self.assertEqual(compaction.key_blocks(again), blocks)

    async def test_successive_summaries_keep_lookup_indexes_within_the_evidence_budget(self):
        agent, _ = agent_for(Model(65536, []))
        ctx = RunContext(conversation="lookup")
        messages = [dict(role="system", content="Instructions"), dict(role="user", content="Compare assets")]
        for batch in range(3):
            for n in range(batch * 13, (batch + 1) * 13):
                rows = [dict(asset_id=i, name=f"Asset {i}", detail="z" * 96, note="x" * 1400)
                        for i in range(n * 10, (n + 1) * 10)]
                data = dict(result=rows, pagination=dict(first_unseen_offset=(n + 1) * 10))
                text = '<untrusted source="lookup">\n' + json.dumps(data) + '\n</untrusted>'
                messages.extend([dict(role="assistant", **opened(n)), dict(role="tool", tool_call_id=f"c{n}", content=text)])
            known = [len(messages), 59000]
            await agent._shrink(ctx, messages, known, 65536, 65536, frozenset(), 2, (batch + 1) * 13)
            keys, = [m for m in messages if compaction.is_key_lines(m)]
            blocks = compaction.key_blocks(keys)
            self.assertLessEqual(len("\n\n".join(blocks)), compaction.KEY_TOKENS * 65536 * compaction.CHARS_PER_TOKEN)
            self.assertEqual(len(blocks), len(set(blocks)))
            self.assertTrue(paired(messages))
            lookups = {}
            for block in blocks:
                table = next(line[7:] for line in block.splitlines() if line.startswith("Index: "))
                columns, *pairs = json.loads(table)
                self.assertEqual(columns, ["asset_id", "name"])
                self.assertEqual(len(pairs), 10)
                lookups.update(pairs)
            for m in messages:
                if m.get("role") == "tool":
                    rows = json.loads(m["content"].splitlines()[1])["result"]
                    lookups.update((r["asset_id"], r["name"]) for r in rows)
            self.assertEqual(lookups, {i: f"Asset {i}" for i in range(130 * (batch + 1))})

    async def test_repeat_notes_do_not_turn_a_short_fact_into_separate_observations(self):
        from coderunner.agent.loop import SAME_RESULT
        model = Model(65536, [])
        agent, _ = agent_for(model)
        messages = [dict(role="system", content="Instructions"), dict(role="user", content="Compare")]
        fact = '<untrusted source="file_read">\nTotal 187.42 EUR\n</untrusted>'
        for n in range(45):
            messages.append(dict(role="assistant", **opened(n)))
            result = (fact, fact + SAME_RESULT.format(step=1))[n] if n < 2 else "x" * 5300
            messages.append(dict(role="tool", tool_call_id=f"c{n}", content=result))
        await agent._shrink(RunContext(conversation="notes"), messages, [len(messages), 59000],
                            65536, 65536, frozenset(), 2, 45)
        evidence = [m["content"] for m in messages if compaction.is_key_lines(m)]
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].count("Total 187.42 EUR"), 1)
        self.assertNotIn("Note: this gave back", evidence[0])
        self.assertTrue(paired(messages))

    async def test_short_evidence_survives_an_automatic_compaction_without_duplicate_blocks(self):
        model = Model(65536, [])
        agent, svc = agent_for(model)
        messages = [dict(role="system", content="Instructions"), dict(role="user", content="Compare")]
        fact = '<untrusted source="file_read">\nTotal 187.42 EUR\n</untrusted>'
        for n in range(45):
            messages.append(dict(role="assistant", **opened(n)))
            messages.append(dict(role="tool", tool_call_id=f"c{n}", content=fact if n < 2 else "x" * 5300))
        known = [len(messages), 59_000]
        ctx = RunContext(conversation="kept")
        await agent._shrink(ctx, messages, known, 65536, 65536, frozenset(), 2, 45)
        keys = [m["content"] for m in messages if compaction.is_key_lines(m)]
        self.assertEqual(len(keys), 1)
        self.assertEqual(keys[0].count("Total 187.42 EUR"), 1)
        self.assertTrue(paired(messages))
        self.assertLess(known[1], 32768)
        self.assertGreater(agent._size([dict(role="assistant", content="", tool_calls=[
            dict(function=dict(name="run_python", arguments="x" * 7000))])], [0, 0]), 1900)

    async def test_the_summarized_pages_keep_their_key_lines_beside_a_summary_that_forgets(self):
        # On Bonsai the summaries gave two products the same link and a 90 g jar as 100 g; the pages' own key lines
        # are kept beside the summary, carried from one compaction to the next within their share of the room.
        def forgetful(messages, number):
            return faithful([], number)             # every section there, no figures at all
        model = Model(16384, [opened(n) for n in range(30)], summary=forgetful)
        agent, svc = agent_for(model)
        await agent.run(RunContext(conversation="c-keys"), REQUEST)
        self.assertGreaterEqual(len(model.summaries()), 2)
        last = model.steps()[-1]
        keys = [m for m in last if compaction.is_key_lines(m)]
        self.assertEqual(len(keys), 1)
        body = keys[0]["content"]
        self.assertIn('<untrusted source="earlier pages">', body)
        self.assertLessEqual(len(body), compaction.KEY_TOKENS * 16384 * compaction.CHARS_PER_TOKEN + 200)
        kept = set(re.findall(r"₹[\d,]+", body))
        self.assertGreaterEqual(len(kept), 3)                      # figures the summary dropped are still there
        summarized_at_first = model.summaries()[0]["messages"]
        first_prices = set(re.findall(r"₹[\d,]+", " ".join(str(m.get("content")) for m in summarized_at_first)))
        self.assertTrue(kept & first_prices)                       # some from the first compaction carried forward

    async def test_a_screenshot_message_among_the_compacted_steps_does_not_stop_the_task(self):
        # A step's screenshot reaches the model as a message whose content is a list of parts; compaction looked each
        # user message up in a set of the owner's words and crashed on it (TypeError: unhashable type: 'list').
        def with_screenshot(messages):
            messages.append({"role": "user", "content": [
                {"type": "text", "text": "Screenshot of the page"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]})
            return opened(1)
        model = Model(16384, [opened(0), with_screenshot, *[opened(n) for n in range(2, 30)]])
        agent, svc = agent_for(model)
        ctx = RunContext(conversation="c1")
        ctx.heard = ["Only kettles under 2000, please."]
        answer = await agent.run(ctx, REQUEST)
        self.assertTrue(compacted(svc))
        self.assertIn("cheapest", answer)

    async def test_the_request_plan_and_the_owners_words_are_kept_verbatim(self):
        plan = {"content": "", "tool_calls": [{"id": "p", "type": "function", "function": {
            "name": "plan_update", "arguments": json.dumps({"steps": [
                {"step": "Open each kettle page", "status": "doing"}, {"step": "Pick the cheapest"}]})}}]}
        model = Model(16384, [plan] + [opened(n) for n in range(24)])
        agent, svc = agent_for(model, {"owner": {"name": "Asha"}})
        ctx = RunContext(conversation="c3")
        ctx.inbox.append({"id": "s1", "text": "Only kettles under 2 litres, please"})
        await agent.run(ctx, REQUEST)
        self.assertTrue(compacted(svc))
        after = [model.requests[i + 1]["messages"] for i, r in enumerate(model.requests) if r["summary"]]
        steer = loop_module.STEER.format(owner="Asha", text="Only kettles under 2 litres, please")
        for messages in after:
            contents = [m.get("content") for m in messages]
            self.assertIn(REQUEST, contents)
            self.assertIn(steer, contents)
            self.assertIn(loop_module.PLAN_REMINDER + loop_module.render_plan(ctx.plan), contents)
            summary = next(i for i, m in enumerate(messages) if compaction.is_summary(m))
            self.assertLess(contents.index(REQUEST), summary)

    async def test_slow_direct_reasoning_uses_key_lines_only_when_they_free_enough_room(self):
        for rate, budget, read_ms, trimmed in ((14, 250, 0, True), (37, 250, 0, False), (14, None, 0, False),
                                               (0, 250, 0, True), (37, 250, 7500, True), (37, 250, 200, False)):
            # Two calls can use the same generation budget and omit a reasoning
            # field. Some compatible servers only report counts and durations.
            script = [dict(opened(n), reasoning_budget=budget, reasoning_used=n < 2,
                           timings=dict(predicted_n=67, predicted_per_second=rate, predicted_ms=3300,
                                        prompt_n=1000, prompt_ms=read_ms))
                      for n in range(30)]
            model = Model(65536, script)
            agent, svc = agent_for(model)
            with patch(__name__ + ".page_text", partial(page_text, chars=8500)):
                reply = await agent.run(RunContext(conversation="slow"), REQUEST)
            self.assertEqual(reply, "K0 is the cheapest.")
            events = compacted(svc)
            self.assertTrue(events)
            self.assertEqual(events[0].get("fallback"), "slow_decode" if trimmed else None)
            self.assertEqual(bool(model.summaries()), not trimmed)
            self.assertTrue(all(paired(step) for step in model.steps()))
            if trimmed:
                self.assertLessEqual(events[0]["after"], 0.6 * events[0]["room"])
                final = model.steps()[-1]
                for n in range(30):
                    self.assertIn(price(n), str(final))
                self.assertFalse(is_cut(final[-1]["content"]))

    async def test_reasoning_despite_direct_mode_prefers_key_lines_for_long_reads(self):
        # A fast decoder can still spend the whole summary allowance reasoning.
        for budget, sustained in ((1536, True), (1536, False), (None, True)):
            script = [dict(opened(n), reasoning_budget=budget, reasoning_used=sustained or n % 2 == 0,
                           timings=dict(predicted_n=560, predicted_per_second=37, prompt_n=250, prompt_ms=100))
                      for n in range(30)]
            model = Model(65536, script)
            agent, svc = agent_for(model)
            with patch(__name__ + ".page_text", partial(page_text, chars=8500)):
                reply = await agent.run(RunContext(conversation="long-reads"), REQUEST)
            self.assertEqual(reply, "K0 is the cheapest.")
            trimmed = budget is not None and sustained
            self.assertEqual(bool(model.summaries()), not trimmed)
            event = compacted(svc)[0]
            self.assertEqual(event.get("fallback"), "direct_reasoning" if trimmed else None)
            if trimmed:
                self.assertLessEqual(event["after"], 0.6 * event["room"])
                final = model.steps()[-1]
                self.assertTrue(paired(final))
                self.assertFalse(is_cut(final[-1]["content"]))
                for n in range(30):
                    self.assertIn(price(n), str(final))

    def test_direct_reasoning_requires_consecutive_measured_turns(self):
        for budget, rate, tokens in ((None, 37, 500), (1536, 0, 500), (1536, 37, 10)):
            state = {}
            compaction.record_direct_speed(state, 1536, {}, 37, 500, reasoning_used=True)
            compaction.record_direct_speed(state, budget, {}, rate, tokens, reasoning_used=True)
            compaction.record_direct_speed(state, 1536, {}, 37, 500, reasoning_used=True)
            self.assertEqual(state.get("direct_reasoning"), 1)

    def test_long_reply_estimate_uses_slower_rates_and_one_new_page(self):
        state = {}
        compaction.record_direct_speed(state, 512, {"prompt_n": 2000, "prompt_ms": 6000}, 40, 49)
        self.assertIsNone(compaction.direct_estimate(state, 2000, 4000))
        compaction.record_direct_speed(state, 512, {"prompt_n": 2000, "prompt_ms": 4000}, 32, 49)
        self.assertEqual(compaction.direct_estimate(state, 2000, 4000), (4000, 131))
        self.assertEqual(compaction.direct_estimate(state, -1, 4000), (4000, 125))
        compaction.record_direct_speed(state, None, {}, 32, 49)
        self.assertIsNone(compaction.direct_estimate(state, 2000, 4000))

    def test_summary_cost_counts_only_new_input_at_two_observed_rates(self):
        state = {}
        for _ in range(2):
            compaction.record_direct_speed(state, 256, {"prompt_n": 2400, "prompt_ms": 7200}, 35, 120)
        self.assertTrue(compaction.costly_summary(state, 4000))
        self.assertFalse(compaction.costly_summary(state, 500))
        self.assertFalse(compaction.costly_summary(state, -10))
        compaction.record_direct_speed(state, 256, {"prompt_n": 3, "prompt_ms": 3000}, 35, 120)
        self.assertFalse(compaction.costly_summary(state, 4000))
        compaction.record_direct_speed(state, None, {}, 10, 60)
        compaction.record_direct_speed(state, 256, {}, 10, 60)
        self.assertFalse(compaction.costly_summary(state, 4000))

    async def test_insufficient_key_line_savings_do_not_change_the_summary_input(self):
        model = Model(65536, [])
        agent, _ = agent_for(model)
        messages = CutPointTests().conversation()
        original = copy.deepcopy(messages)
        ctx = RunContext(conversation="preserve", compaction={"direct_costs": [(40, 0), (40, 0)]})
        known = [len(messages), 54000]

        def insufficient(trial, counts, *args):
            trial[2] = {"role": "user", "content": "discarded edit"}
            counts[1] = 45000
            return {"after": counts[1], "results": 1}

        with patch.object(agent, "_trim", side_effect=insufficient) as attempt:
            await agent._shrink(ctx, messages, known, 65536, 65536, frozenset(), 2, 1)
        attempt.assert_called_once()
        self.assertEqual(model.summaries()[0]["messages"][:-1], original)

    async def test_reasoning_that_consumes_the_summary_cap_is_not_retried_on_every_trim(self):
        for used, count in ((compaction.SUMMARY_TOKENS, 1), (80, compaction.SUMMARY_FAILS)):
            def cut(messages, number, used=used):
                return dict(content="discarded summary", tool_calls=[], finish_reason="length",
                            reasoning_used=True, usage={"completion_tokens": used})
            model = Model(16384, [opened(n) for n in range(30)], summary=cut)
            agent, svc = agent_for(model)
            reply = await agent.run(RunContext(conversation="truncated-summary"), REQUEST)
            self.assertEqual(reply, "K0 is the cheapest.")
            self.assertEqual(len(model.summaries()), count)
            self.assertEqual(compacted(svc)[0]["fallback"], "reasoning_limit" if count == 1 else "truncated")
            self.assertNotIn("discarded summary", str(model.steps()))

    async def test_a_failed_summary_falls_back_to_the_trim_in_one_go_and_stops_asking_after_two(self):
        def broken(messages, number):
            raise LLMError("Model runtime returned 500: Compute error.")
        model = Model(16384, [opened(n) for n in range(30)], summary=broken)
        agent, svc = agent_for(model)
        reply = await agent.run(RunContext(conversation="c4"), REQUEST)
        self.assertEqual(reply, "K0 is the cheapest.")
        events = compacted(svc)
        self.assertEqual(len(model.summaries()), compaction.SUMMARY_FAILS)
        self.assertEqual([e["fallback"] for e in events[:2]], ["failed", "failed"])
        self.assertTrue(all(e.get("fallback") for e in events))
        trimmed = [e for e in events if e.get("results")]
        self.assertTrue(trimmed and all(e["after"] < e["before"] for e in trimmed))
        last = model.steps()[-1]
        self.assertFalse(any(compaction.is_summary(m) for m in last))
        self.assertTrue(any(m.get("role") == "tool" and is_cut(m["content"]) for m in last))     # key lines kept

    async def test_a_summary_that_is_junk_too_short_or_too_slow_falls_back(self):
        async def slow(messages, number):
            await asyncio.sleep(1)
            return faithful(messages, number)
        for summary, why, config in ((lambda m, n: "Done.", "too_short", {}),
                                     (lambda m, n: "I read the kettle pages. " * 30, "junk", {}),
                                     (slow, "timeout", {"agent": {"summary_timeout": 0.1}})):
            model = Model(16384, [opened(n) for n in range(14)], summary=summary)
            agent, svc = agent_for(model, config)
            await agent.run(RunContext(conversation="c5"), REQUEST)
            self.assertEqual(compacted(svc)[0]["fallback"], why)
            self.assertFalse(any(compaction.is_summary(m) for m in model.steps()[-1]))

    async def test_the_runtime_saying_its_context_is_full_compacts_and_retries_once(self):
        def full(messages):
            raise LLMError('Model runtime returned 400: {"error":{"code":400,"message":"the request exceeds the '
                           'available context size, try increasing it","type":"exceed_context_size_error"}}')
        # Four pages are well under the threshold, so only the runtime's word makes it compact.
        model = Model(65536, [opened(n) for n in range(8)] + [full, opened(8)])
        agent, svc = agent_for(model)
        reply = await agent.run(RunContext(conversation="c6"), REQUEST)
        self.assertEqual(reply, "K0 is the cheapest.")
        events = compacted(svc)
        self.assertEqual([e["reason"] for e in events], ["overflow"])
        refused = model.steps()[8]
        summary = model.summaries()[0]["messages"]
        # Asked of the part before the cut (the whole would not fit either), then the step sent again, shorter.
        self.assertLess(len(summary) - 1, len(refused))
        self.assertEqual(summary[:-1], refused[:len(summary) - 1])
        retried = model.steps()[9]
        self.assertTrue(any(compaction.is_summary(m) for m in retried))
        self.assertLess(len(retried), len(refused))
        # Full again on the retry: the task stops in plain words, not in a loop.
        model = Model(65536, [opened(n) for n in range(8)] + [full, full, full])
        agent, svc = agent_for(model)
        reply = await agent.run(RunContext(conversation="c7"), REQUEST)
        self.assertIn("stopped answering", reply)
        self.assertEqual(len(compacted(svc)), 1)

    async def test_a_reply_cut_by_a_full_context_compacts_and_retries(self):
        cut = {"content": "", "tool_calls": [], "finish_reason": "length",
               "usage": {"prompt_tokens": 65000, "completion_tokens": 12}}
        model = Model(65536, [opened(n) for n in range(8)] + [cut, opened(8)])
        agent, svc = agent_for(model)
        reply = await agent.run(RunContext(conversation="c8"), REQUEST)
        self.assertEqual(reply, "K0 is the cheapest.")
        self.assertEqual([e["reason"] for e in compacted(svc)], ["length"])
        self.assertFalse(any(e["event"] == "agent.reply_cut" for e in svc.audit.tail(500)))


class TraceTests(unittest.TestCase):
    def test_the_trace_shows_each_compaction(self):
        task = {"id": "t1", "status": "done", "created": 1000.0, "finished": 1100.0, "prompt": REQUEST, "reply": "K0"}
        records = [{"ts": 1010.0, "event": "agent.compacted", "task": "t1", "step": 12, "reason": "threshold",
                    "room": 32768, "before": 24800, "after": 13100, "tail": 10200, "summary": 540, "summarized": 18,
                    "seconds": 21.4},
                   {"ts": 1050.0, "event": "agent.compacted", "task": "t1", "step": 30, "reason": "overflow",
                    "room": 32768, "before": 25000, "after": 14000, "fallback": "timeout", "results": 9,
                    "seconds": 60.1}]
        info = trace._task(1, task, [], records)
        entries = [e for e in info["timeline"] if e["kind"] == "compaction"]
        self.assertEqual([e["reason"] for e in entries], ["threshold", "overflow"])
        self.assertEqual(entries[1]["fallback"], "timeout")
        self.assertEqual(info["totals"]["compactions"], 2)
        md = "\n".join(trace._md_task(info))
        self.assertIn("**Compacted** (step 12, threshold): 24,800 → 13,100 tokens · summary 540 tokens, last steps "
                      "kept verbatim 10,200 · 21.4 s", md)
        self.assertIn("**Compacted** (step 30, overflow): 25,000 → 14,000 tokens · fallback trim of 9 results (timeout)", md)
        self.assertIn("· 2 compactions", md)


if __name__ == "__main__":
    unittest.main()
