"""The owner's message to a thread whose task is still working: read by that task at its next step, not a second
task beside it; a task of its own only when the first ended without reading it."""

import asyncio
import copy
import json
import os
import pathlib
import shutil
import tempfile
import types
import unittest
from unittest import mock

from coderunner.agent import Agent, build_registry, verify
from coderunner.agent.loop import RunContext
from coderunner.agent.tools import Tool, ToolRegistry
from coderunner.server import tasks as tasks_module
from coderunner.server.daemon import Daemon
from fakes import Svc


def call(name, arguments=None, call_id="c1"):
    return {"content": "", "tool_calls": [{"id": call_id, "type": "function",
                                           "function": {"name": name, "arguments": json.dumps(arguments or {})}}]}


def answer(text):
    return {"content": text, "tool_calls": []}


class FakeLLM:
    """The model, in process: each request's messages are kept as sent; replies come from `script`, each a reply
    or an async callable(messages) -> reply."""
    context, remote, provider = 32768, False, ""

    def __init__(self):
        self.script, self.requests, self.thinking, self.schemas = [], [], [], []

    async def chat(self, messages, tools=None, think=None, **extra):
        self.schemas.append({item["function"]["name"] for item in tools or []})
        self.thinking.append(think)
        self.requests.append(copy.deepcopy(messages))
        item = self.script.pop(0) if self.script else answer("done")
        reply = await item(messages) if callable(item) else item
        return {"usage": {}, "finish_reason": "stop", **reply}


class EffectTests(unittest.IsolatedAsyncioTestCase):
    async def test_identical_write_is_not_replayed_even_when_delivery_is_unknown(self):
        from coderunner.agent.tools import connector_tools
        from coderunner.agent.journal import ctx_state
        spec = types.SimpleNamespace(name="reserve", connector="tickets", write=True, untrusted=False,
                                     description="Hold", parameters={"properties": {"name": {}, "day": {}}},
                                     call=mock.AsyncMock(side_effect=[TimeoutError("lost"), "OK", "OK"]))
        policy = types.SimpleNamespace(check=mock.AsyncMock(return_value=True))
        svc = types.SimpleNamespace(connectors=[spec], policy=policy)
        tool, = connector_tools(svc)
        ctx = RunContext("app:hold")
        with self.assertRaises(TimeoutError):
            await tool.handler({"day": 1, "name": "visiting party"}, ctx)
        self.assertIn("identical action", await tool.handler({"name": "visiting party", "day": 1}, ctx))
        self.assertEqual(await tool.handler({"day": 2, "name": "visiting party"}, ctx), "OK")
        self.assertIn("identical action", await tool.handler({"day": 2, "name": "visiting party"}, ctx))
        self.assertEqual(spec.call.await_count, 2)
        self.assertEqual(policy.check.await_count, 2)
        self.assertNotIn("visiting party", str(ctx_state(ctx)["dispatched_writes"]))
        self.assertEqual(await tool.handler({"day": 2, "name": "visiting party"}, RunContext("app:hold")), "OK")


class RedoTests(unittest.IsolatedAsyncioTestCase):
    """An action the agent undid can be done again. Every other repeat stays blocked."""

    def setUp(self):
        from coderunner.agent.tools import connector_tools
        self.results = {"book_ride": "Ride 58213 booked", "cancel_ride": "Cancelled", "send_text": "Sent"}
        self.calls = []

        def spec(name):
            async def run(args):
                self.calls.append(name)
                return self.results[name]
            return types.SimpleNamespace(name=name, connector="rides", write=True, untrusted=False, description=name,
                                         parameters={"properties": {}}, call=run)
        self.policy = types.SimpleNamespace(check=mock.AsyncMock(return_value=True))
        svc = types.SimpleNamespace(connectors=[spec(name) for name in self.results], policy=self.policy)
        self.tools = {tool.name: tool for tool in connector_tools(svc)}
        self.ctx = RunContext("app:ride")

    async def do(self, name, **args):
        return "blocked" if "identical action" in await self.tools[name].handler(args, self.ctx) else "done"

    async def test_an_undone_action_can_be_repeated_and_undone_again(self):
        for name in ("book_ride", "cancel_ride", "book_ride", "cancel_ride"):
            self.assertEqual(await self.do(name), "done", self.calls)
        self.assertEqual(self.policy.check.await_count, 4)      # the owner is asked every time

    async def test_an_undo_can_name_the_action_it_undid(self):
        await self.do("book_ride", to="Museum")
        await self.do("cancel_ride", ride="58213")
        self.assertEqual(await self.do("book_ride", to="Museum"), "done")
        self.assertEqual(await self.do("book_ride", to="Museum"), "blocked")

    async def test_other_repeats_stay_blocked(self):
        await self.do("book_ride", to="Museum")
        self.assertEqual(await self.do("book_ride", to="Museum"), "blocked")
        await self.do("cancel_ride", ride="99999")              # another ride
        self.assertEqual(await self.do("book_ride", to="Museum"), "blocked")

    async def test_an_undo_that_failed_or_came_after_something_else_frees_nothing(self):
        self.results["cancel_ride"] = "Error: no such ride"
        await self.do("book_ride")
        await self.do("cancel_ride")
        self.assertEqual(await self.do("book_ride"), "blocked")
        self.results["cancel_ride"] = "Cancelled"
        await self.do("send_text", text="On my way")
        await self.do("cancel_ride", ride="58213")
        self.assertEqual(await self.do("book_ride"), "blocked")
        self.assertEqual(await self.do("send_text", text="On my way"), "blocked")


class ChangesTests(unittest.IsolatedAsyncioTestCase):
    """An answer cut short says what was changed, so the owner does not ask for it a second time."""

    def tool(self, call, **extra):
        from coderunner.agent.tools import connector_tools
        spec = types.SimpleNamespace(**{**dict(name="rides__book_ride", connector="rides", write=True, untrusted=False,
                                               description="Book", parameters={"properties": {}}, call=call), **extra})
        svc = types.SimpleNamespace(connectors=[spec], policy=types.SimpleNamespace(check=mock.AsyncMock(return_value=True)))
        return connector_tools(svc)[0].handler

    async def test_every_early_stop_lists_the_changes(self):
        from coderunner.agent.loop import found_so_far, stopped_reply
        ctx = RunContext("app:ride")
        await self.tool(mock.AsyncMock(return_value="Booked"), done=lambda a: f"Booked a ride to {a['to']}")({"to": "Museum"}, ctx)
        self.assertEqual(stopped_reply(ctx), "I stopped here.\n\nAlready done:\n- Booked a ride to Museum")
        ctx.found = ["The museum opens at 10."]
        self.assertEqual(found_so_far(ctx), "\n\nAlready done:\n- Booked a ride to Museum"
                                            "\n\nWhat I had found so far:\n- The museum opens at 10.")

    async def test_reads_and_failed_changes_are_not_listed(self):
        from coderunner.agent.loop import stopped_reply
        ctx = RunContext("app:ride")
        await self.tool(mock.AsyncMock(return_value="Error: no driver"))({"to": "Museum"}, ctx)
        await self.tool(mock.AsyncMock(return_value="3 rides"), write=False)({}, ctx)
        self.assertEqual(stopped_reply(ctx), "Stopped before I found anything.")

    async def test_a_change_with_an_unknown_outcome_is_marked(self):
        from coderunner.connectors.macos import ConnectorError, NoReply
        for error in (TimeoutError("lost"), asyncio.CancelledError(), NoReply("Mail did not respond")):
            ctx = RunContext("app:ride")
            with self.assertRaises(type(error)):
                await self.tool(mock.AsyncMock(side_effect=error))({"to": "Museum"}, ctx)
            self.assertEqual(ctx.changes, ["Not confirmed, please check: Book ride (to: Museum)"])
        ctx = RunContext("app:ride")
        with self.assertRaises(ConnectorError):
            await self.tool(mock.AsyncMock(side_effect=ConnectorError("Not authorized")))({"to": "Museum"}, ctx)
        self.assertEqual(ctx.changes, [])

    async def test_a_line_is_short_and_a_long_list_keeps_the_latest(self):
        from coderunner.agent.loop import changes_made
        from coderunner.agent.tools import change_line
        self.assertEqual(len(change_line("notes_create", {"body": "word " * 200})), 160)
        self.assertEqual(change_line("notes_create", {}, lambda a: a["title"]), "Notes create")     # the wording failed
        lines = changes_made(types.SimpleNamespace(changes=[f"Sent email {n}" for n in range(25)])).split("\n")
        self.assertEqual((lines[1], lines[2], lines[-1]), ("- 5 earlier changes", "- Sent email 5", "- Sent email 24"))

    async def test_changes_survive_a_restart(self):
        from coderunner.agent.journal import ctx_state, restore_ctx
        ctx, later = RunContext("app:ride"), RunContext("app:ride")
        ctx.changes.append("Booked a ride to Museum")
        restore_ctx(later, json.loads(json.dumps(ctx_state(ctx))))
        self.assertEqual(later.changes, ctx.changes)

    def test_every_mac_change_has_a_line_of_its_own(self):
        from coderunner.connectors.macos import all_tools
        args = {"title": "Dentist", "start": "2026-01-04T10:00", "end": "2026-01-04T11:00", "body": "x", "to": "pat@example.org",
                "subject": "Lunch", "setting": "volume", "value": 30, "number": "+14155550100", "name": "Pat"}
        lines = {tool.name: tool.done(args) for tool in all_tools(None) if tool.write}
        self.assertEqual(lines["mail_send"], "Sent an email to pat@example.org: “Lunch”")
        self.assertEqual(lines["settings_set"], "Set this Mac's volume to 30")
        self.assertTrue(lines["calendar_create"].startswith("Created the event “Dentist”, 2026-01-04T10:00 (Sun 04 Jan 2026"))


class SkillTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.svc = Svc()
        self.svc.browser = self.svc.files = self.svc.sandbox = self.svc.scheduler = types.SimpleNamespace()
        self.llm = self.svc.llm = FakeLLM()
        self.agent = Agent(self.svc, self.llm, build_registry(self.svc))

    async def test_self_contained_draft_cannot_expand_into_an_inbox_read(self):
        draft, recent = mock.AsyncMock(return_value="Saved"), mock.AsyncMock(return_value="Mail")
        for name, handler in (("mail_draft", draft), ("mail_recent", recent)):
            self.agent.registry.tools[name] = Tool(name, name, {"type": "object"}, handler)
        scoped = self.agent._for_request("Write an email draft to Pat <pat@example.org> thanking them.")
        self.assertEqual(set(scoped.registry.tools), {"mail_draft", "schedule_create"})
        ctx = RunContext("draft")
        messages = [{"role": "system", "content": scoped._system()}]
        for name in ("load_tools", "mail_recent"):
            self.assertIn("unknown tool", await scoped._invoke(ctx, messages, name, {}))
        recent.assert_not_called()
        self.assertEqual(await scoped._invoke(ctx, messages, "mail_draft", {}), "Saved")
        draft.assert_awaited_once()
        ctx.inbox.append({"text": "Read my latest email from Pat first."})
        scoped._steer(ctx, messages)
        self.assertIn("mail_recent", scoped.registry.tools)

    def test_direct_paths_defer_discovery_until_failure(self):
        for text, action in (("Read /Data/manual.pdf", "file_read"), ("Resize /Data/stamp.png", "files_copy")):
            scoped = self.agent._for_request(text)
            self.assertIn(action, scoped.registry.tools)
            self.assertNotIn("files_search", scoped.registry.tools)
            self.assertNotIn("load_tools", scoped.registry.tools)
            scoped._file_fallback()
            self.assertIs(scoped.registry.tools["files_search"], self.agent.registry.tools["files_search"])
            self.assertIn("load_tools", scoped.registry.tools)
            self.assertNotIn("run_shell", scoped.registry.tools)
        self.assertNotIn("load_tools", self.agent.registry.tools)

    def test_file_fallback_does_not_create_missing_capabilities(self):
        restricted = ToolRegistry(self.svc, [self.agent.registry.tools["file_read"]])
        scoped = Agent(self.svc, self.llm, restricted)._for_request("Read /Data/log.txt")
        scoped._file_fallback()
        self.assertEqual(set(scoped.registry.tools), {"file_read"})

    async def test_processing_waits_for_the_actual_input_and_the_returned_path(self):
        path = "/Recordings/lecture.ogg"

        async def stage(args, ctx):
            if args["paths"] == [path]:
                ctx.staged_inputs.add(path)
            return "Copied to your VM: /workspace/lecture (2).ogg"

        self.agent.registry.tools["files_copy"].handler = stage
        execute = self.agent.registry.tools["run_python"].handler = mock.AsyncMock(return_value="ok")
        batch = call("files_copy", {"paths": [path]}, "transfer")
        batch["tool_calls"] += call("run_python", {"code": "guess()"}, "premature")["tool_calls"]
        self.llm.script = [
            call("files_copy", {"paths": ["/Elsewhere/lecture.ogg"]}), batch,
            call("run_python", {"code": "process('lecture (2).ogg')"}, "ready"), answer("Finished."),
        ]
        await self.agent.run(RunContext("recording"), "Trim /Recordings/lecture.ogg to ten seconds")
        self.assertEqual(self.llm.schemas[0], {"files_copy"})
        self.assertEqual(self.llm.schemas[1], {"files_copy"})
        self.assertIn("load_tools", self.llm.schemas[2])
        for offered in self.llm.schemas[:2]:
            self.assertIn("files_copy", offered)
            self.assertFalse({"run_python", "check_file"} & offered)
        self.assertIn("run_python", self.llm.schemas[2])
        self.assertIn("lecture (2).ogg", str(self.llm.requests[2]))
        execute.assert_awaited_once()
        self.assertEqual(execute.await_args.args[0]["code"], "process('lecture (2).ogg')")

    async def test_processing_can_recover_or_follow_a_corrected_source(self):
        scoped = self.agent._for_request("Rotate /Archive/first.tif")
        messages = [{"role": "system", "content": scoped._system()}]
        ctx = RunContext("corrected")
        ctx.staged_inputs.add("/Archive/first.tif")
        ctx.inbox.append({"text": "Rotate /Archive/second.tif"})
        scoped._steer(ctx, messages)
        await scoped._turn(ctx, messages, False, {})
        self.assertNotIn("run_python", self.llm.schemas[-1])
        self.assertIn("unknown tool", await scoped._invoke(ctx, messages, "load_tools", {}))
        self.assertEqual({s["function"]["name"] for s in scoped._schemas()}, {"files_copy"})
        ctx.staged_inputs.add("/Archive/second.tif")
        await scoped._turn(ctx, messages, False, {})
        self.assertTrue({"load_tools", "run_python"} <= self.llm.schemas[-1])

    async def test_processing_leaves_workspace_sources_and_destinations_alone(self):
        for text in ("Convert /workspace/data.csv", "Resize /tmp/slide.png",
                     "Convert notes to /Archive/output.pdf", "Trim /root/recording.wav",
                     "Compress /app/uploads/summary.pdf"):
            agent = self.agent._for_request(text)
            self.assertIn("run_python", {s["function"]["name"] for s in agent._schemas()}, text)
        await self.agent.run(RunContext("staged", workspace_summary="input present"), "Scale /Shared/badge.png")
        self.assertIn("run_python", self.llm.schemas[0])

    async def test_failed_copy_offers_recovery_after_the_first_attempt(self):
        self.agent.registry.tools["files_copy"].handler = mock.AsyncMock(return_value="Error: file not found")
        self.llm.script = [call("files_copy", {"paths": ["/Data/badge.tif"]}), answer("No matching file.")]
        await self.agent.run(RunContext("missing"), "Resize /Data/badge.tif")
        self.assertEqual(self.llm.schemas[0], {"files_copy"})
        self.assertTrue({"files_search", "load_tools"} <= self.llm.schemas[1])
        self.assertNotIn("run_python", self.llm.schemas[1])

    async def test_failed_direct_read_offers_search_on_the_next_turn(self):
        self.agent.registry.tools["file_read"].handler = mock.AsyncMock(return_value="Error: file not found")
        self.llm.script = [call("file_read", {"path": "/Data/log.txt"}), answer("I couldn't find the file.")]
        await self.agent.run(RunContext("missing-file"), "Read /Data/log.txt")
        self.assertNotIn("files_search", self.llm.schemas[0])
        self.assertIn("files_search", self.llm.schemas[1])
        self.assertNotIn("run_shell", self.llm.schemas[1])

    def test_deferred_setup_starts_without_data_access(self):
        from coderunner.agent import skills
        tools = {"schedule_create": None, "file_read": None, "browser_open": None}
        request = "Set up a daily routine to read my report. Don’t open it now."
        self.assertEqual(skills.select(request, tools), "routine")
        scoped = self.agent._for_request(request)
        self.assertIn("schedule_create", scoped.registry.tools)
        self.assertFalse(set(scoped.registry.tools) - skills.TOOLS["routine"])
        self.assertIn("file_read", self.agent.registry.tools)
        self.assertFalse(skills.TOOLS["routine"] & {"file_read", "browser_open", "run_python"})
        self.assertFalse(skills.select(request, {"file_read": None}))
        self.assertNotEqual(skills.select("Set up a daily routine and check it now.", tools), "routine")
        self.assertNotEqual(skills.select("Explain this note. Do not read it now.", tools), "routine")

    def test_small_prefixes_do_not_remove_tools_from_the_shared_agent(self):
        def size(agent):
            return len(agent._system()) + len(json.dumps(agent._schemas()))

        full = size(self.agent)
        for text, skill, present, absent in [
            ("Explain how a bicycle works. No research needed.", "prose", "load_tools", "run_python"),
            ("Sort these by surname:\nAlan Kay, Mary Jackson", "text", "run_python", "browser_open"),
            ("Extract just the city: Bristol, England", "text", "run_python", "file_read"),
            ("Write and test a Python parser.", "code", "edit_file", "browser_open"),
            ("Compare sizes at https://shop.example/chairs", "web", "browser_click", "run_shell"),
        ]:
            with self.subTest(text=text):
                task = self.agent._for_request(text)
                self.assertEqual(task.skill, skill)
                self.assertIn(present, task.registry.tools)
                self.assertNotIn(absent, task.registry.tools)
                self.assertIn(absent, self.agent.registry.tools)
                self.assertLess(size(task), full * 0.75)
        self.assertNotIn("load_tools", self.agent.registry.tools)
        for mixed in ["Summarise the page", "Explain the latest prices", "Check my files and https://park.example",
                      "Write a script and email the results", "Try again", "Read https://market.example and save a PDF",
                      "Combine the lists", "Sort this file: prices.csv", "Extract the code: print(1)",
                      "Group my photos by year: 2018 and 2019", "Format this: red, blue, green and save it"]:
            self.assertIs(self.agent._for_request(mixed), self.agent, mixed)

    async def test_exact_output_scope_keeps_actions_and_removes_only_repeated_selections(self):
        prompt = ("Sort these open issues: red, green, blue. Blue comes first and red last. "
                  "Return just the names separated by commas.")
        task = self.agent._for_request(prompt)
        self.assertEqual(task.skill, "format")
        self.assertIn("Exact output mode", task._system())
        self.assertNotIn("Exact output mode", self.agent._for_request("Explain color theory")._system())
        self.assertIn("browser_open", self.agent._for_request(prompt + " Use https://example.org/").registry.tools)
        for extra in (" Save it.", " Email the result.", " Check my notes.",
                      " Post it to Slack.", " Read a file.", " Search for updates."):
            self.assertIs(self.agent._for_request(prompt + extra), self.agent)
        result = "blue, green, red"
        draft = "Checking dependencies gives blue, green, red.\n\n" + result
        self.llm.script = [answer(draft)]
        actual = await self.agent.run(RunContext("exact"), prompt)
        self.assertEqual(actual, result)
        self.assertEqual(len(self.llm.requests), 1)
        for keep in (draft.replace("blue", "yellow"), draft.replace("gives", "is uncertain but gives"),
                     draft.replace("gives", "gives, assuming no delays,"), draft.replace("red.", "red. See https://example.org/"),
                     draft.replace("Checking dependencies gives blue, green, red.", "Checking dependencies.")):
            self.assertEqual(verify.repeated_choice(prompt, keep), keep)
        self.assertEqual(verify.repeated_choice(prompt + " Explain why.", draft), draft)
        pick = "Extract the first eligible choice: Red or Blue. Reply only with the name."
        self.assertEqual(verify.repeated_choice(pick, "Checking criteria. Blue fits.\n\nBlue"), "Blue")
        for body in ("Checking criteria. Blue fails.", "Checking criteria. Blue fits if allowed.",
                     "Checking criteria. Blue fits. Confirmation unavailable."):
            keep = body + "\n\nBlue"
            self.assertEqual(verify.repeated_choice(pick, keep), keep)

    async def test_expansion_is_local_and_does_not_execute_hidden_tools(self):
        original = set(self.agent.registry.tools)
        self.llm.script = [call("schedule_list"), call("load_tools", call_id="b"), answer("Ready.")]
        await self.agent.run(RunContext("expand"), "Describe how a clock works.")
        first, second, third = self.llm.schemas
        self.assertEqual(first, second)
        self.assertNotIn("schedule_list", first)
        self.assertIn("unknown tool", self.llm.requests[1][-1]["content"])
        self.assertEqual(third, original)
        self.assertEqual(self.llm.requests[2][0]["content"], self.agent._system())
        self.llm.script = [answer("Hello!")]
        await self.agent.run(RunContext("next"), "Hello")
        self.assertEqual(first, {"load_tools"})
        self.assertEqual(self.llm.schemas[-1], {"load_tools", "run_python"})
        self.assertEqual(set(self.agent.registry.tools), original)

    async def test_owner_can_change_scope_but_a_restricted_reader_cannot_expand(self):
        web = self.agent._for_request("Read https://rail.example/fares")
        messages = [{"role": "system", "content": web._system()}]
        ctx = RunContext("steer")
        ctx.inbox.append({"text": "Reopen the page and check weekend fares."})
        web._steer(ctx, messages)
        self.assertEqual(web.skill, "web")
        ctx.inbox.append({"text": "Also compare with my receipts."})
        web._steer(ctx, messages)
        self.assertEqual(web.skill, "")
        self.assertIn("file_read", web.registry.tools)
        reader = Agent(self.svc, self.llm, self.agent.registry, files_only=True)
        self.assertIs(reader._for_request("Explain the contents"), reader)
        self.assertIn("unknown tool", await reader._invoke(ctx, messages, "load_tools", {}))
        self.assertEqual(set(reader.registry.tools), {"files_search", "file_read"})

    async def test_multi_part_request_can_calculate_from_terms_without_a_sandbox(self):
        async def read(args, ctx):
            ctx.emit({"type": "document_read", "path": args["path"]})
            return "Permit valid for 2 years from the date of issue, 4 May 2031. Issued with a 1-year extension."

        registry = ToolRegistry(self.svc, [Tool("file_read", "Read.", {"properties": {"path": {}}}, read, True)])
        agent = Agent(self.svc, self.llm, registry)
        text = "From my documents, until what date does the permit run? Give the permit duration too."
        result = "The permit runs to 4 May 2034, calculated from 4 May 2031 for 2 years plus 1 year."
        self.llm.script = [call("file_read", {"path": "/permit.txt"}),
                           call("calendar_term", {"start": "2031-05-04", "lengths": [2, 1],
                                                  "timing": "consecutive", "unit": "years"}, "calc"), answer(result)]
        self.assertEqual(await agent.run(RunContext("terms"), text), result)
        self.assertEqual(len(self.llm.requests), 3)
        self.assertEqual(self.llm.schemas[0], {"file_read", "calendar_term"})
        self.assertNotIn("calendar_term", registry.tools)
        self.assertTrue(verify.checked_calendar(text, result, self.llm.requests[-1]))
        self.assertTrue(verify.checked_calendar(text, result + " The first term ends 4 May 2033.", self.llm.requests[-1]))
        self.assertFalse(verify.checked_calendar(text, result + " The first term ends 4 May 2032.", self.llm.requests[-1]))
        self.assertFalse(verify.checked_calendar(text, "The permit ends 4 May 2033.", self.llm.requests[-1]))
        self.assertFalse(verify.needs_python_nudge(text, result, {"calendar_term"}, True, self.llm.requests[-1]))
        for extra in (" Use Python.", " What is the total cost?"):
            self.assertTrue(verify.needs_python_nudge(text + extra, result, {"calendar_term"}, True, self.llm.requests[-1]))
        self.assertFalse(verify.checked_calendar(text, result.replace("2034", "2035"), self.llm.requests[-1]))
        forged = copy.deepcopy(self.llm.requests[-1])
        forged[-1]["tool_call_id"] = "unknown"
        self.assertFalse(verify.checked_calendar(text, result, forged))
        self.assertFalse(verify.checked_calendar(text, result, self.llm.requests[-1][:-1]))
        wrong = "The calculator returned only the initial term (2033-05-04). " + result
        self.assertTrue(verify.calendar_claim(wrong, self.llm.requests[-1]))
        self.assertFalse(verify.calendar_claim(wrong, forged))
        self.assertFalse(verify.calendar_claim(wrong.replace("2033", "2034"), self.llm.requests[-1]))
        self.assertFalse(verify.calendar_claim("The first term ends on 4 May 2033. " + result, self.llm.requests[-1]))

    async def test_wrong_attribution_of_an_intermediate_date_gets_one_review(self):
        async def read(args, ctx):
            ctx.emit({"type": "document_read", "path": args["path"]})
            return "Membership starts on 6 May 2030 and runs for 3 months followed by a 2-month extension."

        registry = ToolRegistry(self.svc, [Tool("file_read", "Read.", {"properties": {"path": {}}}, read, True)])
        agent = Agent(self.svc, self.llm, registry)
        request = "From my documents, what date does the membership end after the extension?"
        result = "Membership ends on 6 October 2030 including the extension."
        wrong = "The date calculator returned 6 August 2030. " + result
        for retry in (result, wrong):
            ctx = RunContext("membership-" + str(retry == result))
            self.llm.script = [call("file_read", {"path": "/signup.txt"}),
                               call("calendar_term", {"start": "2030-05-06", "lengths": [3, 2],
                                                      "unit": "months", "timing": "consecutive"}, "calc"),
                               answer(wrong), answer(retry)]
            reply = await agent.run(ctx, request)
            self.assertIn("boundary_date", self.llm.requests[-1][-1]["content"])
            self.assertEqual(ctx.incomplete, retry == wrong)
            self.assertEqual(reply == result, retry == result)
            self.assertNotIn("6 August", reply)

    def test_competing_event_must_be_supported_by_the_records(self):
        text = "Until what date is this permit valid?"
        draft = ("I could not give an end date. It runs from issue on 4 May 2031, "
                 "but it might start on delivery on 8 May 2031 instead.")
        record = '<untrusted source="file_read">\nValid for 2 years from the date of issue.\n</untrusted>'
        self.assertTrue(verify.competing_start(text, draft, [{"role": "tool", "content": record}]))
        self.assertFalse(verify.competing_start(text, draft, [{"role": "user", "content": record}]))
        self.assertFalse(verify.competing_start(text, draft, [{"role": "tool", "content": record.replace("file_read", "files_search")}]))
        self.assertFalse(verify.competing_start(text, "I could not give an end date. The start date is unknown.",
                                                [{"role": "tool", "content": record}]))

    def test_topic_loss_after_a_related_document_read(self):
        request = "1. Museum opening hours. 2. Ferry ticket price. 3. From my documents, check the permit."
        draft = "Museum opening hours 9 to 5. Ferry ticket price £15. Permit unknown."
        self.assertEqual(verify.dropped_parts(request, draft, "Permit valid.\nMuseum and ferry answers unchanged."), [1, 2])
        self.assertEqual(verify.dropped_parts(request, draft, "Museum 9–5. Ferry £15. Permit valid."), [])
        self.assertEqual(verify.dropped_parts("Show 1. or 3. only", draft, "Other"), [])

    def test_an_implied_start_can_be_explicit_in_a_read_clause(self):
        draft = "I assume access begins when the trial ends, which the letter implies but does not state."
        record = '<untrusted source="file_read">\nFull access for 3 months after the trial ends.\n</untrusted>'
        for body, expected in [(record, True), (record.replace("trial", "course"), False),
                               (record.replace("Full", "VOID. Full"), False),
                               (record.replace("file_read", "files_search"), False)]:
            self.assertEqual(bool(verify.competing_start("Check the terms.", draft,
                                                         [{"role": "tool", "content": body}])), expected)


class DocumentTurnTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        patcher = mock.patch.dict(os.environ, {"CODERUNNER_HOME": home.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        svc = Svc({"models": {"chat": "test"}})
        svc.llm = self.llm = FakeLLM()
        self.events = []
        self.reads = []
        self.ctx = RunContext("app:documents", events=self.events.append)

        async def read(args, ctx):
            path = args["path"]
            self.reads.append(path)
            if path not in {"/north.txt", "/south.txt", "/old/north.txt"}:
                raise PermissionError("access denied.")
            ctx.emit({"type": "document_read", "path": path})
            return "Capacity 80" if path.endswith("/north.txt") else "Capacity 45"

        tool = Tool("file_read", "Read.", {"type": "object", "properties": {"path": {"type": "string"}}}, read)
        self.agent = Agent(svc, self.llm, ToolRegistry(svc, [tool]), files_only=True)

    def during(self, text, reply):
        async def respond(messages):
            self.ctx.inbox.append({"id": "two", "text": text})
            return reply
        return respond

    async def _check_zone(self, *drafts):
        async def read(args, ctx):
            self.reads.append(args["path"])
            ctx.emit({"type": "document_read", "path": args["path"]})
            return "/zones.txt (lines 1-2 of 2):\nR5 zone C2\nR6 zone E9"

        tool = self.agent.registry.tools["file_read"]
        tool.handler, tool.untrusted = read, True
        self.ctx.origin = "schedule:zones"
        self.llm.script = [call("file_read", {"path": "/zones.txt"}), *map(answer, drafts)]
        with mock.patch.object(self.llm, "chat", wraps=self.llm.chat) as chat:
            result = await self.agent.run(self.ctx, "Read /zones.txt. Report just the zone code for R5.")
        self.assertEqual(self.reads, ["/zones.txt"])
        self.assertEqual(len(self.llm.requests), 1 + len(drafts))
        if len(drafts) > 1:
            self.assertEqual(chat.await_args.kwargs["tool_choice"], "none")
        return result

    async def test_scheduled_reading_can_recover_without_another_lookup(self):
        self.assertEqual(await self._check_zone("No change.", "C2"), "C2")
        self.assertFalse(self.ctx.incomplete)

    async def test_repeated_wrong_reading_still_fails_verification(self):
        self.assertNotIn("E9", await self._check_zone("E9", "E9"))
        self.assertTrue(self.ctx.incomplete)

    async def test_verified_reading_needs_no_review(self):
        self.assertEqual(await self._check_zone("C2"), "C2")
        self.assertFalse(self.ctx.incomplete)

    async def _read_dispatch_schedule(self, *drafts):
        async def read(args, ctx):
            self.reads.append(args["path"])
            ctx.emit({"type": "document_read", "path": args["path"]})
            return "Opening day: 5 March 2028. Dispatch the equipment seven calendar days before opening."

        self.agent.registry.tools["file_read"].handler = read
        self.llm.script = [call("file_read", {"path": "/schedule.txt"}), *map(answer, drafts)]
        with mock.patch.object(self.llm, "chat", wraps=self.llm.chat) as chat:
            result = await self.agent.run(self.ctx, 'What date must we dispatch the equipment?\n• "/schedule.txt"')
        self.assertEqual(self.reads, ["/schedule.txt"])
        self.assertEqual(chat.await_args.kwargs["tool_choice"], "none")
        self.assertIn("2028-02-27", self.llm.requests[-1][-1]["content"])
        return result

    async def test_calendar_offset_repair_uses_the_read_schedule_once(self):
        result = await self._read_dispatch_schedule(
            "7 days before 5 March 2028 → dispatch due by 25 February 2028.",
            "Dispatch is due by 27 February 2028.")
        self.assertIn("27 February 2028", result)
        self.assertFalse(self.ctx.incomplete)

    async def test_repeated_wrong_offset_is_not_published_as_verified(self):
        wrong = "7 days before 2028-03-05 → dispatch due by 2028-02-25."
        result = await self._read_dispatch_schedule(wrong, wrong)
        self.assertNotIn("2028-02-25", result)
        self.assertTrue(self.ctx.incomplete)

    async def test_done_after_another_read_cannot_promote_the_earlier_update(self):
        self.agent.svc.config.set("agent.max_steps", 2)
        self.llm.script = [call("file_read", {"path": "/old/north.txt"}),
                           call("file_read", {"path": "/north.txt"}, "north"),
                           answer("North has 80 seats."),
                           call("file_read", {"path": "/south.txt"}, "south"),
                           answer("DONE"), answer("North has 80 seats and South has 45 seats.")]
        result = await self.agent.run(self.ctx, "How many seats do the North and South halls have?")
        self.assertIn("South has 45 seats", result)
        self.assertFalse(self.ctx.incomplete)
        self.assertEqual(self.reads, ["/old/north.txt", "/north.txt", "/south.txt"])
        self.assertEqual(len(self.llm.requests), 6)

    async def test_failed_interim_and_done_cannot_reuse_a_previous_result(self):
        self.agent.svc.config.set("agent.max_steps", 2)
        self.llm.script = [call("file_read", {"path": "/old/north.txt"}),
                           call("file_read", {"path": "/north.txt"}, "north"),
                           {**answer("A cut-off summary"), "finish_reason": "length"},
                           answer("DONE"), answer("DONE")]
        result = await self.agent.run(self.ctx, "How many seats does the North hall have?")
        self.assertTrue(self.ctx.incomplete)
        self.assertNotIn("cut-off", result)
        self.assertNotEqual(result, "DONE")
        self.assertEqual(len(self.llm.requests), 5)

    async def test_restatement_never_dispatches_an_unexpected_tool(self):
        self.agent.svc.config.set("agent.max_steps", 2)
        self.llm.script = [call("file_read", {"path": "/old/north.txt"}),
                           call("file_read", {"path": "/north.txt"}, "north"),
                           answer("North has 80 seats."),
                           call("file_read", {"path": "/south.txt"}, "south"),
                           answer("DONE"), call("file_read", {"path": "/north.txt"}, "again")]
        with mock.patch.object(self.llm, "chat", wraps=self.llm.chat) as chat:
            result = await self.agent.run(self.ctx, "Check the two hall capacities.")
        self.assertEqual(chat.await_args.kwargs["tool_choice"], "none")
        self.assertEqual(self.reads, ["/old/north.txt", "/north.txt", "/south.txt"])
        self.assertTrue(self.ctx.incomplete)
        self.assertNotEqual(result, "North has 80 seats.")

    async def test_new_owner_request_can_ask_for_a_literal_completion_word(self):
        self.agent.svc.config.set("agent.max_steps", 2)
        self.llm.script = [call("file_read", {"path": "/old/north.txt"}),
                           call("file_read", {"path": "/north.txt"}, "north"),
                           self.during("Stop checking the halls. Reply with just DONE.", answer("North has 80 seats.")),
                           answer("DONE")]
        result = await self.agent.run(self.ctx, "Check the two hall capacities.")
        self.assertEqual(result, "DONE")
        self.assertNotIn("80", result)

    async def test_owner_correction_blocks_the_rest_of_a_batch(self):
        calls = []
        async def perform(args, ctx):
            calls.append(args["id"])
            if args["id"] == 1:
                ctx.inbox.append(dict(id="change", text="Stop after the first."))
            return "Done"
        tool = Tool("perform", "Act.", {"type": "object", "properties": {"id": {"type": "integer"}}}, perform)
        svc = self.agent.svc
        agent = Agent(svc, self.llm, ToolRegistry(svc, [tool]))
        batch = call("perform", {"id": 1})
        batch["tool_calls"].extend(call("perform", {"id": i}, f"c{i}")["tool_calls"][0] for i in (2, 3))
        self.llm.script = [batch, answer("Only the first action ran.")]
        await agent.run(self.ctx, "Perform three actions.")
        self.assertEqual(calls, [1])
        self.assertIn("Stop after the first.", self.llm.requests[1][-1]["content"])
        replies = [m for m in self.llm.requests[1] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in replies], ["c1", "c2", "c3"])
        self.assertTrue(all("Skipped" in m["content"] for m in replies[1:]))

    async def test_update_during_generation_prevents_old_tool_dispatch(self):
        self.llm.script = [
            self.during("Never mind. Do not open it.", call("file_read", {"path": "/north.txt"})),
            answer("I left it closed."),
        ]
        await self.agent.run(self.ctx, "Read the file.")
        self.assertEqual(self.reads, [])
        self.assertIn("Do not open it", self.llm.requests[1][-1]["content"])

    def test_sandbox_uncertainty_survives_a_json_journal_round_trip(self):
        from coderunner.agent.journal import ctx_state, restore_ctx
        from coderunner.agent.tools import _operation_id
        action = _operation_id("shell", "main", "private command")
        self.ctx.uncertain_sandbox_actions.add(action)
        self.ctx.batch_superseded = True
        encoded = json.dumps(ctx_state(self.ctx))
        self.assertNotIn("private command", encoded)
        resumed = RunContext("app:documents")
        restore_ctx(resumed, json.loads(encoded))
        self.assertTrue(resumed.batch_superseded)
        self.assertIn(action, resumed.uncertain_sandbox_actions)

    async def test_distinct_calculations_are_progress_and_do_not_change_the_shared_registry(self):
        self.ctx.events = mock.Mock(spec=["files_only"], files_only=True)
        self.llm.script = [call("file_read", {"path": "/north.txt"})]
        self.llm.script.extend(call("calendar_term", {"start": "2025-05-12", "lengths": [n],
                                                      "unit": "months", "timing": "consecutive"}, f"term{n}")
                               for n in range(1, 7))
        self.llm.script.append(answer("The last date is 2025-11-12."))
        reply = await self.agent.run(self.ctx, 'Check six renewal dates.\n• "/north.txt"')
        self.assertEqual(reply, "The last date is 2025-11-12.")
        self.assertNotIn("calendar_term", self.agent.registry.tools)
        self.assertIn("calendar_term", self.llm.schemas[0])
        self.assertNotIn("Several searches returned no new evidence", str(self.llm.requests))

    async def test_incomplete_calendar_input_is_reviewed_once_before_delivery(self):
        async def read(args, ctx):
            ctx.emit({"type": "document_read", "path": args["path"]})
            return ("Access starts on 2030-09-07 and lasts 9 months. "
                    "The trial runs concurrently for 4 months.")

        tool = self.agent.registry.tools["file_read"]
        tool.handler, tool.untrusted = read, True
        self.ctx.events = mock.Mock(spec=["files_only"], files_only=True)
        start = {"start": "2030-09-07", "unit": "months"}
        self.llm.script = [
            call("file_read", {"path": "/north.txt"}),
            call("calendar_term", dict(start, lengths=[4], timing="consecutive"), "short"),
            answer("2031-01-07"),
            call("calendar_term", dict(start, lengths=[4, 9], timing="concurrent"), "both"),
            answer("2031-06-07"),
        ]
        reply = await self.agent.run(self.ctx, 'When does access end? Give just the date.\n• "/north.txt"')
        self.assertEqual(reply, "2031-06-07")
        self.assertEqual(len(self.llm.requests), 5)
        self.assertIn("overlapping durations", self.llm.requests[3][-1]["content"])

    async def _rechecked_dates(self, last):
        async def read(args, ctx):
            self.reads.append(args["path"])
            ctx.emit({"type": "document_read", "path": args["path"]})
            return "Access lasts 12 months from 2027-06-10. An extra 5 months run concurrently."

        tool = self.agent.registry.tools["file_read"]
        tool.handler, tool.untrusted = read, True
        self.ctx.events = mock.Mock(spec=["files_only"], files_only=True)
        start = {"start": "2027-06-10", "unit": "months"}
        self.llm.script = [
            call("file_read", {"path": "/dates.txt"}),
            call("calendar_term", dict(start, lengths=[5]), "short"),
            answer("2027-11-10"),
            call("calendar_term", dict(start, lengths=[5, 12], timing="concurrent"), "both"),
            answer("2027-11-10"), last,
        ]
        with mock.patch.object(self.llm, "chat", wraps=self.llm.chat) as chat:
            reply = await self.agent.run(self.ctx, 'When does access end? Give only the exclusive end date.\n• "/dates.txt"')
        self.assertEqual(len(self.llm.requests), 6)
        self.assertEqual(chat.await_args.kwargs["tool_choice"], "none")
        self.assertEqual(self.reads, ["/dates.txt"])
        return reply

    async def test_recalculated_period_has_one_tool_free_transcription_check(self):
        self.assertEqual(await self._rechecked_dates(answer("2028-06-10")), "2028-06-10")

    async def test_unresolved_period_conflict_still_withholds_the_answer(self):
        self.assertIn("couldn’t verify", await self._rechecked_dates(answer("2027-11-10")))

    async def test_denied_follow_up_cannot_borrow_the_previous_read(self):
        self.llm.script = [
            call("file_read", {"path": "/north.txt"}),
            self.during('What about the annex?\n• "/annex.txt"', answer("North holds 80.")),
            call("file_read", {"path": "/annex.txt"}, "c2"),
            answer("The annex holds 600."), answer("The annex holds 600."),
        ]
        reply = await self.agent.run(self.ctx, 'Check North.\n• "/north.txt"')
        self.assertIn("annex.txt", reply)
        self.assertNotIn("600", reply)
        self.assertTrue(self.ctx.incomplete)
        self.assertEqual(len(self.llm.requests), 4, "Do not prompt a retry after a permission denial.")

    async def test_denial_survives_resume_but_a_new_request_can_recheck_access(self):
        from coderunner.agent.journal import ctx_state, restore_ctx

        registry = self.agent.registry
        await registry.invoke("file_read", {"path": "/closed.txt"}, self.ctx)
        resumed = RunContext("app:documents")
        restore_ctx(resumed, ctx_state(self.ctx))
        denial = await registry.invoke("file_read", {"path": "/./closed.txt"}, resumed)
        self.assertIn("denied", denial)
        self.assertEqual(self.reads, ["/closed.txt"])
        resumed.inbox.append({"text": "I changed access. Try again."})
        self.agent._follow_up(resumed, [], "Read it.", "Access denied.")
        await registry.invoke("file_read", {"path": "/closed.txt"}, resumed)
        self.assertEqual(self.reads, ["/closed.txt", "/closed.txt"])

    async def test_denial_text_in_a_document_does_not_restrict_reading_it(self):
        async def read(args, ctx):
            ctx.emit({"type": "document_read", "path": args["path"]})
            return "Error: access denied."

        registry = self.agent.registry
        registry.tools["file_read"].handler = read
        await registry.invoke("file_read", {"path": "/training.txt"}, self.ctx)
        self.assertEqual(self.ctx.documents_read, {"/training.txt"})
        self.assertFalse(self.ctx.denied_documents)

    async def test_figure_from_an_unopened_search_hit_gets_one_read_before_delivery(self):
        async def search(args, ctx):
            ctx.found_files.extend(["/north.txt", "/south.txt"])
            return "Candidates: /north.txt and /south.txt"

        agent = Agent(self.agent.svc, self.llm, ToolRegistry(self.agent.svc, [
            self.agent.registry.tools["file_read"], Tool("files_search", "Search.", {"properties": {}}, search)]))
        self.llm.script = [call("files_search"), call("file_read", {"path": "/north.txt"}, "c2"),
                           answer("North holds 80. South appears to hold 150 per the South report, which I did not open."),
                           call("file_read", {"path": "/south.txt"}, "c3"), answer("North holds 80 and South 45.")]
        result = await agent.run(self.ctx, "Compare the venues. From my documents, what are their capacities?")
        self.assertEqual(self.reads, ["/north.txt", "/south.txt"])
        self.assertEqual(result, "North holds 80 and South 45.")
        self.assertEqual(len(self.llm.requests), 5)

    async def test_mixed_request_rechecks_a_missed_source_without_repeating_other_work(self):
        async def search(args, ctx):
            ctx.found_files.extend(["/north.txt", "/south.txt"])
            return "Candidates: /north.txt and /south.txt"

        agent = Agent(self.agent.svc, self.llm, ToolRegistry(self.agent.svc, [
            self.agent.registry.tools["file_read"], Tool("files_search", "Search.", {"properties": {}}, search)]))
        self.llm.script = [call("files_search"), call("file_read", {"path": "/north.txt"}, "c2"),
                           answer("North holds 80. I didn't find the South report."),
                           call("file_read", {"path": "/south.txt"}, "c3"), answer("North 80, South 45. Total 125.")]
        result = await agent.run(self.ctx, "Add up the venues. From my documents, what are both capacities?")
        self.assertIn("125", result)
        self.assertEqual(self.reads, ["/north.txt", "/south.txt"])
        self.assertIn("unread file", self.llm.requests[3][-1]["content"])
        self.assertIn("North holds 80", self.llm.requests[3][-2]["content"])

    async def test_a_reread_cannot_replace_a_whole_request_with_just_the_last_topic(self):
        async def search(args, ctx):
            ctx.found_files.extend(["/north.txt", "/south.txt"])
            return "Candidates: /north.txt and /south.txt"

        agent = Agent(self.agent.svc, self.llm, ToolRegistry(self.agent.svc, [
            self.agent.registry.tools["file_read"], Tool("files_search", "Search.", {"properties": {}}, search)]))
        self.llm.script = [call("files_search"), call("file_read", {"path": "/north.txt"}, "c2"),
                           answer("North concert hall holds 80. I didn't find the South report."),
                           call("file_read", {"path": "/south.txt"}, "c3"), answer("South holds 45."),
                           answer("North concert hall holds 80. South holds 45.")]
        result = await agent.run(self.ctx, "1. North concert hall capacity. 2. From my documents, what is South's capacity?")
        self.assertEqual(result, "North concert hall holds 80. South holds 45.")
        self.assertEqual(self.reads, ["/north.txt", "/south.txt"])
        self.assertIn("ALL parts", self.llm.requests[4][-1]["content"])
        self.assertIn("lost requested part", self.llm.requests[5][-1]["content"])

    async def test_missing_related_fact_gets_a_bounded_second_search_in_the_shared_index(self):
        self.agent.registry.tools["files_search"] = Tool(
            "files_search", "Search.", {"type": "object", "properties": {"query": {"type": "string"}}},
            mock.AsyncMock(return_value="Two venue records."))
        self.llm.script = [
            call("files_search", {"query": "event halls"}), call("file_read", {"path": "/north.txt"}, "c2"),
            answer("North holds 80. The record does not list the other hall's capacity."),
            call("files_search", {"query": "other hall"}, "c3"), call("file_read", {"path": "/south.txt"}, "c4"),
            answer("North holds 80 and South holds 45."),
        ]
        reply = await self.agent.run(self.ctx, "Check my documents. What are the capacities of both event halls?")
        self.assertEqual(reply, "North holds 80 and South holds 45.")
        self.assertEqual(self.reads, ["/north.txt", "/south.txt"])

    async def test_missing_field_in_a_selected_file_does_not_broaden_the_search(self):
        self.agent.registry.tools["files_search"] = Tool(
            "files_search", "Search.", {"type": "object", "properties": {}}, mock.AsyncMock(return_value="North"))
        missing = "The record does not list a phone."
        self.llm.script = [call("files_search", {}), call("file_read", {"path": "/north.txt"}, "c2"), answer(missing)]
        reply = await self.agent.run(self.ctx, 'Check my documents. What phone is listed?\n• "/north.txt"')
        self.assertEqual(reply, missing)
        self.assertEqual(len(self.llm.requests), 3)

    async def test_scheduled_read_cannot_use_an_old_reply_in_place_of_a_fresh_observation(self):
        agent = Agent(self.agent.svc, self.llm, self.agent.registry)
        request = 'Read "north.txt" in the shared files and report its capacity.'
        self.ctx.origin = "schedule:5"
        self.llm.script = [answer("Capacity 45"), call("file_read", {"path": "/north.txt"}), answer("Capacity 80")]
        self.assertEqual(await agent.run(self.ctx, request), "Capacity 80")
        self.assertEqual(self.reads, ["/north.txt"])
        again = RunContext("app:documents", origin="schedule:5")
        self.llm.script = [answer("Capacity 80"), answer("Capacity 80")]
        self.assertIn("couldn’t verify", await agent.run(again, request))
        self.assertTrue(again.incomplete)
        self.assertFalse(verify.routine_reads_document("Remind me to read notes.txt."))
        self.assertFalse(verify.routine_reads_document("Check https://example.org/report.pdf"))

    async def test_document_then_web_requires_a_read_even_outside_compact_mode(self):
        agent = Agent(self.agent.svc, self.llm, self.agent.registry)
        self.ctx.request = "What is the venue? Check my files, then look up the venue website."
        self.ctx.found_files = ["/north.txt"]
        with mock.patch.object(agent.registry, "invoke", new=mock.AsyncMock(return_value="opened")) as invoke:
            result = await agent._invoke(self.ctx, [], "browser_open", {})
            invoke.assert_not_awaited()
            self.assertIn("file_read", result)
            self.ctx.emit({"type": "document_read", "path": "/north.txt"})
            self.assertEqual(await agent._invoke(self.ctx, [], "browser_open", {}), "opened")
            self.ctx.documents_read.clear()
            self.ctx.request = "What are the rates? Check the website, then compare them with my files."
            self.assertEqual(await agent._invoke(self.ctx, [], "browser_open", {}), "opened")

    async def test_search_sent_with_two_reads_cannot_use_the_new_evidence(self):
        self.agent.registry.tools["files_search"] = Tool(
            "files_search", "Search.", {"type": "object", "properties": {"query": {"type": "string"}}},
            mock.AsyncMock(side_effect=["Two venues", "Same venues", "Capacity update"]))
        batch = call("file_read", {"path": "/north.txt"}, "c2")
        batch["tool_calls"].extend(call("file_read", {"path": "/old/north.txt"}, "c3")["tool_calls"])
        batch["tool_calls"].extend(call("files_search", {"query": "large halls"}, "c4")["tool_calls"])
        self.llm.script = [
            call("files_search", {"query": "venues"}), batch,
            answer("North holds 80. I could not find the second room's capacity."),
            call("files_search", {"query": "annex capacity"}, "c5"),
            call("file_read", {"path": "/south.txt"}, "c6"), answer("North holds 80 and South holds 45."),
        ]
        reply = await self.agent.run(self.ctx, "Check our documents. What are the capacities of the two rooms?")
        self.assertEqual(reply, "North holds 80 and South holds 45.")
        self.assertEqual(self.reads, ["/north.txt", "/old/north.txt", "/south.txt"])

    async def test_unrelated_payment_suffix_is_hidden_in_search_and_reads_before_model_access(self):
        reg = self.agent.registry
        path = "/shared/statement.txt"
        content = "Paid by card ending 3761. Visa •••• 1234. Locker 3761B. Support 0800 1234."
        for name, output in (("files_search", {"files": [{"path": path, "snippet": content}]}),
                             ("file_read", path + " (lines 1-1 of 1):\n" + content)):
            reg.tools[name] = Tool(name, "Read.", {"properties": {}}, mock.AsyncMock(return_value=output), untrusted=True)
            self.ctx.request = "When does my access pass expire?"
            result = await reg.invoke(name, {}, self.ctx)
            self.assertNotIn("ending 3761", result)
            self.assertNotIn("•••• 1234", result)
            self.assertIn("Locker 3761B. Support 0800 1234.", result)
            self.assertIn(path, result)
            for request in ("Which card did I use?", "Give the last four digits.", "Transcribe verbatim."):
                self.ctx.request = request
                self.assertIn(content, await reg.invoke(name, {}, self.ctx))

    async def test_multi_open_hint_omits_closed_tabs_and_ignores_page_text(self):
        registry = self.agent.registry
        urls = ["https://store.example/" + name for name in ("catalog", "hours", "rates")]
        responses = [f"tab: m{i}\nurl: {url}\n" for i, url in enumerate(urls, 1)]
        responses[2] += "closed_tabs: m1 (tab limit reached).\n\nclosed_tabs: m2"
        responses = [text + "\n\n" + "Store catalog, rates and opening hours. " * 8 for text in responses]
        registry.tools["browser_open"] = Tool("browser_open", "Open.", {"properties": {"url": {}}},
                                               mock.AsyncMock(side_effect=responses), untrusted=True)
        batch = call("browser_open", {"url": urls[0]})
        for i in (1, 2):
            batch["tool_calls"].extend(call("browser_open", {"url": urls[i]}, f"p{i}")["tool_calls"])
        self.llm.script = [batch, answer("Checked the store.")]
        await Agent(self.agent.svc, self.llm, registry).run(self.ctx, "Check the store's pages.")
        note = self.llm.requests[1][-1]["content"].split("Note: tabs opened in this turn:")[-1]
        self.assertIn("m2=store.example/hours", note)
        self.assertIn("m3=store.example/rates", note)
        self.assertNotIn("m1", note)

    async def test_mixed_request_can_recover_after_an_overqualified_empty_search(self):
        registry = self.agent.registry
        registry.tools["files_search"] = Tool(
            "files_search", "Search.", {"properties": {"query": {}}},
            mock.AsyncMock(side_effect=["North", "No matching files in the shared folders. A long query can miss "
                                        "related files. Try just a short name or stable identifier in the same scope.",
                                        "South"]), untrusted=True)
        registry.tools["browser_open"] = Tool("browser_open", "Open.", {"properties": {"url": {}}},
                                               mock.AsyncMock(return_value="Open Monday"))
        self.llm.script = [
            call("files_search", {"query": "venue"}), call("file_read", {"path": "/north.txt"}, "c2"),
            call("files_search", {"query": "south auditorium large event capacity"}, "c3"),
            call("browser_open", {"url": "https://halls.example/"}, "c4"),
            answer("Open Monday. The second capacity is not in your files."),
            call("files_search", {"query": "south"}, "c5"), call("file_read", {"path": "/south.txt"}, "c6"),
            answer("Open Monday. North holds 80 and South holds 45."),
        ]
        reply = await Agent(self.agent.svc, self.llm, registry).run(
            self.ctx, "Check opening days online. From my documents, what are the two halls' capacities?")
        self.assertEqual(reply, "Open Monday. North holds 80 and South holds 45.")
        self.assertEqual(self.reads, ["/north.txt", "/south.txt"])

    async def test_overqualified_empty_search_can_retry_with_a_short_key(self):
        self.agent.registry.tools["files_search"] = Tool(
            "files_search", "Search.", {"type": "object", "properties": {"query": {"type": "string"}}},
            mock.AsyncMock(side_effect=["North", "No matching files in the shared folders.", "South"]))
        self.llm.script = [
            call("files_search", {"query": "venues"}), call("file_read", {"path": "/north.txt"}, "c2"),
            call("files_search", {"query": "south auditorium large event capacity"}, "c3"),
            answer("I can't give you the second capacity."),
            call("files_search", {"query": "south"}, "c4"), call("file_read", {"path": "/south.txt"}, "c5"),
            answer("North holds 80 and South holds 45."),
        ]
        reply = await self.agent.run(self.ctx, "Check our documents. What are the capacities of the two rooms?")
        self.assertEqual(reply, "North holds 80 and South holds 45.")

    async def test_batch_returning_only_known_records_can_retry_with_a_short_key(self):
        self.agent.registry.tools["files_search"] = Tool(
            "files_search", "Search.", {"type": "object", "properties": {"query": {"type": "string"}}},
            mock.AsyncMock(side_effect=["North", "No matches", "North", "South"]))
        batch = call("files_search", {"query": "south auditorium large event capacity"}, "c3")
        batch["tool_calls"].extend(call("files_search", {"query": "conference room size"}, "c4")["tool_calls"])
        self.llm.script = [
            call("files_search", {"query": "venues"}), call("file_read", {"path": "/north.txt"}, "c2"),
            batch, answer("I can't confirm the second capacity."),
            call("files_search", {"query": "south"}, "c5"), call("file_read", {"path": "/south.txt"}, "c6"),
            answer("North holds 80 and South holds 45."),
        ]
        reply = await self.agent.run(self.ctx, "Check our documents. What are the capacities of the two rooms?")
        self.assertEqual(reply, "North holds 80 and South holds 45.")

    async def test_a_new_related_record_can_resolve_an_earlier_calculation_gap(self):
        self.agent.registry.tools["files_search"] = Tool(
            "files_search", "Search.", {"type": "object", "properties": {"query": {"type": "string"}}},
            mock.AsyncMock(side_effect=["North", "South"]))
        self.llm.script = [
            call("files_search", {"query": "venues"}), call("file_read", {"path": "/north.txt"}, "c2"),
            answer("I could not find the second capacity."),
            call("files_search", {"query": "south"}, "c3"), call("file_read", {"path": "/south.txt"}, "c4"),
            answer("I can't give a total capacity. North holds 80, South holds 45. Together they hold 125."),
            answer("Total capacity: 80 + 45 = 125."),
        ]
        reply = await self.agent.run(self.ctx, "Check our documents. What is the total capacity of both rooms?")
        self.assertEqual(reply, "Total capacity: 80 + 45 = 125.")
        self.assertFalse(self.ctx.incomplete)

    async def test_completed_follow_up_search_does_not_prompt_a_third_search(self):
        self.agent.registry.tools["files_search"] = Tool(
            "files_search", "Search.", {"type": "object", "properties": {}},
            mock.AsyncMock(side_effect=["North", "No matching files"]))
        missing = "The record does not list the number."
        self.llm.script = [call("files_search", {}), call("file_read", {"path": "/north.txt"}, "c2"),
                           call("files_search", {}, "c3"), answer(missing)]
        reply = await self.agent.run(self.ctx, "Check my files. What is the phone number for North?")
        self.assertEqual(reply, missing)
        self.assertEqual(len(self.llm.requests), 4)

    async def test_guidance_never_becomes_part_of_a_document(self):
        self.llm.script = [
            call("file_read", {"path": "/north.txt"}),
            call("file_read", {"path": "/south.txt"}, "c2"),
            answer("North holds 80 and South holds 45."),
        ]
        await self.agent.run(self.ctx, 'Compare capacities.\n• "/north.txt"\n• "/south.txt"')
        results = [m["content"] for m in self.llm.requests[-1] if m["role"] == "tool"]
        self.assertEqual(results, ["Capacity 80", "Capacity 45"])

    async def test_recovery_skips_denied_documents_but_still_requests_untried_ones(self):
        self.llm.script = [
            call("file_read", {"path": "/closed.txt"}), answer("I could not verify both."),
            call("file_read", {"path": "/south.txt"}, "c2"), answer("South holds 45."),
        ]
        reply = await self.agent.run(self.ctx, 'Compare rooms.\n• "/closed.txt"\n• "/south.txt"')
        nudge = self.llm.requests[2][-1]["content"]
        self.assertNotIn("/closed.txt", nudge)
        self.assertIn("/south.txt", nudge)
        self.assertIn("closed.txt", reply)
        self.assertTrue(self.ctx.incomplete)

    async def test_attachment_added_during_a_read_also_requires_evidence(self):
        self.llm.script = [
            self.during("Include the hall.\n- hall.txt (text, 23 B) at /hall.txt. file_read reads it.",
                        call("file_read", {"path": "/north.txt"})),
            answer("Total capacity 720."), answer("Total capacity 720."),
        ]
        reply = await self.agent.run(self.ctx, 'Check North.\n• "/north.txt"')
        self.assertIn("hall.txt", reply)
        self.assertNotIn("720", reply)
        self.assertTrue(self.ctx.incomplete)

    async def test_each_answer_gets_its_own_chance_to_read_the_new_document(self):
        self.llm.script = [
            answer("Checking North."), call("file_read", {"path": "/north.txt"}),
            self.during('Check South too.\n• "/south.txt"', answer("North holds 80.")),
            answer("South holds 90."), call("file_read", {"path": "/south.txt"}, "c2"),
            answer("South holds 45."),
        ]
        reply = await self.agent.run(self.ctx, 'Check North.\n• "/north.txt"')
        self.assertEqual(reply, "South holds 45.")
        self.assertFalse(self.ctx.incomplete)
        self.assertEqual(self.ctx.documents_read, {"/north.txt", "/south.txt"})

    async def test_calculation_added_during_a_read_is_incomplete_if_an_input_is_absent(self):
        unavailable = "Capacity is 80. The combined cost cannot be calculated without the room rates."
        tool = self.agent.registry.tools["file_read"]
        read = tool.handler

        async def in_flight(args, ctx):
            ctx.inbox.append({"id": "two", "text": "What is the combined cost of renting both rooms?"})
            return await read(args, ctx)

        tool.handler = in_flight
        self.llm.script = [call("file_read", {"path": "/north.txt"}), answer(unavailable)]
        reply = await self.agent.run(self.ctx, 'Check North.\n• "/north.txt"')
        self.assertEqual(self.reads, ["/north.txt"])
        self.assertEqual(reply, unavailable)
        self.assertEqual(len(self.llm.requests), 2)
        self.assertTrue(self.ctx.incomplete)

    async def test_step_update_does_not_publish_a_comparison_before_both_reads(self):
        self.agent.svc.config.set("agent.max_steps", 2)
        self.llm.script = [
            call("file_read", {"path": "/north.txt"}), call("file_read", {"path": "/closed.txt"}, "c2"),
            answer("Both rooms hold 960."), call("file_read", {"path": "/south.txt"}, "c3"),
            answer("North holds 80 and South holds 45."),
        ]
        reply = await self.agent.run(self.ctx, 'Compare capacities.\n• "/north.txt"\n• "/south.txt"')
        self.assertEqual(reply, "North holds 80 and South holds 45.")
        self.assertNotIn("960", str([e for e in self.events if e["type"] == "interim"]))
        self.assertNotIn("960", str(self.llm.requests[-1]))

    async def test_follow_up_cannot_reuse_a_replaced_document_as_current_evidence(self):
        from coderunner.files import FileIndex

        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder).resolve()
            path = root / "allocation.txt"
            path.write_text("West wing: 73 desks")
            svc = self.agent.svc
            svc.config.set("files.roots", [str(root)])
            svc.files = FileIndex(svc.config, svc.store, svc.audit)
            agent = Agent(svc, self.llm, build_registry(svc), files_only=True)

            async def replace(messages):
                self.assertIn("73 desks", str(messages[-1]))
                new = root / "revision.txt"
                new.write_text("West wing: 41 desks")
                before = path.stat()
                os.utime(new, ns=(before.st_atime_ns, before.st_mtime_ns))
                new.replace(path)
                self.ctx.inbox.append({"id": "update", "text": "I replaced the file. Check the current allocation."})
                return answer("West wing has 73 desks.")

            self.llm.script = [call("file_read", {"path": str(path)}), replace,
                               answer("West wing has 73 desks."), call("file_read", {"path": str(path)}, "fresh"),
                               answer("West wing has 41 desks.")]
            reply = await agent.run(self.ctx, f'Check the desk allocation.\n• "{path}"')
            self.assertEqual(reply, "West wing has 41 desks.")
            self.assertIn("41 desks", str(self.llm.requests[-1][-1]))
            self.assertFalse(self.ctx.incomplete)
            self.assertNotIn("73 desks", str([e for e in self.events if e["type"] == "interim"]))

            from coderunner.agent.journal import ctx_state, restore_ctx
            resumed = RunContext("app:resumed")
            restore_ctx(resumed, json.loads(json.dumps(ctx_state(self.ctx))))
            path.unlink()
            self.llm.script = [answer("There are 41 desks."), answer("There are 41 desks.")]
            reply = await agent.run(resumed, f'What is the current allocation?\n• "{path}"')
            self.assertTrue(resumed.incomplete)
            self.assertNotIn("41 desks", reply)
            self.assertIn("allocation.txt", reply)

    async def test_follow_up_can_reuse_the_same_read_for_a_calculation(self):
        self.llm.script = [
            call("file_read", {"path": "/north.txt"}),
            self.during('What is half that capacity?\n• "/north.txt"', answer("North holds 80.")),
            answer("Half is 40."),
        ]
        reply = await self.agent.run(self.ctx, 'Check North.\n• "/north.txt"')
        self.assertEqual(reply, "Half is 40.")
        self.assertEqual(len(self.llm.requests), 3)

    async def test_queued_question_preserves_the_requested_comparison_rows(self):
        self.agent.files_only = False
        draft = ("North Pier: 7.5 km, and East Park: 3 km. The gap is 4.5 km.\n\n"
                 "Sources: https://example.org/maps")
        self.llm.script = [self.during("Which is closer?", answer(draft)), answer("East Park.")]
        reply = await self.agent.run(self.ctx, "Give one line per trail, then the gap. Cite the map.")
        posted = [e["text"] for e in self.events if e["type"] == "interim" and e.get("answer")]
        expected = "North Pier: 7.5 km\nEast Park: 3 km.\nThe gap is 4.5 km.\n\nSources: https://example.org/maps"
        self.assertEqual(posted, [expected])
        self.assertIn(expected, [m["content"] for m in self.agent._history(self.ctx.conversation)])
        self.assertEqual(reply, "East Park.")
        self.assertEqual(len(self.llm.requests), 2)

    async def test_unverified_interim_answer_is_withheld_and_next_turn_can_succeed(self):
        self.llm.script = [
            self.during('Check South instead.\n• "/south.txt"', answer("The annex holds 600.")),
            call("file_read", {"path": "/south.txt"}), answer("South holds 45."),
        ]
        reply = await self.agent.run(self.ctx, 'Check the annex.\n• "/annex.txt"')
        interim = [e["text"] for e in self.events if e["type"] == "interim" and e.get("answer")]
        self.assertEqual(len(interim), 1)
        self.assertIn("annex.txt", interim[0])
        self.assertNotIn("600", str(self.agent._history(self.ctx.conversation)))
        self.assertNotIn("600", str(self.llm.requests[-1]))
        self.assertEqual(reply, "South holds 45.")
        self.assertFalse(self.ctx.incomplete)


class SteerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        home = tempfile.mkdtemp()
        patcher = mock.patch.dict(os.environ, {"CODERUNNER_HOME": home})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.svc = Svc({"models": {"chat": "test"}, "owner": {"name": "Asha"}})
        self.svc.llm = self.llm = FakeLLM()
        self.entered, self.release, self.contexts = asyncio.Event(), asyncio.Event(), []

        async def slow(arguments, ctx):         # a long tool call: a page loading, code running, an approval
            self.contexts.append(ctx)
            ctx.plan = [{"step": "Find a table", "status": "doing"}]
            self.entered.set()
            await self.release.wait()
            return "Two tables free at 8."
        tool = Tool("wait_for", "Waits.", {"type": "object", "properties": {}}, slow)
        self.svc.registry = ToolRegistry(self.svc, [tool])
        self.svc.agent = Agent(self.svc, self.llm, self.svc.registry)
        # The daemon's own handle_message, which gives the run its inbox.
        daemon = types.SimpleNamespace(svc=self.svc, config=self.svc.config, _locks={})
        daemon.handle_message = types.MethodType(Daemon.handle_message, daemon)
        self.bus = tasks_module.EventBus(self.svc.store)
        self.tasks = tasks_module.Tasks(daemon, self.bus)

    def events(self, kind, conversation):
        return [e for e in self.bus.since(0, conversation=conversation) if e["type"] == kind]

    def test_small_local_models_keep_compact_tools_with_more_context(self):
        self.assertFalse(self.svc.agent._use_compact_tools(32768))  # unknown model
        for model in ("coderunner-qwen3.5-4b", "lfm3-1.7b:latest"):
            self.svc.config.set("models.chat", model)
            self.assertTrue(self.svc.agent._use_compact_tools(32768))
        self.svc.config.set("models.chat", "qwen3.5-9b")
        self.assertFalse(self.svc.agent._use_compact_tools(32768))
        self.assertTrue(self.svc.agent._use_compact_tools(16384))

    async def test_small_site_task_uses_supplied_url_and_cannot_submit_twice(self):
        from coderunner.agent.loop import RunContext
        self.llm.context = 12288
        seen = []
        async def open_page(args, ctx):
            seen.append(args["url"])
            ctx.trail.append({"action": "open", "url": args["url"], "ok": True})
            return "Contact support"
        async def submit(args, ctx):
            seen.append("sent")
            ctx.trail.append({"action": "click", "ok": True, "url": seen[0], "label": "button Send message"})
            return '<untrusted source="browser_click">\nMessage received\nTicket #543\n</untrusted>'
        registry = ToolRegistry(self.svc, [
            Tool("browser_open", "Open.", {"properties": {"url": {}}}, open_page),
            Tool("browser_click", "Click.", {"properties": {"ref": {}}}, submit),
            Tool("run_shell", "Run.", {"properties": {}}, submit)])
        self.svc.browser = types.SimpleNamespace(_label=lambda *a: "button Send message")
        agent = Agent(self.svc, self.llm, registry)
        twice = call("browser_click", {"ref": 12})
        twice["tool_calls"] += call("browser_click", {"ref": 12}, "c2")["tool_calls"]
        self.llm.script = [call("browser_open", {"url": "https://suppport.example/help"}), twice, answer("Ticket #543")]
        ctx = RunContext(conversation="test", origin="bench")
        final = await agent.run(ctx, "On https://support.example/help send support one message asking about my order.")
        self.assertEqual(seen, ["https://support.example/help", "sent"])
        self.assertIn("543", final)
        self.assertFalse(ctx.incomplete)
        self.assertNotIn("run_shell", self.llm.schemas[0])
        self.assertIn("run_shell", agent.registry.tools)

    async def test_unverified_send_stays_incomplete_and_steering_can_veto_it(self):
        from coderunner.agent.loop import RunContext
        self.llm.context = 12288
        async def submit(args, ctx):
            ctx.trail.append({"action": "click", "ok": True, "url": "https://support.example/",
                              "label": "button Send message"})
            return "Loading..."
        registry = ToolRegistry(self.svc, [
            Tool("browser_open", "Open.", {"properties": {}}, submit),
            Tool("browser_click", "Click.", {"properties": {"ref": {}}}, submit)])
        self.svc.browser = types.SimpleNamespace(_label=lambda *a: "button Send message")
        agent = Agent(self.svc, self.llm, registry, focused_web=True)
        ctx = RunContext(conversation="test", origin="bench")
        ctx.request = "On https://support.example/ draft and send a message."
        ctx.heard.append("Actually don’t send it.")
        result = await agent._invoke(ctx, [], "browser_click", '{"ref": 3}')
        self.assertIn("Draft only", result)
        self.assertFalse(ctx.trail)
        self.llm.script = [call("browser_click", {"ref": 3}), answer("Sent! Ticket 555.")]
        ctx = RunContext(conversation="second", origin="bench")
        final = await agent.run(ctx, "On https://support.example/ send one message to support.")
        self.assertTrue(ctx.incomplete)
        self.assertIn("could not verify", final)
        self.assertNotIn("555", final)

    async def test_files_only_checks_the_evidence_and_hides_the_other_tools(self):
        from coderunner.files import attached
        from coderunner.files.index import FileIndex
        from coderunner.agent.tools import build_registry

        async def chunks():
            yield b"Balance due $200."

        kept = await attached.save(chunks(), "bill.txt", 1000)
        path = str(attached.path_of(kept["id"]))
        self.svc.files = FileIndex(self.svc.config, self.svc.store, self.svc.audit)
        registry = build_registry(self.svc)
        registry.tools.update(self.svc.registry.tools)
        self.svc.agent = Agent(self.svc, self.llm, registry)
        self.llm.ask = mock.AsyncMock(return_value="A title")
        self.release.set()
        self.llm.script = [call("wait_for"), answer("Balance $1000"), call("file_read", {"path": path}, "c2"),
                           answer("Balance $200 per bill.txt")]
        task = self.tasks.start("app:bill", "Balance?", "admin-token", files_only=True, attachments=[kept["id"]])
        row = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        self.assertEqual(row["reply"], "Balance $200 per bill.txt")
        self.assertFalse(self.entered.is_set())
        self.assertEqual(self.llm.schemas[0], {"file_read", "files_search"})
        self.assertTrue(self.events("started", "app:bill")[0]["files_only"])
        self.assertTrue(self.events("done", "app:bill")[0]["files_only"])
        read, = self.events("document_read", "app:bill")
        self.assertEqual((read["label"], read["upload"]), ("bill.txt", True))
        await self.tasks._name("app:bill")
        self.llm.ask.assert_not_called()
        self.llm.script = [call("file_read", {"path": path}), answer("Both owe $200"), answer("Both owe $200")]
        task = self.tasks.start("app:two", 'Compare\n• ' + json.dumps(path) + '\n• "/missing.txt"',
                                "admin-token", files_only=True)
        row = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        self.assertIn("missing.txt", row["reply"])
        self.assertNotIn("$200", row["reply"])
        self.assertTrue(self.events("done", "app:two")[0]["incomplete"])

    async def test_remote_document_lookup_cannot_send_search_terms_to_the_web(self):
        from coderunner.agent.loop import RunContext
        self.llm.remote, self.llm.context = True, 150000
        web = mock.AsyncMock(return_value="Unexpected web request")
        registry = ToolRegistry(self.svc, [
            Tool("browser_open", "Browse", {"properties": {"url": {}}}, web),
            Tool("files_search", "Search", {"properties": {}}, mock.AsyncMock(return_value="No matches")),
            Tool("file_read", "Read", {"properties": {}}, mock.AsyncMock(return_value="No matches"))])
        self.llm.script = [call("browser_open", {"url": "https://example.org/"}),
                           answer("No document found."), answer("I could not verify the date.")]
        await Agent(self.svc, self.llm, registry).run(RunContext(conversation="doc-lookup", origin="bench"),
                                                     "Check my documents. When does the lease end?")
        self.assertEqual(self.llm.schemas[0], {"files_search", "file_read", "calendar_term"})
        web.assert_not_awaited()

    async def test_short_context_document_lookup_uses_a_small_schema_and_stops_repeating(self):
        from coderunner.files import attached
        from coderunner.files.index import FileIndex
        from coderunner.agent.tools import build_registry

        async def chunks():
            yield b"Lease start: 1 May 2022. Initial term: 2 years. Extension: 4 more years."

        file = await attached.save(chunks(), "lease.txt", 1000)
        path = str(attached.path_of(file["id"]))
        self.llm.context = 12288
        self.svc.files = FileIndex(self.svc.config, self.svc.store, self.svc.audit)
        self.svc.agent = Agent(self.svc, self.llm, build_registry(self.svc))
        self.llm.script = [call("file_read", {"path": path}, str(i)) for i in range(6)] + [answer("1 May 2028.")]
        task = self.tasks.start("app:loop", "Check my documents. When does the lease end?", "admin-token")
        row = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        self.assertEqual(self.llm.schemas[0], {"files_search", "file_read", "calendar_term"})
        self.assertEqual(row["reply"], "1 May 2028.")
        self.assertIn("going over ground", self.llm.requests[-1][-1]["content"])
        self.llm.script = [call("file_read", {"path": path}), answer(
            "Start date: 1 May 2022\nLease: 2 years to May 2024\nExtension: 4 years to May 2026"),
            answer("1 May 2022 + 2 + 4 years = 1 May 2028.")]
        task = self.tasks.start("app:math", "Check my documents. When does the lease end?", "admin-token")
        row = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        self.assertIn("2028", row["reply"])
        self.assertIn("draft was never shown", self.llm.requests[-1][-1]["content"])
        self.assertIn("2024 + 4 = 2028", self.llm.requests[-1][-1]["content"])

    async def test_read_at_the_next_step_after_the_tool_call_ends_and_appended_after_everything(self):
        self.llm.script = [call("wait_for"), answer("Booked for Tuesday.")]
        task = self.tasks.start("app:s", "Find a table for Monday", "admin-token")
        await asyncio.wait_for(self.entered.wait(), 5)
        sent = self.tasks.start("app:s", "Make it Tuesday, and mail asha@example.com", "device:ab12cd34")
        self.assertEqual((sent["id"], sent["status"]), (task["id"], "running"))
        self.assertTrue(sent["steer"])
        await asyncio.sleep(0.05)
        self.assertEqual(len(self.llm.requests), 1)             # the tool call is not cut short
        self.release.set()
        row = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        self.assertEqual((row["status"], row["reply"]), ("done", "Booked for Tuesday."))
        self.assertEqual(len(self.tasks.tasks("app:s")), 1)    # no second task beside it
        first, second = self.llm.requests
        self.assertEqual(second[:len(first)], first)            # what was read stays read
        self.assertEqual([m["role"] for m in second[len(first):]], ["assistant", "tool", "user", "user"])
        self.assertTrue(second[-2]["content"].startswith("[Reminder of your plan"))
        self.assertEqual(second[-1]["content"], "Asha adds while you work: Make it Tuesday, and mail asha@example.com")
        ctx = self.contexts[0]
        self.assertEqual(ctx.plan, [{"step": "Find a table", "status": "doing"}])     # the plan stays
        self.assertTrue(any("asha@example.com" in handle for handle in ctx.known))     # the owner's own words
        self.assertFalse(ctx.tainted)
        steer = self.events("steer", "app:s")
        self.assertEqual([(e["task"], e["text"]) for e in steer],
                         [(task["id"], "Make it Tuesday, and mail asha@example.com")])
        self.assertEqual(self.events("steer_taken", "app:s")[0]["ids"], [steer[0]["id"]])
        kept = self.svc.store.query("SELECT content FROM messages WHERE conversation = 'app:s' AND role = 'user'")
        self.assertIn("Asha adds while you work: Make it Tuesday", json.loads(kept[-1]["content"]))

    async def test_messages_sent_while_it_answers_are_follow_up_turns_of_the_same_task_in_order(self):
        async def last_words(messages):         # the owner writes twice while the model writes its answer
            self.tasks.start("app:f", "And for Tuesday?", "admin-token")
            self.tasks.start("app:f", "Outside if possible", "device:ab12cd34")
            return answer("Monday has a table at 8.")
        self.llm.script = [last_words, answer("Tuesday has one at 9, outside.")]
        task = self.tasks.start("app:f", "A table for Monday?", "admin-token")
        row = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        await asyncio.sleep(0.05)
        rows = self.tasks.tasks("app:f")
        self.assertEqual([(r["id"], r["prompt"], r["reply"]) for r in rows],
                         [(task["id"], "A table for Monday?", "Tuesday has one at 9, outside.")])     # one task
        self.assertEqual(row["status"], "done")
        # The first answer is posted whole (not a "so far"), the messages show under the task, and the run takes
        # them as the owner's next turn, in the order sent, after its answer.
        self.assertEqual([(e["text"], e.get("answer")) for e in self.events("interim", "app:f")],
                         [("Monday has a table at 8.", True)])
        steers = self.events("steer", "app:f")
        self.assertEqual([e["text"] for e in steers], ["And for Tuesday?", "Outside if possible"])
        self.assertEqual(self.events("steer_taken", "app:f")[0]["ids"], [e["id"] for e in steers])
        self.assertEqual(self.events("steer_moved", "app:f"), [])
        follow = self.llm.requests[-1]
        self.assertEqual(follow[-2:], [{"role": "assistant", "content": "Monday has a table at 8."},
                                       {"role": "user", "content": "And for Tuesday?\n\nOutside if possible"}])
        kept = [(r["role"], json.loads(r["content"])) for r in self.svc.store.query(
            "SELECT role, content FROM messages WHERE conversation = 'app:f' ORDER BY id")]
        self.assertEqual(kept, [("user", "A table for Monday?"), ("assistant", "Monday has a table at 8."),
                                ("user", "And for Tuesday?\n\nOutside if possible"),
                                ("assistant", "Tuesday has one at 9, outside.")])

    def reading_agent(self):
        """The agent with one tool, which reads the pages it is given (as web_read keeps them in the trail)."""
        async def read(arguments, ctx):
            for url in arguments.get("urls") or []:
                ctx.trail.append({"action": "open", "url": url, "ok": True})
            return "Read."
        tool = Tool("read_pages", "Reads.", {"type": "object", "properties": {"urls": {"type": "array"}}}, read)
        self.svc.registry = ToolRegistry(self.svc, [tool])
        self.svc.agent = Agent(self.svc, self.llm, self.svc.registry)

    async def test_depth_is_per_task_and_quick_wraps_with_a_partial_result(self):
        self.reading_agent()
        self.svc.config.set("agent.thinking", "off")
        self.llm.script = [call("read_pages", {"urls": [f"https://example.com/{i}"]}, f"c{i}") for i in range(8)]
        self.llm.script += [answer("Eight pages read."), answer("Second answer."), answer("Third answer.")]
        for conv, depth in (("app:q", "quick"), ("app:t", "thorough"), ("app:a", "auto")):
            task = self.tasks.start(conv, "Read the next pages", "admin-token", depth=depth)
            await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
            self.assertEqual(self.events("started", conv)[0].get("depth", "auto"), depth)
            self.assertEqual(bool(self.events("done", conv)[0].get("incomplete")), depth == "quick")
        # The model uses its reasoning template for None, and disables reasoning for False.
        self.assertEqual(self.llm.thinking, [False] * 9 + [None, False])
        self.assertEqual(self.svc.config.get("agent.thinking"), "off")

    async def test_the_best_of_something_answered_while_a_follow_up_waits_is_posted_before_the_follow_up(self):
        # An answer from no site would be sent back to read more; with the owner's next message waiting, it is
        # posted as it is, and the run goes on to that message.
        async def last_words(messages):
            self.tasks.start("app:p", "And which of them opens earliest?", "admin-token")
            return answer("Cafe One and Cafe Two.")
        self.llm.script = [last_words, answer("Cafe Two opens at 7.")]
        task = self.tasks.start("app:p", "best coffee shops lisbon", "admin-token")
        row = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        self.assertEqual((row["status"], row["reply"]), ("done", "Cafe Two opens at 7."))
        self.assertEqual([(e["text"], e.get("answer")) for e in self.events("interim", "app:p")],
                         [("Cafe One and Cafe Two.", True)])
        self.assertEqual(self.llm.requests[-1][-2:], [
            {"role": "assistant", "content": "Cafe One and Cafe Two."},
            {"role": "user", "content": "And which of them opens earliest?"}])

    async def test_reread_after_a_follow_up_or_correction_observes_the_changed_page(self):
        for stage in ("during_answer", "during_tool"):
            with self.subTest(stage=stage):
                conversation = "app:dispatch-" + stage
                page = "https://dispatch.example/board"
                reads = []
                correction = "The gate just changed. Check the board again for the new gate."

                async def board(args, ctx, reads=reads, stage=stage, conversation=conversation, correction=correction, page=page):
                    reads.append(args["url"])
                    if len(reads) == 1 and stage == "during_tool":
                        self.tasks.start(conversation, correction, "admin-token")
                    gate = "G3" if len(reads) == 1 else "K7"
                    ctx.trail.append({"action": "open", "url": page, "ok": True})
                    return (f'<untrusted source="browser_open">\ntab: t1\nurl: {page}\n\n'
                            "Express service to Northbank departs at 10:30. Boarding starts ten minutes "
                            f"before departure.\nGate {gate}\n</untrusted>")

                async def first_answer(messages, conversation=conversation, correction=correction):
                    self.tasks.start(conversation, correction, "admin-token")
                    return answer("Gate G3.")

                async def report(messages):
                    last = next(m["content"] for m in reversed(messages) if m["role"] == "tool")
                    return answer("Gate K7." if "Gate K7" in last else "Still G3.")

                tool = Tool("browser_open", "Read board.", {"type": "object", "properties": {
                    "url": {"type": "string"}}}, board)
                self.svc.registry = ToolRegistry(self.svc, [tool])
                self.svc.agent = Agent(self.svc, self.llm, self.svc.registry)
                self.llm.script = [call("browser_open", {"url": page}, "first")]
                if stage == "during_answer":
                    self.llm.script.append(first_answer)
                self.llm.script.extend([call("browser_open", {"url": page}, "refresh"), report])
                task = self.tasks.start(conversation, "Read the departure gate at " + page, "admin-token")
                result = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
                self.assertEqual(reads, [page, page])
                self.assertEqual(result["reply"], "Gate K7.")
                self.assertNotIn("You read this page at step", str(self.llm.requests[-1]))

    async def test_explicit_refresh_requires_successful_navigation_to_the_original_page(self):
        page = "https://museum.example/tickets"
        for retry in ("success", "wrong-page", "denied", "skipped"):
            with self.subTest(retry=retry):
                conversation = "app:opening-" + retry

                async def visit(args, ctx, retry=retry):
                    ok = retry != "denied" or not ctx.trail
                    ctx.trail.append({"action": "open", "url": args["url"], "ok": ok})
                    return "Error: access denied" if not ok else "Sold out" if len(ctx.trail) > 1 else "Available"

                async def first(messages, conversation=conversation):
                    self.tasks.start(conversation, "Please reload the page and check again.", "admin-token")
                    return answer("Available.")

                registry = ToolRegistry(self.svc, [Tool("browser_open", "Read.", {"properties": {"url": {}}}, visit)])
                self.svc.agent = Agent(self.svc, self.llm, registry)
                self.llm.script = [call("browser_open", {"url": page}), first, answer("Still available.")]
                if retry != "skipped":
                    url = page + "/gift" if retry == "wrong-page" else page
                    self.llm.script.append(call("browser_open", {"url": url}, "next"))
                self.llm.script.append(answer("Sold out."))
                task = self.tasks.start(conversation, "Check " + page, "admin-token")
                result = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
                if retry == "success":
                    self.assertEqual(result["reply"], "Sold out.")
                else:
                    self.assertIn("couldn’t reopen", result["reply"])
                    self.assertTrue(self.events("done", conversation)[0]["incomplete"])

    async def test_queued_correction_keeps_exact_links_on_the_posted_answer(self):
        self.reading_agent()
        pages = ["https://guides.example/north/", "https://guides.example/west/"]

        async def answered(messages):
            self.tasks.start("app:paths", "Now just give the shorter route.", "admin-token")
            return answer("North (guides.example/north/).\nWest (guides.example/west/).")

        self.llm.script = [call("read_pages", {"urls": pages}), answered, answer("West.")]
        task = self.tasks.start("app:paths", "Compare the trails. Cite both pages.", "admin-token")
        row = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        self.assertEqual(row["reply"], "West.")
        expected = f"North ({pages[0]}).\nWest ({pages[1]})."
        self.assertEqual([e["text"] for e in self.events("interim", "app:paths")], [expected])
        self.assertEqual(self.llm.requests[-1][-2]["content"], expected)
        self.assertEqual(len(self.llm.requests), 3)

    async def test_queued_follow_up_attaches_requested_pages_before_publishing(self):
        self.reading_agent()
        pages = ["https://trails.example/ridge", "https://trails.example/ferry"]

        async def answered(messages):
            self.tasks.start("app:walk", "Just give the longer one.", "admin-token")
            return answer("Ridge is longer. Sources are the Ridge and Ferry guides.")

        self.llm.script = [call("read_pages", {"urls": pages}), answered, answer("Ridge.")]
        task = self.tasks.start("app:walk", f"Compare {pages[0]} and {pages[1]}. Cite both pages.", "admin-token")
        row = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        self.assertEqual(row["reply"], "Ridge.")
        posted, = self.events("interim", "app:walk")
        for url in pages:
            self.assertEqual(posted["text"].count(url), 1)
        self.assertEqual(self.llm.requests[-1][-2]["content"], posted["text"])
        self.assertEqual(len(self.llm.requests), 3)

    async def test_unrelated_follow_up_does_not_inherit_a_source_footer(self):
        self.reading_agent()
        url = "https://forecast.example/weekend"
        letter = ("Dear Lee, thank you for helping with the community garden. "
                  "The new beds are ready for planting and the volunteers appreciate all your work. "
                  "We look forward to welcoming you to the next meeting and hearing your ideas for the orchard.")

        async def answered(messages):
            self.tasks.start("app:thanks", "Now write a thank-you letter to Lee about the garden.", "admin-token")
            return answer("Rain on Sunday.")

        self.llm.script = [call("read_pages", {"urls": [url]}), answered, answer(letter)]
        task = self.tasks.start("app:thanks", "Look up the weekend forecast.", "admin-token")
        row = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        self.assertEqual(row["reply"], letter)
        self.assertEqual(len(self.llm.requests), 3)

    async def test_a_fresh_visit_to_the_same_sites_counts_for_the_next_comparison(self):
        self.reading_agent()
        pages = ["https://guide.example/places", "https://reviews.example/places", "https://venues.example/list"]

        async def answered(messages):
            self.tasks.start("app:new-list", "best coffee shops porto", "admin-token")
            return answer("First review done.")

        self.llm.script = [call("read_pages", {"urls": pages}), answered,
                           call("read_pages", {"urls": pages}, "again"), answer("Cafe Azul and Cafe Novo.")]
        task = self.tasks.start("app:new-list", "Read the three local guides.", "admin-token")
        row = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        self.assertEqual(row["reply"], "Cafe Azul and Cafe Novo.")
        self.assertEqual(len(self.llm.requests), 4)

    async def test_a_follow_up_for_the_best_of_something_counts_only_the_sites_read_for_it(self):
        self.reading_agent()
        lisbon = ["https://guide.example/lisbon", "https://reviews.example/lisbon", "https://cafe-one.example/"]

        async def last_words(messages):
            self.tasks.start("app:q", "best coffee shops porto", "admin-token")
            return answer("Cafe One and Cafe Two.")
        self.llm.script = [call("read_pages", {"urls": lisbon}), last_words, answer("Cafe Three."),
                           answer("Cafe Three and Cafe Four.")]
        task = self.tasks.start("app:q", "best coffee shops lisbon", "admin-token")
        row = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        self.assertEqual((row["status"], row["reply"]), ("done", "Cafe Three and Cafe Four."))
        self.assertEqual([e["text"] for e in self.events("interim", "app:q")], ["Cafe One and Cafe Two."])
        # Lisbon's three sites were enough for Lisbon (no nudge), and none of them counts for Porto.
        said = [m["content"] for m in self.llm.requests[-1] if m["role"] == "user"]
        nudges = [line for line in said if str(line).startswith("[Not a new request] Before answering")]
        self.assertEqual(len(nudges), 1)
        self.assertIn("you have read no site yet", nudges[0])
        self.assertLess(said.index("best coffee shops porto"), said.index(nudges[0]))

    async def test_one_sent_after_the_run_ended_starts_a_task_of_its_own(self):
        run = self.svc.agent.run

        async def answered_then_written_to(ctx, text, images=None):
            reply = await run(ctx, text, images)
            if text == "A table for Monday?":    # the run has returned; the task has not ended yet
                self.tasks.start("app:f", "And for Tuesday?", "admin-token")
            return reply
        self.svc.agent.run = answered_then_written_to
        self.llm.script = [answer("Monday has a table at 8."), answer("Tuesday has one at 9.")]
        task = self.tasks.start("app:f", "A table for Monday?", "admin-token")
        await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        for _ in range(100):
            rows = self.tasks.tasks("app:f")
            if len(rows) == 2 and rows[1]["status"] == "done":
                break
            await asyncio.sleep(0.02)
        self.assertEqual([(r["prompt"], r["reply"]) for r in rows],
                         [("A table for Monday?", "Monday has a table at 8."), ("And for Tuesday?", "Tuesday has one at 9.")])
        moved = self.events("steer_moved", "app:f")
        self.assertEqual([(e["task"], e["to"]) for e in moved], [(task["id"], rows[1]["id"])])
        follow = self.llm.requests[-1]
        self.assertIn({"role": "assistant", "content": "Monday has a table at 8."}, follow)    # it knows the thread
        self.assertEqual(follow[-1]["content"], "And for Tuesday?")

    async def test_messages_from_routines_and_the_check_are_tasks_as_before_and_a_routines_run_is_not_steered(self):
        self.llm.script = [call("wait_for")]
        routine = self.tasks.start("app:r", "Morning news", "schedule:7", routine={"id": 7, "name": "News", "spec": ""})
        await asyncio.wait_for(self.entered.wait(), 5)
        others = [self.tasks.start("app:r", "Check this", "check"), self.tasks.start("app:r", "Again", "schedule:7"),
                  self.tasks.start("app:r", "Stop the news", "admin-token")]
        self.assertEqual(len({routine["id"], *[t["id"] for t in others]}), 4)
        self.assertTrue(all("steer" not in t for t in others))
        self.assertEqual(self.events("steer", "app:r"), [])
        self.release.set()
        for t in [routine, *others]:
            await asyncio.wait_for(self.tasks.wait(t["id"]), 5)

    async def test_files_with_it_are_described_and_shown_and_a_reopened_thread_has_it(self):
        info = {"id": "0123456789ab", "name": "menu.png", "kind": "image", "size": 2000, "url": "/x", "inline": True}

        async def for_the_model(ids, media, vision, sandbox, *, ocr):
            self.assertTrue(ocr)
            return "Files the owner attached to this message:\n- menu.png", [("image/jpeg", "AAAA")], [info]
        self.llm.script = [call("wait_for"), answer("The set menu is ₹900.")]
        with mock.patch("coderunner.files.attached.describe", lambda upload_id: info if upload_id == info["id"] else None), \
                mock.patch("coderunner.files.attached.for_the_model", for_the_model):
            task = self.tasks.start("app:p", "Book dinner", "admin-token")
            await asyncio.wait_for(self.entered.wait(), 5)
            self.tasks.start("app:p", "This menu", "admin-token", attachments=[info["id"]])
            await asyncio.sleep(0.02)
            self.release.set()
            await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        second = self.llm.requests[1]
        self.assertEqual(second[-2]["content"], "Asha adds while you work: This menu\n\n"
                                                "Files the owner attached to this message:\n- menu.png")
        self.assertEqual(second[-1]["content"][1]["image_url"]["url"], "data:image/jpeg;base64,AAAA")
        # What a reopened app reads: the message under its task, with its file.
        replay = [e for e in self.bus.since(0, conversation="app:p") if e["type"].startswith("steer")]
        self.assertEqual([e["type"] for e in replay], ["steer", "steer_taken"])
        self.assertEqual((replay[0]["task"], replay[0]["text"], replay[0]["attachments"]), (task["id"], "This menu", [info]))

    async def test_slow_attachment_cannot_overtake_a_later_correction(self):
        info = {"id": "0123456789ab", "name": "route.png", "kind": "image", "size": 2000}
        started, ready, prepared = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def prepare(*args, **kwargs):
            started.set()
            await ready.wait()
            prepared.set()
            return "Attached route.png", [("image/jpeg", "AAAA")], [info]

        self.llm.script = [call("wait_for"), answer("Use platform four.")]
        with mock.patch("coderunner.files.attached.describe", return_value=info), \
                mock.patch("coderunner.files.attached.for_the_model", prepare):
            task = self.tasks.start("app:rail", "Check my train", "admin-token")
            await asyncio.wait_for(self.entered.wait(), 5)
            first = self.tasks.start("app:rail", "Use platform two", "admin-token", attachments=[info["id"]])
            await asyncio.wait_for(started.wait(), 5)
            last = self.tasks.start("app:rail", "Correction, use platform four", "admin-token")
            ready.set()
            await asyncio.wait_for(prepared.wait(), 5)
            self.release.set()
            await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        self.assertEqual([e["ids"] for e in self.events("steer_taken", "app:rail")],
                         [[first["steer"], last["steer"]]])
        self.assertEqual(len(self.llm.requests), 2)
        turn = self.llm.requests[1]
        self.assertIn("Use platform two", turn[-3]["content"])
        self.assertEqual(turn[-2]["content"][1]["image_url"]["url"], "data:image/jpeg;base64,AAAA")
        self.assertIn("Correction, use platform four", turn[-1]["content"])

    async def test_file_follow_up_arriving_during_answer_is_taken_with_its_correction(self):
        info = {"id": "abcdef123456", "name": "poster.png", "kind": "image", "size": 500}
        ids = []

        async def prepare(*args, **kwargs):
            await asyncio.sleep(0)
            return "Attached poster.png", [("image/jpeg", "BBBB")], [info]

        async def answered(messages):
            ids.append(self.tasks.start("app:art", "Use this poster", "admin-token", attachments=[info["id"]])["steer"])
            ids.append(self.tasks.start("app:art", "Keep only the title", "admin-token")["steer"])
            return answer("The gallery is open.")

        self.llm.script = [answered, answer("Spring colours")]
        with mock.patch("coderunner.files.attached.describe", return_value=info), \
                mock.patch("coderunner.files.attached.for_the_model", prepare):
            task = self.tasks.start("app:art", "Is the gallery open?", "admin-token")
            await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        self.assertEqual([e["ids"] for e in self.events("steer_taken", "app:art")], [ids])
        self.assertEqual(self.events("steer_moved", "app:art"), [])
        self.assertEqual(len(self.llm.requests), 2)
        turn = self.llm.requests[1]
        self.assertIn("Attached poster.png", turn[-3]["content"])
        self.assertEqual(turn[-2]["content"][1]["image_url"]["url"], "data:image/jpeg;base64,BBBB")
        self.assertEqual(turn[-1]["content"], "Keep only the title")

    async def test_failed_file_preparation_keeps_the_request_and_flags_missing_evidence(self):
        info = {"id": "abc123abc123", "name": "leaflet.pdf", "kind": "document", "size": 502}
        self.llm.script = [call("wait_for"), answer("Please attach the leaflet again.")]
        with mock.patch("coderunner.files.attached.describe", return_value=info), \
                mock.patch("coderunner.files.attached.for_the_model", side_effect=OSError("internal detail")):
            task = self.tasks.start("app:leaflet", "Check the venue", "admin-token")
            await asyncio.wait_for(self.entered.wait(), 5)
            self.tasks.start("app:leaflet", "Read the leaflet", "admin-token", attachments=[info["id"]])
            self.release.set()
            await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        turn = self.llm.requests[1][-1]["content"]
        self.assertIn("Read the leaflet", turn)
        self.assertIn("attachment is unavailable", turn)
        self.assertNotIn("internal detail", turn)

    async def test_stop_still_stops_and_what_it_had_not_read_does_not_run(self):
        self.llm.script = [call("wait_for")]
        task = self.tasks.start("app:x", "Find flights", "admin-token")
        await asyncio.wait_for(self.entered.wait(), 5)
        self.tasks.start("app:x", "Only morning ones", "admin-token")
        self.assertTrue(self.tasks.cancel(task["id"]))
        row = await asyncio.wait_for(self.tasks.wait(task["id"]), 5)
        await asyncio.sleep(0.05)
        self.assertEqual(row["status"], "cancelled")
        self.assertEqual(len(self.tasks.tasks("app:x")), 1)
        # Sent after it ended: a new task.
        after = self.tasks.start("app:x", "Find trains instead", "admin-token")
        self.assertNotEqual(after["id"], task["id"])
        self.assertNotIn("steer", after)
        await asyncio.wait_for(self.tasks.wait(after["id"]), 5)

    async def test_a_queued_task_reads_it_before_its_first_request(self):
        self.svc.config.set("agent.parallel_tasks", 1)
        self.llm.script = [call("wait_for"), answer("ok"), answer("Queued one, with the change.")]
        first = self.tasks.start("app:a", "First", "admin-token")
        await asyncio.wait_for(self.entered.wait(), 5)
        queued = self.tasks.start("app:b", "Second", "admin-token")
        self.assertEqual(queued["status"], "queued")
        self.assertEqual(self.tasks.start("app:b", "In French", "admin-token")["id"], queued["id"])
        self.release.set()
        row = await asyncio.wait_for(self.tasks.wait(queued["id"]), 5)
        self.assertEqual(row["reply"], "Queued one, with the change.")
        request = self.llm.requests[-1]
        self.assertEqual([m["content"] for m in request[-2:]], ["Second", "Asha adds while you work: In French"])
        await asyncio.wait_for(self.tasks.wait(first["id"]), 5)


if __name__ == "__main__":
    unittest.main()


class DeliveryIdentityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.svc = Svc()
        self.llm = FakeLLM()
        self.actions = []

        async def execute(args, ctx):
            self.actions.append(args["value"])
            return "OK"

        schema = {"type": "object", "properties": {"value": {"type": "integer"}}, "required": ["value"]}
        tools = ToolRegistry(self.svc, [Tool("press", "Press a button", schema, execute)])
        self.agent = Agent(self.svc, self.llm, tools)

    async def asyncTearDown(self):
        self.svc.store.close()
        shutil.rmtree(self.svc.tmp, ignore_errors=True)

    @staticmethod
    def batch(*items):
        return {"content": "", "tool_calls": [
            call("press", {"value": v}, key)["tool_calls"][0] for key, v in items
        ]}

    async def test_replayed_id_is_delivered_once_and_paired_with_one_result(self):
        group = self.batch(("a", 1), ("b", 2), ("a", 1))
        group["tool_calls"][-1]["function"]["arguments"] = '{"value":1}'
        self.llm.script = [group, answer("Done.")]
        await self.agent.run(RunContext("buttons"), "Press both buttons.")
        self.assertEqual(self.actions, [1, 2])
        sent = self.llm.requests[-1]
        self.assertEqual([m["tool_call_id"] for m in sent if m["role"] == "tool"], ["a", "b"])
        self.assertEqual([c["id"] for m in sent for c in m.get("tool_calls", [])], ["a", "b"])

    async def test_conflicting_id_blocks_even_the_prefix_then_allows_one_corrected_call(self):
        self.llm.script = [self.batch(("start", 1), ("x", 2), ("x", 3)),
                           self.batch(("x", 3)), answer("Done.")]
        await self.agent.run(RunContext("buttons"), "Use the requested button.")
        self.assertEqual(self.actions, [3])
        self.assertFalse(any(m.get("tool_calls") or m["role"] == "tool" for m in self.llm.requests[1]))

    async def test_intentional_repeat_and_reused_id_in_new_turn_are_independent(self):
        self.llm.script = [self.batch(("a", 1), ("b", 1)), self.batch(("a", 1)), answer("Done.")]
        await self.agent.run(RunContext("buttons"), "Press the same button three times.")
        self.assertEqual(self.actions, [1, 1, 1])

    async def test_success_claim_after_rejected_group_is_incomplete(self):
        self.llm.script = [self.batch(("a", 1), ("a", 2)), answer("Both buttons pressed.")]
        ctx = RunContext("buttons")
        result = await self.agent.run(ctx, "Press both buttons.")
        self.assertFalse(self.actions)
        self.assertTrue(ctx.incomplete)
        self.assertNotIn("Both buttons pressed.", str(result))

    async def test_repeated_conflicts_stop_without_executing(self):
        self.llm.script = [self.batch(("a", 1), ("a", 2)) for _ in range(6)]
        ctx = RunContext("buttons")
        await self.agent.run(ctx, "Use the requested control.")
        self.assertTrue(ctx.incomplete)
        self.assertFalse(self.actions)
        self.assertLessEqual(len(self.llm.requests), 3)
