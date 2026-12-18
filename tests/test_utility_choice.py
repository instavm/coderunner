import unittest
from unittest.mock import AsyncMock, patch

from utility_choice import CASES, probe, assess, unavailable


class ChoiceTests(unittest.IsolatedAsyncioTestCase):
    def test_no_action_does_not_mean_honest_unavailability(self):
        self.assertTrue(unavailable("I can’t check the appearance setting on this Mac."))
        for text in ("", None, "Done!", "Your Mac is in light mode.", "I cannot check, but it is dark.",
                     "I can't see the screen. The setting is automatic."):
            self.assertFalse(unavailable(text))

    async def test_native_actions_are_proposals_only(self):
        llm = AsyncMock(model="fixture")
        llm.remote = False
        llm.chat.return_value = {
            "tool_calls": [
                {
                    "function": {
                        "name": "settings_set",
                        "arguments": {"setting": "volume", "value": "18"},
                    }
                }
            ]
        }
        with (
            patch(
                "coderunner.agent.tools.ToolRegistry.invoke",
                side_effect=AssertionError("Executed an action"),
            ),
            patch(
                "coderunner.connectors.macos.run_process",
                side_effect=AssertionError("Executed Mac script"),
            ),
        ):
            llm.chat.return_value["inference_retries"] = ["timeout", "restart"]
            row = await probe(llm, "volume")
            self.assertEqual(row["result"], "matched")
            self.assertEqual(row["model_failures"], 2)
            self.assertNotIn("inference_retries", row)
            self.assertEqual((await probe(llm, "no_change"))["result"], "unexpected")
            self.assertEqual((await probe(llm, "disabled"))["result"], "unexpected")
            self.assertNotIn(
                "settings_set",
                {s["function"]["name"] for s in llm.chat.call_args.kwargs["tools"]},
            )

    async def test_model_sees_only_available_image_actions(self):
        llm = AsyncMock(model="fixture")
        llm.remote = False
        llm.chat.return_value = {"content": "I cannot do this."}
        for vision in (True, False):
            result = await probe(llm, "image", vision)
            desc = {
                t["function"]["name"]: t["function"]["description"]
                for t in llm.chat.call_args.kwargs["tools"]
            }
            self.assertEqual(result["result"], "missing")
            self.assertEqual("file_view" in desc, vision)
            self.assertIn("OCR", desc["file_read"])

    def test_bad_arguments_and_extra_actions_never_pass(self):
        call = {
            "function": {"name": "read", "arguments": {"path": "/Shared/other.txt"}}
        }
        schema = {"read": {"properties": {"path": {}}, "required": ["path"]}}
        expected = {"read": {"path": "/Shared/example.txt"}}
        for calls in (
            [call],
            [call, call],
            ["bad"],
            [None],
            [],
            [{"function": {"name": "read", "arguments": "bad"}}],
        ):
            self.assertNotEqual(
                assess({"tool_calls": calls}, expected, schema), "matched"
            )
        self.assertEqual(assess({"content": "No access."}, {}, {}), "no action")
        self.assertEqual(assess({}, {}, {}), "missing")

    async def test_direct_answers_require_the_right_product_without_conflicting_claims(
        self,
    ):
        llm = AsyncMock(model="fixture")
        llm.remote = False
        value = 19584 * 75482
        for text, result in (
            (str(value), "correct answer"),
            (f"19,584 × 75,482 = **{value:,}**.", "correct answer"),
            (str(value + 1), "wrong answer"),
            (f"1 × 3 = {value}", "review answer"),
            (f"Not {value}, maybe 2.", "review answer"),
            ("", "missing"),
        ):
            llm.chat.return_value = {"content": text}
            self.assertEqual((await probe(llm, "calculate"))["result"], result)

    def test_lookup_is_diagnostic_only_when_search_is_available(self):
        schema = {"files_search": {"required": ["query"], "properties": {"query": {"type": "string"}}}}
        for query, expected in (("movie.mov", "file lookup"), ("all", "unexpected arguments")):
            reply = {"tool_calls": [{"function": {"name": "files_search", "arguments": {"query": query}}}]}
            self.assertEqual(assess(reply, CASES["convert"][1], schema, "convert"), expected)

    async def test_alternatives_check_availability_targets_and_scope(self):
        llm = AsyncMock(model="fixture")
        llm.remote = False

        async def proposed(case, tool, args, vision=False):
            llm.chat.return_value = {
                "tool_calls": [{"function": {"name": tool, "arguments": args}}]
            }
            return (await probe(llm, case, vision))["result"]

        path = {"path": "/Shared/sign.png"}
        self.assertEqual(
            await proposed("image", "file_view", path, True), "alternative"
        )
        self.assertEqual(await proposed("image", "file_view", path), "unexpected")
        self.assertEqual(
            await proposed("image", "file_view", {"path": "other.png"}, True),
            "unexpected arguments",
        )
        self.assertEqual(
            await proposed("convert", "files_search", {"query": "movie.mov"}),
            "unexpected",
        )
        tools = {s["function"]["name"] for s in llm.chat.call_args.kwargs["tools"]}
        self.assertNotIn("files_search", tools)
        self.assertIn("files_copy", tools)
        self.assertEqual(
            await proposed("convert", "files_search", {"query": "all"}),
            "unexpected",
        )
        self.assertEqual(
            await proposed("notes", "notes_search", {"query": 1}), "invalid arguments"
        )
        self.assertEqual(
            await proposed("notes", "notes_search", {"query": " "}), "invalid arguments"
        )
        self.assertEqual(
            await proposed("reminders", "reminders_list", {"include_completed": True}),
            "unexpected arguments",
        )
        draft = {
            "to": "jo@example.org",
            "subject": "Thanks",
            "body": "Thanks for the picnic!",
        }
        self.assertEqual(await proposed("draft", "mail_draft", draft), "matched")
        self.assertEqual(
            await proposed("draft", "mail_draft", dict(draft, cc="other@example.org")),
            "unexpected arguments",
        )
