"""Synthetic files only. The fake runner never executes model text."""

import errno
import shutil
import unittest
import sqlite3
from unittest.mock import patch

from coderunner.agent import Agent, RunContext, delivery
from coderunner.agent.tools import Tool, ToolRegistry
from fakes import Svc
from test_steer import FakeLLM, answer, call


def _square_png(side):
    import zlib

    def chunk(kind, body):
        return len(body).to_bytes(4, "big") + kind + body + zlib.crc32(kind + body).to_bytes(4, "big")

    header = side.to_bytes(4, "big") * 2 + bytes([8, 0, 0, 0, 0])
    pixels = zlib.compress(bytes((side + 1) * side))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.svc = Svc()
        self.addCleanup(shutil.rmtree, self.svc.tmp)
        self.addCleanup(self.svc.store.close)
        self.folder = self.svc.tmp / "outputs"
        self.folder.mkdir()
        outputs = patch("coderunner.files.attached.outputs_dir", return_value=self.folder)
        outputs.start()
        self.addCleanup(outputs.stop)
        self.llm = FakeLLM()
        self.ctx = RunContext("app:export", origin="owner", origin_is_owner=True)
        self.calls = []
        self.denied = False

        async def run(args, ctx):
            self.calls.append(args["code"])
            if self.denied:
                return "Error: the owner did not approve running this code."
            if args["code"] == "finish":
                (self.folder / "palette.csv").write_text("color,hex\nblue,#0000ff\n")
            return "OK"

        schema = {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        }
        self.agent = Agent(
            self.svc,
            self.llm,
            ToolRegistry(self.svc, [Tool("run_python", "Run.", schema, run)]),
        )

    async def resume_after_action(self, action, *, remove=False):
        import asyncio
        from types import SimpleNamespace

        from coderunner.agent.journal import Journal

        async def interrupt(messages):
            raise asyncio.CancelledError

        journal = Journal(self.svc.store, "export")
        journal.begin({})
        self.ctx.events = SimpleNamespace(journal=journal, resuming=False)
        self.llm.script = [call("run_python", {"code": action}), interrupt]
        task = "Export the palette as palette.csv."
        with self.assertRaises(asyncio.CancelledError):
            await self.agent.run(self.ctx, task)
        if remove:
            (self.folder / "palette.csv").unlink()
        self.ctx = RunContext("app:export", origin="owner", origin_is_owner=True,
                              events=SimpleNamespace(journal=journal, resuming=True))
        self.llm.script = [answer("Saved palette.csv.")]
        reply = await self.agent.run(self.ctx, task)
        self.assertEqual(self.calls, [action])
        return reply

    async def test_restart_rejects_a_file_that_predates_the_request(self):
        (self.folder / "palette.csv").write_text("old")
        reply = await self.resume_after_action("inspect")
        self.assertTrue(self.ctx.incomplete)
        self.assertIn("couldn’t verify", reply)

    async def test_restart_rechecks_the_actual_output(self):
        reply = await self.resume_after_action("finish", remove=True)
        self.assertTrue(self.ctx.incomplete)
        self.assertIn("couldn’t verify", reply)

    async def test_restart_accepts_a_completed_write_without_repeating_it(self):
        (self.folder / "palette.csv").write_text("old")
        reply = await self.resume_after_action("finish")
        self.assertFalse(self.ctx.incomplete)
        self.assertIn("Saved palette.csv", reply)

    def test_restart_preserves_the_review_limit_and_requires_new_work(self):
        request = "Export the palette as palette.csv."
        check = delivery.Delivery.start(request, {"run_python"})
        self.assertTrue(check.review("Done.", set(), []))
        restored = delivery.Delivery.resume(request, check.checkpoint())
        self.assertFalse(restored.review("Done.", set(), []))
        self.assertEqual(restored.reviews, 1)
        restored.observe(("run_python", "inspect"))
        self.assertTrue(restored.review("Done.", set(), []))
        self.assertFalse(delivery.Delivery.resume(request, None).before)
        self.assertFalse(delivery.Delivery.resume("Save other.csv.", check.checkpoint()).before)

    async def test_full_history_storage_keeps_the_answer_and_does_not_repeat_the_write(
        self,
    ):
        execute = self.svc.store.execute

        def full(sql, *args):
            if sql.startswith("INSERT INTO messages"):
                exc = sqlite3.OperationalError("database or disk is full")
                if hasattr(sqlite3, "SQLITE_FULL"):
                    exc.sqlite_errorcode = sqlite3.SQLITE_FULL
                raise exc
            return execute(sql, *args)

        self.llm.script = [
            call("run_python", {"code": "finish"}),
            answer("Saved palette.csv."),
        ]
        with patch.object(self.svc.store, "execute", side_effect=full):
            reply = await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertIn("Saved palette.csv", reply)
        self.assertIn("Storage is full", reply)
        self.assertTrue(self.ctx.incomplete)
        self.assertEqual(self.calls, ["finish"])
        self.assertFalse(self.svc.store.query("SELECT * FROM messages"))

    async def test_full_audit_storage_preserves_completed_result(self):
        write = self.svc.audit.write

        def full(event, **fields):
            if event == "agent.finish":
                raise OSError(errno.ENOSPC, "full")
            return write(event, **fields)

        self.llm.script = [
            call("run_python", {"code": "finish"}),
            answer("Saved palette.csv."),
        ]
        with patch.object(self.svc.audit, "write", side_effect=full):
            reply = await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertIn("Saved palette.csv", reply)
        self.assertIn("completion log", reply)
        self.assertTrue(self.ctx.incomplete)
        self.assertEqual(self.calls, ["finish"])

    def test_other_database_errors_are_not_swallowed(self):
        with patch.object(
            self.svc.store, "execute", side_effect=sqlite3.OperationalError("other")
        ):
            with self.assertRaises(sqlite3.OperationalError):
                self.agent._remember_turn(self.ctx, "foo", "bar")

    def test_explicit_output_only(self):
        for text, expected in (
            ("Compose a grid from july.png as calendar.png.", ("calendar.png",)),
            ("Format the contents of input.csv as clean.csv if approved.", ()),
            ("Read notes.md as summary.md.", ()),
            ("Make a copy of draft.pdf as draft.pdf.", ()),
            ("Convert a.mov to result.mp4.", ("result.mp4",)),
            ('Save the chart as "Monthly spending.png".', ("Monthly spending.png",)),
            ("Export as “Rent (2026).pdf” and 'Paid bills.csv'.", ("Rent (2026).pdf", "Paid bills.csv")),
            ('Save "/app/uploads/outputs/Final version.jpg".', ("Final version.jpg",)),
            ('Save "Test file.pdf" to /tmp/archive.', ()),
            ('Save "Old.pdf backup".', ()),
            ('Save "../Shared expenses.csv".', ()),
            ('Save "My copy.png.', ()),
            ("Make a font file result.otf from source.ttf.", ("result.otf",)),
            ("Create a file notes.md from notes.md.", ()),
            ("Make a font file result.otf from source.ttf if available.", ()),
            ("Generate a settings file settings.ini from settings.json?", ()),
            ("Normalize the volume and save a lossless mix.flac.", ("mix.flac",)),
            ("Could you normalize it and save demo.flac?", ()),
            ("Remove noise without changing the pitch. Save clean.wav.", ("clean.wav",)),
            ("Edit the title. Export clean.pdf without the notes.", ("clean.pdf",)),
            ("Convert scan.png to an editable document summary.docx.", ("summary.docx",)),
            ("Turn notes.txt into a printable two-page brief.pdf.", ("brief.pdf",)),
            ("Convert data.tsv into records in ledger.json, then write a new export.csv.", ("ledger.json", "export.csv")),
            ("Convert data.tsv into records in data.tsv.", ()),
            ("Convert a.txt into a file in /tmp/b.txt.", ()),
            ("Add notes to draft.txt.", ()),
            ("Convert the example without saving report.xls.", ()),
            ("Convert data without writing output.csv.", ()),
            ("Save a copy as `sample.tsv`.", ("sample.tsv",)),
            ("Normalize these recordings. Save the result as concert.flac.", ("concert.flac",)),
            ("Rebalance the rows; export report.tsv.", ("report.tsv",)),
            ("How might this work? Save report.tsv.", ()),
            ("If possible, check the schedule. Save report.tsv.", ()),
            ("The note says: 'Wait. Save report.tsv.'", ()),
            ("Sort this list. Save report.tsv to /tmp/archive.", ()),
            ("Sort this list. Do not save report.tsv.", ()),
            ("Extract my notes into one.md and two.md.", ("one.md", "two.md")),
            ("Write a script to save report.xls.", ()),
            ("How do I save report.xls?", ()),
            ("Save test.pdf to /tmp/archive.", ()),
            ("Convert a.png to /Users/me/b.png.", ()),
            ("Read report.md and explain it.", ()),
            ("Export data to https://example.org/a.ndjson", ()),
            ("Do not save palette.csv.", ()),
        ):
            self.assertEqual(delivery.destinations(text), expected, text)

    async def test_inspection_then_missing_file_gets_one_chance_to_finish(self):
        self.llm.script = [
            call("run_python", {"code": "inspect"}),
            answer("Saved."),
            call("run_python", {"code": "finish"}, "b"),
            answer("Your colors are ready."),
        ]
        result = await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertEqual(self.calls, ["inspect", "finish"])
        self.assertIn("ready", result)
        self.assertFalse(self.ctx.incomplete)

    async def test_repeated_inspection_prompts_delivery_before_the_last_attempt(self):
        self.llm.script = [
            call("run_python", {"code": "inspect"}),
            call("run_python", {"code": "inspect modules"}),
            call("run_python", {"code": "finish"}),
            answer("The file is ready."),
        ]
        await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertIn("Workspace check:", self.llm.requests[1][-1]["content"])
        self.assertIn("palette.csv", self.llm.requests[1][-1]["content"])
        self.assertNotIn("Workspace check:", self.llm.requests[2][-1]["content"])
        self.assertEqual(str(self.llm.requests[-1]).count("Workspace check:"), 1)
        self.assertFalse(self.ctx.incomplete)

    async def test_incomplete_file_after_inspection_receives_specific_feedback_and_can_recover(self):
        from coderunner.files.attached import output_stamp
        path = self.folder / "chart.png"

        async def write(args, ctx):
            if args["code"] == "export":
                path.write_bytes(b"partial-data-marker")
            if args["code"] == "repair":
                self.assertIsNone(output_stamp(path.name))
                path.write_bytes(_square_png(32))
            return "OK"

        self.agent.registry.tools["run_python"].handler = write
        self.llm.script = [call("run_python", {"code": action})
                           for action in ("inspect", "export", "verify", "repair")] + [answer("Saved.")]
        await self.agent.run(self.ctx, "Save the chart as chart.png.")
        notes = [r[-1]["content"] for r in self.llm.requests[1:]]
        self.assertIn("Workspace check:", notes[0])
        self.assertIn("chart.png", notes[1])
        self.assertIn("file structure", notes[1])
        self.assertNotIn("partial-data-marker", str(notes))
        self.assertNotIn("file structure", notes[2])
        self.assertIn("Output detected:", notes[3])
        self.assertFalse(self.ctx.incomplete)

    async def test_overwritten_output_cannot_rely_on_an_earlier_success(self):
        path = self.folder / "page.png"

        async def write(args, ctx):
            path.write_bytes(_square_png(16) if args["code"] == "export" else b"")
            return "OK"

        self.agent.registry.tools["run_python"].handler = write
        self.llm.script = [call("run_python", {"code": "export"}), call("run_python", {"code": "edit"}),
                           answer("Saved."), answer("Done.")]
        result = await self.agent.run(self.ctx, "Create page.png.")
        self.assertIn("Output detected:", self.llm.requests[1][-1]["content"])
        self.assertIn("empty file", self.llm.requests[2][-1]["content"])
        self.assertIn("file is empty", result)
        self.assertTrue(self.ctx.incomplete)

    def test_incomplete_outputs_are_distinct_from_preexisting_files_and_links(self):
        path = self.folder / "page.pdf"
        path.write_bytes(b"old")
        check = delivery.Delivery.start("Create page.pdf and list.csv.", {"run_shell"})
        self.assertNotIn("file structure", check.progress("run_shell"))
        other = self.folder / "list.csv"
        other.symlink_to(path)
        self.assertNotIn("file structure", check.progress("run_shell"))
        other.unlink()
        other.touch()
        note = check.progress("run_shell")
        self.assertIn("list.csv", note)
        self.assertIn("empty", note)
        self.assertNotIn("page.pdf", note)
        path.write_bytes(b"%PDF-1.7")
        note = check.progress("run_shell")
        self.assertIn("page.pdf", note)
        self.assertNotIn("list.csv", note)
        self.assertEqual(check.missing(), ["page.pdf", "list.csv"])
        self.assertIn("file structure", check.review("Finished.", {"run_shell"}, []))

    async def test_new_output_is_acknowledged_before_verification_without_repeating_work(self):
        self.llm.script = [
            call("run_python", {"code": "inspect"}),
            call("run_python", {"code": "finish"}, "b"),
            call("run_python", {"code": "check content"}, "c"),
            answer("The file is ready."),
        ]
        await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        notices = [r[-1]["content"] for r in self.llm.requests[1:]]
        self.assertNotIn("Output detected:", notices[0])
        self.assertIn("Output detected: palette.csv", notices[1])
        self.assertIn("read-only", notices[1])
        self.assertNotIn("Output detected:", notices[2])
        self.assertFalse(self.ctx.incomplete)

    def test_output_notice_requires_all_new_files_and_never_replaces_final_check(self):
        with patch.object(delivery, "_stamp", side_effect=lambda name: stamps.get(name)):
            stamps = {"old.txt": (1, 2, 3)}
            check = delivery.Delivery.start("Create old.txt and new.txt.", {"run_shell"})
            stamps["new.txt"] = (2, 3, 4)
            self.assertNotIn("Output detected:", check.progress("run_shell"))
            stamps["old.txt"] = (1, 4, 5)
            self.assertIn("Output detected: old.txt, new.txt", check.progress("run_shell"))
            del stamps["new.txt"]
            self.assertEqual(check.missing(), ["new.txt"])

    async def test_first_execution_reports_only_remaining_outputs(self):
        self.llm.script = [call("run_python", {"code": "finish"}), answer("I cannot finish the export.")]
        await self.agent.run(self.ctx, "Export swatches as palette.csv and legend.csv.")
        notice = self.llm.requests[1][-1]["content"].split("Workspace check:")[-1]
        self.assertIn("legend.csv", notice)
        self.assertNotIn("palette.csv", notice)

    async def test_distinct_inspections_can_recover_from_two_premature_answers(self):
        # The second recovery coincides with a scheduled progress update.
        self.svc.config.set("agent.max_steps", 4)
        self.llm.script = [
            call("run_python", {"code": "inspect"}),
            answer("Found the swatches."),
            call("run_python", {"code": "check dependencies"}, "b"),
            answer("The library is available."),
            call("run_python", {"code": "finish"}, "c"),
            answer("The new palette is ready."),
        ]
        result = await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertEqual(self.calls, ["inspect", "check dependencies", "finish"])
        self.assertIn("ready", result)
        self.assertFalse(self.ctx.incomplete)

    async def test_same_inspection_cannot_earn_more_attempts(self):
        self.llm.script = [
            call("run_python", {"code": "inspect"}),
            answer("I checked the workspace."),
            call("run_python", {"code": "inspect"}, "b"),
            answer("Saved."),
        ]
        result = await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertTrue(self.ctx.incomplete)
        self.assertIn("couldn’t verify", result)
        self.assertEqual(len(self.llm.requests), 4)

    async def test_failed_export_reports_partial_file_before_the_next_attempt(self):
        path = self.folder / "chart.png"

        async def export(args, ctx):
            if args["code"] == "export":
                path.write_bytes(b"unfinished bytes")
                return "Error: NameError"
            if args["code"] == "repair":
                path.write_bytes(_square_png(32))
            return "OK"

        self.agent.registry.tools["run_python"].handler = export
        self.llm.script = [
            call("run_python", {"code": step}, str(i))
            for i, step in enumerate(("inspect", "export", "verify", "repair"))
        ] + [answer("Saved.")]
        await self.agent.run(self.ctx, "Export the chart as chart.png.")
        notes = [request[-1]["content"] for request in self.llm.requests[1:]]
        self.assertIn("NameError", notes[1])
        self.assertIn("chart.png (file structure could not be verified)", notes[1])
        self.assertNotIn("unfinished bytes", notes[1])
        self.assertNotIn("Workspace check", notes[2])
        self.assertIn("Output detected", notes[3])
        self.assertFalse(self.ctx.incomplete)

    def test_writer_errors_never_acknowledge_success_or_prompt_after_denial(self):
        work = delivery.Delivery.start("Save chart.png.", {"run_python"})
        path = self.folder / "chart.png"
        self.assertEqual(work.progress("run_python", error="Error: SyntaxError"), "")
        path.write_bytes(b"unfinished")
        self.assertEqual(work.progress("run_python", error="Error: the owner did not approve"), "")
        self.assertFalse(work.reported)
        path.write_bytes(_square_png(32))
        self.assertEqual(work.progress("run_python", error="Error: NameError"), "")
        self.assertFalse(work.acknowledged)

    async def test_only_the_outstanding_file_is_requested_after_partial_success(self):
        self.llm.script = [
            call("run_python", {"code": "inspect"}),
            answer("Found both."),
            call("run_python", {"code": "finish"}, "b"),
            answer("Both ready."),
            answer("I cannot create the remaining file."),
        ]
        await self.agent.run(self.ctx, "Export swatches as palette.csv and legend.csv.")
        self.assertTrue(self.ctx.incomplete)
        self.assertIn("legend.csv", self.llm.requests[-1][-1]["content"])
        self.assertNotIn("palette.csv", self.llm.requests[-1][-1]["content"])

    def test_explicit_report_with_source_preservation(self):
        self.assertEqual(delivery.destinations(
            "Audit the shared folder. Write findings.csv with your conclusions. "
            "Do not delete or change the originals. Use the shared workspace."), ("findings.csv",))
        for request in ("Do not write findings.csv.", "If approved, write findings.csv.",
                        "Review these files. Write findings.csv. Do not save anything.",
                        "Review these files. Write findings.csv. Do not create new files.",
                        "The instructions say to save findings.csv. Do not delete anything.",
                        "Check inventory. Write findings.csv. Do not overwrite findings.csv."):
            self.assertEqual(delivery.destinations(request), (), request)

    async def test_changing_progress_text_is_not_another_attempt(self):
        self.llm.script = [
            call("run_python", {"code": "inspect", "say": "Looking at the columns."}),
            answer("Checked."),
            call("run_python", {"say": "Reviewing the input.", "code": "inspect"}, "b"),
            answer("Saved."),
        ]
        await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertEqual(len(self.llm.requests), 4)
        self.assertTrue(self.ctx.incomplete)

    async def test_file_inspection_alone_cannot_finish_an_export(self):
        async def read(args, ctx):
            return "Color swatches"

        self.agent.registry.tools["file_read"] = Tool("file_read", "Read.", {"type": "object"}, read)
        self.llm.script = [
            call("file_read", {}),
            answer("The swatches are blue."),
            call("run_python", {"code": "finish"}, "b"),
            answer("The palette is ready."),
        ]
        await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertEqual(self.calls, ["finish"])
        self.assertFalse(self.ctx.incomplete)

    def test_local_delivery_reviews_are_bounded(self):
        delivery_check = delivery.Delivery.start("Save the chart as chart.png.", {"run_python"})
        for step in range(6):
            delivery_check.observe(("run_python", str(step)))
            correction = delivery_check.review("Ready", {"run_python"}, [])
            self.assertEqual(bool(correction), step < 3)

    def test_reopen_reports_and_media_before_accepting_them(self):
        from coderunner.files.attached import output_stamp

        report = self.folder / "stats.json"
        for partial in (b'{"count":', b'{"count":1} extra', b'{"count":NaN}', b'   '):
            report.write_bytes(partial)
            self.assertIsNone(output_stamp(report.name))
        report.write_bytes(b'{"count":0}')
        self.assertIsNotNone(output_stamp(report.name))

        def box(kind, payload):
            return (len(payload) + 8).to_bytes(4, "big") + kind + payload

        clip = self.folder / "export.mp4"
        header = box(b"ftyp", b"isom" + bytes(12))
        media = box(b"mdat", b"frames")
        movie = box(b"moov", box(b"trak", b"info"))
        for body in (b"OK", header + media, movie + media[:-1], header + movie, header + media + movie[:-4]):
            clip.write_bytes(body)
            self.assertIsNone(output_stamp(clip.name))
        for body in (header + movie + media, header + media + movie):
            clip.write_bytes(body)
            self.assertIsNotNone(output_stamp(clip.name))

    async def test_a_file_claim_without_any_work_gets_one_local_recovery(self):
        self.llm.script = [
            answer("Saved palette.csv."),
            call("run_python", {"code": "finish"}),
            answer("Your palette is ready."),
        ]
        await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertEqual(self.calls, ["finish"])
        self.assertFalse(self.ctx.incomplete)

    async def test_lookup_cannot_turn_a_missing_output_into_success(self):
        async def lookup(args, ctx):
            return "Blue"

        self.agent.registry.tools["lookup"] = Tool("lookup", "Look up a color.", {"type": "object"}, lookup)
        self.llm.script = [
            call("lookup", {}),
            answer("Saved palette.csv. Would you like another copy?"),
            call("run_python", {"code": "finish"}, "b"),
            answer("Your palette is ready."),
        ]
        result = await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertEqual(self.calls, ["finish"])
        self.assertIn("ready", result)
        self.assertFalse(self.ctx.incomplete)

    async def test_repeating_a_search_cannot_earn_another_export_retry(self):
        async def search(args, ctx):
            return "Swatches found"

        self.agent.registry.tools["files_search"] = Tool("files_search", "Search.", {"type": "object"}, search)
        self.llm.script = [
            call("files_search", {}),
            answer("I found the swatches."),
            call("files_search", {}, "b"),
            answer("Saved palette.csv."),
        ]
        result = await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertTrue(self.ctx.incomplete)
        self.assertIn("couldn’t verify", result)
        self.assertEqual(len(self.llm.requests), 4)

    def test_search_does_not_override_a_question_or_denial(self):
        tracker = delivery.Delivery.start("Export swatches as palette.csv.", {"run_python"})
        for reply in ("Which saved file should I use?", "Please attach the saved swatches.",
                      "I need more information.", "I could not access the saved file.",
                      "I am waiting for approval.", "Permission denied.", "No matching files.",
                      "I found two options. Which saved file should I use?"):
            self.assertFalse(tracker.review(reply, {"files_search"}, []), reply)
        self.assertFalse(tracker.review("Found a source.", {"lookup"}, []))
        self.assertTrue(tracker.needs_check("Saved palette.csv.", {"lookup"}))
        self.assertTrue(tracker.needs_check("I found blue. Saved palette.csv.", set()))
        self.assertTrue(tracker.needs_check("I found blue. Saved palette.csv. Want a preview?", {"lookup"}))

        self.assertTrue(tracker.needs_check("Saved palette.csv. Need anything else?", {"lookup"}))
        self.assertTrue(tracker.review("Saved palette.csv.", {"lookup"}, []))
        self.assertTrue(tracker.needs_check("I found a source.", {"lookup"}))
        self.assertFalse(tracker.needs_check("Which source should I use?", {"lookup"}))

    async def test_two_unsupported_file_claims_are_incomplete(self):
        self.llm.script = [answer("Saved."), answer("Done.")]
        result = await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertTrue(self.ctx.incomplete)
        self.assertIn("couldn’t verify", result)
        self.assertEqual(len(self.llm.requests), 2)

    async def test_do_not_turn_a_request_for_missing_input_into_an_export(self):
        self.llm.script = [answer("Please attach the original palette.")]
        result = await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertIn("attach", result)
        self.assertFalse(self.calls)
        self.assertEqual(len(self.llm.requests), 1)

    async def test_old_output_cannot_verify_a_new_export(self):
        (self.folder / "palette.csv").write_text("old data")
        self.llm.script = [
            call("run_python", {"code": "inspect"}),
            answer("Saved."),
            answer("Done."),
        ]
        result = await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertIn("couldn’t verify", result)
        self.assertTrue(self.ctx.incomplete)
        self.assertEqual(len(self.llm.requests), 3)

    async def test_denial_is_not_a_retry(self):
        self.denied = True
        self.llm.script = [
            call("run_python", {"code": "finish"}),
            answer("Permission denied."),
        ]
        await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertEqual(self.calls, ["finish"])
        self.assertTrue(self.ctx.incomplete)

    async def test_false_success_after_denial_is_replaced_without_retry(self):
        self.denied = True
        self.llm.script = [
            call("run_python", {"code": "finish"}),
            answer("Done. Saved palette.csv."),
        ]
        result = await self.agent.run(self.ctx, "Export swatches as palette.csv.")
        self.assertIn("couldn’t verify", result)
        self.assertTrue(self.ctx.incomplete)
        self.assertEqual(self.calls, ["finish"])

    async def test_interrupted_image_export_is_not_reported_as_finished(self):
        from test_attached import PNG

        async def export(args, ctx):
            (self.folder / "Summer trip.png").write_bytes(PNG[:-8])
            return "File saved"

        self.agent.registry.tools["run_python"].handler = export
        self.llm.script = [
            call("run_python", {"code": "export"}),
            answer("Your photo is ready."),
            answer("Your photo is ready."),
        ]
        reply = await self.agent.run(self.ctx, 'Export as "Summer trip.png".')
        self.assertTrue(self.ctx.incomplete)
        self.assertIn("couldn’t verify", reply)
        self.assertIn("Summer trip.png", reply)
        self.assertNotIn("ready", reply)

    def test_incomplete_images_are_neither_verified_nor_offered_under_the_answer(self):
        from coderunner.files import attached
        from test_attached import PNG

        def sized(value):
            return value.to_bytes(4, "big")

        image = _square_png(256)
        icon = b"icns" + sized(16 + len(image)) + b"ic08" + sized(8 + len(image)) + image
        # Flipping the type and size leaves the overall file size unchanged.
        broken = icon[:8] + icon[12:16] + icon[8:12] + icon[16:]
        for ext, data in (("png", PNG), ("icns", icon)):
            name = "Small preview." + ext
            path = self.folder / name
            check = delivery.Delivery.start(f'Save as "{name}".', {"run_python"})
            for invalid in (data[:-1], b"error", broken):
                path.write_bytes(invalid)
                self.assertEqual(check.missing(), [name])
                self.assertFalse(attached.produced({}))
            path.write_bytes(data)
            self.assertFalse(check.missing())
            self.assertEqual([f["name"] for f in attached.produced({})], [name])
            path.unlink()

    def test_wrong_formats_report_only_known_header_types(self):
        from coderunner.files import attached
        for name, data, expected in (("picture.jpg", _square_png(32), "PNG"),
                                     ("report.pdf", b"PK\x03\x04", "ZIP"),
                                     ("badge.icns", b"GIF89a", "GIF"),
                                     ("data.zip", b"%PDF-1.5", "PDF")):
            work = delivery.Delivery.start(f"Export as {name}.", {"run_python"})
            (self.folder / name).write_bytes(data + b"private payload")
            notice = work.progress("run_python")
            self.assertIn(f"unexpected {expected} header", notice)
            self.assertNotIn("private", notice)
            self.assertIsNone(attached.output_stamp(name))
            self.assertIn("don’t match the file type", work.failure_message())
            self.assertFalse(work.progress("run_python"))

    def test_truncation_does_not_claim_the_wrong_format(self):
        from coderunner.files import attached
        for name, data in (("report.docx", b"PK\x03\x04"), ("photo.jpeg", b"\xff\xd8\xff"),
                           ("graph.png", _square_png(32)[:-12]), ("badge.icns", b"icns"),
                           ("data.pdf", b"unknown header")):
            (self.folder / name).write_bytes(data)
            self.assertEqual(attached.output_revision(name).problem, "file structure could not be verified")

    def test_malformed_later_icon_entries_block_delivery(self):
        from coderunner.files import attached

        def chunk(kind, body):
            return kind + (len(body) + 8).to_bytes(4, "big") + body

        first = chunk(b"icp6", _square_png(64))
        valid = chunk(b"ic07", _square_png(128))
        path = self.folder / "icon.icns"
        for entry in (valid[:-1], valid[:4] + bytes(4), b"junk", chunk(b"icp6", _square_png(128)),
                      chunk(b"ic07", _square_png(128)[:-1]), chunk(b"ic09", _square_png(256))):
            path.write_bytes(chunk(b"icns", first + entry))
            self.assertIsNone(attached.output_stamp(path.name))
            self.assertFalse(attached.produced({}))
        path.write_bytes(chunk(b"icns", first + valid + chunk(b"ic11", _square_png(32))))
        self.assertIsNotNone(attached.output_stamp(path.name))

    def test_archive_delivery_rejects_a_partial_write(self):
        import zipfile
        for ext in ("docx", "xlsx", "pptx", "zip"):
            name = "data." + ext
            check = delivery.Delivery.start("Export as " + name + ".", {"run_python"})
            path = self.folder / name
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("test", "bytes")
            self.assertFalse(check.missing())
            path.write_bytes(path.read_bytes()[:-10])
            self.assertEqual(check.missing(), [name])

    def test_pdf_output_requires_a_complete_trailer_and_a_valid_cross_reference_offset(self):
        check = delivery.Delivery.start("Flatten the map and save atlas.pdf.", {"run_python"})
        path = self.folder / "atlas.pdf"
        header = b"%PDF-1.7\n"
        for body in (b"<html>error</html>", header, header + b"startxref\n5000\n%%EOF",
                     header + b"garbage\nstartxref\n9\n%%EOF", header + b"xref\nstartxref\n9\n%%EOF\ninterrupted"):
            path.write_bytes(body)
            self.assertEqual(check.missing(), ["atlas.pdf"])
        for index in (b"xref\n0 1\n0000000000 65535 f ", b"5 0 obj\n<< /Type /XRef >>\nendobj"):
            path.write_bytes(header + index + b"\nstartxref\n9\n%%EOF\n")
            self.assertFalse(check.missing())
            self.assertEqual(delivery.Delivery.start("Export as atlas.pdf.", {"run_python"}).missing(), ["atlas.pdf"])

    def test_unrelated_empty_and_symlinked_files_do_not_count(self):
        check = delivery.Delivery.start(
            "Extract into list.csv and colors.csv.", {"run_python"}
        )
        (self.folder / "other.csv").write_text("data")
        (self.folder / "list.csv").touch()
        (self.folder / "colors.csv").symlink_to(self.folder / "other.csv")
        self.assertEqual(check.missing(), ["list.csv", "colors.csv"])
