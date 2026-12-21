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
        self.assertNotIn("Workspace check:", str(self.llm.requests[1]))
        self.assertIn("Workspace check:", self.llm.requests[2][-1]["content"])
        self.assertIn("palette.csv", self.llm.requests[2][-1]["content"])
        self.assertEqual(str(self.llm.requests[-1]).count("Workspace check:"), 1)
        self.assertFalse(self.ctx.incomplete)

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

        icon = b"icns" + sized(16 + len(PNG)) + b"ic08" + sized(8 + len(PNG)) + PNG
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
