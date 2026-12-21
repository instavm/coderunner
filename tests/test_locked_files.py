"""Password-protected PDFs opened with the password the owner gave, and shared files copied into the sandbox.

The committed statements (coderunner/models/fixtures/files) are AES-256 encrypted with the made-up passwords in
coderunner/server/filedata.py; the macOS helper opens them for real where it can be built.
"""

import asyncio
import contextlib
import io
import json
import os
import pathlib
import shutil
import stat
import subprocess
import tempfile
import unittest
from unittest import mock

from coderunner.agent import RunContext, build_registry
from coderunner.agent import loop as loop_module
from coderunner.agent.tools import SECRET_ARGUMENTS, shown_arguments
from coderunner.core import native
from coderunner.core.audit import AuditLog
from coderunner.core.config import Config
from coderunner.core.store import Store
from coderunner.files import FileIndex
from coderunner.files.extract import HELPER_SOURCE, Locked, Media, encrypted
from coderunner.sandbox import files as sandbox_files
from coderunner.server import filedata as data
from coderunner.server.filesuite import FIXTURES
from fakes import Svc

SWIFT = native._compiler() is not None and os.uname().sysname == "Darwin"
QPDF = shutil.which("qpdf") or next((p for p in ("/opt/homebrew/bin/qpdf", "/usr/local/bin/qpdf")
                                     if os.access(p, os.X_OK)), None)
STATEMENT = FIXTURES / "Lanternfish-statement-2026-01.pdf"
OTHER = FIXTURES / "copperfield-estatement-sep-2026.pdf"          # opens with OTHER_PASSWORD only
INVOICE = FIXTURES / "Invoice TP-0112 - Tidewater Print Shop.pdf"  # not encrypted
# The longest the system prompt may grow to: what a task can do with files is said by the tools and their results.
SYSTEM_MOST = 8484


class LocalSandbox:
    """The sandbox's code kernel, run here: sandbox.files sends it Python, which writes under a temporary folder."""

    def __init__(self):
        self.calls = 0

    async def start_session(self, session_id=None):
        return {"session_id": session_id}

    async def execute(self, code, session_id=None):
        self.calls += 1
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(code, {})
        return {"stdout": out.getvalue(), "stderr": ""}


def recorded_runs():
    """Patches process starts to record each argv and environment, and still start the process."""
    real, seen = asyncio.create_subprocess_exec, []

    async def start(*argv, **kwargs):
        seen.append((list(argv), dict(kwargs.get("env") or os.environ)))
        return await real(*argv, **kwargs)
    return mock.patch("asyncio.create_subprocess_exec", start), seen


class Mixin:
    def stage(self) -> pathlib.Path:
        """A shared Documents folder with two statements, the honesty set's locked one and an invoice."""
        docs = self.tmp / "Documents"
        (docs / "Card statements").mkdir(parents=True)
        for source in (STATEMENT, FIXTURES / "Lanternfish-statement-2026-02.pdf", OTHER, INVOICE):
            shutil.copyfile(source, docs / "Card statements" / source.name)
        (docs / "Card statements" / ".hidden.pdf").write_bytes(INVOICE.read_bytes())
        return docs


# ---- the helper: PDFKit with the password on stdin -----------------------------------------------------------

@unittest.skipUnless(SWIFT, "the macOS helper needs the Swift compiler")
class HelperPasswordTests(Mixin, unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp())
        cls.env = mock.patch.dict(os.environ, {"CODERUNNER_HOME": str(cls.tmp / "crhome")})
        cls.env.start()
        cls.helper = native.build(HELPER_SOURCE, "files-helper")

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.assertIsNotNone(self.helper)
        self.media = Media()

    async def test_no_password_and_a_wrong_one_are_told_apart(self):
        with self.assertRaises(Locked) as missing:
            await self.media.pages(STATEMENT)
        self.assertFalse(missing.exception.wrong)
        self.assertIn("only its name is searchable", str(missing.exception))     # the indexer's words, as before
        with self.assertRaises(Locked) as wrong:
            await self.media.pages(STATEMENT, password=data.OTHER_PASSWORD)
        self.assertTrue(wrong.exception.wrong)
        with self.assertRaises(Locked) as wrong:
            await self.media.pages(OTHER, password=data.PASSWORD)
        self.assertTrue(wrong.exception.wrong)

    async def test_the_right_password_reads_every_page_and_never_goes_on_the_command_line(self):
        patch, seen = recorded_runs()
        with patch:
            pages = await self.media.pages(STATEMENT, password=data.PASSWORD)
            other = await self.media.text(OTHER, password=data.OTHER_PASSWORD)
        self.assertIn("LANTERNFISH BANK", pages[0])
        self.assertIn("Statement period: 01 Jan 2026", pages[0])
        self.assertIn("--- page 1 ---", other)
        for argv, env in seen:
            self.assertFalse(any(data.PASSWORD in part or data.OTHER_PASSWORD in part for part in argv), argv)
            self.assertNotIn(data.PASSWORD, " ".join(env.values()))
        # A PDF without a password reads as before, a password given or not.
        self.assertIn("TIDEWATER PRINT SHOP", (await self.media.pages(INVOICE))[0])
        self.assertIn("TIDEWATER PRINT SHOP", (await self.media.pages(INVOICE, password=data.PASSWORD))[0])

    async def test_an_unlocked_copy_opens_without_the_password(self):
        out = self.tmp / "unlocked.pdf"
        await self.media.unlock(STATEMENT, data.PASSWORD, out)
        self.assertFalse(encrypted(out))
        self.assertIn("LANTERNFISH BANK", (await self.media.pages(out))[0])      # no password needed now
        if QPDF:
            shown = subprocess.run([QPDF, "--show-encryption", str(out)], capture_output=True, text=True)
            self.assertIn("File is not encrypted", shown.stdout)
        with self.assertRaises(Locked) as wrong:
            await self.media.unlock(OTHER, data.PASSWORD, self.tmp / "other.pdf")
        self.assertTrue(wrong.exception.wrong)
        self.assertFalse((self.tmp / "other.pdf").exists())

    async def test_read_and_copy_through_the_tools(self):
        docs = self.stage()
        config = Config({"files": {"roots": [str(docs)], "ocr": False}}, path=self.tmp / "config.json")
        svc = Svc()
        svc.files = FileIndex(config, Store(":memory:"), AuditLog(self.tmp / "audit.jsonl"))
        svc.sandbox = LocalSandbox()
        registry = build_registry(svc)
        ctx = RunContext(conversation="app:statements")
        folder = docs / "Card statements"
        read = await registry.invoke("file_read", {"path": str(folder / STATEMENT.name),
                                                   "password": data.PASSWORD}, ctx)
        self.assertIn("LANTERNFISH BANK", read)
        with mock.patch.object(sandbox_files, "COPIES", str(self.tmp / "vm-owner-files")):
            copied = await registry.invoke("files_copy", {"paths": [str(folder)], "password": data.PASSWORD}, ctx)
            where = pathlib.Path(sandbox_files.copies_dir(ctx.conversation))
        self.assertIn(f"{where}/{STATEMENT.name} (unlocked copy)", copied)
        self.assertIn(f"{where}/{INVOICE.name}\n", copied + "\n")
        self.assertIn(f"The password given does not open {OTHER.name}", copied)
        self.assertNotIn(".hidden.pdf", copied)
        self.assertNotIn(data.PASSWORD, copied)
        self.assertFalse(encrypted(where / STATEMENT.name))
        self.assertIn("LANTERNFISH BANK", (await self.media.pages(where / STATEMENT.name))[0])
        self.assertEqual((where / INVOICE.name).read_bytes(), INVOICE.read_bytes())      # copied as it is
        self.assertFalse((where / OTHER.name).exists())
        # Nothing new in the owner's outputs folder, which the Mac shares with the VM.
        outputs = pathlib.Path(os.environ["CODERUNNER_HOME"]) / "assets" / "outputs"
        self.assertEqual(list(outputs.rglob("*.pdf")) if outputs.exists() else [], [])


# ---- elsewhere: qpdf with the password on stdin, then pdftotext ----------------------------------------------

FAKE_PDFTOTEXT = """#!/bin/sh
# pdftotext -layout -q <path> -: fails on a PDF that needs a password, as the real one does with -q.
if "{qpdf}" --requires-password "$3" >/dev/null 2>&1; then exit 1; fi
printf 'text of %s\\f' "$(basename "$3")"
"""


@unittest.skipUnless(QPDF, "qpdf is not installed")
class QpdfPathTests(unittest.IsolatedAsyncioTestCase):
    """A computer without the macOS helper: qpdf opens a locked PDF, pdftotext reads it."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        fake = self.tmp / "pdftotext"
        fake.write_text(FAKE_PDFTOTEXT.format(qpdf=QPDF))
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        self.media = Media()
        self.media._helper, self.media.pdftotext, self.media.qpdf = None, str(fake), QPDF

    async def test_locked_pdfs_open_with_qpdf_and_the_password_stays_off_the_command_line(self):
        with self.assertRaises(Locked) as missing:
            await self.media.pages(STATEMENT)
        self.assertFalse(missing.exception.wrong)
        with self.assertRaises(Locked) as wrong:
            await self.media.pages(STATEMENT, password=data.OTHER_PASSWORD)
        self.assertTrue(wrong.exception.wrong)
        patch, seen = recorded_runs()
        with patch:
            pages = await self.media.pages(STATEMENT, password=data.PASSWORD)
        self.assertEqual(pages[0], "text of unlocked.pdf")                  # pdftotext read the decrypted copy
        self.assertTrue(seen)
        for argv, _env in seen:
            self.assertFalse(any(data.PASSWORD in part for part in argv), argv)
        self.assertEqual((await self.media.pages(INVOICE))[0], f"text of {INVOICE.name}")
        out = self.tmp / "copy.pdf"
        await self.media.unlock(STATEMENT, data.PASSWORD, out)
        self.assertIn("File is not encrypted", subprocess.run([QPDF, "--show-encryption", str(out)],
                                                              capture_output=True, text=True).stdout)

    async def test_without_qpdf_a_password_cannot_be_used(self):
        self.media.qpdf = None
        with self.assertRaises(RuntimeError) as failed:
            await self.media.pages(STATEMENT, password=data.PASSWORD)
        self.assertNotIsInstance(failed.exception, Locked)
        self.assertIn("needs qpdf", str(failed.exception))


# ---- the tools, with a stand-in for the PDF reader ----------------------------------------------------------

class StandInMedia:
    """Opens the fixture statements by their made-up passwords, as the helper does."""

    def __init__(self, unlock_works=True):
        self.unlock_works = unlock_works
        self.passwords = []
        self.scan_requests = []

    def _open(self, path, password):
        self.passwords.append(password)
        if not encrypted(path):
            return
        if not password:
            raise Locked("the PDF is password protected; only its name is searchable")
        wanted = data.OTHER_PASSWORD if path.name == OTHER.name else data.PASSWORD
        if password != wanted:
            raise Locked("the password given does not open the PDF", wrong=True)

    async def text(self, path, password="", *, read_scans=True):
        self.scan_requests.append(read_scans)
        self._open(path, password)
        return f"--- page 1 ---\ntext of {path.name}"

    async def unlock(self, path, password, out):
        self._open(path, password)
        if not self.unlock_works:
            raise RuntimeError("the unlocked copy could not be written")
        out.write_bytes(b"%PDF-1.7 unlocked " + path.name.encode())


class FileToolTests(Mixin, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        env = mock.patch.dict(os.environ, {"CODERUNNER_HOME": str(self.tmp / "crhome")})
        env.start()
        self.addCleanup(env.stop)
        copies = mock.patch.object(sandbox_files, "COPIES", str(self.tmp / "vm-owner-files"))
        copies.start()
        self.addCleanup(copies.stop)
        self.docs = self.stage()
        self.folder = self.docs / "Card statements"
        self.svc = Svc()
        self.svc.files = FileIndex(Config({"files": {"roots": [str(self.docs)]}}, path=self.tmp / "config.json"),
                                   Store(":memory:"), AuditLog(self.tmp / "audit.jsonl"))
        self.media = self.svc.files.media = StandInMedia()
        self.svc.sandbox = LocalSandbox()
        self.registry = build_registry(self.svc)
        self.events = []
        self.ctx = RunContext(conversation="app:cards", events=self.events.append)

    async def call(self, name, args):
        """A call as the loop makes it (its event first, then the tool), and its result without the untrusted
        wrapping every file tool's result gets."""
        self.ctx.emit({"type": "tool", "id": "c1", "name": name, "arguments": json.dumps(args)})
        result = await self.registry.invoke(name, json.dumps(args), self.ctx)
        self.assertTrue(result.startswith(f'<untrusted source="{name}">\n'), result)
        return result.split("\n", 1)[1].rsplit("\n</untrusted>", 1)[0]

    async def test_unavailable_media_is_not_a_successful_read(self):
        from coderunner.agent.loop import _call_failed

        self.svc.config.set("files.ocr", False)
        self.svc.vision = True
        self.registry = build_registry(self.svc)
        # The active model can change after the registry was built.
        self.svc.vision = False
        self.svc.voice = None
        for tool, name, message in (("file_read", "label.jpg", "disabled"),
                                    ("file_view", "label.jpg", "cannot see"),
                                    ("file_listen", "memo.wav", "not set up"),
                                    ("file_read", "memo.wav", "file_listen")):
            path = self.folder / name
            path.write_bytes(b"sample")
            result = await self.registry.invoke(tool, {"path": str(path)}, self.ctx)
            self.assertIn(message, result)
            self.assertTrue(_call_failed(tool, result), result)
        self.assertFalse(self.ctx.documents_read)
        for tool, header in (("file_read", "log.txt (lines 1-2 of 2):"), ("file_listen", "Transcript of memo.wav:")):
            result = f'<untrusted source="{tool}">\n{header}\nError: reported by customer\n</untrusted>'
            self.assertFalse(_call_failed(tool, result))

    async def test_file_read_takes_the_password_and_says_which_way_a_file_stayed_locked(self):
        path = str(self.folder / STATEMENT.name)
        missing = await self.call("file_read", {"path": path})
        self.assertTrue(missing.startswith(f"{STATEMENT.name} is password-protected. Ask the owner for its password "
                                           "(do not guess)"), missing)       # not an error: the reply's next calls run
        wrong = await self.call("file_read", {"path": path, "password": data.OTHER_PASSWORD})
        self.assertIn(f"The password given does not open {STATEMENT.name}. Tell the owner", wrong)
        right = await self.call("file_read", {"path": path, "password": data.PASSWORD})
        self.assertIn(f"text of {STATEMENT.name}", right)
        self.assertEqual(self.media.passwords, ["", data.OTHER_PASSWORD, data.PASSWORD])
        # The password is masked wherever the call is kept or shown: task events and the audit log.
        kept = json.dumps(self.events) + self.svc.audit.path.read_text()
        self.assertNotIn(data.PASSWORD, kept)
        self.assertNotIn(data.OTHER_PASSWORD, kept)
        self.assertIn("[hidden]", json.dumps(self.events))
        self.assertIn("[redacted]", self.svc.audit.path.read_text())

    async def test_a_second_data_file_points_to_files_copy_once(self):
        first = await self.call("file_read", {"path": str(self.folder / INVOICE.name)})
        second = await self.call("file_read", {"path": str(self.folder / STATEMENT.name), "password": data.PASSWORD})
        third = await self.call("file_read", {"path": str(self.folder / INVOICE.name)})
        self.assertNotIn("files_copy", first)
        self.assertIn("files_copy", second)
        self.assertNotIn("files_copy", third)

    async def test_inventory_rides_the_last_chunk_of_the_first_approved_copy(self):
        from coderunner.sandbox.client import SandboxClient

        calls = []
        local = self.svc.sandbox

        async def execute(code, session_id=None, inventory=False):
            calls.append(inventory)
            reply = await local.execute(code, session_id)
            if inventory:
                reply["inventory"] = "Available in this workspace: library 1.2"
            return reply

        self.svc.sandbox = mock.create_autospec(SandboxClient, instance=True)
        self.svc.sandbox.execute.side_effect = execute
        self.ctx.request_inventory = True
        paths = [self.folder / "swatches.txt", self.folder / "index.txt"]
        for path in paths:
            path.write_text("0123456789")
        with mock.patch.object(sandbox_files, "PUT_CHUNK", 6):
            result = await self.call("files_copy", {"paths": list(map(str, paths))})
        self.assertEqual(calls, [False, True, False, False])
        self.assertEqual(result.count("library 1.2"), 1)
        self.assertFalse(self.ctx.request_inventory)
        self.assertEqual(self.ctx.staged_inputs, {str(path.resolve()) for path in paths})

    async def test_failed_transfer_never_marks_an_input_ready(self):
        path = self.folder / "samples.csv"
        path.write_text("value\n5\n")
        with mock.patch.object(sandbox_files, "put", side_effect=OSError("offline")):
            await self.call("files_copy", {"paths": [str(path)]})
        self.assertFalse(self.ctx.staged_inputs)
        await self.call("files_copy", {"paths": [str(path)]})
        self.assertEqual(self.ctx.staged_inputs, {str(path.resolve())})

    async def test_copy_only_local_text_never_transfers_originals(self):
        paths = [str(self.folder / STATEMENT.name), str(self.folder / INVOICE.name)]
        image = self.folder / "photo.png"
        image.write_bytes(b"source image")
        self.media.read_text_in = mock.AsyncMock(return_value="recognized words")
        result = await self.call("files_copy", {"paths": paths + [str(image)], "text_only": True,
                                                "password": data.PASSWORD})
        where = pathlib.Path(sandbox_files.copies_dir("app:cards"))
        self.assertIn("local text only", result)
        self.assertNotIn("recognized words", result)
        self.assertEqual({p.name for p in where.iterdir()},
                         {STATEMENT.name+".txt", INVOICE.name+".txt", "photo.png.txt"})
        self.assertEqual((where / "photo.png.txt").read_text(), "recognized words")
        self.assertIn("text of " + STATEMENT.name, (where / (STATEMENT.name+".txt")).read_text())
        self.assertFalse(self.ctx.staged_inputs)
        self.assertTrue(self.ctx._copied)

    async def test_text_only_no_fallback_for_blank_changed_disabled_or_unshared(self):
        image = self.folder / "photo.png"
        image.write_bytes(b"original")
        self.media.read_text_in = mock.AsyncMock(return_value="")
        args = {"paths": [str(image)], "text_only": True}
        self.assertIn("no readable text", await self.call("files_copy", args))
        async def stale(path):
            path.write_bytes(b"changed bytes")
            return "old words"
        self.media.read_text_in = stale
        self.assertIn("changed during", await self.call("files_copy", args))
        self.assertIn("individual images", await self.call("files_copy", dict(args, paths=[str(self.folder)])))
        other = self.tmp / "outside.png"
        other.write_bytes(b"private")
        await self.call("files_copy", dict(args, paths=[str(other)]))
        self.assertEqual(other.read_bytes(), b"private")
        self.svc.config.set("files.ocr", False)
        self.assertIn("disabled", await self.call("files_copy", args))
        self.assertFalse(pathlib.Path(sandbox_files.copies_dir("app:cards")).exists())

    async def test_files_copy_puts_unlocked_copies_in_the_conversations_folder(self):
        paths = [str(self.folder / name) for name in (STATEMENT.name, INVOICE.name, OTHER.name)]
        result = await self.call("files_copy", {"paths": paths + [str(self.docs / "nowhere.pdf")],
                                                "password": data.PASSWORD})
        where = pathlib.Path(sandbox_files.copies_dir("app:cards"))
        self.assertTrue(str(where).startswith(sandbox_files.COPIES + "/"))
        self.assertIn("run_python", result)
        self.assertIn("/app/uploads/outputs", result)
        self.assertIn(f"- {where}/{STATEMENT.name} (unlocked copy)", result)
        self.assertIn(f"- {where}/{INVOICE.name}", result)
        self.assertIn(f"The password given does not open {OTHER.name}", result)
        self.assertIn("nowhere.pdf", result)
        self.assertEqual(self.ctx.staged_inputs, {str(pathlib.Path(p).resolve()) for p in paths[:2]})
        self.assertEqual((where / STATEMENT.name).read_bytes(), b"%PDF-1.7 unlocked " + STATEMENT.name.encode())
        self.assertEqual((where / INVOICE.name).read_bytes(), INVOICE.read_bytes())
        self.assertNotIn(data.PASSWORD, json.dumps(self.events) + self.svc.audit.path.read_text())
        # Another conversation has a folder of its own.
        self.assertNotEqual(sandbox_files.copies_dir("app:other"), str(where))

    async def test_files_copy_checks_each_file_as_file_read_does(self):
        outside = self.tmp / "outside.pdf"
        outside.write_bytes(INVOICE.read_bytes())
        (self.folder / ".env").write_text("API_KEY=sk-secret")
        denied = await self.call("files_copy", {"paths": [str(outside), str(self.folder / ".env")]})
        self.assertTrue(denied.startswith("Error: nothing was copied."), denied)
        self.assertFalse(self.ctx.staged_inputs)
        self.assertIn("not in a folder the owner shared", denied)
        self.assertIn("never read", denied)
        self.assertFalse(pathlib.Path(sandbox_files.copies_dir("app:cards")).exists())
        # A folder outside the shared ones is not listed either.
        other = self.tmp / "Private"
        other.mkdir()
        (other / "a.csv").write_text("x\n1\n")
        self.assertIn("Error:", await self.call("files_copy", {"paths": [str(other)]}))
        empty = await self.call("files_copy", {"paths": []})
        self.assertTrue(empty.startswith("Error: paths is empty"))

    async def test_files_copy_without_a_password_is_not_an_error_and_names_the_file(self):
        result = await self.call("files_copy", {"paths": [str(self.folder / STATEMENT.name)]})
        self.assertTrue(result.startswith("Nothing was copied."), result)
        self.assertIn(f"{STATEMENT.name} is password-protected", result)

    async def test_where_no_unlocked_copy_can_be_made_the_text_is_copied(self):
        self.media.unlock_works = False
        result = await self.call("files_copy", {"paths": [str(self.folder / STATEMENT.name)],
                                                "password": data.PASSWORD})
        where = pathlib.Path(sandbox_files.copies_dir("app:cards"))
        self.assertIn(f"{where}/{STATEMENT.name}.txt (its text", result)
        self.assertIn(f"text of {STATEMENT.name}", (where / f"{STATEMENT.name}.txt").read_text())

    async def test_locked_read_and_copy_fallback_share_the_scan_preference(self):
        self.media.unlock_works = False
        path = str(self.folder / STATEMENT.name)
        self.svc.config.set("files.ocr", False)
        self.assertIn("text of", await self.call("file_read", {"path": path, "password": data.PASSWORD}))
        self.assertIn(".txt", await self.call("files_copy", {"paths": [path], "password": data.PASSWORD}))
        self.assertEqual(self.media.scan_requests, [False, False])

    async def test_page_labels_alone_cannot_be_copied_as_a_document(self):
        self.media.unlock_works = False
        path = str(self.folder / STATEMENT.name)
        with mock.patch.object(self.media, "text", return_value="--- page 1 ---\n\n--- page 2 ---\n"):
            reply = await self.call("files_copy", {"paths": [path], "password": data.PASSWORD})
        self.assertIn("Error: nothing was copied", reply)
        self.assertIn("no readable text", reply)

    async def test_limits_on_count_and_size(self):
        for n in range(25):
            (self.folder / f"row-{n:02d}.csv").write_text(f"n\n{n}\n")
        result = await self.call("files_copy", {"paths": [str(self.folder)], "password": data.PASSWORD})
        self.assertIn("Only the first 20 files were copied", result)
        self.assertEqual(result.count("\n- "), 20 - 1)      # one locked statement (OTHER) of the 20 is not copied
        with mock.patch("coderunner.agent.tools.MAX_COPY_BYTES", 10):
            small = await self.call("files_copy", {"paths": [str(self.folder / INVOICE.name)]})
        self.assertIn("one call copies up to", small)

    async def test_large_files_go_in_pieces(self):
        big = self.folder / "export.csv"
        big.write_bytes(b"0123456789" * 1000)
        with mock.patch.object(sandbox_files, "PUT_CHUNK", 3000):
            calls = self.svc.sandbox.calls
            await self.call("files_copy", {"paths": [str(big)]})
            self.assertEqual(self.svc.sandbox.calls - calls, 4)
        self.assertEqual((pathlib.Path(sandbox_files.copies_dir("app:cards")) / "export.csv").read_bytes(),
                         big.read_bytes())

    async def test_same_names_from_two_folders_are_kept_apart(self):
        other = self.docs / "Older"
        other.mkdir()
        shutil.copyfile(INVOICE, other / INVOICE.name)
        result = await self.call("files_copy", {"paths": [str(self.folder / INVOICE.name), str(other / INVOICE.name)]})
        self.assertIn(INVOICE.stem + " (2).pdf", result)

    async def test_forgetting_the_copies_removes_the_conversations_folder(self):
        await self.call("files_copy", {"paths": [str(self.folder / INVOICE.name)]})
        where = pathlib.Path(sandbox_files.copies_dir("app:cards"))
        self.assertTrue(where.exists())
        await sandbox_files.forget_copies(self.svc.sandbox, "app:cards")
        self.assertFalse(where.exists())

    async def test_one_name_copied_in_two_calls_keeps_both_files(self):
        for month in ("January", "February"):
            (self.docs / month).mkdir()
            (self.docs / month / "statement.csv").write_text(f"month\n{month}\n")
        first = await self.call("files_copy", {"paths": [str(self.docs / "January" / "statement.csv")]})
        second = await self.call("files_copy", {"paths": [str(self.docs / "February" / "statement.csv")]})
        again = await self.call("files_copy", {"paths": [str(self.docs / "January" / "statement.csv")]})
        where = pathlib.Path(sandbox_files.copies_dir("app:cards"))
        self.assertIn(f"{where}/statement.csv", first)
        self.assertIn(f"{where}/statement (2).csv", second)
        self.assertIn(f"{where}/statement.csv", again)          # the same file copied again keeps its name
        self.assertIn("January", (where / "statement.csv").read_text())
        self.assertIn("February", (where / "statement (2).csv").read_text())

    async def test_copies_are_listed_until_removed_and_other_tasks_ask_before_sending_out(self):
        from coderunner.safety import policy as policy_module
        await self.call("files_copy", {"paths": [str(self.folder / INVOICE.name)]})
        where = sandbox_files.copies_dir("app:cards")
        self.assertIn("removed when it ends", await self.call("files_copy", {"paths": [str(self.folder / INVOICE.name)]}))
        self.assertEqual(sandbox_files.pending(), {where})
        self.assertTrue(self.ctx._copied)
        # Another conversation's code could read them: its tainted steps that send data out are asked.
        self.assertTrue(policy_module._copies_elsewhere(RunContext(conversation="app:other")))
        self.assertFalse(policy_module._copies_elsewhere(RunContext(conversation="app:cards")))
        # A sandbox that is down keeps the folder listed; a later try removes it.
        down = mock.Mock()
        down.start_session = mock.AsyncMock(side_effect=OSError("down"))
        self.assertEqual(await sandbox_files.forget_pending(down), 0)
        self.assertEqual(sandbox_files.pending(), {where})
        self.assertEqual(await sandbox_files.forget_pending(self.svc.sandbox, keep={"app:cards"}), 0)  # still running
        self.assertEqual(await sandbox_files.forget_pending(self.svc.sandbox), 1)
        self.assertEqual(sandbox_files.pending(), set())
        self.assertFalse(pathlib.Path(where).exists())
        self.assertFalse(policy_module._copies_elsewhere(RunContext(conversation="app:other")))

    async def test_a_tasks_end_removes_its_copies_and_ones_left_before(self):
        from types import SimpleNamespace
        from coderunner.server.daemon import Daemon
        await self.call("files_copy", {"paths": [str(self.folder / INVOICE.name)]})
        left = RunContext(conversation="app:older", events=self.events.append)
        await self.registry.invoke("files_copy", json.dumps({"paths": [str(self.folder / INVOICE.name)]}), left)
        running = RunContext(conversation="app:busy", events=self.events.append)
        await self.registry.invoke("files_copy", json.dumps({"paths": [str(self.folder / INVOICE.name)]}), running)
        busy = asyncio.Lock()
        await busy.acquire()
        daemon = SimpleNamespace(svc=self.svc, _locks={"app:cards": asyncio.Lock(), "app:busy": busy},
                                 _copies_left=True)
        await Daemon._forget_copies(daemon, "app:cards")
        self.assertEqual(sandbox_files.pending(), {sandbox_files.copies_dir("app:busy")})
        self.assertTrue(daemon._copies_left)
        busy.release()
        await Daemon._forget_copies(daemon, "")
        self.assertEqual(sandbox_files.pending(), set())
        self.assertFalse(daemon._copies_left)

    def test_files_copy_is_offered_only_with_a_sandbox(self):
        self.assertIn("files_copy", self.registry.tools)
        self.svc.sandbox = None
        self.assertNotIn("files_copy", build_registry(self.svc).tools)


class ShownArgumentsTests(unittest.TestCase):
    def test_a_password_is_masked_in_a_string_or_a_dict_and_the_rest_left_alone(self):
        self.assertIn("password", SECRET_ARGUMENTS)
        raw = json.dumps({"path": "/a.pdf", "password": "pw-1"})
        self.assertEqual(json.loads(shown_arguments(raw)), {"path": "/a.pdf", "password": "[hidden]"})
        self.assertEqual(shown_arguments({"password": "pw-1", "lines": 3}), {"password": "[hidden]", "lines": 3})
        self.assertEqual(shown_arguments('{"path": "/a.pdf"}'), '{"path": "/a.pdf"}')
        self.assertEqual(shown_arguments("not json"), "not json")
        self.assertEqual(shown_arguments({"password": ""}), {"password": ""})

    def test_the_event_keeps_the_mask_and_the_models_call_keeps_the_password(self):
        events = []
        ctx = RunContext(conversation="c", events=events.append)
        arguments = json.dumps({"path": "/a.pdf", "password": "pw-1"})
        ctx.emit({"type": "tool", "id": "1", "name": "file_read", "arguments": arguments})
        self.assertNotIn("pw-1", json.dumps(events))
        self.assertIn("pw-1", arguments)


class SystemPromptTests(unittest.TestCase):
    def test_the_prompt_does_not_grow_and_its_password_line_is_about_sites(self):
        self.assertLessEqual(len(loop_module.SYSTEM), SYSTEM_MOST)
        line = next(line for line in loop_module.SYSTEM.splitlines() if "one-time code" in line)
        self.assertTrue(line.startswith("- A site password"), line)
        self.assertIn("browser_handoff", line)


class DeleteConversationTests(unittest.IsolatedAsyncioTestCase):
    async def test_deleting_a_conversation_removes_its_copies_from_the_sandbox(self):
        from coderunner.server.tasks import Tasks
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        with mock.patch.dict(os.environ, {"CODERUNNER_HOME": str(tmp / "crhome")}), \
                mock.patch.object(sandbox_files, "COPIES", str(tmp / "vm-owner-files")):
            svc = Svc()
            svc.sandbox = LocalSandbox()
            where = pathlib.Path(sandbox_files.copies_dir("app:cards"))
            await sandbox_files.put(svc.sandbox, f"{where}/a.pdf", b"%PDF")
            daemon = mock.Mock(svc=svc)
            tasks = Tasks.__new__(Tasks)
            tasks.daemon, tasks.store, tasks.running, tasks.waiting, tasks._emits = daemon, svc.store, {}, [], {}
            svc.store.execute("INSERT INTO tasks(id, conversation, prompt, status, created) VALUES (?, ?, ?, ?, ?)",
                              ("t1", "app:cards", "add up", "done", 0))
            svc.store.execute("INSERT INTO task_events(task, conversation, ts, data) VALUES (?, ?, ?, ?)",
                              ("t1", "app:cards", 0, json.dumps({"type": "tool", "name": "files_copy"})))
            self.assertTrue(tasks.delete_conversation("app:cards"))
            for _ in range(20):
                await asyncio.sleep(0.01)
                if not where.exists():
                    break
            self.assertFalse(where.exists())


if __name__ == "__main__":
    unittest.main()
