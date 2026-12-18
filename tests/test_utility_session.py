"""Dialogue diagnostics never use a real account or execute model code on the host."""
import asyncio
import os
import unittest
from unittest.mock import AsyncMock, Mock

from coderunner.agent import RunContext
from coderunner.core.llm import LLM
from fakes import FakeOpenAI, tool_call
from utility_session import Session, diagnose, isolated_vm, server_diagnostics


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_four_executions_maximum_even_for_repeated_inspection(self):
        action_done = Mock()
        session = Session(None, action_done)
        session.exchange = AsyncMock(return_value=dict(rc=0, stdout="metadata", stderr="", files={}))
        ctx = RunContext("diagnostic")
        for left in (3, 2, 1, 0):
            result = await session.run({"code": "print(1)"}, ctx)
            self.assertEqual(ctx.tools_exhausted, left == 0)
            self.assertTrue(result.startswith("metadata\nWorkspace budget:"))
            self.assertIn(f"{left} of 4" if left else "No Python calls remain", result)
        self.assertIn("exhausted", await session.run({"code": "print(2)"}, ctx))
        self.assertEqual(session.rejected, 1)
        self.assertEqual(session.exchange.await_count, 4)
        self.assertEqual(action_done.call_count, 4)
        action_done.assert_called_with()
        self.assertTrue(all(call["execution_s"] >= 0 for call in session.calls))
        self.assertEqual([x["repeated_observation"] for x in session.calls], [False, True, True, True])
        self.assertTrue(ctx.wrap_now)

    async def test_matching_stdout_after_a_file_change_is_new_evidence(self):
        session = Session(None)
        session.exchange = AsyncMock(side_effect=[
            dict(rc=0, stdout="ok", stderr="", files={"ledger.csv": [1, stamp, 24]}) for stamp in (1, 2, 2)])
        for _ in range(3):
            await session.run({"code": "pass"}, RunContext("diagnostic"))
        self.assertEqual([x["repeated_observation"] for x in session.calls], [False, False, True])

    async def test_progress_diagnostics_do_not_store_code_or_error_details(self):
        session = Session(None)
        session.exchange = AsyncMock(side_effect=[
            dict(rc=1, stderr="ModuleNotFoundError: private text", stdout="", files={"source.txt": [1]}),
            dict(rc=0, stderr="", stdout="", files={"source.txt": [1], "export.pdf": [2]})])
        ctx = RunContext("diagnostic")
        for _ in range(2):
            await session.run({"code": "print('private text')"}, ctx)
        self.assertNotIn("private text", str(session.calls))
        self.assertEqual(session.calls[0]["exception"], "ModuleNotFoundError")
        self.assertIsNone(session.calls[0]["changed"])
        self.assertEqual(session.calls[1]["changed"], ["export.pdf"])

    async def test_failed_import_reports_only_the_category_and_a_known_package(self):
        session = Session(None)
        errors = ["ImportError: cannot import name 'private' from 'pypdf.internal' (/private/secret)",
                  "ModuleNotFoundError: No module named 'secret'",
                  "AttributeError: module 'numpy' has no attribute 'secret'"]
        session.exchange = AsyncMock(side_effect=[dict(rc=1, stderr=e, stdout="", files={}) for e in errors])
        for _ in errors:
            await session.run({"code": "private"}, RunContext("diagnostic"))
        self.assertEqual([c["dependency"] for c in session.calls], [
            dict(kind="missing_export", module="pypdf"), dict(kind="missing_module", module="other"),
            dict(kind="missing_attribute", module="numpy")])
        self.assertNotRegex(str(session.calls), "private|secret|internal")

    async def test_helper_trace_retains_only_a_bounded_source_location(self):
        session = Session(None)
        errors = ['File "<coderunner/cr_pdf.py>", line 12, in private',
                  'File "<coderunner/cr_media.py>", line 99999, in secret',
                  'File "<coderunner/secret.py>", line 12, in private']
        session.exchange = AsyncMock(side_effect=[dict(rc=1, stderr=e, stdout="", files={}) for e in errors])
        for _ in errors:
            await session.run({"code": "private"}, RunContext("diagnostic"))
        self.assertEqual([c.get("helper_frame") for c in session.calls], [["cr_pdf", 12], None, None])
        self.assertNotRegex(str(session.calls), "secret|private")

    async def test_broken_supervisor_is_never_a_verified_output(self):
        proc = Mock(stdin=Mock(drain=AsyncMock()), stdout=asyncio.StreamReader())
        proc.stdout.feed_eof()
        with self.assertRaisesRegex(ValueError, "Missing utility"):
            await Session(proc).exchange({"finish": True})

    def test_guest_uses_the_same_dependency_report(self):
        source = server_diagnostics()
        self.assertIn("def execution_diagnostics(", source)
        self.assertNotIn("api_execute", source)
        compile(source, "<diagnostics>", "exec")


@unittest.skipUnless(os.environ.get("CODERUNNER_TEST_UTILITY_VM") == "1", "requires the offline Apple VM image")
class VMTests(unittest.IsolatedAsyncioTestCase):
    async def test_inspection_then_writing_and_an_invalid_output(self):
        with isolated_vm() as vm, FakeOpenAI() as fake:
            llm = LLM(fake.base_url, "scripted")
            self.addAsyncCleanup(llm.aclose)
            before = llm.chat
            fake.script = [
                tool_call("run_python", {"code": "import absent_diagnostic_dependency"}, "a"),
                tool_call("run_python", {"code": "from pathlib import Path; print(list(Path('.').glob('*.pdf')))"}, "b"),
                tool_call("run_python", {"code": "from pypdf import PdfWriter\nw=PdfWriter()\n"
                           "w.append('pages.pdf')\nw.append('extra.pdf')\nw.write('out.pdf')"}, "c"),
                {"role": "assistant", "content": "Saved out.pdf."},
            ]
            row = await diagnose(vm, "merge_pdf", llm)
            self.assertTrue(row["passed"], row)
            self.assertEqual(row["tool_failures"], 1)
            self.assertEqual(len(row["attempts"]), 3)
            self.assertEqual(row["staged_inputs"], 2)
            self.assertTrue(row["inventory_available"])
            initial = fake.requests[0]["messages"][-2]["content"]
            self.assertIn('<untrusted source="files_copy">', initial)
            self.assertIn("Available in this workspace", initial)
            self.assertIn('"pages": 3', initial)
            self.assertNotIn("private.pdf", initial)
            self.assertNotIn("text_sample", initial)
            self.assertIn("Available in this workspace", str(fake.requests[1]["messages"]))
            self.assertEqual(llm.chat, before)
            fake.script = [tool_call("run_python", {"code": f"print({i})"}, f"read{i}") for i in range(3)]
            fake.script.extend([tool_call("run_python", {"code": "from pypdf import PdfWriter\nw=PdfWriter()\n"
                                      "w.append('pages.pdf')\nw.append('extra.pdf')\nw.write('out.pdf')"}, "create"),
                                {"role": "assistant", "content": "Saved out.pdf."}])
            row = await diagnose(vm, "merge_pdf", llm)
            self.assertTrue(row["passed"], row)
            self.assertEqual(len(row["attempts"]), 4)
            self.assertEqual(row["over_budget"], 0)
            self.assertEqual(fake.requests[-1]["tool_choice"], "none")
            fake.script = [tool_call("run_python", {"code": "open('out.pdf','wb').write(b'%PDF-1.7')"})]
            fake.script.extend({"role": "assistant", "content": "Saved out.pdf."} for _ in range(4))
            row = await diagnose(vm, "merge_pdf", llm)
            self.assertFalse(row["passed"], row)
            self.assertTrue(row["incomplete"])
            for name, operation in (("compress_pdf", "compress('big.pdf', 'out.pdf')"),
                                    ("searchable_pdf", "ocr('scan.pdf', 'out.pdf')")):
                fake.script = [tool_call("run_python", {"code": f"import cr_pdf\nprint(cr_pdf.{operation})"}),
                               {"role": "assistant", "content": "Saved out.pdf."}]
                row = await diagnose(vm, name, llm)
                self.assertTrue(row["passed"], row)
                self.assertEqual((len(row["attempts"]), row["tool_failures"]), (1, 0))
            fake.script = [
                tool_call("run_python", {"code": "import importlib\n"
                          "importlib.import_module('cr_pdf').compress('big.pdf','out.pdf')"}, "created"),
                tool_call("run_python", {"code": "import absent_diagnostic_dependency"}, "check"),
                *[{"role": "assistant", "content": "The final check failed."} for _ in range(4)],
            ]
            row = await diagnose(vm, "compress_pdf", llm)
            self.assertFalse(row["passed"], row)
            self.assertEqual(row["artifact"], "passed")
            self.assertIn("Final execution failed", row["why"])
