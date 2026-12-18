"""Synthetic forms exercise the sandbox helper without running generated code."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from coderunner.sandbox.helpers import with_helpers

try:
    from reportlab.pdfgen.canvas import Canvas
    from coderunner.sandbox import pdf_forms
except ImportError:
    Canvas = None


class ModuleSelection(unittest.TestCase):
    def test_multiple_imports_and_non_imports(self):
        code = "print('import cr_pdf') # import cr_media"
        self.assertEqual(with_helpers(code), code)
        code = "from __future__ import annotations\nimport os, cr_pdf as pdf, cr_media"
        wrapped = with_helpers(code)
        self.assertIn("def fill_form(", wrapped)
        self.assertIn("def transcode(", wrapped)
        compile(wrapped, "<wrapper>", "exec")
        self.assertNotIn("def transcode(", with_helpers("from cr_pdf import fields"))


@unittest.skipIf(Canvas is None, "Requires sandbox PDF dependencies")
class FormTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "order.pdf"
        self.dest = self.source.with_name("result.pdf")
        pdf = Canvas(str(self.source))
        for name, value in (("City", "London"), ("Department", "")):
            pdf.drawString(50, 720, name)
            pdf.acroForm.textfield(
                name=name, value=value, x=50, y=630, width=180, height=30
            )
            pdf.linkURL("https://example.org", (20, 40, 150, 60))
            pdf.showPage()
        pdf.save()
        self.original = self.source.read_bytes()

    def test_flatten_preserves_other_values_and_links(self):
        self.assertEqual(pdf_forms.fields(self.source), ["City", "Department"])
        pdf_forms.fill_form(
            self.source, self.dest, {"Department": "Engineering"}, flatten=True
        )
        doc = pdf_forms.PdfReader(self.dest)
        self.assertFalse(doc.get_fields())
        for page, label, value in zip(
            doc.pages, ["City", "Department"], ["London", "Engineering"], strict=True
        ):
            self.assertIn(label, page.extract_text())
            self.assertIn(value, page.extract_text())
            self.assertEqual(
                [a.get_object()["/Subtype"] for a in page["/Annots"]], ["/Link"]
            )
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_editable_and_no_overwrite(self):
        pdf_forms.fill_form(self.source, self.dest, {"City": "Berlin"})
        self.assertEqual(
            pdf_forms.PdfReader(self.dest).get_fields()["City"]["/V"], "Berlin"
        )
        with self.assertRaises(FileExistsError):
            pdf_forms.fill_form(self.source, self.dest, {"City": "Prague"})

    def test_unknown_field_and_failed_verification_leave_no_output(self):
        with self.assertRaisesRegex(ValueError, "Unknown field"):
            pdf_forms.fill_form(self.source, self.dest, {"Other": "unknown"})
        with patch.object(pdf_forms.PdfWriter, "update_page_form_field_values"):
            with self.assertRaisesRegex(ValueError, "Could not verify"):
                pdf_forms.fill_form(
                    self.source, self.dest, {"City": "Oxford"}, flatten=True
                )
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_unsupported_widgets(self):
        pdf = Canvas(str(self.source))
        pdf.acroForm.checkbox(name="agree", x=20, y=30)
        pdf.showPage()
        pdf.save()
        with self.assertRaisesRegex(ValueError, "Only text"):
            pdf_forms.fill_form(self.source, self.dest, {"agree": "yes"}, flatten=True)
        self.assertFalse(self.dest.exists())


@unittest.skipIf(Canvas is None, "Requires sandbox PDF dependencies")
class TextPages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "source.pdf"
        self.dest = self.source.with_name("result.pdf")

    def make(self, hidden=False):
        canvas = Canvas(str(self.source), pagesize=(400, 500))
        canvas.setAuthor("Original metadata")
        for name in ("West wing", "East wing"):
            canvas.drawString(25, 420, name)
            canvas.drawString(25, 330, "Shared row")
            if name.startswith("West"):
                canvas.drawString(
                    25, 250, "Personal number 733", mode=3 if hidden else 0
                )
            canvas.showPage()
        canvas.save()

    def test_public_lines_only_are_rebuilt(self):
        self.make()
        before = self.source.read_bytes()
        pdf_forms.edit_lines(
            self.source,
            self.dest,
            {"West wing": "North wing", "Personal number 733": ""},
        )
        self.assertEqual(
            pdf_forms.lines(self.dest),
            ["North wing", "Shared row", "East wing", "Shared row"],
        )
        doc = pdf_forms.PdfReader(self.dest)
        self.assertNotIn("Original metadata", str(doc.metadata))
        self.assertEqual(len(doc.pages), 2)
        self.assertNotIn(b"733", doc.pages[0].get_contents().get_data())
        self.assertEqual(self.source.read_bytes(), before)
        with self.assertRaises(FileExistsError):
            pdf_forms.edit_lines(self.source, self.dest, {"West wing": "Other"})

    def test_refuse_missing_repeated_overflow_and_hidden(self):
        self.make()
        for changes in ({"Missing": ""}, {"Shared row": ""}, {"East wing": "W" * 200}):
            with self.assertRaises(ValueError):
                pdf_forms.edit_lines(self.source, self.dest, changes)
            self.assertFalse(self.dest.exists())
        self.make(hidden=True)
        with self.assertRaises(ValueError):
            pdf_forms.edit_lines(self.source, self.dest, {"East wing": "Other"})
        self.assertFalse(self.dest.exists())


@unittest.skipIf(Canvas is None, "Requires sandbox PDF dependencies")
class DocumentTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "manifest.pdf"
        self.dest = self.source.with_name("copy.pdf")

    def make(self, scan=False):
        pdf = Canvas(str(self.source), pagesize=(420, 260), pageCompression=0)
        pdf.drawString(20, 220, "Existing words")
        for n in range(150):
            pdf.line(30, n, 42, n)
        pdf.showPage()
        if scan:
            from PIL import Image, ImageDraw, ImageFont
            from reportlab.lib.utils import ImageReader
            image = Image.new("RGB", (840, 520), "white")
            ImageDraw.Draw(image).text((70, 80), "RIVER 837", fill="black", font=ImageFont.load_default(size=80))
            pdf.drawImage(ImageReader(image), 0, 0, width=420, height=260)
            pdf.showPage()
        pdf.save()

    def test_lossless_repack_never_replaces_existing_files(self):
        self.make()
        original = self.source.read_bytes()
        stats = pdf_forms.compress(self.source, self.dest)
        self.assertGreater(stats["saved_bytes"], 0)
        self.assertLess(self.dest.stat().st_size, len(original))
        self.assertEqual(self.source.read_bytes(), original)
        self.assertIn("Existing words", pdf_forms.PdfReader(self.dest).pages[0].extract_text())
        with self.assertRaises(FileExistsError):
            pdf_forms.compress(self.source, self.dest)

    def test_ocr_mixed_pages_keep_searchable_page_and_add_text_only_to_scan(self):
        self.make(scan=True)
        result = pdf_forms.ocr(self.source, self.dest)
        self.assertEqual(result, {"pages": 2, "pages_with_added_text": 1})
        pages = pdf_forms.PdfReader(self.dest).pages
        self.assertEqual(pages[0].extract_text().strip(), "Existing words")
        self.assertEqual(" ".join(pages[1].extract_text().split()), "RIVER 837")

    def test_no_publication_for_unverified_changes(self):
        self.make()
        with patch("shutil.which", return_value=None), self.assertRaisesRegex(FileNotFoundError, "Tesseract"):
            pdf_forms.ocr(self.source, self.dest)
        self.assertFalse(self.dest.exists())
        with self.assertRaisesRegex(ValueError, "already have text"):
            pdf_forms.ocr(self.source, self.dest)
        with patch.object(pdf_forms, "_verify_copy", side_effect=ValueError("bad render")):
            with self.assertRaisesRegex(ValueError, "bad render"):
                pdf_forms.compress(self.source, self.dest)
        self.assertFalse(self.dest.exists())
