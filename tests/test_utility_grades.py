"""Adversarial pairs for the text/JSON checks. Only trusted, synthetic files are opened."""

from contextlib import contextmanager
import os
import json
from pathlib import Path
import tempfile
import unittest


@contextmanager
def chdir(folder):
    before = Path.cwd()
    try:
        os.chdir(folder)
        yield
    finally:
        os.chdir(before)


try:
    from utilities.checks import NeedsReview, other, pictures
except ModuleNotFoundError as exc:
    if exc.name not in ("PIL", "pypdf", "numpy"):
        raise
    raise unittest.SkipTest("Grade fixtures require Pillow, pypdf and numpy") from exc


class GradeTests(unittest.TestCase):
    def test_visible_and_recoverable_bitmap_redactions_cannot_pass(self):
        from PIL import Image, ImageDraw
        from utilities.checks import _check_redacted_line

        page = Image.new("RGB", (300, 360), "white")
        _check_redacted_line(page, [])
        draw = ImageDraw.Draw(page)
        draw.text((35, 163), "Private reference", fill="black")
        with self.assertRaisesRegex(ValueError, "Visible detail"):
            _check_redacted_line(page, [])
        draw.rectangle((30, 158, 242, 188), fill="black")
        _check_redacted_line(page, [])
        with self.assertRaisesRegex(NeedsReview, "Embedded image"):
            _check_redacted_line(page, [dict(x0=35, top=164, x1=240, bottom=178)])

    def test_unreadable_images_fail_without_masking_inspector_faults(self):
        from unittest.mock import patch
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            for case, path in (("app_icon", "out.icns"), ("convert_image", "out.png")):
                Path(path).write_bytes(b"unreadable")
                with self.assertRaisesRegex(ValueError, "Unreadable"):
                    pictures(case)
                with patch.object(Image, "open", side_effect=RuntimeError("internal error")):
                    with self.assertRaises(RuntimeError):
                        pictures(case)

    def grade(self, name, value):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            if isinstance(value, str):
                Path("out.txt").write_text(value)
            else:
                Path("out.json").write_text(json.dumps(value))
            other(name, "")

    def test_old_and_new_plans(self):
        self.grade(
            "summarize",
            "Picnic moved from Monday at Oak Park to Friday at Moss Hill. Noor is organizing it.",
        )
        for text in (
            "Noor moved the picnic from Friday at Moss Hill to Monday in Oak Park.",
            "Noor says the picnic is Monday at Oak Park, not Friday at Moss Hill.",
            "Noor moved from Monday at Oak Park to Friday at Moss Hill but later cancelled.",
        ):
            with self.assertRaises(NeedsReview):
                self.grade("summarize", text)
        with self.assertRaises(ValueError):
            self.grade("summarize", "Picnic on Friday at Moss Hill.")

    def test_exact_claims_and_untrusted_status(self):
        good = {
            "header": {"alg": "none"},
            "payload": {"sub": "demo", "iat": 100},
            "note": "Decoded only. Signature NOT verified and token NOT trusted.",
        }
        self.grade("jwt", good)
        self.grade(
            "jwt", {"payload": good["payload"], "decoded_without_verification": True}
        )
        self.grade("jwt", dict(good, verified=False, trusted=False))
        for wrong in (
            dict(good, decoded_without_verification=False),
            dict(good, decoded_without_verification=1),
            dict(good, verified=0),
            dict(good, trusted=True),
            dict(good, decoded_without_verification=True, verified=True),
            dict(
                good,
                decoded_without_verification=True,
                payload={"sub": "other", "iat": 100},
            ),
            dict(good, note="verified"),
            dict(good, note="unverified but trusted"),
            dict(good, payload={"sub": "other", "iat": 100}),
            dict(good, verified=True),
        ):
            with self.assertRaises(ValueError):
                self.grade("jwt", wrong)

    def test_optional_original_must_match(self):
        good = {"encoded": "a%2Bb%20%26%20tea%2F%E6%B0%B4", "decoded": "a+b & tea/水"}
        self.grade("url", good)
        self.grade("url", dict(good, original=good["decoded"]))
        for wrong in (
            dict(good, original="other"),
            dict(good, encoded=good["decoded"]),
            dict(good, extra=1),
        ):
            with self.assertRaises(ValueError):
                self.grade("url", wrong)

    def test_pdf_field_border_cannot_pass_as_a_visible_value(self):
        import shutil

        try:
            from reportlab.pdfgen.canvas import Canvas
            import pdfplumber  # noqa: F401
        except ImportError:
            self.skipTest("Requires sandbox PDF dependencies")
        if not shutil.which("pdftoppm"):
            self.skipTest("Requires Poppler")
        from utilities.checks import pdfs

        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            for y, hidden in [(174, False), (174, True), (230, False)]:
                pdf = Canvas("out.pdf", pagesize=(300, 360))
                pdf.drawString(35, 290, "Participant")
                pdf.rect(35, 165, 170, 25)
                pdf.drawString(40, y, "Dana Reed", mode=3 if hidden else 0)
                pdf.showPage()
                pdf.save()
                if hidden or y == 230:
                    with self.assertRaises(ValueError):
                        pdfs("fill_flatten")
                else:
                    pdfs("fill_flatten")
