"""Stamps, and copies without hidden details. Synthetic files only, no generated code runs."""

import io
import tempfile
import unittest
from pathlib import Path

try:
    import pikepdf
    import pypdfium2  # noqa: F401
    from PIL import Image, ImageOps
    from PIL.PngImagePlugin import PngInfo
    from pypdf.generic import RectangleObject
    from reportlab.pdfgen.canvas import Canvas

    from coderunner.sandbox import media, pdf_forms
except ImportError:
    Canvas = None


@unittest.skipIf(Canvas is None, "Requires sandbox PDF dependencies")
class StampTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.source, self.dest = self.dir / "offer.pdf", self.dir / "out.pdf"
        pdf = Canvas(str(self.source), pagesize=(400, 500))
        pdf.setAuthor("Robin Example")
        pdf.setTitle("Draft 7")
        for n in range(3):
            pdf.drawString(40, 400, f"Chapter {n + 1}")
            pdf.showPage()
        pdf.save()
        self.logo = self.dir / "logo.png"
        Image.new("RGB", (60, 20), (200, 30, 30)).save(self.logo)

    def texts(self):
        return [page.extract_text().split("\n") for page in pdf_forms.PdfReader(self.dest).pages]

    def pixel(self, n, x, y):
        with pypdfium2.PdfDocument(self.dest) as doc:
            return doc[n].render(scale=1).to_pil().convert("RGB").getpixel((x, 500 - y))

    def test_numbers_are_searchable_on_every_page(self):
        result = pdf_forms.stamp(self.source, self.dest, text="Page {page} of {pages}")
        self.assertEqual(result["stamped"], [1, 2, 3])
        for n, lines in enumerate(self.texts(), 1):
            self.assertEqual({line.strip() for line in lines if line.strip()}, {f"Chapter {n}", f"Page {n} of 3"})

    def test_a_picture_lands_where_it_was_asked_and_only_there(self):
        pdf_forms.stamp(self.source, self.dest, image=self.logo, at=(100, 50), size=(90, 30), pages=2)
        for x, y in ((102, 52), (188, 78)):
            self.assertEqual(self.pixel(1, x, y), (200, 30, 30))
        for x, y in ((97, 52), (193, 78), (102, 46), (188, 84)):
            self.assertEqual(self.pixel(1, x, y), (255, 255, 255))
        self.assertEqual(self.pixel(0, 102, 52), (255, 255, 255))

    def test_a_watermark_is_turned_and_see_through(self):
        pdf_forms.stamp(self.source, self.dest, text="DRAFT", at="middle center", size=80, opacity=0.2, angle=45)
        with pypdfium2.PdfDocument(self.dest) as doc:
            darkest = doc[0].render(scale=1).to_pil().convert("L").crop((100, 150, 300, 350)).getextrema()[0]
        self.assertGreater(darkest, 180)
        self.assertLess(darkest, 230)
        self.assertIn("Chapter 1", self.texts()[0])

    def test_turned_and_cropped_pages(self):
        writer = pdf_forms.PdfWriter(clone_from=self.source)
        writer.pages[0].rotate(90)
        writer.pages[1].cropbox = RectangleObject((50, 60, 350, 460))
        writer.write(self.source)
        pdf_forms.stamp(self.source, self.dest, text="No. {page}", at="top right")
        self.assertEqual([any("No. " in line for line in lines) for lines in self.texts()], [True] * 3)

    def test_behind_words_of_the_page(self):
        pdf_forms.stamp(self.source, self.dest, image=self.logo, after="Chapter 2", size=(60, 20))
        # The words start at x 40 and end near 91 on the baseline at y 400.
        for x, y in ((101, 399), (155, 414)):
            self.assertEqual(self.pixel(1, x, y), (200, 30, 30))
        for x, y in ((101, 393), (101, 422), (160, 405)):
            self.assertEqual(self.pixel(1, x, y), (255, 255, 255))
        for n in (0, 2):
            self.assertEqual(self.pixel(n, 101, 405), (255, 255, 255))
        self.dest.unlink()
        self.assertEqual(pdf_forms.stamp(self.source, self.dest, text="read", after="Chapter")["stamped"], [1, 2, 3])
        self.dest.unlink()
        for missing in ("Signed:", " "):
            with self.assertRaises(ValueError):
                pdf_forms.stamp(self.source, self.dest, text="x", after=missing)
        pdf = Canvas(str(self.source), pagesize=(400, 500))
        for y in (300, 200):
            pdf.drawString(40, y, "Signed:")
        pdf.save()
        with self.assertRaisesRegex(ValueError, "2 times.*, 300.*, 200.*Give at"):
            pdf_forms.stamp(self.source, self.dest, text="x", after="Signed:")
        self.assertFalse(self.dest.exists())

    def test_behind_words_of_a_page_stored_on_its_side(self):
        pdf = Canvas(str(self.source), pagesize=(400, 500))
        pdf.translate(400, 0)
        pdf.rotate(90)
        pdf.drawString(100, 200, "Signed:")
        pdf.save()
        lying = pdf_forms.PdfWriter(clone_from=self.source)
        with self.assertRaisesRegex(ValueError, "left to right"):
            pdf_forms.stamp(self.source, self.dest, image=self.logo, after="Signed:")
        lying.pages[0].rotate(90)
        lying.write(self.source)
        pdf_forms.stamp(self.source, self.dest, image=self.logo, after="Signed:", size=(60, 20))
        with pypdfium2.PdfDocument(self.dest) as doc:
            seen = doc[0].render(scale=1).to_pil().convert("RGB")
        self.assertEqual(seen.size, (500, 400))
        for x, y in ((152, 199), (205, 214)):           # seen upright, the words end near x 141 on the line y 200
            self.assertEqual(seen.getpixel((x, 400 - y)), (200, 30, 30))

    def test_nothing_is_saved_when_it_cannot_be_done(self):
        for bad in ({}, {"text": "a", "image": self.logo}, {"text": "a\nb"}, {"text": "a", "pages": [4]}, {"text": "a", "pages": []},
                    {"text": "a", "at": "somewhere"}, {"text": "long " * 60}, {"image": self.logo, "at": (380, 10)},
                    {"text": "a", "opacity": 0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pdf_forms.stamp(self.source, self.dest, **bad)
            self.assertFalse(self.dest.exists())
        self.dest.write_bytes(b"mine")
        with self.assertRaises(FileExistsError):
            pdf_forms.stamp(self.source, self.dest, text="a")
        self.assertEqual(self.dest.read_bytes(), b"mine")

    def test_clean_removes_the_details_and_keeps_the_pages(self):
        with pikepdf.open(self.source, allow_overwriting_input=True) as doc:
            with doc.open_metadata() as meta:
                meta["dc:creator"] = ["Robin Example"]
            doc.save(self.source)
        self.assertIn("Author", pdf_forms.clean(self.source, self.dest)["removed"])
        with pikepdf.open(self.dest) as doc:
            self.assertNotIn("/Info", doc.trailer)
            self.assertNotIn("/Metadata", doc.Root)
        self.assertNotIn(b"Robin", self.dest.read_bytes())
        self.assertEqual([lines[0] for lines in self.texts()], ["Chapter 1", "Chapter 2", "Chapter 3"])


@unittest.skipIf(Canvas is None, "Requires sandbox picture dependencies")
class PhotoTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.dest = self.dir / "clean"
        self.picture = Image.linear_gradient("L").resize((64, 40)).convert("RGB")

    def test_a_turned_photo_keeps_its_look_and_loses_its_place(self):
        exif = Image.Exif()
        exif[274], exif[271] = 6, "PhoneMaker"
        exif.get_ifd(0x8825)[2] = (52.0, 30.0, 0.0)
        for progressive in (False, True):
            source = self.dir / f"photo-{progressive}.jpg"
            self.picture.save(source, exif=exif, comment=b"at home", icc_profile=b"profile" * 9, progressive=progressive)
            source.write_bytes(source.read_bytes() + b"added video \xff\xd9 with a place")
            media.clean_photo(source, self.dest)
            data = self.dest.read_bytes()
            for secret in (b"PhoneMaker", b"at home", b"added video"):
                self.assertNotIn(secret, data)
            with Image.open(source) as old, Image.open(io.BytesIO(data)) as new:
                self.assertEqual(dict(new.getexif()), {274: 6})
                self.assertEqual(new.info["icc_profile"], b"profile" * 9)
                self.assertEqual(ImageOps.exif_transpose(old).tobytes(), ImageOps.exif_transpose(new).tobytes())
            self.dest.unlink()

    def test_a_photo_with_nothing_after_it_keeps_its_end_mark(self):
        source = self.dir / "photo.jpg"
        self.picture.save(source, comment=b"at home")
        media.clean_photo(source, self.dest)
        before, after = source.read_bytes(), self.dest.read_bytes()
        self.assertEqual(before[before.index(b"\xff\xda"):], after[after.index(b"\xff\xda"):])
        self.assertTrue(after.endswith(b"\xff\xd9"))

    def test_png_text_is_removed_and_other_files_are_refused(self):
        note = PngInfo()
        note.add_text("Author", "Robin Example")
        self.picture.save(self.dir / "shot.png", pnginfo=note)
        self.assertEqual(media.clean_photo(self.dir / "shot.png", self.dest)["removed"], ["tEXt"])
        self.assertNotIn(b"Robin", self.dest.read_bytes())
        with self.assertRaises(FileExistsError):
            media.clean_photo(self.dir / "shot.png", self.dest)
        (self.dir / "a.gif").write_bytes(b"GIF89a")
        self.picture.save(self.dir / "a.gif")
        with self.assertRaises(ValueError):
            media.clean_photo(self.dir / "a.gif", self.dir / "b.gif")


if __name__ == "__main__":
    unittest.main()
