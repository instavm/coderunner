"""Exercise the two isolated photo readers with synthetic pixels and metadata."""
import base64
import importlib.util
import inspect
import io
import json
import tempfile
import unittest
from pathlib import Path

from coderunner.agent.research import CHECK_SCRIPT
from coderunner.sandbox import files
from coderunner.sandbox.describe import describe


@unittest.skipUnless(importlib.util.find_spec("PIL"), "requires Pillow")
class PhotoTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image

        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "photo.jpg"
        self.image = Image.new("RGB", (120, 80), "white")
        self.image.paste("black", (0, 0, 60, 40))

    def save(self, orientation):
        from PIL import Image

        tags = Image.Exif()
        tags[274] = orientation
        tags[271] = "Private camera"
        tags[272] = "Private device"
        tags[34853] = {1: "N"}
        self.image.save(self.path, exif=tags, quality=95)

    def test_description_distinguishes_storage_from_display_without_tag_values(self):
        self.save(6)
        for output in (False, True):
            facts = describe(self.path, output=output)
            self.assertEqual(facts["size"], (120, 80))
            self.assertEqual(facts["display_size"], (80, 120))
            self.assertEqual(facts["exif_orientation"], 6)
            self.assertEqual(set(facts["exif_fields"]), {"camera", "GPS"})
            self.assertNotIn("Private", json.dumps(facts))

    def test_plain_png_can_still_be_verified(self):
        png = self.path.with_suffix(".png")
        self.image.save(png)
        self.assertEqual(describe(png, output=True), {"size": (120, 80), "mode": "RGB", "format": "PNG"})

    def test_invalid_orientation_does_not_turn_the_picture(self):
        self.save(15)
        facts = describe(self.path)
        self.assertNotIn("display_size", facts)
        self.assertNotIn("exif_orientation", facts)
        self.assertIn("camera", facts["exif_fields"])

    def check_preview(self, jpeg, orientation):
        from PIL import Image

        # Index of the black quadrant, in reading order, after each EXIF transform.
        expected = (0, 1, 3, 2, 0, 1, 3, 2)[orientation - 1]
        with Image.open(io.BytesIO(base64.b64decode(jpeg))) as preview:
            self.assertEqual(preview.size, (80, 120) if orientation >= 5 else (120, 80))
            w, h = preview.size
            values = [preview.getpixel((x * w // 4, y * h // 4))[0] for y in (1, 3) for x in (1, 3)]
            self.assertEqual(values.index(min(values)), expected)
            self.assertFalse(preview.getexif())

    def test_sandbox_preview_and_output_check_agree_for_all_orientations(self):
        for orientation in range(1, 9):
            self.save(orientation)
            original = self.path.read_bytes()
            for operation in ("image", "check"):
                with self.subTest(orientation=orientation, operation=operation):
                    jpeg = self.preview(operation, 256)
                    self.check_preview(jpeg, orientation)
                    self.assertEqual(original, self.path.read_bytes())

    def test_letters_stay_readable_in_a_picture_with_few_colours(self):
        from PIL import Image, ImageChops, ImageDraw, ImageStat

        page = Image.new("RGB", (2400, 1500), "white")
        draw = ImageDraw.Draw(page)
        for x in range(0, 2400, 6):
            draw.line((x, 0, x, 1500), fill="black", width=2)
        smooth = page.copy()
        smooth.thumbnail((1000, 1000))
        self.path = self.path.with_suffix(".png")
        for mode in ("RGB", "P", "1"):
            page.convert(mode).save(self.path)
            for operation in ("image", "check"):
                with self.subTest(mode=mode, operation=operation):
                    with Image.open(io.BytesIO(base64.b64decode(self.preview(operation, 1000)))) as shown:
                        difference = ImageChops.difference(shown.convert("RGB"), smooth).convert("L")
                        self.assertLess(ImageStat.Stat(difference).mean[0], 5)

    def preview(self, operation, side):
        result = []
        env = {"print": result.append, "PATH": str(self.path), "json": json,
               "ARGS": json.dumps({"op": "image", "path": str(self.path), "side": side})}
        if operation == "image":
            exec(files.SCRIPT, env)
            return json.loads(result[0].removeprefix(files.MARK))["jpeg"]
        exec(inspect.getsource(describe) + "\n" + CHECK_SCRIPT, env)
        checked = json.loads(result[0])
        self.assertEqual(checked["problems"], [])
        return checked["images"][0]

    def test_scaled_photo_and_png_metadata(self):
        for ext in ("jpg", "png"):
            with self.subTest(ext=ext):
                self.path = self.path.with_suffix("." + ext)
                self.save(8)
                facts = describe(self.path, output=True)
                self.assertEqual(facts["display_size"], (80, 120))
                jpeg = self.preview("image", 60)
                from PIL import Image

                with Image.open(io.BytesIO(base64.b64decode(jpeg))) as preview:
                    self.assertEqual(preview.size, (40, 60))
                    self.assertFalse(preview.getexif())
