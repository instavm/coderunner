"""Exercise the same file inspection helper used by the sandbox with local synthetic data."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from coderunner.sandbox.describe import describe


class FileFacts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_icon_variants_report_pixels_and_mislabeled_files_are_flagged(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("requires Pillow")
        image = Image.new("RGB", (1024, 1024), "navy")
        icon = self.folder / "sample.icns"
        image.save(icon)
        variants = describe(icon, output=True)["pixel_sizes"]
        self.assertIn((1024, 1024), variants)
        self.assertIn((512, 512), variants)
        windows = self.folder / "sample.ico"
        image.save(windows, sizes=[(16, 16), (64, 64)])
        self.assertEqual(describe(windows, output=True)["pixel_sizes"], [(16, 16), (64, 64)])
        image.save(icon, format="PNG")
        self.assertIn("PNG", describe(icon, output=True)["warning"])

    def test_field_inventory_accepts_plain_pages_without_enabling_form_edits(self):
        try:
            from pypdf import PdfWriter
            from coderunner.sandbox.pdf_forms import fields, fill_form
        except ImportError:
            self.skipTest("requires the PDF helper dependencies")
        original = self.folder / "plain.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.write(original)
        self.assertEqual(fields(original), [])
        with self.assertRaises(ValueError):
            fill_form(original, self.folder / "out.pdf", {"name": "A"})
        writer.encrypt("example")
        writer.write(original)
        with self.assertRaises(ValueError):
            fields(original)

    def test_input_text_is_not_in_metadata(self):
        path = self.folder / "text.txt"
        path.write_text("four words are here\n\ntwo words")
        self.assertEqual(describe(path), {"bytes": path.stat().st_size})
        self.assertEqual(
            describe(path, output=True), {"paragraph_words": [4, 2], "words": 6}
        )

    def test_corrupt_json_does_not_pass(self):
        path = self.folder / "out.json"
        path.write_text('{"a":')
        with self.assertRaises(ValueError):
            describe(path, output=True)
        path.write_text('{"a":"private"}')
        result = describe(path, output=True)
        self.assertEqual(result["keys"], ["a"])
        self.assertNotIn("private", json.dumps(result))

    def test_media_duration_warning(self):
        path = self.folder / "clip.mp4"
        meta = {
            "format": {"duration": "15.0"},
            "streams": [
                {
                    "width": 3840,
                    "height": 2160,
                    "r_frame_rate": "24/1",
                    "duration": "15",
                },
                {"duration": "14.8"},
            ],
        }
        with patch(
            "subprocess.run", return_value=SimpleNamespace(stdout=json.dumps(meta))
        ) as probe:
            self.assertIn("warning", describe(path, output=True))
            self.assertNotIn("warning", describe(path))
            self.assertEqual(probe.call_args.args[0][-1], str(path))
        meta["streams"][1]["duration"] = "14.98"
        with patch(
            "subprocess.run", return_value=SimpleNamespace(stdout=json.dumps(meta))
        ):
            self.assertNotIn("warning", describe(path, output=True))


class MediaModule(unittest.TestCase):
    def test_dynamic_import_and_availability_probes_see_the_same_helpers(self):
        import subprocess
        import sys
        from coderunner.sandbox.helpers import with_helpers

        code = with_helpers("""from importlib import import_module
from importlib.util import find_spec
name = "cr_media"
assert find_spec(name) is not None
assert import_module(name).probe is __import__(name).probe
""")
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable, "-I", "-c", code], cwd=folder, check=True, timeout=10)
            self.assertFalse(list(Path(folder).iterdir()))
        for unused in ('print("cr_media")', '__import__("cr_media_other")', '# import cr_pdf'):
            self.assertEqual(with_helpers(unused), unused)

    def test_virtual_helpers_support_standard_python_discovery(self):
        import subprocess
        import sys
        from coderunner.sandbox.helpers import with_helpers

        code = with_helpers("""from __future__ import annotations
import importlib.util, inspect, cr_media
assert importlib.util.find_spec("cr_media").origin == cr_media.__file__
assert "def transcode(" in inspect.getsource(cr_media)
assert "def probe(" in inspect.getsource(cr_media.probe)
assert "speed" in inspect.signature(cr_media.transcode).parameters
""")
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable, "-I", "-c", code], cwd=folder, check=True, timeout=10)
            self.assertFalse(list(Path(folder).iterdir()))

    def test_helper_is_only_loaded_when_requested(self):
        from coderunner.sandbox.helpers import with_helpers

        self.assertEqual(with_helpers("print(1)"), "print(1)")
        self.assertEqual(with_helpers("import cr_media_extra"), "import cr_media_extra")
        wrapped = with_helpers("from cr_media import probe")
        self.assertIn("ModuleType", wrapped)
        compile(wrapped, "<wrapped>", "exec")

    def test_transcode_cannot_overwrite(self):
        from coderunner.sandbox.media import transcode

        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "movie.mp4"
            video.write_bytes(b"original bytes")
            with self.assertRaises(ValueError):
                transcode(video, video)
            for speed in (float("nan"), -1, 0, 999):
                with self.assertRaises(ValueError):
                    transcode(video, Path(tmp) / "edited.mp4", speed=speed)
            self.assertEqual(video.read_bytes(), b"original bytes")

    def test_tempo_factors(self):
        from math import prod
        from coderunner.sandbox.media import _tempo

        for speed in (0.125, 0.25, 0.7, 1, 1.7, 3, 6, 8):
            factors = [float(f.split("=")[1]) for f in _tempo(speed)]
            self.assertAlmostEqual(prod(factors), speed)
            self.assertTrue(all(0.5 <= f <= 2 for f in factors))


class AudioFilter(unittest.TestCase):
    def test_separate_channels_and_clip_boundaries(self):
        import wave
        from coderunner.sandbox.media import remove_tones

        try:
            import numpy as np
        except ImportError:
            self.skipTest("Needs the sandbox array library")
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
            t = np.arange(36250) / 16000
            clean = (
                np.column_stack(
                    [np.sin(2 * np.pi * 300 * t), np.cos(2 * np.pi * 450 * t)]
                )
                * 7000
            )
            noise = (
                np.column_stack(
                    [np.cos(2 * np.pi * 50 * t), np.sin(2 * np.pi * 50 * t)]
                )
                * 3000
            )
            with wave.open(str(src), "wb") as audio:
                audio.setparams((2, 2, 16000, len(t), "NONE", "not compressed"))
                audio.writeframes(np.rint(clean + noise).astype("<i2").tobytes())
            for hz in ([], [0], [8000], [50, 50]):
                with self.assertRaises(ValueError):
                    remove_tones(src, dest, hz)
            remove_tones(src, dest, [50])
            with wave.open(str(dest), "rb") as audio:
                samples = np.frombuffer(audio.readframes(len(t)), dtype="<i2").reshape(
                    -1, 2
                )
                self.assertLess(abs(samples - clean).max(), 15)
            with self.assertRaises(FileExistsError):
                remove_tones(src, dest, [50])
