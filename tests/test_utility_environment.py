import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from utilities import environment


class EnvironmentTests(unittest.TestCase):
    def test_offline_packages_must_be_pinned_and_checked_before_any_model_work(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True), \
                patch("utilities.environment.subprocess.run") as install:
            environment.prepare_guest("fixture", lambda *_: "[]")
            install.assert_not_called()
            path = Path(tmp) / "bundle.tar"
            path.write_bytes(b"verified")
            os.environ["CODERUNNER_UTILITY_DEBS"] = str(path)
            with self.assertRaises(ValueError):
                environment.prepare_guest("fixture", lambda *_: "[]")
            os.environ["CODERUNNER_UTILITY_DEBS_SHA256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                environment.prepare_guest("fixture", lambda *_: "[]")
            install.assert_not_called()
            path.write_bytes(b"verified")
            with self.assertRaisesRegex(ValueError, "tesseract"):
                environment.prepare_guest("fixture", lambda *_: '["tesseract"]')
            self.assertEqual(install.call_args.kwargs["input"], b"verified")
            self.assertTrue(install.call_args.kwargs["check"])

    def test_preflight_reports_missing_and_broken_tools(self):
        with patch("shutil.which", side_effect=lambda name: None if name == "convert" else name), \
                patch("subprocess.run", side_effect=OSError("unavailable")), \
                patch("importlib.import_module", return_value=None):
            self.assertEqual(environment.guest_dependencies(), ["convert", "tesseract-ocr-eng"])
        with patch("importlib.import_module", side_effect=ImportError):
            with self.assertRaisesRegex(ValueError, "local QR verification"):
                environment.check_host()

    def test_guest_must_return_an_empty_list(self):
        environment.check_guest("vm", lambda *_: "[]")
        for response in ('["numpy"]', 'null', '{}', '["bad\\noutput"]', 'true', 'oops'):
            with self.assertRaises(ValueError):
                environment.check_guest("vm", lambda *_, response=response: response)
