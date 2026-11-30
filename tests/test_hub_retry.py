"""Hub downloads on a busy or odd network: busy answers are waited out, a full disk and a sign-in page are plain errors."""

import errno
import hashlib
import pathlib
import tempfile
import unittest
from unittest import mock

import httpx

from coderunner.models.hub import BUSY_TRIES, Hub, HubError

BLOB = bytes(range(256)) * 40
DIGEST = hashlib.sha256(BLOB).hexdigest()
URL = "/org/M/resolve/abc/model.gguf"


def served(statuses, seen):
    """The first answers are `statuses` (a status, or (status, headers)); then the file, honouring Range."""
    queue = list(statuses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("range"))
        if queue:
            item = queue.pop(0)
            status, headers = item if isinstance(item, tuple) else (item, {})
            return httpx.Response(status, headers=headers, content=b"nope")
        start = int((request.headers.get("range") or "bytes=0-").split("=")[1].split("-")[0])
        return httpx.Response(206 if start else 200, content=BLOB[start:])
    return handler


class Downloads(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dest = pathlib.Path(self._tmp.name) / "model.gguf"

    def get(self, statuses, seen=None):
        hub = Hub(httpx.Client(transport=httpx.MockTransport(served(statuses, [] if seen is None else seen))),
                  cache_dir=False)
        return hub.download("org/M", "model.gguf", self.dest, revision="abc", sha256=DIGEST, size=len(BLOB))

    def test_a_busy_server_is_waited_out_and_the_download_completes(self):
        with mock.patch("coderunner.models.hub.time.sleep") as sleep:
            self.get([503, 502, 504])
        self.assertEqual(self.dest.read_bytes(), BLOB)
        self.assertEqual(sleep.call_count, 3)

    def test_retry_after_is_honoured_up_to_a_cap(self):
        with mock.patch("coderunner.models.hub.time.sleep") as sleep:
            self.get([(429, {"Retry-After": "7"}), (429, {"Retry-After": "9999"})])
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [7, 60])

    def test_it_resumes_from_the_partial_file_after_a_busy_answer(self):
        self.dest.with_name("model.gguf.part").write_bytes(BLOB[:1000])
        seen = []
        with mock.patch("coderunner.models.hub.time.sleep"):
            self.get([503], seen)
        self.assertEqual(seen, ["bytes=1000-", "bytes=1000-"])
        self.assertEqual(self.dest.read_bytes(), BLOB)

    def test_it_gives_up_after_a_bounded_number_of_tries_and_keeps_the_partial_file(self):
        part = self.dest.with_name("model.gguf.part")
        part.write_bytes(BLOB[:1000])
        with mock.patch("coderunner.models.hub.time.sleep"):
            with self.assertRaisesRegex(HubError, "failed with 503"):
                self.get([503] * 50)
        self.assertEqual(part.read_bytes(), BLOB[:1000])
        self.assertGreater(BUSY_TRIES, 1)

    def test_missing_and_forbidden_are_not_retried(self):
        for status in (404, 401, 403):
            seen = []
            with mock.patch("coderunner.models.hub.time.sleep") as sleep:
                with self.assertRaises(HubError):
                    self.get([status] * 3, seen)
            self.assertEqual((len(seen), sleep.call_count), (1, 0), status)

    def test_a_full_disk_is_a_plain_error_and_the_partial_file_stays(self):
        part = self.dest.with_name("model.gguf.part")
        real = open

        def full(path, mode="r", *args, **kwargs):
            handle = real(path, mode, *args, **kwargs)
            if str(path).endswith(".part") and ("a" in mode or "w" in mode):
                handle.close()
                raise OSError(errno.ENOSPC, "No space left on device")
            return handle
        with mock.patch("builtins.open", full):
            with self.assertRaisesRegex(HubError, "disk filled up"):
                self.get([])
        self.assertTrue(part.exists())

    def test_a_sign_in_page_instead_of_json_is_a_hub_error(self):
        page = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>Sign in to the Wi-Fi</html>"))
        with self.assertRaisesRegex(HubError, "sign-in page"):
            Hub(httpx.Client(transport=page), cache_dir=False).model_info("org/M")


if __name__ == "__main__":
    unittest.main()
