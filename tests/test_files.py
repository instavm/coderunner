import asyncio
import json
import os
import pathlib
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import httpx

from coderunner.core import native
from coderunner.agent import RunContext, build_registry
from coderunner.core.audit import AuditLog
from coderunner.core.config import Config
from coderunner.files import Embedder, FileAccessError, FileIndex, pack, unpack
from coderunner.files import power, search
from coderunner.files.extract import HELPER_SOURCE, Media, passages, wordy
from coderunner.files.vectors import VectorIndex, code_bytes, signs
from coderunner.core.store import Store
from fakes import Svc

CONCEPTS = ["invoice", "dentist", "holiday", "image", "audio"]
SWIFT = native._compiler() is not None and os.uname().sysname == "Darwin"


def fake_embed_server(capabilities=("embedding",), digest="sha256:aaaa1111bbbb2222"):
    """Ollama's /api/show, /api/tags and /api/embed: a vector per concept word, media on their own axis."""
    seen, requests = [], []

    def handler(request: httpx.Request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "embeddinggemma-2:latest", "digest": digest}]})
        body = json.loads(request.content)
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": list(capabilities)})
        requests.append(len(body["input"]))
        vectors = []
        for item in body["input"]:
            seen.append(item)
            vector = [0.01] * len(CONCEPTS)
            if isinstance(item, dict):
                vector[CONCEPTS.index("image" if "image" in item else "audio")] += 1
            else:
                for i, word in enumerate(CONCEPTS):
                    vector[i] += item.lower().count(word)
            vectors.append(vector)
        return httpx.Response(200, json={"embeddings": vectors})
    transport = httpx.MockTransport(handler)
    transport.requests = requests
    return transport, seen


class LocalReadTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = pathlib.Path(folder.name) / "gallery.pdf"
        self.path.write_bytes(b"sample")
        self.media = Media()
        self.addAsyncCleanup(self.media.close)

    async def test_cancelled_preview_reaps_its_local_converter(self):
        started = asyncio.Event()
        spawn = asyncio.create_subprocess_exec
        processes = []

        async def record(*args, **kwargs):
            child = await spawn(*args, **kwargs)
            processes.append(child)
            started.set()
            return child

        with mock.patch("asyncio.create_subprocess_exec", record):
            preview = asyncio.create_task(self.media._run(sys.executable, "-c", "import time; time.sleep(30)"))
            await asyncio.wait_for(started.wait(), 5)
            preview.cancel()
            try:
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(preview, 5)
                self.assertIsNotNone(processes[0].returncode)
            finally:
                if processes[0].returncode is None:
                    processes[0].kill()
                    await processes[0].wait()

    async def test_repeated_reads_share_work_without_reusing_stale_or_protected_pages(self):
        async def load(path, read_scans, password):
            await asyncio.sleep(0)
            return ["label" if read_scans else "text layer"]

        with mock.patch.object(self.media, "_pages", side_effect=load) as extract:
            first, second = await asyncio.gather(self.media.pages(self.path), self.media.pages(self.path))
            first.clear()
            self.assertEqual(second, ["label"])
            self.assertEqual(await self.media.pages(self.path), ["label"])
            self.assertEqual(extract.await_count, 1)
            self.assertEqual(await self.media.pages(self.path, read_scans=False), ["text layer"])
            for password in ("one", "another"):
                await self.media.pages(self.path, password=password)
            self.assertEqual(extract.await_count, 4)
            self.path.write_bytes(b"new sample")
            await self.media.pages(self.path)
            self.assertEqual(extract.await_count, 5)
            await self.media.close()
            await self.media.pages(self.path)
            self.assertEqual(extract.await_count, 6)

    async def test_cached_image_text_is_bounded_and_an_empty_read_can_recover(self):
        with mock.patch.object(self.media, "_recognize", side_effect=["", "Blue", "Gold"]) as read:
            self.assertEqual(await self.media.read_text_in(self.path), "")
            self.assertEqual(await self.media.read_text_in(self.path), "Blue")
            self.assertEqual(await self.media.read_text_in(self.path), "Blue")
            self.path.write_bytes(b"other")
            self.assertEqual(await self.media.read_text_in(self.path), "Gold")
            self.assertEqual(read.await_count, 3)
        with mock.patch.object(self.media, "_recognize", return_value="a" * 100000):
            for i in range(18):
                path = self.path.with_name(f"sign-{i}.png")
                path.write_bytes(b"sample")
                await self.media.read_text_in(path)
        self.assertLessEqual(self.media._read_chars, 1_000_000)
        self.assertLessEqual(len(self.media._reads), 10)

    async def test_stalled_vision_restarts_once_and_does_not_mix_images(self):
        self.media._helper = "mock-helper"
        for first in (b'{"retry_fast":true}', asyncio.TimeoutError()):
            self.media._fast_until = 0
            slow, fast = [mock.Mock(returncode=None, wait=mock.AsyncMock()) for _ in range(2)]
            for worker in (slow, fast):
                worker.stdin.drain = mock.AsyncMock()
            slow.stdout.readline = mock.AsyncMock(side_effect=[first])
            fast.stdout.readline = mock.AsyncMock(side_effect=[
                json.dumps(dict(path=str(self.path), text="first")).encode(),
                json.dumps(dict(path="second.png", text="second")).encode()])
            self.media._ocr = slow
            self.media._ocr_fast = False
            with mock.patch("asyncio.create_subprocess_exec", return_value=fast) as launch:
                self.assertEqual(await self.media._recognize(self.path), "first")
                self.assertEqual(await self.media._recognize("second.png"), "second")
                self.assertEqual(launch.call_count, 1)
                self.assertEqual(launch.call_args.args, ("mock-helper", "ocr-fast"))
                slow.kill.assert_called_once()
                slow.wait.assert_awaited_once()
                await self.media._discard_ocr()

    async def test_pdf_ocr_retries_once_without_password_in_arguments(self):
        self.media._helper = "helper"
        with mock.patch.object(self.media, "_run", side_effect=[
                b'{"retry_fast":true}', b'{"pages":["scan"]}', b'{"pages":["layer"]}']) as run:
            self.assertEqual(await self.media.pages(self.path, password="hidden"), ["scan"])
            self.assertEqual(await self.media.pages(self.path, read_scans=False), ["layer"])
            self.assertEqual([call.args[1] for call in run.await_args_list], ["pdf", "pdf-fast", "pdf"])
            for call in run.await_args_list[:2]:
                self.assertEqual(call.kwargs["given"], b"hidden")
                self.assertNotIn("hidden", call.args)

    async def test_cancelled_ocr_cannot_label_the_next_picture(self):
        self.media._helper = "mock-helper"
        worker = mock.Mock(returncode=None, wait=mock.AsyncMock())
        worker.stdin.drain = mock.AsyncMock()
        worker.stdout.readline = mock.AsyncMock(side_effect=asyncio.CancelledError)
        self.media._ocr = worker
        with self.assertRaises(asyncio.CancelledError):
            await self.media.read_text_in(self.path)
        worker.kill.assert_called_once()
        self.assertIsNone(self.media._ocr)
        self.assertFalse(self.media._reads)


class FileIndexTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.home = self.tmp / "crhome"
        self.env = mock.patch.dict(os.environ, {"CODERUNNER_HOME": str(self.home)})
        self.env.start()
        charging = mock.patch.object(power, "state", mock.AsyncMock(return_value=(False, 100, False)))
        charging.start()                # on the charger unless a test says otherwise (media waits on battery)
        self.addCleanup(charging.stop)
        self.docs = self.tmp / "Documents"
        (self.docs / "taxes").mkdir(parents=True)
        (self.docs / "taxes" / "invoice-2026.txt").write_text("Invoice 2026-41\nTotal due: 420 USD\n")
        (self.docs / "notes.md").write_text("Dentist on Friday at 3pm.\n" * 3)
        (self.docs / "code.py").write_text("def holiday_planner():\n    return 'holiday'\n")
        (self.docs / ".env").write_text("API_KEY=sk-secret")
        (self.docs / "server.pem").write_text("-----BEGIN PRIVATE KEY-----")
        (self.docs / ".hidden").mkdir()
        (self.docs / ".hidden" / "notes.txt").write_text("hidden invoice")
        (self.docs / "node_modules").mkdir()
        (self.docs / "node_modules" / "readme.md").write_text("invoice library")
        outside = self.tmp / "outside.txt"
        outside.write_text("private invoice elsewhere")
        (self.docs / "link.txt").symlink_to(outside)
        # OCR needs the macOS helper (built in its own test); the others read without it.
        # cloud_file_mb 0: files only iCloud holds are named, not downloaded (the download path has its own test).
        self.config = Config({"files": {"roots": [str(self.docs)], "ocr": False, "cloud_file_mb": 0}},
                             path=self.tmp / "config.json")
        self.store = Store(":memory:")
        self.audit = AuditLog(self.tmp / "audit.jsonl")

    async def asyncTearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def index(self, embedder=None):
        return FileIndex(self.config, self.store, self.audit, embedder)

    def embedder(self, capabilities=("embedding",), digest="sha256:aaaa1111bbbb2222"):
        transport, seen = fake_embed_server(capabilities, digest)
        return Embedder("http://ollama/v1", "embeddinggemma-2", transport=transport), seen, transport

    async def test_a_scan_reads_what_is_indexed_off_the_event_loop_on_a_connection_of_its_own(self):
        import threading
        index, readers, real = self.index(), [], self.store.reader

        def reader():
            readers.append(threading.current_thread())
            return real()
        self.store.reader = reader
        with mock.patch.object(self.store, "query", wraps=self.store.query) as shared:
            await index.index_once()
        # With 107,000 files that read took 8 s; on the shared connection the daemon answered nothing meanwhile.
        self.assertTrue(readers and all(thread is not threading.main_thread() for thread in readers))
        self.assertFalse([c for c in shared.call_args_list if "FROM files f" in c.args[0]])

    async def test_the_names_still_to_embed_are_found_by_an_index_and_vectors_are_read_once_off_the_loop(self):
        import threading
        # Asked on every pass: without an index of its own the question read every piece (13 s with 518,000).
        for sql in ("SELECT c.id FROM file_chunks c JOIN files f ON f.path = c.path WHERE c.modality = 'name' "
                    "AND c.code IS NULL AND c.embedding IS NULL LIMIT 5",
                    "SELECT 1 AS x FROM file_chunks WHERE modality = 'name' AND code IS NULL AND embedding IS NULL LIMIT 1"):
            plan = " ".join(row["detail"] for row in self.store.query("EXPLAIN QUERY PLAN " + sql))
            self.assertIn("USING INDEX files_names_waiting", plan)
        index, threads = self.index(), []
        real = index.vectors.load

        def load():
            threads.append(threading.current_thread())
            real()
        index.vectors.load = load
        await asyncio.gather(index.vectors.ready(), index.vectors.ready(), index.vectors.ready())
        await index.vectors.ready()
        self.assertEqual(len(threads), 1)                                   # however many ask
        self.assertIsNot(threads[0], threading.main_thread())               # and never on the event loop

    async def test_only_shared_non_secret_files_are_indexed_and_readable(self):
        index = self.index()
        result = await index.index_once()
        self.assertEqual(result["indexed"], 3)
        paths = {pathlib.Path(r["path"]).name for r in self.store.query("SELECT path FROM files WHERE kind != 'folder'")}
        self.assertEqual(paths, {"invoice-2026.txt", "notes.md", "code.py"})
        self.assertEqual([r["path"] for r in self.store.query("SELECT path FROM files WHERE kind = 'folder'")],
                         [str((self.docs / "taxes").resolve())])                # the folder, by its name
        self.assertEqual(index.resolve(str(self.docs / "notes.md")).name, "notes.md")
        for path in (self.docs / ".env", self.docs / "server.pem", self.docs / ".hidden" / "notes.txt",
                     self.docs / "link.txt", self.tmp / "outside.txt", self.home / "api-token", self.docs):
            with self.subTest(path=path.name), self.assertRaises(FileAccessError):
                index.resolve(str(path))

    async def test_cloud_only_files_and_bundles_are_left_alone(self):
        (self.docs / "Photos Library.photoslibrary" / "originals").mkdir(parents=True)
        (self.docs / "Photos Library.photoslibrary" / "originals" / "trip.txt").write_text("photo notes")
        (self.docs / "Tool.app" / "Contents").mkdir(parents=True)
        (self.docs / "Tool.app" / "Contents" / "readme.md").write_text("bundle insides")
        (self.docs / "in-icloud.txt").write_text("cloud!!")                  # 7 bytes: stands for a cloud-only file
        (self.docs / "repo" / ".git").mkdir(parents=True)
        (self.docs / "repo" / "src").mkdir()
        (self.docs / "repo" / "src" / "main.c").write_text("int main() { return 0; }")
        (self.docs / "repo" / "README.md").write_text("How to build the invoice tool")
        index = self.index()
        cloud = mock.patch("coderunner.files.discover.in_cloud_only", lambda stat: stat.st_size == 7)
        with cloud:
            result = await index.index_once()
        self.assertEqual((result["indexed"], result["cloud_only"]), (5, 1))
        parts = {}
        for row in self.store.query("SELECT path, part FROM file_chunks"):
            parts.setdefault(pathlib.Path(row["path"]).name, []).append(row["part"])
        self.assertNotIn("trip.txt", parts)                                  # inside a Photos library
        self.assertNotIn("readme.md", parts)                                 # inside an app
        self.assertNotIn("main.c", parts)                                    # source code in a git checkout
        self.assertIn("README.md", parts)                                    # ...but its docs are kept
        self.assertEqual(len(parts["in-icloud.txt"]), 1)                     # not downloaded: its name only
        self.assertTrue(parts["in-icloud.txt"][0].startswith("name only"))
        self.assertEqual(index.status()["cloud_only_skipped"], 1)
        self.config.set("files.cloud_files", True)                          # the owner opts in to downloads
        with cloud:
            self.assertEqual((await index.index_once())["indexed"], 1)
        parts = [r["part"] for r in self.store.query("SELECT part FROM file_chunks WHERE path LIKE '%in-icloud.txt'")]
        self.assertEqual(parts, ["name", "from line 1"])

    async def test_cloud_names_are_findable_at_once_and_embedded_after_local_files(self):
        for n in range(5):
            (self.docs / f"scan-{n}.pdf").write_text("x" * 7)               # 7 bytes: only in iCloud
        embedder, seen, _ = self.embedder()
        index = self.index(embedder)
        cloud = mock.patch("coderunner.files.discover.in_cloud_only", lambda stat: stat.st_size == 7)
        with cloud:
            await index._scan()
            self.assertEqual([f.remote for f in index._queue if not f.folder], [False] * 3 + [True] * 5)  # local first
            first = await index.index_once(budget=5)
        self.assertTrue(first["more"])
        # Named in the keyword index straight away, before any vector exists for them.
        self.assertEqual(self.store.one("SELECT COUNT(*) AS n FROM file_chunks WHERE modality = 'name' "
                                        "AND code IS NULL")["n"], 1)      # 3 local files, the taxes folder + 1 name
        with cloud:
            while (await index.index_once(budget=8))["more"]:
                pass
        self.assertEqual(self.store.one("SELECT COUNT(*) AS n FROM file_chunks WHERE modality = 'name' AND code IS NULL")["n"], 0)
        self.assertTrue(any(isinstance(item, str) and "scan 3 (PDF document)" in item for item in seen))
        await embedder.aclose()

    async def test_vectors_are_half_precision_with_sign_codes(self):
        self.assertEqual(list(unpack(pack([0.5, -0.25]))), [0.5, -0.25])
        self.assertEqual(len(pack([0.1] * 768)), 1536)
        self.assertEqual(list(unpack("[0.5, -0.25]")), [0.5, -0.25])      # rows from before
        self.assertEqual(signs([0.3, -0.1, 0.2]), 0b101)
        self.assertEqual(len(code_bytes([0.1] * 768)), 96)

    async def test_folders_that_cannot_be_shared(self):
        index = self.index()
        for folder in ("/", str(pathlib.Path.home() / "Library"), str(self.home)):
            self.home.mkdir(parents=True, exist_ok=True)
            with self.subTest(folder=folder), self.assertRaises(ValueError):
                index.add_root(folder)
        extra = self.tmp / "Music"
        extra.mkdir()
        self.assertEqual(index.add_root(str(extra)), str(extra.resolve()))
        self.assertIn(str(extra.resolve()), self.config.get("files.roots"))

    async def test_keyword_search_and_changes(self):
        index = self.index()
        await index.index_once()
        found = await index.search("Total due")
        self.assertEqual(pathlib.Path(found[0]["path"]).name, "invoice-2026.txt")
        self.assertIn("420 USD", found[0]["snippet"])
        self.assertEqual(found[0]["line"], 1)
        # Changed and removed files are picked up on the next pass.
        (self.docs / "notes.md").write_text("Moved the dentist to Monday, and a total due reminder.")
        (self.docs / "taxes" / "invoice-2026.txt").unlink()
        result = await index.index_once()
        self.assertEqual((result["indexed"], result["removed"]), (1, 1))
        self.assertEqual([pathlib.Path(r["path"]).name for r in await index.search("total due")], ["notes.md"])
        # Unsharing a folder forgets what was indexed from it (two files and the taxes folder).
        self.assertEqual(index.remove_root(str(self.docs)), 3)
        self.assertEqual(await index.search("dentist"), [])

    def held_embedder(self):
        """The fake embedder, stopped at its first request until `release` is set (`entered` says it got there)."""
        embedder, _, _ = self.embedder()
        real, entered, release = embedder.embed, asyncio.Event(), asyncio.Event()

        async def embed(inputs):
            if not release.is_set():
                entered.set()
                await release.wait()
            return await real(inputs)
        embedder.embed = embed
        return embedder, entered, release

    def assert_nothing_of(self, index, folder: pathlib.Path):
        prefix = str(folder.resolve()) + os.sep
        like = (prefix + "%",)
        self.assertEqual(self.store.query("SELECT path FROM files WHERE path LIKE ?", like), [])
        self.assertEqual(self.store.query("SELECT path FROM file_chunks WHERE path LIKE ?", like), [])
        ids = {r["id"] for r in self.store.query("SELECT id FROM file_chunks")}
        self.assertEqual(self.store.query("SELECT id FROM file_names_src WHERE id NOT IN (SELECT id FROM file_chunks)"), [])
        for table, word in (("file_chunks_fts", "dentist"), ("file_chunks_fts", "invoice"), ("file_names", "notes"),
                            ("file_names", "invoice"), ("file_names", "taxes")):
            hits = {r["rowid"] for r in self.store.query(f"SELECT rowid FROM {table} WHERE {table} MATCH ?", (word,))}
            self.assertLessEqual(hits, ids, (table, word))
        # Every code kept in memory for search is one of a piece still in the index.
        self.assertLessEqual(set(index.vectors.ids) - index.vectors.dead, ids)
        self.assertFalse([f for f in index._queue if str(f.path).startswith(prefix)])
        self.assertFalse([p for p in index._waiting if p.startswith(prefix)])

    async def test_a_folder_forgotten_while_its_files_are_embedded_stays_forgotten(self):
        # The last shared folder, forgotten while a batch of its files waited for the model: the batch was written
        # back after the forget, and with no folder left the walk that would have dropped it again never ran.
        (self.docs / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 64)     # waits for the charger
        for n in range(4):
            (self.docs / f"later-{n}.txt").write_text(f"invoice {n} in the batch")
        for n in range(2):
            (self.docs / f"tool_{n}.py").write_text(f"# invoice tool {n}, still queued\n")
        embedder, entered, release = self.held_embedder()
        index = self.index(embedder)
        await index.vectors.ready()                     # codes kept in memory, as in the daemon
        with mock.patch.object(power, "state", mock.AsyncMock(return_value=(True, 80, False))):
            passing = asyncio.create_task(index.index_once(budget=8))
            await entered.wait()
            self.assertTrue(index._queue and index._waiting)
            index.remove_root(str(self.docs))
            release.set()
            await passing
        self.assert_nothing_of(index, self.docs)
        self.assertEqual(await index.search("dentist"), [])
        self.assertEqual(await index.keywords("invoice"), [])
        await embedder.aclose()

    async def test_names_embedded_while_their_folder_is_forgotten_leave_no_codes_behind(self):
        other = self.tmp / "Other"
        other.mkdir()
        (other / "trip.md").write_text("Holiday in Goa")
        first, _, _ = self.embedder()
        index = self.index(first)
        index.add_root(str(other))
        await index.index_once()
        await first.aclose()
        # Names still to embed (files only iCloud holds, renamed files), embedded once the rest is done.
        self.store.execute("UPDATE file_chunks SET embedding = NULL, code = NULL WHERE modality = 'name'")
        embedder, entered, release = self.held_embedder()
        index = self.index(embedder)
        await index.vectors.ready()
        passing = asyncio.create_task(index.index_once())
        await entered.wait()
        index.remove_root(str(self.docs))
        release.set()
        await passing
        self.assert_nothing_of(index, self.docs)
        self.assertEqual([r["path"] for r in await index.search("goa")], [str((other / "trip.md").resolve())])
        await embedder.aclose()

    async def test_a_forgotten_folder_is_not_found_from_counts_kept_for_search(self):
        # Two folders shared, one inside the other: the outer one forgotten, its subfolder "taxes" is gone from
        # the index, but the folder counts search keeps for ten minutes still named it.
        inner = self.docs / "taxes" / "2026"
        inner.mkdir()
        for n in range(3):
            (inner / f"invoice-{n}.txt").write_text(f"invoice number {n} for the dentist")
        embedder, _, _ = self.embedder()
        index = self.index(embedder)
        index.add_root(str(inner))
        await index.index_once()
        taxes = str((self.docs / "taxes").resolve())
        self.assertIn(taxes, [r["path"] for r in await index.search("dentist invoice", limit=20)])
        index.remove_root(str(self.docs))
        found = [r["path"] for r in await index.search("dentist invoice", limit=20)]
        self.assertTrue(found)
        self.assertNotIn(taxes, found)
        await embedder.aclose()

    async def test_revisions_with_preserved_timestamps_replace_search_results(self):
        index = self.index()
        path = self.docs / "route.txt"
        path.write_text("Dispatch destination Harborview")
        await index.index_once()
        self.assertTrue(await index.keywords("Harborview"))
        for change, old, new in (("replace", "Harborview", "Cloverhill"), ("rewrite", "Cloverhill", "Bridgeport"),
                                 ("rename", "Bridgeport", "Summerland")):
            # Reset the index to the actual old revision before testing the next mutation.
            await index.changed({str(path)})
            await index.index_once()
            with self.subTest(change=change):
                before = path.stat()
                edited = self.tmp / "incoming.txt" if change == "replace" else path
                edited.write_text("Dispatch destination " + new)
                os.utime(edited, ns=(before.st_atime_ns, before.st_mtime_ns))
                if change == "replace":
                    edited.replace(path)
                if change == "rename":
                    path = path.rename(self.docs / "updates.txt")
                self.assertEqual(path.stat().st_size, before.st_size)
                self.assertEqual(path.stat().st_mtime_ns, before.st_mtime_ns)
                await index.index_once()
                self.assertEqual(await index.keywords(old), [])
                self.assertEqual([r["path"] for r in await index.keywords(new)], [str(path.resolve())])
        self.assertEqual((await index.index_once())["indexed"], 0)

    async def test_an_upgrade_rechecks_legacy_sampled_copies_without_rebuilding_everything(self):
        index = self.index()
        first, second = self.docs / "coast.txt", self.docs / "plain.txt"
        for path, place in ((first, "Oldtown"), (second, "Newport")):
            path.write_text("Preamble.\n" * 7000 + place + "\n" + "Appendix.\n" * 20000)
        await index.index_once()
        # Simulate two older index entries that received the same sampled digest.
        self.store.execute("UPDATE files SET ctime_ns = NULL")
        self.store.execute("UPDATE files SET digest = ? WHERE size > 200000", (b"prior-sample",))
        self.assertEqual((await index.index_once())["indexed"], 2)
        self.assertEqual(len({r["digest"] for r in self.store.query("SELECT digest FROM files WHERE size > 200000")}), 2)
        self.assertEqual((await index.index_once())["indexed"], 0)

    async def test_edit_during_extraction_cannot_poison_a_later_copy(self):
        index = self.index()
        await index.index_once()
        changed = self.docs / "meeting.txt"
        changed.write_text("Location Riverbend")
        extractor = await index._extractor()
        original = extractor.pieces

        async def edit(path, kind, repo):
            if path == changed.resolve():
                path.write_text("Location Fairhaven")
            return await original(path, kind, repo)

        with mock.patch.object(index, "_extractor", return_value=extractor), mock.patch.object(extractor, "pieces", edit):
            await index.index_once()
        copy = self.docs / "earlier.txt"
        copy.write_text("Location Riverbend")
        await index.changed({str(copy)})
        await index.index_once()
        self.assertEqual([r["path"] for r in await index.keywords("Riverbend")], [str(copy.resolve())])
        await index.index_once()
        self.assertEqual([r["path"] for r in await index.keywords("Fairhaven")], [str(changed.resolve())])

    async def test_plain_rename_preserves_indexed_pieces_and_unchanged_scans_skip_hashing(self):
        index = self.index()
        await index.index_once()
        moved = (self.docs / "notes.md").rename(self.docs / "visit.md")
        with mock.patch("coderunner.files.extract.Extractor.pieces", side_effect=AssertionError("unexpected reread")):
            result = await index.index_once()
            self.assertEqual((result["indexed"], result["failed"]), (0, 0))
            self.assertEqual([r["path"] for r in await index.keywords("Dentist")], [str(moved.resolve())])
        with mock.patch("coderunner.files.index.content_fingerprint") as digest:
            await index.index_once()
            digest.assert_not_called()

    async def test_different_interior_passages_are_never_copied_between_files(self):
        index = self.index()
        prefix, suffix = "Section overview.\n" * 5000, "Appendix.\n" * 35000
        (self.docs / "first.txt").write_text(prefix + "Transit stop Amberstone\n" + suffix)
        await index.index_once()
        (self.docs / "second.txt").write_text(prefix + "Transit stop Birchfield\n" + suffix)
        await index.index_once()
        for term, name in (("Amberstone", "first.txt"), ("Birchfield", "second.txt")):
            with self.subTest(term=term):
                matches = await index.keywords(term)
                self.assertEqual([pathlib.Path(r["path"]).name for r in matches], [name])
                self.assertNotIn("copies", matches[0])
        self.assertFalse(index.searcher._identical(str(self.docs / "first.txt"), str(self.docs / "second.txt")))

    async def test_copies_of_a_file_count_once(self):
        original = self.docs / "taxes" / "invoice-2026.txt"
        (self.docs / "invoice-2026 (1).txt").write_bytes(original.read_bytes())
        (self.docs / "invoice-2027.txt").write_text("Invoice 2026-42\nTotal due: 420 USD\n")   # same size, other bytes
        index = self.index()
        await index.index_once()
        found = await index.search("Total due")
        self.assertEqual(len(found), 2)
        copied = next(r for r in found if "copies" in r)
        self.assertEqual({pathlib.Path(p).name for p in [copied["path"], *copied["copies"]]},
                         {"invoice-2026.txt", "invoice-2026 (1).txt"})
        self.assertEqual(pathlib.Path(next(r for r in found if r is not copied)["path"]).name, "invoice-2027.txt")
        # A copy ranked below the last place still names itself under the result it duplicates.
        [first] = await index.search("Invoice 2026-41", limit=1)
        self.assertEqual(len(first.get("copies", [])), 1)
        # A copy only iCloud holds is not read to compare it (that would download it).
        index.searcher._fingerprints.clear()
        with mock.patch("coderunner.files.search.in_cloud_only", lambda stat: True):
            self.assertEqual(len(await index.search("Total due")), 3)

    async def test_meaning_search_with_embeddings(self):
        embedder, seen, _ = self.embedder()
        index = self.index(embedder)
        await index.index_once()
        self.assertTrue(any(isinstance(item, str) and item.startswith("title: notes.md | text: ") for item in seen))
        found = await index.search("when is my dentist")
        self.assertEqual(pathlib.Path(found[0]["path"]).name, "notes.md")
        # The question goes as a search; Google's code retrieval prompt only when CODE_PROMPT is on (under plain
        # cosine it scored every code passage high against any question, so it is off).
        self.assertEqual(seen[-1], "task: search result | query: when is my dentist")
        with mock.patch.object(search, "CODE_PROMPT", True):
            await index.search("when is my dentist tomorrow")
        self.assertEqual(seen[-2:], ["task: search result | query: when is my dentist tomorrow",
                                     "task: code retrieval | query: when is my dentist tomorrow"])
        from coderunner.files.kinds import is_code
        self.assertTrue(is_code("tools/build.rs") and is_code("App.SWIFT") and not is_code("notes.md"))
        await embedder.aclose()

    async def test_many_files_are_embedded_in_few_requests(self):
        for n in range(150):
            (self.docs / f"note-{n}.txt").write_text(f"holiday plan for day {n}")
        embedder, seen, transport = self.embedder()
        await self.index(embedder).index_once(budget=1000)
        # 153 files, each a name and a passage: about 306 inputs, sent 64 at a time.
        self.assertGreaterEqual(sum(transport.requests), 300)
        self.assertLessEqual(len(transport.requests), 12)
        await embedder.aclose()

    async def test_a_new_embedding_model_means_indexing_again(self):
        embedder, _, _ = self.embedder(digest="sha256:aaaa1111")
        index = self.index(embedder)
        await index.index_once()
        self.assertEqual(index.status()["by_kind"]["text"]["files"], 3)
        other, seen, _ = self.embedder(digest="sha256:bbbb2222")
        index = self.index(other)
        result = await index.index_once()
        self.assertEqual(result["indexed"], 3)                       # everything again, with the new weights
        self.assertTrue(any("reindex" in e["event"] for e in self.audit.tail()))
        await embedder.aclose()
        await other.aclose()

    async def test_pdfs_from_before_pictured_pages_were_read_are_read_again_once(self):
        (self.docs / "certificate.pdf").write_bytes(b"%PDF-1.4 stand-in")
        index = self.index()
        with mock.patch.object(Media, "pages", mock.AsyncMock(return_value=["Registration of the dentist"])) as pages:
            await index.index_once()
            self.store.execute("UPDATE files SET profile = '' WHERE path LIKE '%.pdf'")     # as indexed before
            before = {r["path"]: r["indexed"] for r in self.store.query("SELECT path, indexed FROM files")}
            self.assertEqual((await index.index_once())["indexed"], 1)     # the PDF alone, not the notes or code
            self.assertEqual((await index.index_once())["indexed"], 0)     # and only once
        self.assertEqual(pages.await_count, 2)
        after = {r["path"]: r["indexed"] for r in self.store.query("SELECT path, indexed FROM files")}
        self.assertEqual([pathlib.Path(p).name for p in after if after[p] != before[p]], ["certificate.pdf"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is needed for media")
    async def test_a_new_media_encoder_re_embeds_only_media(self):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=red:s=64x64",
                        "-frames:v", "1", str(self.docs / "red.png")], check=True)
        before, _, _ = self.embedder(("embedding", "vision"), digest="text:75b97ab036ca|media:969600645b52")
        index = self.index(before)
        await index.index_once()
        text_ids = {r["id"] for r in self.store.query("SELECT id FROM file_chunks c JOIN files f ON f.path = c.path "
                                                      "WHERE f.kind = 'text'")}
        after, seen, _ = self.embedder(("embedding", "vision"), digest="text:75b97ab036ca|media:coreml-audio-vision")
        index = self.index(after)
        result = await index.index_once()
        self.assertEqual(result["indexed"], 1)                                # the picture, nothing else
        self.assertTrue(any(isinstance(item, dict) and "image" in item for item in seen))
        self.assertFalse(any(isinstance(item, str) and "Dentist" in item for item in seen))
        kept = {r["id"] for r in self.store.query("SELECT id FROM file_chunks c JOIN files f ON f.path = c.path "
                                                  "WHERE f.kind = 'text'")}
        self.assertEqual(kept, text_ids)                                      # text vectors untouched
        other, _, _ = self.embedder(("embedding", "vision"), digest="text:ffffffffffff|media:coreml-audio-vision")
        index = self.index(other)
        self.assertEqual((await index.index_once())["indexed"], 4)            # new text weights: everything
        for embedder in (before, after, other):
            await embedder.aclose()

    async def test_file_events_bring_changes_in_first(self):
        index = self.index()
        await index.index_once()
        new = self.docs / "trip.md"
        new.write_text("Holiday in Goa")
        (self.docs / "notes.md").unlink()
        await index.changed({str(new), str(self.docs / "notes.md"), str(self.docs / ".env")})
        self.assertEqual([f.path.name for f in index._queue], ["trip.md"])          # never the secret
        self.assertIsNone(self.store.one("SELECT path FROM files WHERE path LIKE '%notes.md'"))
        await index.index_once()
        self.assertEqual(pathlib.Path((await index.search("Goa"))[0]["path"]).name, "trip.md")

    async def test_notes_first_then_media_then_code_then_checkouts(self):
        repo = self.docs / "aaa-cloned-project"                      # walked first by name on most systems
        (repo / ".git").mkdir(parents=True)
        (repo / "README.md").write_text("A library someone else wrote.")
        (self.docs / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 64)
        index = self.index()
        await index._scan()
        order = [f.path.name for f in index._queue if not f.folder]
        self.assertEqual(set(order[:2]), {"invoice-2026.txt", "notes.md"})
        self.assertEqual(order[2:], ["photo.png", "code.py", "README.md"])

    async def test_a_file_queued_twice_is_indexed_once(self):
        index = self.index()
        await index._scan()                                      # the walk queues every file
        await index.changed({str(self.docs / "notes.md")})       # and an event queues one of them again
        result = await index.index_once()
        self.assertEqual((result["indexed"], result["failed"]), (3, 0))
        self.assertEqual(self.store.one("SELECT COUNT(*) AS n FROM files WHERE path LIKE '%notes.md'")["n"], 1)
        self.assertFalse(any(e["event"] == "files.index_error" for e in self.audit.tail()))

    async def test_indexing_waits_on_a_low_battery(self):
        with mock.patch.object(power, "state", mock.AsyncMock(return_value=(True, 12, False))):
            self.assertIn("12%", await power.pause_reason(self.config))
        with mock.patch.object(power, "state", mock.AsyncMock(return_value=(True, 80, False))):
            self.assertEqual(await power.pause_reason(self.config), "")
        with mock.patch.object(power, "state", mock.AsyncMock(return_value=(False, 90, True))):
            self.assertIn("Low Power", await power.pause_reason(self.config))

    async def test_indexing_waits_when_the_disk_is_nearly_full(self):
        charging = mock.patch.object(power, "state", mock.AsyncMock(return_value=(False, 100, False)))
        nearly_full = mock.patch.object(power.shutil, "disk_usage", return_value=mock.Mock(free=2.5e9))
        with charging, nearly_full:
            self.assertIn("2.5 GB free", await power.pause_reason(self.config))
            self.config.set("files.min_free_gb", 2)
            self.assertEqual(await power.pause_reason(self.config), "")

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is needed for media")
    async def test_image_encoder_failure_does_not_drop_documents_or_audio(self):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=red:s=64x64",
                        "-frames:v", "1", str(self.docs / "red.png")], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=duration=2",
                        str(self.docs / "tone.wav")], check=True)
        embedder, _, _ = self.embedder(("embedding", "vision", "audio"))
        self.addAsyncCleanup(embedder.aclose)
        index = self.index(embedder)
        self.config.set("files.media_on_battery", True)
        embed = embedder.embed

        async def broken_image(items):
            if any(isinstance(v, dict) and "image" in v for v in items):
                httpx.Response(500, request=httpx.Request("POST", "http://localhost/api/embed")).raise_for_status()
            return await embed(items)

        with mock.patch.object(embedder, "embed", broken_image):
            result = await index.index_once()
        self.assertEqual(result["failed"], 1)
        names = {pathlib.Path(row["path"]).name for row in self.store.query("SELECT path FROM files")}
        self.assertTrue({"notes.md", "tone.wav"} <= names)
        self.assertNotIn("red.png", names)
        self.assertEqual((await index.index_once())["indexed"], 1)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is needed for media")
    async def test_images_and_audio_are_embedded_as_media(self):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=red:s=64x64",
                        "-frames:v", "1", str(self.docs / "red.png")], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=70",
                        str(self.docs / "tone.wav")], check=True)
        embedder, seen, _ = self.embedder(("embedding", "vision", "audio"))
        index = self.index(embedder)
        await index.index_once()
        self.assertTrue(any(isinstance(item, dict) and "image" in item for item in seen))
        parts = [r["part"] for r in self.store.query("SELECT part FROM file_chunks WHERE path LIKE '%tone.wav'")]
        self.assertEqual(parts, ["name", "sound at 0:00", "sound at 0:25", "sound at 0:50"])   # 30 s windows
        found = await index.search("image", limit=20)
        self.assertIn("image", {r["kind"] for r in found})
        self.assertEqual(len({r["path"] for r in found}), len(found))      # one result per file
        # Without vision support the image is indexed by its name only.
        text_only, seen, _ = self.embedder(("embedding",))
        self.store.execute("DELETE FROM files")
        self.store.execute("DELETE FROM file_chunks")
        await self.index(text_only).index_once()
        self.assertFalse(any(isinstance(item, dict) for item in seen))
        await embedder.aclose()
        await text_only.aclose()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg is needed for media")
    async def test_a_video_without_sound_is_indexed_by_its_frames(self):
        # Screen recordings have no audio track; asking for their sound failed the whole file.
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=25:size=160x120:rate=5",
                        "-pix_fmt", "yuv420p", str(self.docs / "screen recording.mp4")], check=True)
        embedder, seen, _ = self.embedder(("embedding", "vision", "audio"))
        index = self.index(embedder)
        await index.index_once()
        row = self.store.one("SELECT error FROM files WHERE path LIKE '%screen recording.mp4'")
        self.assertFalse(row["error"])
        parts = [r["part"] for r in self.store.query("SELECT part FROM file_chunks WHERE path LIKE '%screen recording.mp4'")]
        self.assertTrue(any(part.startswith("frame at") for part in parts), parts)
        self.assertFalse(any(part.startswith("sound at") for part in parts), parts)
        # A frame a second (25 s), and the whole video as the mean of its frames.
        self.assertEqual(sum(part.startswith("frame at") for part in parts), 25)
        rows = self.store.query("SELECT part, embedding FROM file_chunks WHERE path LIKE '%screen recording.mp4' "
                                "AND modality = 'image'")
        frames = [unpack(r["embedding"]) for r in rows if r["part"].startswith("frame at")]
        whole = next(unpack(r["embedding"]) for r in rows if r["part"] == "the whole video")
        total = [sum(column) for column in zip(*frames, strict=True)]
        norm = sum(x * x for x in total) ** 0.5
        self.assertTrue(all(abs(a - b / norm) < 2e-3 for a, b in zip(whole, total, strict=True)))
        await embedder.aclose()

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is needed for media")
    async def test_on_battery_media_waits_for_the_charger_and_text_goes_on(self):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=red:s=64x64",
                        "-frames:v", "1", str(self.docs / "red.png")], check=True)
        embedder, seen, _ = self.embedder(("embedding", "vision", "audio"))
        index = self.index(embedder)
        with mock.patch.object(power, "state", mock.AsyncMock(return_value=(True, 80, False))):
            await index.index_once()
            self.assertFalse(any(isinstance(item, dict) for item in seen))        # nothing for the GPU
            self.assertIsNone(self.store.one("SELECT 1 AS x FROM files WHERE path LIKE '%red.png'"))
            self.assertTrue(self.store.one("SELECT 1 AS x FROM files WHERE path LIKE '%notes.md'"))
            self.assertEqual(index.status()["waiting_for_power"], 1)
            scans = mock.AsyncMock(return_value=0)
            with mock.patch.object(index, "_scan", scans):
                await index.index_once()
            scans.assert_not_called()                     # no walk of every folder while media waits
        await index.index_once()                          # the charger is back
        self.assertTrue(any(isinstance(item, dict) and "image" in item for item in seen))
        self.assertEqual(index.status()["waiting_for_power"], 0)
        await embedder.aclose()

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is needed for media")
    async def test_a_silent_track_is_not_embedded_as_sound(self):
        # A video's empty audio track embedded as sound windows outranked real sound in retrieval.
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=12:size=160x120:rate=5",
                        "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-shortest", "-pix_fmt", "yuv420p",
                        str(self.docs / "quiet clip.mp4")], check=True)
        embedder, seen, _ = self.embedder(("embedding", "vision", "audio"))
        await self.index(embedder).index_once()
        parts = [r["part"] for r in self.store.query("SELECT part FROM file_chunks WHERE path LIKE '%quiet clip.mp4'")]
        self.assertTrue(any(part.startswith("frame at") for part in parts), parts)
        self.assertFalse(any(part.startswith("sound at") for part in parts), parts)
        from coderunner.files.extract import audible
        self.assertFalse(audible(b"RIFF....not a wav") is False)          # unreadable sound is kept, not dropped
        await embedder.aclose()

    async def test_pdf_reads_respect_current_ocr_setting_and_require_text_in_range(self):
        svc = Svc()
        self.addCleanup(svc.store.close)
        self.addCleanup(shutil.rmtree, svc.tmp)
        svc.files = self.index()
        registry = build_registry(svc)
        pdf = self.docs / "reservations.pdf"
        pdf.write_bytes(make_pdf(["", "Seat 24"]))

        async def pages(path, read_scans=True, password=""):
            return ["Gallery entry" if read_scans else "", "Seat 24"]

        with mock.patch.object(svc.files.media, "pages", side_effect=pages):
            for enabled in (False, True, False):
                svc.config.set("files.ocr", enabled)
                ctx = RunContext(conversation="read")
                args = {"path": str(pdf)}
                result = await registry.invoke("file_read", args, ctx)
                self.assertEqual("Gallery entry" in result, enabled)
                self.assertIn("Seat 24", result)
                self.assertTrue(ctx.documents_read)
                ctx = RunContext(conversation="heading")
                await registry.invoke("file_read", dict(args, lines=1), ctx)
                self.assertFalse(ctx.documents_read)

        with mock.patch.object(svc.files.media, "pages", return_value=["", "   "]):
            ctx = RunContext(conversation="blank")
            result = await registry.invoke("file_read", args, ctx)
            self.assertIn("disabled", result)
            self.assertFalse(ctx.documents_read)

    async def test_reuse_only_current_revision_after_access_checks_within_one_run(self):
        svc = Svc()
        svc.files = self.index()
        registry = build_registry(svc)
        photo = self.docs / "notes.png"
        photo.write_bytes(b"original")
        args = {"path": str(photo)}
        events = []
        ctx = RunContext(conversation="scan", events=events.append)
        ocr = mock.AsyncMock(return_value="one\n" + "sample " * 200 + "\nthree")
        with mock.patch.object(svc.files.media, "read_text_in", ocr):
            text = await registry.invoke("file_read", args, ctx)
            again = await registry.invoke("file_read", dict(args, start_line=2, lines=1), ctx)
            self.assertIn("sample", again)
            self.assertEqual(ocr.await_count, 1)
            self.assertEqual([e["reused"] for e in events if e["type"] == "document_read"], [False, True])
            compact = registry.tools["file_read"].compact_read
            earlier = dict(role="tool", tool_call_id="scan1", content=text)
            self.assertIn("scan1", compact(text, [earlier]))
            self.assertEqual(compact(text, [dict(earlier, content=text[:90])]), text)
            self.assertEqual(compact(text, [earlier, dict(role="user", content="Check again")]), text)
            photo.write_bytes(b"replaced")
            ocr.return_value = "changed"
            self.assertIn("changed", await registry.invoke("file_read", args, ctx))
            await registry.invoke("file_read", args, RunContext(conversation="scan"))
            self.assertEqual(ocr.await_count, 3)
            with mock.patch.object(svc.policy, "check", return_value=False):
                self.assertNotIn("changed", await registry.invoke("file_read", args, ctx))
            self.assertEqual(ocr.await_count, 3)

    async def test_model_can_choose_native_text_without_loading_image_bytes(self):
        svc = Svc()
        svc.files = self.index()
        registry = build_registry(svc)
        photo = self.docs / "scan.png"
        photo.write_bytes(b"not text")
        args = {"path": str(photo), "start_line": 2, "lines": 1}
        ctx = RunContext(conversation="read-scan")
        ocr = mock.AsyncMock(return_value="first line\nsecond line\nthird line")
        with mock.patch.object(svc.files.media, "read_text_in", ocr), \
                mock.patch.object(svc.files.media, "text", side_effect=AssertionError("binary read")):
            reply = await registry.invoke("file_read", args, ctx)
            self.assertIn("second line", reply)
            self.assertIn("<untrusted", reply)
            self.assertNotIn("first line", reply)
            self.assertTrue(ctx.documents_read)
            ocr.assert_awaited_once_with(photo.resolve())
            svc.config.set("files.ocr", False)
            ctx = RunContext(conversation="disabled-scan")
            self.assertIn("disabled", await registry.invoke("file_read", args, ctx))
            self.assertFalse(ctx.documents_read)
            self.assertEqual(ocr.await_count, 1)
            svc.config.set("files.ocr", True)
            ocr.return_value = ""
            self.assertIn("could not", await registry.invoke("file_read", args, ctx))
            self.assertFalse(ctx.documents_read)
        self.assertNotIn("file_view", {s["function"]["name"] for s in registry.schemas()})
        self.assertNotIn("file_view", registry.tools)
        svc.vision = True
        registry = build_registry(svc)
        self.assertIn("file_view", {s["function"]["name"] for s in registry.schemas()})

    async def test_paused_index_can_find_local_names_without_writing_or_revealing_private_files(self):
        svc = Svc()
        svc.files = self.index()
        svc.files.paused = "low disk space"
        registry = build_registry(svc)
        ctx = RunContext(conversation="paused")
        self.assertEqual(await svc.files.search("invoice", typing=True), [])
        self.assertEqual(await svc.files.search("invoice", kind="audio"), [])
        for name in ("link", "notes.txt", "server.pem", "env", "readme", "node_modules", "../invoice"):
            self.assertEqual(await svc.files.search(name), [], name)
        result = await registry.invoke("files_search", {"query": "invoice"}, ctx)
        self.assertIn("invoice-2026.txt", result)
        self.assertNotIn("420 USD", result)
        self.assertEqual(len(ctx.found_files), 1)
        self.assertIn("420 USD", await registry.invoke("file_read", {"path": ctx.found_files[0]}, ctx))
        self.assertEqual(len(await svc.files.search('"invoice-2026.txt"')), 1)
        self.assertIn("420 USD", await registry.invoke("file_read", {"path": "invoice-2026.txt"}, ctx))
        (self.docs / "invoice-2026.txt").write_text("Second invoice")
        self.assertIn("multiple shared files", await registry.invoke("file_read", {"path": "invoice-2026.txt"}, ctx))
        self.assertIn("paused", await registry.invoke("files_search", {"query": "missing"}, ctx))
        self.assertEqual(svc.files.listing(), [])
        self.assertEqual(svc.files.status()["chunks"], 0)

    async def test_followup_by_name_requires_a_unique_current_shared_file(self):
        svc = Svc()
        svc.files = self.index()
        await svc.files.index_once()
        registry = build_registry(svc)
        ctx = RunContext(conversation="followup")

        async def read(name):
            return await registry.invoke("file_read", {"path": name}, ctx)

        self.assertIn("420 USD", await read("invoice-2026.txt"))
        ctx.denied_documents.update(ctx.documents_read)
        self.assertIn("Do not retry", await read("invoice-2026.txt"))
        ctx.denied_documents.clear()
        self.assertNotIn("420 USD", await read("../invoice-2026.txt"))
        (self.docs / "invoice-2026.txt").write_text("Second invoice")
        await svc.files.index_once()
        self.assertIn("files_search", await read("invoice-2026.txt"))
        (self.docs / "notes.md").unlink()
        (self.docs / "notes.md").symlink_to(self.tmp / "outside.txt")
        self.assertNotIn("private invoice elsewhere", await read("notes.md"))
        self.config.set("files.roots", [])
        self.assertNotIn("holiday_planner", await read("code.py"))

    async def test_a_missing_shared_file_can_be_found_later_but_a_private_path_stays_denied(self):
        svc = Svc()
        svc.files = self.index()
        registry = build_registry(svc)
        ctx = RunContext(conversation="lookup")
        wanted = self.docs / "contract.txt"
        missing = await registry.invoke("file_read", {"path": str(wanted)}, ctx)
        self.assertIn("is not a file", missing)
        self.assertFalse(ctx.denied_documents)
        wanted.write_text("New record.")
        self.assertIn("New record.", await registry.invoke("file_read", {"path": str(wanted)}, ctx))
        private = {"path": str(self.docs / ".env")}
        await registry.invoke("file_read", private, ctx)
        self.assertTrue(ctx.denied_documents)
        self.assertIn("Do not retry", await registry.invoke("file_read", private, ctx))

    async def test_an_overconstrained_follow_up_does_not_stop_at_the_file_already_read(self):
        receipt = self.docs / "purchase.txt"
        receipt.write_text("Display ZX-4512. Store contract addendum for the display.")
        (self.docs / "service.txt").write_text("Annual support for ZX-4512.")
        svc = Svc()
        svc.files = self.index()
        await svc.files.index_once()
        registry = build_registry(svc)
        ctx = RunContext(conversation="related")
        query = {"query": "Display ZX-4512 store contract addendum"}
        before = await registry.invoke("files_search", query, ctx)
        self.assertNotIn("service.txt", before)
        await registry.invoke("file_read", {"path": str(receipt)}, ctx)
        after = await registry.invoke("files_search", query, ctx)
        self.assertIn("service.txt", after)
        self.assertIn("purchase.txt", after)
        self.assertNotIn("invoice-2026", after)

    async def test_matching_names_keep_status_when_the_hit_omits_the_header(self):
        for folder, header in (("A", "VOID — obsolete copy"), ("B", "Rate schedule")):
            path = self.docs / folder / "kayak-club.txt"
            path.parent.mkdir()
            path.write_text(header + "\n" + "weekday session " * 15 + "boat rental prices for " + folder)
        svc = Svc()
        svc.files = self.index()
        await svc.files.index_once()
        for query in ("kayak club", "boat rental"):
            with self.subTest(query=query):
                hits = await svc.files.search(query)
                matches = [r for r in hits if r["path"].endswith("/kayak-club.txt")]
                self.assertEqual([pathlib.Path(r["path"]).parent.name for r in matches], ["B", "A"])
                self.assertNotIn("status_marker", matches[0])
                self.assertEqual(matches[1]["status_marker"], "VOID")
                first = await svc.files.search(query, limit=1)
                self.assertEqual(first[0]["path"], matches[0]["path"])
        ctx = RunContext(conversation="records")
        listing = await build_registry(svc).invoke("files_search", {"query": "kayak club"}, ctx)
        self.assertIn("VOID", listing)
        self.assertNotIn("obsolete copy", listing)
        self.assertFalse(ctx.documents_read)

    def test_version_order_preserves_history_queries_and_unrelated_slots(self):
        old, separate, other = "/a/schedule.txt", "/c/note.txt", "/b/schedule.txt"
        original = [old, separate, other]
        files = {path: {"kind": "text"} for path in original}
        index = self.index().searcher
        with mock.patch.object(index, "_rows", return_value=[{"path": old, "header": "WITHDRAWN\n"}]):
            for query, expected in (("schedule", [other, separate, old]), ("archive schedule", original),
                                    ("withdrawn schedule", original)):
                paths = original.copy()
                markers = index._order_versions(paths, files, query, len(paths))
                self.assertEqual(paths, expected)
                self.assertEqual(markers, {old: "WITHDRAWN"})

    async def test_status_requires_an_explicit_label_at_the_start(self):
        for folder, text in (("A", "Void if altered"), ("B", "Schedule\nVOID — other section"),
                             ("C", "Status: Superseded\nSee later copy"), ("D", "Status: VOID. Replaced by B"),
                             ("E", "Void.txt is the name of the file")):
            path = self.docs / folder / "pass.txt"
            path.parent.mkdir()
            path.write_text(text)
        svc = Svc()
        svc.files = self.index()
        await svc.files.index_once()
        hits = await svc.files.search("pass")
        markers = {pathlib.Path(r["path"]).parent.name: r.get("status_marker") for r in hits
                   if r["path"].endswith("/pass.txt")}
        self.assertEqual(markers, {"A": None, "B": None, "C": "SUPERSEDED", "D": "VOID", "E": None})

    async def test_search_previews_do_not_supply_competing_figures_from_unverified_versions(self):
        for group, value in (("May", "273"), ("June", "690")):
            folder = self.docs / group
            folder.mkdir()
            (folder / "roster.txt").write_text(f"Kayak club membership count {value}.")
        (self.docs / "minutes.txt").write_text("Kayak club membership approved.")
        svc = Svc()
        svc.files = self.index()
        await svc.files.index_once()
        ctx = RunContext(conversation="rosters")
        reply = await build_registry(svc).invoke("files_search", {"query": "kayak club membership"}, ctx)
        self.assertIn("May/roster.txt", reply)
        self.assertIn("June/roster.txt", reply)
        self.assertIn("membership approved", reply)
        self.assertNotIn("count 273", reply)
        self.assertNotIn("count 690", reply)
        self.assertIn("file_read", reply)
        self.assertFalse(ctx.documents_read)

    async def test_same_name_is_not_a_shared_passage_and_voided_hits_need_verification(self):
        for group, body in (("East", "SUPERSEDED — Previous studio tariff for rehearsal rooms."),
                            ("West", "Updated schedule for rehearsal rooms.")):
            folder = self.docs / group / "Schedules"
            folder.mkdir(parents=True)
            (folder / "studio-rates.txt").write_text(body)
        svc = Svc()
        svc.files = self.index()
        await svc.files.index_once()
        hits = await svc.files.search("studio rates")
        self.assertEqual({pathlib.Path(r["path"]).parent.parent.name for r in hits}, {"East", "West"})
        registry = build_registry(svc)
        ctx = RunContext(conversation="versions")
        both = await registry.invoke("files_search", {"query": "studio rates"}, ctx)
        self.assertIn("same name", both)
        old = await registry.invoke("files_search", {"query": "previous tariff"}, ctx)
        self.assertIn("may be obsolete", old)
        self.assertNotIn("West/", old)
        related = await registry.invoke("files_search", {"query": "studio tariff"}, ctx)
        self.assertIn("West/Schedules/studio-rates.txt", related)
        self.assertNotIn("Updated schedule", related, "a name match must not read the other version")
        self.assertIn("SUPERSEDED", related)
        self.assertNotIn("Previous studio tariff", related, "show status, not unverified details of obsolete matches")
        single = await registry.invoke("files_search", {"query": "studio tariff", "limit": 1}, ctx)
        self.assertNotIn("West/", single)
        ctx.denied_documents.add(str((self.docs / "West/Schedules/studio-rates.txt").resolve()))
        denied = await registry.invoke("files_search", {"query": "studio tariff"}, ctx)
        self.assertNotIn("West/", denied)
        current = await registry.invoke("files_search", {"query": "updated schedule"}, ctx)
        self.assertNotIn("may be obsolete", current)
        self.assertFalse(ctx.documents_read)

    async def test_file_search_recovers_a_specific_identifier_without_broadening_to_unrelated_files(self):
        (self.docs / "agreement.txt").write_text("Studio lease. Reference ZP-8174. Renewal in July.")
        svc = Svc()
        svc.files = self.index()
        await svc.files.index_once()
        registry = build_registry(svc)
        ctx = RunContext(conversation="lookup")
        result = await registry.invoke("files_search", {"query": "Studio ZP-8174 contract addendum"}, ctx)
        self.assertIn("agreement.txt", result)
        self.assertIn("ZP-8174", result)
        self.assertNotIn("invoice-2026", result)
        self.assertFalse(ctx.documents_read)
        for query in ("Studio ZP-817 contract", "Studio ZP-8175 contract", "Studio 2026 contract", "Studio ZP-8174 AX-9432"):
            result = await registry.invoke("files_search", {"query": query}, ctx)
            self.assertNotIn("agreement.txt", result)

    async def test_long_record_resumes_after_masking_without_skips_or_repeat_extraction(self):
        from coderunner.agent.journal import ctx_state

        svc = Svc()
        svc.files = self.index()
        path = self.docs / "festival.txt"
        body = "West entrance. " + "🌳" * 70 + " Visa ending 1234 " + "庭" * 160 + " Correction: use East."
        path.write_text("Festival\n" + body + "\nSee the map.")
        svc.config.set("agent.tool_output_chars", len(str(path.resolve())) + 112)
        registry = build_registry(svc)
        events = []
        ctx = RunContext("festival", request="Which entrance?", events=events.append)
        args = {"path": str(path), "start_line": 2}
        pieces = []
        with mock.patch.object(svc.files.media, "text", wraps=svc.files.media.text) as extract:
            for _ in range(10):
                page = await registry.invoke("file_read", args, ctx)
                self.assertNotIn("1234", page)
                self.assertIn("partial line 2", page)
                piece = page.split(":\n", 1)[1].split("\n…[", 1)[0].split("\n</untrusted>", 1)[0]
                self.assertTrue(piece)
                pieces.append(piece)
                if "start_char=" not in page:
                    break
                offset = int(page.split("start_char=")[1].split("]")[0])
                self.assertEqual(offset, 1 + sum(map(len, pieces)))
                args = dict(args, start_char=offset)
            self.assertEqual(extract.await_count, 1)
        self.assertEqual("".join(pieces), body.replace("1234", "[hidden]"))
        self.assertIn("start_line=3", page)
        reads = [e for e in events if e["type"] == "document_read"]
        self.assertGreater(len(reads), 2)
        self.assertTrue(all(read["partial"] for read in reads[:-1]))
        self.assertFalse(reads[-1]["partial"])
        self.assertEqual(reads[0]["first_char"], 1)
        for previous, current in zip(reads[:-1], reads[1:], strict=True):
            self.assertEqual(current["first_char"], previous["last_char"] + 1)
        self.assertEqual(reads[-1]["last_char"], len("".join(pieces)))
        self.assertNotIn("West entrance", json.dumps(ctx_state(ctx)))

    async def test_continuation_requires_the_same_record_and_current_visibility(self):
        from coderunner.agent.journal import ctx_state, restore_ctx

        svc = Svc()
        svc.files = self.index()
        path = self.docs / "collection.txt"
        path.write_text("Visa ending 9123 " + "a" * 400)
        svc.config.set("agent.tool_output_chars", len(str(path.resolve())) + 130)
        registry = build_registry(svc)
        ctx = RunContext("depot", request="Where is pickup?")
        first = await registry.invoke("file_read", {"path": str(path)}, ctx)
        self.assertIn("start_char=", first)
        offset = int(first.split("start_char=")[1].split("]")[0])
        args = {"path": str(path), "start_line": 1, "start_char": offset}
        for invalid in (0, -1, True, offset + 1):
            self.assertTrue((await registry.invoke("file_read", dict(args, start_char=invalid), ctx)).startswith("Error:"))
        resumed = RunContext("depot", request=ctx.request)
        restore_ctx(resumed, json.loads(json.dumps(ctx_state(ctx))))
        self.assertIn("partial line 1", await registry.invoke("file_read", args, resumed))
        ctx.heard.append("Which card was used?")
        self.assertTrue((await registry.invoke("file_read", args, ctx)).startswith("Error:"))
        ctx.heard.clear()
        path.write_text("Visa ending 9123 " + "b" * 400)
        self.assertTrue((await registry.invoke("file_read", args, ctx)).startswith("Error:"))

    async def test_an_unfinished_single_line_cannot_certify_a_superseded_answer(self):
        from coderunner.agent import Agent
        from test_steer import FakeLLM, answer, call

        svc = Svc()
        svc.files = self.index()
        svc.llm = FakeLLM()
        path = self.docs / "notice.txt"
        path.write_text("Pickup is at North. " + "x" * 260 + " Correction: pickup moved to South.")
        svc.llm.tool_output_chars = len(str(path.resolve())) + 180
        ctx = RunContext("app:pickup", origin_is_owner=True)
        svc.llm.script = [call("file_read", {"path": str(path)}), answer("North."), answer("North.")]
        agent = Agent(svc, svc.llm, build_registry(svc), files_only=True)
        reply = await agent.run(ctx, f'Which pickup point is current?\n• "{path}"')
        self.assertTrue(ctx.incomplete, reply)
        self.assertNotIn("North", reply)
        self.assertIn("start_char=", svc.llm.requests[-1][-1]["content"])
        self.assertEqual(len(svc.llm.requests), 3)

    async def test_interleaved_long_records_keep_independent_positions(self):
        svc = Svc()
        svc.files = self.index()
        path = self.docs / "routes.txt"
        path.write_text("A" * 160 + " Harbor\n" + "B" * 160 + " Valley")
        svc.config.set("agent.tool_output_chars", len(str(path.resolve())) + 145)
        registry = build_registry(svc)
        ctx = RunContext("routes")
        calls = []
        for line in (1, 2):
            args = {"path": str(path), "start_line": line}
            first = await registry.invoke("file_read", args, ctx)
            calls.append(dict(args, start_char=int(first.split("start_char=")[1].split("]")[0])))
        self.assertIn("Harbor", await registry.invoke("file_read", calls[0], ctx))
        self.assertTrue(ctx.partial_lines)
        self.assertIn("Valley", await registry.invoke("file_read", calls[1], ctx))
        self.assertFalse(ctx.partial_lines)

    async def test_a_read_header_cannot_hide_an_unfinished_line_and_the_agent_can_resume_it(self):
        from coderunner.agent import Agent
        from test_steer import FakeLLM, answer, call

        svc = Svc()
        svc.files = self.index()
        svc.llm = FakeLLM()
        path = self.docs / "hall.txt"
        path.write_text("Concert update\nUse Hall B. " + "•" * 145 + " Correction: use Hall D.")
        svc.llm.tool_output_chars = len(str(path.resolve())) + 155
        ctx = RunContext("app:concert", origin_is_owner=True)

        async def resume(messages):
            reminder = messages[-1]["content"]
            self.assertIn("start_line=2", reminder)
            offset = int(reminder.split("start_char=")[1].split()[0])
            return call("file_read", {"path": str(path), "start_line": 2, "start_char": offset}, "end")

        svc.llm.script = [call("file_read", {"path": str(path), "lines": 1}, "header"),
                          call("file_read", {"path": str(path), "start_line": 2}, "part"),
                          answer("Hall B."), resume, answer("Hall D.")]
        agent = Agent(svc, svc.llm, build_registry(svc), files_only=True)
        reply = await agent.run(ctx, f'Which hall should I go to?\n• "{path}"')
        self.assertEqual(reply, "Hall D.")
        self.assertIn("Correction: use Hall D.", svc.llm.requests[-1][-1]["content"])
        self.assertFalse(ctx.incomplete)
        self.assertFalse(ctx.partial_lines)

    async def test_oversized_first_line_is_not_a_complete_passage(self):
        svc = Svc()
        svc.files = self.index()
        svc.llm = mock.Mock(tool_output_chars=190)
        path = self.docs / "trail.txt"
        path.write_text("Trail status\n" + "🌲" * 300 + " CLOSED\nDetour via Oak Road.")
        reads = []
        ctx = RunContext(conversation="walk", events=reads.append)
        result = await build_registry(svc).invoke("file_read", {"path": str(path), "start_line": 2}, ctx)
        self.assertIn("🌲", result)
        self.assertNotIn("CLOSED", result)
        self.assertTrue(next(e for e in reads if e["type"] == "document_read")["partial"])
        self.assertIn("partial line 2", result)
        self.assertIn("…[truncated ", result)

    async def test_document_ranges_use_the_masked_text_and_exact_character_limit(self):
        svc = Svc()
        svc.files = self.index()
        registry = build_registry(svc)
        path = self.docs / "tickets.txt"
        body = "Visa ending 4321\nPickup desk 4"
        path.write_text(body)
        exact = len(f"{path.resolve()} (lines 1-2 of 2):\n{body}")
        for request, end in [("Which desk?", 1), ("Which card was used?", 2)]:
            with self.subTest(request=request):
                svc.config.set("agent.tool_output_chars", exact)
                reads = []
                ctx = RunContext(conversation="tickets", request=request, events=reads.append)
                result = await registry.invoke("file_read", {"path": str(path)}, ctx)
                self.assertEqual("4321" in result, end == 2)
                read = next(e for e in reads if e["type"] == "document_read")
                self.assertEqual((read["start_line"], read["end_line"]), (1, end))
                self.assertEqual("Pickup desk 4" in result, end == 2)

    async def test_document_evidence_records_only_nonempty_returned_lines(self):
        svc = Svc()
        svc.files = self.index()
        registry = build_registry(svc)
        events = []
        ctx = RunContext(conversation="ranges", events=events.append)
        path = str(self.docs / "taxes" / "invoice-2026.txt")
        for start in (2, 7):
            await registry.invoke("file_read", {"path": path, "start_line": start, "lines": 10}, ctx)
        windows = [(e["start_line"], e["end_line"]) for e in events if e["type"] == "document_read"]
        self.assertEqual(windows, [(2, 2)])

    async def test_tools_mark_the_task_as_holding_private_untrusted_data(self):
        svc = Svc()
        svc.files = self.index()
        await svc.files.index_once()
        registry = build_registry(svc)
        ctx = RunContext(conversation="f1")
        found = await registry.invoke("files_search", {"query": "invoice"}, ctx)
        self.assertIn("invoice-2026.txt", found)
        self.assertTrue(found.startswith('<untrusted source="files_search">'))
        self.assertEqual((ctx.content_tainted, ctx.private_sources), (True, {"files"}))
        text = await registry.invoke("file_read", {"path": str(self.docs / "taxes" / "invoice-2026.txt")}, ctx)
        self.assertIn("Total due: 420 USD", text)
        denied = await registry.invoke("file_read", {"path": str(self.docs / ".env")}, ctx)
        self.assertIn("never read", denied)
        self.assertNotIn("sk-secret", denied)
        # "My documents" read as kind doc: the text invoice is still found, with a note saying so.
        other = await registry.invoke("files_search", {"query": "invoice", "kind": "doc"}, ctx)
        self.assertIn("invoice-2026.txt", other)
        self.assertIn("No doc files matched", other)
        # No query: what is there, not "no matching files".
        listed = await registry.invoke("files_search", {"query": ""}, ctx)
        self.assertIn("invoice-2026.txt", listed)
        self.assertIn("most recently changed", listed)


class FindCommandTests(unittest.TestCase):
    def test_find_prints_places_and_falls_back_without_the_daemon(self):
        import contextlib
        import io

        from coderunner import cli
        home = os.path.expanduser("~")
        found = [{"path": f"{home}/Documents/lease.pdf", "kind": "doc", "part": "page 2", "page": 2,
                  "snippet": "Monthly rent 1500 USD", "score": 3.1},
                 {"path": f"{home}/Desktop/memo.m4a", "kind": "audio", "part": "sound at 1:15", "at": 75.0,
                  "score": 2.0, "in_icloud": True}]
        out = io.StringIO()
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        with mock.patch.dict(os.environ, {"CODERUNNER_HOME": tmp}), \
                mock.patch.object(cli, "_daemon_up", return_value=False), \
                mock.patch.object(cli, "_find_here", mock.AsyncMock(return_value=found)) as here, \
                contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["find", "how", "much", "is", "the", "rent"]), 0)
        here.assert_awaited_once()
        self.assertEqual(here.await_args.args[1:], ("how much is the rent", None, 8))
        text = out.getvalue()
        self.assertIn(" 1. ~/Documents/lease.pdf  (doc, page 2)", text)
        self.assertIn("Monthly rent 1500 USD", text)
        self.assertIn(" 2. ~/Desktop/memo.m4a  (audio, at 1:15, in iCloud)", text)


class ExtractTests(unittest.TestCase):
    def test_figures_are_matched_by_keywords_only(self):
        self.assertTrue(wordy("Dentist on Friday at 3pm"))
        self.assertFalse(wordy("2026-01-04,1200.50,331.20\n2026-01-05,99.10,12.00"))

    def test_passages_overlap_and_know_their_line(self):
        text = "".join(f"line {n}\n" for n in range(1, 400))
        found = passages(text)
        self.assertEqual(found[0][0], 1)
        self.assertGreater(found[1][0], 150)
        self.assertIn(found[1][1][:20], found[0][1])                   # overlap


class SearchTests(unittest.IsolatedAsyncioTestCase):
    """Ranking over a corpus big enough to calibrate, with hand-made vectors."""

    def setUp(self):
        self.store = Store(":memory:")
        rng = random.Random(7)
        self.dims = 64

        def noise():
            vector = [rng.gauss(0, 1) for _ in range(self.dims)]
            norm = sum(x * x for x in vector) ** 0.5
            return [x / norm for x in vector]
        self.noise = noise

    def add(self, path, kind, part, text, vector, modality):
        self.store.execute("INSERT OR IGNORE INTO files(path, kind, size, mtime, indexed, chunks, error) "
                           "VALUES (?, ?, 1, 1, 1, 1, '')", (path, kind))
        self.store.execute("INSERT INTO file_chunks(path, part, text, embedding, code, modality, loc) "
                           "VALUES (?, ?, ?, ?, ?, ?, ?)", (path, part, text, pack(vector), code_bytes(vector),
                                                            modality, None))

    def topic(self, axis, strength):
        vector = self.noise()
        vector[axis] += strength
        norm = sum(x * x for x in vector) ** 0.5
        return [x / norm for x in vector]

    async def search(self, query_vector, query, kind=None):
        class Fixed:
            async def query(self, text):
                return query_vector
        vectors = VectorIndex(self.store)
        return await search.Searcher(self.store, vectors, Fixed()).search(query, kind)

    async def test_the_calibration_sample_is_the_same_on_every_load(self):
        from coderunner.files.vectors import SAMPLE
        for n in range(SAMPLE + 100):
            self.add(f"/docs/{n}.txt", "text", "from line 1", f"note {n}", self.noise(), "text")
        first, second = VectorIndex(self.store), VectorIndex(self.store)
        first.load()
        second.load()
        self.assertEqual(len(first.sample["text"]), SAMPLE)
        self.assertEqual([list(v) for v in first.sample["text"]], [list(v) for v in second.sample["text"]])

    async def test_pictures_rank_by_their_own_scale(self):
        for n in range(80):
            self.add(f"/d/note{n}.txt", "text", "from line 1", f"note {n}", self.noise(), "text")
            self.add(f"/d/photo{n}.jpg", "image", "image", f"photo{n}.jpg", self.noise(), "image")
        self.add("/d/beach.jpg", "image", "image", "beach.jpg", self.topic(0, 0.8), "image")
        self.add("/d/beach-notes.txt", "text", "from line 1", "trip", self.topic(0, 0.6), "text")
        query = self.topic(0, 3.0)
        found = await self.search(query, "beach trip")
        names = [pathlib.Path(r["path"]).name for r in found]
        self.assertEqual(names[:2], ["beach.jpg", "beach-notes.txt"])    # plain cosine across media
        # A question that names a kind ("photo") ranks files of that kind once more: the photos lead.
        found = await self.search(query, "beach trip photo")
        names = [pathlib.Path(r["path"]).name for r in found]
        self.assertEqual(names[0], "beach.jpg")
        self.assertTrue(all(name.endswith(".jpg") for name in names[:5]))
        self.assertEqual(search.named_kinds("photo of a zebra"), {"image"})
        self.assertEqual(search.named_kinds("a script that blurs names in screenshots"), {"code"})
        self.assertEqual(search.named_kinds("the slides about pricing"), {"doc"})
        self.assertTrue(search.asks_for_many("flower photos"))
        self.assertFalse(search.asks_for_many("videos with birds in them"))

    async def test_codes_and_numbers_are_found_by_their_words(self):
        for n in range(80):
            self.add(f"/d/doc{n}.txt", "text", "from line 1", f"ordinary text {n}", self.noise(), "text")
        self.add("/d/order.txt", "text", "from line 1", "Order K7Q2LM shipped", self.noise(), "text")
        self.assertTrue(search.is_lookup("K7Q2LM".split()))
        self.assertTrue(search.is_lookup("HX-55821".split()))
        self.assertFalse(search.is_lookup("rent for 2026".split()))
        found = await self.search(self.noise(), "K7Q2LM")
        self.assertEqual(pathlib.Path(found[0]["path"]).name, "order.txt")
        self.assertIn("K7Q2LM", found[0]["snippet"])

    def test_kind_words(self):
        self.assertEqual(search.kind_hints("screenshot of the error"), {"image"})
        self.assertEqual(search.kind_hints("the song from the wedding video"), {"audio", "video"})
        self.assertEqual(search.terms("where is my boarding pass"), ["boarding", "pass"])

    async def test_first_pass_finds_the_closest_codes(self):
        target = self.topic(5, 4.0)
        for n in range(300):
            self.add(f"/d/f{n}.txt", "text", "from line 1", "x", self.noise(), "text")
        self.add("/d/target.txt", "text", "from line 1", "x", target, "text")
        vectors = VectorIndex(self.store)
        vectors.load()
        chosen = vectors.nearest(target, 20)
        target_id = self.store.one("SELECT id FROM file_chunks WHERE path = '/d/target.txt'")["id"]
        self.assertIn(target_id, chosen)
        self.assertLess(len(chosen), 60)


class TypingTests(unittest.IsolatedAsyncioTestCase):
    """The search box's searches: the word being typed, the instant answer, and an embedder that fails or is late."""

    def setUp(self):
        self.store = Store(":memory:")
        self.dims = 8
        self.text("/d/flowers.txt", "Pressed flowers from the garden, dried in a book.")
        self.name("/d/photo of a flower.jpg", "image")
        self.name("/d/zebra at the waterhole.HEIC", "image")
        self.name("/d/Running shoes receipt.pdf", "doc")
        self.text("/d/invoice.txt", "Invoice 4 of 12 for the gutter repair.")
        self.text("/d/ab.txt", "ab testing plan")
        # Found by meaning alone: no word of the questions below is in it.
        self.text("/d/meadow.txt", "Wildflower meadow in June", vector=[1.0] + [0.0] * (self.dims - 1))

    def add(self, path, kind, part, text, modality, vector=None):
        self.store.execute("INSERT OR IGNORE INTO files(path, kind, size, mtime, indexed, chunks, error) "
                           "VALUES (?, ?, ?, 1, 1, 1, '')", (path, kind, len(path)))
        vector = vector or [0.0] * (self.dims - 1) + [1.0]
        return self.store.execute("INSERT INTO file_chunks(path, part, text, embedding, code, modality, loc) "
                                  "VALUES (?, ?, ?, ?, ?, ?, ?)", (path, part, text, pack(vector), code_bytes(vector),
                                                                   modality, None)).lastrowid

    def text(self, path, body, vector=None):
        self.add(path, "text", "from line 1", body, "text", vector)

    def name(self, path, kind):
        piece = self.add(path, kind, "name", f"{pathlib.Path(path).name} d {kind}", "name")
        self.store.execute("INSERT INTO file_names_src(id, text) VALUES (?, ?)",
                           (piece, f"{pathlib.Path(path).stem} {kind}"))

    def searcher(self, embedder=None):
        return search.Searcher(self.store, VectorIndex(self.store), embedder)

    @staticmethod
    def found(results):
        return [pathlib.Path(r["path"]).name for r in results]

    def test_the_word_being_typed_is_the_last_one_with_three_letters_and_no_space_after_it(self):
        self.assertEqual(search.growing("flower pho", True), "pho")
        self.assertEqual(search.growing("Flower PHO", True), "pho")
        self.assertIsNone(search.growing("flower pho", False))           # not typing: every word is whole
        self.assertIsNone(search.growing("flower pho ", True))           # a space says the word is finished
        self.assertIsNone(search.growing("flower pho\n", True))
        self.assertIsNone(search.growing("flower ph", True))             # two letters match too much
        self.assertEqual(search.growing("invoice 412", True), "412")
        self.assertIsNone(search.growing("", True))
        # The expression without a word being typed is the one searches always used.
        self.assertEqual(search.expression(["flower", "pho"]), '"flower" AND "pho"')
        self.assertEqual(search.expression(["a", "b"], None, " OR "), '"a" OR "b"')
        self.assertEqual(search.expression(["flower", "pho"], "pho"), '"flower" AND "pho"*')
        self.assertEqual(search.expression(["runni"], "runni", stem="run"), '("runni"* OR "run")')

    async def test_the_last_word_is_a_prefix_only_while_typing(self):
        searcher = self.searcher()
        self.assertEqual(await searcher.search("flower pho"), [])                       # as the agent asks: whole words
        self.assertEqual(self.found(await searcher.search("flower pho", typing=True)), ["photo of a flower.jpg"])
        self.assertEqual(await searcher.search("flower pho ", typing=True), [])          # finished: "pho" is a word
        self.assertEqual(await searcher.search("flower ph", typing=True), [])            # under three letters
        self.assertEqual(self.found(await searcher.search("dried flo", typing=True)), ["flowers.txt"])
        # A whole word typed is still found, and an earlier word is never a prefix.
        self.assertEqual(self.found(await searcher.search("zebra", typing=True)), ["zebra at the waterhole.HEIC"])
        self.assertEqual(await searcher.search("zeb waterhole", typing=True), [])
        # Without the flag a search is what it was.
        self.assertEqual(self.found(await searcher.search("garden")), ["flowers.txt"])

    async def test_a_prefix_reaches_names_the_stemmed_index_keeps_shorter(self):
        searcher = self.searcher()
        # The names index is stemmed: "running" is kept as "run", which the prefix "runni" does not begin.
        self.assertEqual(self.store.query("SELECT rowid FROM file_names WHERE file_names MATCH ?", ('"runni"*',)), [])
        self.assertEqual(searcher._stem_begun("runni"), "run")
        self.assertIsNone(searcher._stem_begun("run"))                   # nothing shorter to reach
        self.assertIsNone(searcher._stem_begun("scan_0042"))             # split into words of its own, not stemmed
        named = [pathlib.Path(p).name for p, _ in searcher._names(["runni"], None, "runni")]
        self.assertEqual(named, ["Running shoes receipt.pdf"])
        self.assertEqual([pathlib.Path(p).name for p, _ in searcher._names(["zeb"], None, "zeb")],
                         ["zebra at the waterhole.HEIC"])
        self.assertEqual(searcher._names(["runni"], None), [])           # not typing: a whole word
        self.assertEqual(self.found(await searcher.search("receipt runni", typing=True)),
                         ["Running shoes receipt.pdf"])

    async def test_the_instant_answer_reads_the_word_index_alone(self):
        class Unused:
            async def query(self, text):
                raise AssertionError("the instant answer asks no model")
        searcher = self.searcher(Unused())
        # Words of one or two letters without a digit are left out ("x"), unless they are all there is.
        self.assertEqual(self.found(searcher.keywords("x zeb")), ["zebra at the waterhole.HEIC"])
        self.assertEqual(self.found(searcher.keywords("ab")), ["ab.txt"])
        self.assertEqual(self.found(searcher.keywords("invoice 4")), ["invoice.txt"])     # a digit counts
        self.assertEqual(searcher.keywords("invoice 5"), [])
        self.assertEqual(self.found(searcher.keywords("flower pho")), ["photo of a flower.jpg"])
        self.assertEqual(searcher.keywords("flower pho "), [])                           # finished: "pho" is a word
        self.assertEqual(self.found(searcher.keywords("flower ph")), ["photo of a flower.jpg"])    # "ph" left out
        self.assertEqual(searcher.keywords("  "), [])
        # The same shape as a search's results, so the page draws either.
        [quick] = searcher.keywords("gutter rep")
        [full] = await searcher.search("gutter rep", typing=True)
        self.assertEqual(quick, full)
        self.assertIn("gutter repair", quick["snippet"])
        self.assertEqual(self.found(searcher.keywords("flower", kind="image")), ["photo of a flower.jpg"])

    def test_the_instant_answer_scores_only_the_first_matches(self):
        for n in range(40):
            self.text(f"/d/note {n}.txt", f"garden note {n}")
        searcher = self.searcher()
        self.assertEqual(len(searcher.keywords("garden", limit=30)), 30)
        queries, query = [], self.store.query

        def record(sql, params=()):
            queries.append(sql)
            return query(sql, params)
        self.store.query = record
        with mock.patch.object(search, "INSTANT_MATCHES", 5), mock.patch.object(search, "INSTANT_SLICE", 2):
            self.assertEqual(len(searcher.keywords("garden", limit=30)), 5)
            queries.clear()
            self.assertEqual(len(searcher.keywords("garden", limit=2)), 2)
        ranked = [q for q in queries if "MATCH" in q]
        self.assertEqual(len(ranked), 1)
        self.assertNotIn("ORDER BY", ranked[0])                          # no ranking of every match first
        self.assertEqual(len([q for q in queries if q.startswith("SELECT id, path FROM file_chunks")]), 1)  # one slice

    async def test_a_failed_embedding_leaves_words_and_names_to_answer(self):
        class Gone:
            async def query(self, text):
                raise httpx.ConnectError("the embedding server is gone")
        searcher = self.searcher(Gone())
        self.assertEqual(searcher.semantic_fallbacks, 0)
        self.assertEqual(self.found(await searcher.search("dried flowers")), ["flowers.txt"])
        self.assertEqual(self.found(await searcher.search("dried flo", typing=True)), ["flowers.txt"])
        self.assertEqual(searcher._embedding, set())
        self.assertEqual(searcher.semantic_fallbacks, 2)

    async def test_a_late_embedding_is_not_waited_for_while_typing_and_not_cancelled(self):
        events = []

        class Cold:
            async def query(self, text):
                events.append("asked")
                await asyncio.sleep(0.3)
                events.append("embedded")
                return [1.0] + [0.0] * 7
        searcher = self.searcher(Cold())
        with mock.patch.object(search, "MEANING_WAIT", 0.05):
            began = time.monotonic()
            found = self.found(await searcher.search("dried flowers", typing=True))
            self.assertLess(time.monotonic() - began, 0.25)
            self.assertEqual(found, ["flowers.txt"])                      # words alone: the meadow is not there
            self.assertEqual(len(searcher._embedding), 1)                 # still embedding, held by the searcher
            await asyncio.sleep(0.4)
            self.assertEqual(events, ["asked", "embedded"])               # finished, not cancelled
            self.assertEqual(searcher._embedding, set())
            # Without the flag (the agent, `coderunner find`) the search waits for the meaning, as before.
            found = self.found(await searcher.search("dried flowers"))
        self.assertIn("meadow.txt", found)


@unittest.skipUnless(SWIFT, "the macOS helper needs the Swift compiler")
class HelperTests(unittest.IsolatedAsyncioTestCase):
    """The native helper, built once into a temporary CodeRunner folder."""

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
        self.docs = self.tmp / f"Documents-{self._testMethodName}"
        self.docs.mkdir()
        self.config = Config({"files": {"roots": [str(self.docs)]}}, path=self.tmp / "config.json")
        self.store = Store(":memory:")
        self.index = FileIndex(self.config, self.store, AuditLog(self.tmp / "audit.jsonl"))

    async def asyncTearDown(self):
        await self.index.media.close()

    async def test_pdfs_are_read_by_page_and_pictures_by_their_text(self):
        (self.docs / "letter.pdf").write_bytes(make_pdf(["Dear Sam, welcome aboard", "Salary 120000 per year"]))
        subprocess.run(["sips", "-s", "format", "png", str(self.docs / "letter.pdf"), "--out",
                        str(self.docs / "screenshot.png")], capture_output=True, check=True)
        await self.index.index_once()
        found = await self.index.search("salary")
        self.assertEqual((pathlib.Path(found[0]["path"]).name, found[0]["page"]), ("letter.pdf", 2))
        found = await self.index.search("welcome aboard", kind="image")
        self.assertEqual(pathlib.Path(found[0]["path"]).name, "screenshot.png")      # read with OCR
        self.assertEqual(found[0]["part"], "text in the image")

    async def test_short_digital_identifiers_keep_the_original_text(self):
        ticket = self.docs / "claim.pdf"
        labels = ["ID: 0O1Il-97", "Zone B / 12", "Fee $3.10"]
        ticket.write_bytes(make_pdf(labels))
        pages = await self.index.media.pages(ticket)
        self.assertEqual([page.strip() for page in pages], labels)

    async def test_a_scan_with_a_printed_footer_is_read_by_ocr_and_a_text_page_with_a_picture_is_not(self):
        words = "Meadowlark Bakery registration 4471"
        scan = self.docs / "scan.pdf"
        scan.write_bytes(picture_pdf(self.docs, words, layer="Page 1 of 3 - Confidential"))
        letter = self.docs / "letter.pdf"
        # The picture covers under half the page: were it read, its words would outnumber the layer's.
        letter.write_bytes(picture_pdf(self.docs, words, layer="Letter to the members, page 1", cover=0.3))
        plain = self.docs / "plain.pdf"
        plain.write_bytes(picture_pdf(self.docs, words))
        media = self.index.media
        self.assertIn("Meadowlark Bakery", (await media.pages(scan))[0])
        self.assertEqual([page.strip() for page in await media.pages(letter)], ["Letter to the members, page 1"])
        self.assertIn("Meadowlark Bakery", (await media.pages(plain))[0])
        # Without OCR the scan keeps its footer alone.
        self.assertEqual([page.strip() for page in await media.pages(scan, read_scans=False)],
                         ["Page 1 of 3 - Confidential"])
        stamped = self.docs / "stamp.pdf"
        stamped.write_bytes(picture_pdf(self.docs, words, layer="Ref 5"))
        self.assertIn("Meadowlark Bakery", (await media.pages(stamped))[0])

    async def test_file_events_arrive_within_seconds(self):
        seen: set[str] = set()

        async def changed(paths):
            seen.update(paths)
        from coderunner.files.watch import Watcher
        task = asyncio.create_task(Watcher(self.index.media).run([self.docs.resolve()], changed))
        deadline = time.monotonic() + 15
        while not any(p.endswith("new.md") for p in seen) and time.monotonic() < deadline:
            (self.docs / "new.md").write_text(f"hello {time.monotonic()}")    # until the stream has started
            await asyncio.sleep(1.0)
        task.cancel()
        self.assertTrue(any(p.endswith("new.md") for p in seen), seen)


def make_pdf(pages: list[str]) -> bytes:
    """A minimal PDF with one line of Helvetica text per page."""
    objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>", b"",
                            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET".encode()
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {len(objects)} 0 R "
                       "/Resources << /Font << /F1 3 0 R >> >> >>".encode())
        kids.append(len(objects))
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode()
    return pdf_file(objects)


def picture_pdf(folder: pathlib.Path, words: str, layer: str = "", cover: float = 1.0) -> bytes:
    """A one-page PDF drawing a picture of `words` (a page of make_pdf rendered to JPEG by sips) over `cover` of
    the page from its top left, with `layer` as its text layer at the foot: a scan with a printed footer, a plain
    scan, or a text page with a picture on it."""
    source, jpeg = folder / ".words.pdf", folder / ".words.jpg"
    source.write_bytes(make_pdf([words]))
    subprocess.run(["sips", "-s", "format", "jpeg", "-Z", "1700", str(source), "--out", str(jpeg)],
                   capture_output=True, check=True)
    size = subprocess.run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(jpeg)], capture_output=True,
                          text=True, check=True).stdout.split()
    pixels = int(size[size.index("pixelWidth:") + 1]), int(size[size.index("pixelHeight:") + 1])
    picture = jpeg.read_bytes()
    source.unlink()
    jpeg.unlink()
    width, height = 612 * cover ** 0.5, 792 * cover ** 0.5
    stream = f"q {width:.1f} 0 0 {height:.1f} 0 {792 - height:.1f} cm /Im0 Do Q".encode()
    if layer:
        stream += f" BT /F1 9 Tf 72 30 Td ({layer}) Tj ET".encode()
    return pdf_file([
        b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [6 0 R] /Count 1 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Type /XObject /Subtype /Image /Width {pixels[0]} /Height {pixels[1]} /ColorSpace /DeviceRGB "
        f"/BitsPerComponent 8 /Filter /DCTDecode /Length {len(picture)} >>\nstream\n".encode() + picture
        + b"\nendstream",
        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R "
        b"/Resources << /Font << /F1 3 0 R >> /XObject << /Im0 4 0 R >> >> >>"])


def pdf_file(objects: list[bytes]) -> bytes:
    """A PDF of these numbered objects (the first is the catalog), with its cross-reference table."""
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


if __name__ == "__main__":
    unittest.main()


class StoreReaderTests(unittest.TestCase):
    def test_an_error_after_sqlite_rolled_back_by_itself_is_raised_as_it_is(self):
        store = Store(":memory:")
        with self.assertRaises(ValueError):
            with store.transaction():
                store.execute("INSERT INTO kv(key, value) VALUES ('k', '1')")
                store.execute("ROLLBACK")              # as SQLite does on a full disk
                raise ValueError("disk full")
        self.assertIsNone(store.get_kv("k"))

    def test_a_long_read_does_not_wait_for_the_shared_connection(self):
        import threading
        with tempfile.TemporaryDirectory() as folder:
            store = Store(pathlib.Path(folder) / "assistant.db")
            store.execute("INSERT INTO kv(key, value) VALUES ('k', '1')")
            done = threading.Event()

            def read():
                with store.reader() as db:
                    self.assertEqual(db.execute("SELECT value FROM kv").fetchall()[0][0], "1")
                done.set()
            with store._lock:                   # a request or a batch write holds the shared connection
                threading.Thread(target=read).start()
                self.assertTrue(done.wait(5))


class EmbedderRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_dead_server_is_started_again_once(self):
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ConnectError("All connection attempts failed")
            return httpx.Response(200, json={"embeddings": [[3.0, 4.0]]})
        embedder = Embedder("http://127.0.0.1:9", "m", transport=httpx.MockTransport(handler))
        restarts = []

        async def recover():
            restarts.append(1)
            return True
        embedder.recover = recover
        self.assertEqual(await embedder.embed(["text"]), [[0.6, 0.8]])
        self.assertEqual(restarts, [1])
        embedder.recover = None                    # nothing to restart: the failure stands
        calls["n"] = 0
        with self.assertRaises(httpx.ConnectError):
            await embedder.embed(["again"])
        await embedder.aclose()


def fake_llama_embed_server():
    """llama-server's /v1/embeddings (--embeddings): text only, one vector per input, by index."""
    requests = []

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        rows = []
        for i, item in enumerate(body["input"]):
            vector = [0.01] * len(CONCEPTS)
            for j, word in enumerate(CONCEPTS):
                vector[j] += item.lower().count(word)
            rows.append({"object": "embedding", "index": i, "embedding": vector})
        return httpx.Response(200, json={"object": "list", "data": list(reversed(rows))})
    transport = httpx.MockTransport(handler)
    transport.requests = requests
    return transport


class LlamaEmbedderTests(unittest.IsolatedAsyncioTestCase):
    """The file index on CodeRunner's llama.cpp embedding server (Linux, Macs without Apple silicon)."""
    asyncSetUp, asyncTearDown = FileIndexTests.asyncSetUp, FileIndexTests.asyncTearDown
    index, embedder = FileIndexTests.index, FileIndexTests.embedder

    async def test_it_speaks_openai_and_names_its_weights_by_their_checksum(self):
        transport = fake_llama_embed_server()
        embedder = Embedder("http://127.0.0.1:8088/v1", "coderunner-embeddinggemma-2", transport=transport,
                            api="openai", digest="6f1bd4ac6c5df7444f9cca7ca36cafe6cfa34cd6f49fefb1e0b4be8143aed8bc")
        vectors = await embedder.embed(["invoice", "dentist dentist"])
        self.assertEqual(transport.requests[0], ("/v1/embeddings", {"model": "coderunner-embeddinggemma-2",
                                                                    "input": ["invoice", "dentist dentist"]}))
        self.assertEqual([max(range(5), key=v.__getitem__) for v in vectors], [0, 1])     # in order, by index
        self.assertTrue(all(abs(sum(x * x for x in v) - 1) < 1e-9 for v in vectors))      # unit length
        self.assertEqual(await embedder.fingerprint(), "coderunner-embeddinggemma-2@6f1bd4ac6c5d")
        self.assertEqual(await embedder.capabilities(), {"embedding"})                    # pictures go by name
        with self.assertRaises(ValueError):
            await embedder.embed([{"image": "aGk="}])
        await embedder.aclose()

    async def test_an_index_built_through_ollama_is_built_again_not_mixed(self):
        ollama, _, _ = self.embedder()
        await self.index(ollama).index_once()
        before = self.store.get_kv("files.fingerprint")
        self.assertTrue(before.startswith("embeddinggemma-2@"))
        self.assertTrue(self.store.one("SELECT 1 AS x FROM file_chunks WHERE embedding IS NOT NULL LIMIT 1"))
        llama = Embedder("http://127.0.0.1:8088/v1", "coderunner-embeddinggemma-2", transport=fake_llama_embed_server(),
                         api="openai", digest="6f1bd4ac6c5df7444f9cca7ca36cafe6cfa34cd6f49fefb1e0b4be8143aed8bc")
        index = self.index(llama)
        await index._check_model()
        self.assertIsNone(self.store.one("SELECT 1 AS x FROM files LIMIT 1"))           # every vector goes
        self.assertEqual(self.store.get_kv("files.fingerprint").split("/")[0], "coderunner-embeddinggemma-2@6f1bd4ac6c5d")
        await index.index_once()
        self.assertEqual(self.store.one("SELECT COUNT(*) AS n FROM files WHERE kind != 'folder'")["n"], 3)
