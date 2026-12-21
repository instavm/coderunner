"""The indexer: finds what changed in the shared folders, reads it, embeds it and keeps the index current.

Files are read a group at a time, several at once, and the next group is read while the current one is
embedded; each group is embedded in as few requests as fit and written in one transaction. The folders
are walked in a worker thread (a home folder takes tens of seconds), file events (macOS) bring a new or
changed file in within seconds, and indexing waits while the laptop is on a low battery or in Low Power
Mode. Vectors from a different embedding model, or stored in an older format, are replaced by indexing
again, since they cannot be compared with new ones.

Each file's contents are indexed once: a copy of a file already read (a second checkout, "name (1).pdf", an
export unpacked twice) takes that file's pieces and vectors, and only its name is embedded; in a real
Downloads folder 71% of the files were copies. A file that moved or was renamed keeps its pieces (its
identity on its volume stays the same), and only its name is embedded again when that changed. Folders are
indexed as entries of their own, found by their names and the kinds of file in them. Small files only iCloud
holds are downloaded to be read and given back to iCloud afterwards.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import datetime
import os
import pathlib
import re
import sys
import time

import httpx

from . import power
from .discover import Folders, Found, content_fingerprint, file_identity, in_cloud_only
from .embed import Embedder
from .extract import NAME_ONLY, Extractor, Media, Piece, Skipped, Transcriber
from .kinds import MEDIA, is_code
from .search import Searcher
from .sources import Sources, is_source_path
from .vectors import FORMAT, VectorIndex, code_bytes, pack, unit_mean

GROUP = 32                  # files per embedding round
PARALLEL_READS = 4          # files converted at once
NAME_BATCH = 512            # names written without a vector, embedded per pass once the rest is done
FINGERPRINT = "files.fingerprint"
PAUSE_CHECK = 60.0
YIELD_CHECK = 1.5           # short re-check while yielding background indexing to an active LLM turn
YIELD_REASON = "model turn in progress"
EVICTION_DELAY = 90.0       # seconds after reading before a downloaded file is given back to iCloud (asked right
                            # after the read, iCloud reports the eviction and keeps the file)
DOWNLOAD_WAIT = 120.0       # seconds to wait for iCloud to bring a file's bytes
NEVER = b""                 # the embedding of a piece that gets no vector (code stays NULL; a pending piece has both NULL)


def text_part(fingerprint: str | None) -> str | None:
    """The part of an index fingerprint that text vectors depend on: the model, its text weights and the format.
    None when the fingerprint does not name its parts (every change then means indexing everything again)."""
    if not fingerprint or "|media:" not in fingerprint:
        return None
    model_and_text, _, rest = fingerprint.partition("|media:")
    return model_and_text + "/" + rest.rpartition("/")[2]


def priority(found: Found) -> tuple:
    """Indexing order: what is on this Mac first; notes, documents, screenshots and folders (quick) before
    pictures, sound and video (hours for a big folder), then source code, and git checkouts, mostly other
    people's code, last; newest first within each. In a real Downloads folder, 4,765 exported notes were queued
    behind 146,000 files of cloned projects."""
    heavy = found.kind in MEDIA and not found.screenshot
    return (found.remote or found.evicted, found.in_repo, not found.folder and is_code(found.path), heavy,
            -found.mtime)


class FileIndex:
    def __init__(self, config, store, audit, embedder: Embedder | None = None, media: Media | None = None,
                 transcriber: Transcriber | None = None, should_yield=None):
        self.config = config
        self.store = store
        self.audit = audit
        self.embedder = embedder
        self.media = media or Media()
        self.transcriber = transcriber
        self.should_yield = should_yield
        self.folders = Folders(config)
        self.vectors = VectorIndex(store)
        self.searcher = Searcher(store, self.vectors, embedder)
        self.sources = Sources(config, store, audit, embedder.doc_prefix if embedder else "")
        self._queue: collections.deque[Found] = collections.deque()
        self._waiting: dict[str, Found] = {}      # pictures, sound, video and downloads held back while on battery
        self._downloaded: list[tuple[str, float, int]] = []   # files fetched from iCloud, to give back
        self._files = 0
        self._lock = asyncio.Lock()
        self._fingerprint_checked = False
        self._names_checked = False
        self.wake = asyncio.Event()
        self.paused = ""
        self.watching = False

    # ---- sharing -------------------------------------------------------------------

    def roots(self) -> list[pathlib.Path]:
        return self.folders.roots()

    def resolve(self, path: str) -> pathlib.Path:
        return self.folders.resolve(path)

    def indexed_names(self, name: str) -> list[str]:
        """At most two exact local matches. The caller still has to authorize the read."""
        if not name or name.startswith((".", "~")) or "/" in name or "\\" in name or ":" in name:
            return []
        suffix = "/" + name
        matches = [row["path"] for row in self.store.query(
            "SELECT path FROM files WHERE path LIKE '/%' AND substr(path, -length(?)) = ? LIMIT 2",
            (suffix, suffix))]
        if self.paused and not matches:
            return [r["path"] for r in self._live_names(name, None, 2, exact=True)]
        return matches

    def add_root(self, folder: str) -> str:
        real = self.folders.add(folder)
        self.wake.set()
        return real

    def remove_root(self, folder: str) -> int:
        self.folders.remove(folder)
        self._unqueue()
        return self._forget_outside()

    def remove_source(self, source: str) -> int:
        """Stop indexing an app source and forget its entries."""
        from .sources import SCHEMES
        self.sources.remove(source)
        self._unqueue()
        if source not in SCHEMES:
            return 0
        gone = [r["path"] for r in self.store.query("SELECT path FROM files WHERE path LIKE ?", (SCHEMES[source] + "://%",))]
        self._drop(gone)
        return len(gone)

    def _sharing(self):
        """Whether a path may be in the index now: a file in a shared folder, or an entry of an enabled source.
        Asked again right before anything is written, since a folder or a source can be taken away while a
        batch of it is read or embedded; a forget runs on the event loop and the check and the write have no
        await between them, so the two cannot interleave."""
        roots, enabled = self.roots(), set(self.sources.enabled())

        def shared(path: str) -> bool:
            source = is_source_path(path)
            if source is not None:
                return source in enabled
            parents = pathlib.Path(path).parents
            return any(root in parents for root in roots)
        return shared

    def _unqueue(self) -> None:
        """Drop the queued and waiting work of what is no longer shared, and what search keeps of it: left
        queued, it was indexed again on the next pass (and kept for good when nothing else was shared)."""
        shared = self._sharing()
        kept = [found for found in self._queue if shared(str(found.path))]
        self._queue.clear()
        self._queue.extend(kept)
        self._waiting = {path: found for path, found in self._waiting.items() if shared(path)}
        self.searcher.forget()

    @property
    def cloud_only(self) -> int:
        return self.folders.cloud_only

    # ---- indexing ------------------------------------------------------------------

    async def index_once(self, budget: int = 200) -> dict:
        """Index new or changed files (at most `budget` per pass) and forget removed ones. The folders are
        walked once, then the changed files are worked through over as many passes as it takes."""
        async with self._lock:
            await self._check_model()
            self._ensure_names()
            removed = 0
            hold = await self._media_waits()
            if self._waiting and not hold:
                self._queue.extend(self._waiting.values())
                self._waiting.clear()
            if not self._queue and not (hold and self._waiting):     # no walk of every folder while media waits
                removed = await self._scan()
            batch: list[Found] = []
            while self._queue and len(batch) < budget:
                found = self._queue.popleft()
                if hold and ((found.kind in MEDIA and not found.screenshot) or found.evicted):
                    self._waiting[str(found.path)] = found
                else:
                    batch.append(found)
            done, failed = await self._index(batch)
            waiting = False
            if not self._queue and await self._embed_names(max(NAME_BATCH, budget - len(batch))):
                waiting = self.store.one("SELECT 1 AS x FROM file_chunks WHERE modality = 'name' AND code IS NULL "
                                         "AND embedding IS NULL LIMIT 1") is not None
            entries = 0
            if not self._queue and self.embedder is not None:
                entries, removed_entries = await self._index_sources(max(1, budget - len(batch)))
                removed += removed_entries
                waiting = waiting or any(self.sources._more.values())
            await self._release_downloads()
            result = {"indexed": done, "failed": failed, "removed": removed, "files": self._files,
                      "entries": entries, "more": bool(self._queue) or waiting, "cloud_only": self.cloud_only}
            if done or failed or removed:
                self.audit.write("files.indexed", **result)
            return result

    async def _media_waits(self) -> bool:
        """Whether pictures, sound, video and iCloud downloads wait for the charger (files.media_on_battery turns
        this off)."""
        if self.embedder is None or not self.config.get("files.media", True):
            return False
        if self.config.get("files.media_waits", False):     # the owner holds them back (e.g. to keep the GPU idle)
            return True
        if self.config.get("files.media_on_battery", False):
            return False
        return await power.on_battery()

    async def _check_model(self) -> None:
        """Vectors from other weights, or in an older format, cannot be compared with new ones: index again."""
        if self.embedder is None or self._fingerprint_checked:
            return
        model = await self.embedder.fingerprint()
        if "@" not in model:            # the runtime did not say which weights: check again next time
            return
        fingerprint = f"{model}/{FORMAT}"
        stored = self.store.get_kv(FINGERPRINT)
        if stored != fingerprint:
            if self.store.one("SELECT 1 AS x FROM files LIMIT 1"):
                media_only = text_part(stored) is not None and text_part(stored) == text_part(fingerprint)
                self.audit.write("files.reindex", previous=stored, now=fingerprint, media_only=media_only)
                with self.store.transaction():
                    if media_only:
                        # Same text weights: only pictures, sound and video are embedded anew.
                        kinds = ", ".join("?" for _ in MEDIA)
                        self.store.execute(f"DELETE FROM file_chunks WHERE path IN (SELECT path FROM files "
                                           f"WHERE kind IN ({kinds}))", MEDIA)
                        self.store.execute(f"DELETE FROM files WHERE kind IN ({kinds})", MEDIA)
                    else:
                        self.store.execute("DELETE FROM file_chunks")
                        self.store.execute("DELETE FROM files")
                self._queue.clear()
                self.vectors.loaded = False
            self.store.set_kv(FINGERPRINT, fingerprint)
        self._fingerprint_checked = True

    def _ensure_names(self) -> None:
        """The names of an index from before the ranking by names, once: each name piece's own name and kind."""
        if self._names_checked:
            return
        self._names_checked = True
        if self.store.one("SELECT 1 AS x FROM file_names_src LIMIT 1"):
            return
        rows = self.store.query("SELECT c.id, c.path, f.kind FROM file_chunks c JOIN files f ON f.path = c.path "
                                "WHERE c.modality = 'name'")
        if not rows:
            return
        with self.store.transaction():
            for row in rows:
                self.store.execute("INSERT OR REPLACE INTO file_names_src(id, text) VALUES (?, ?)",
                                   (row["id"], Extractor.own_name(pathlib.Path(row["path"]), row["kind"])))

    @staticmethod
    def _matches(row: dict, found: Found, *, moved: bool = False) -> bool:
        """Whether an indexed row describes `found` as it is now."""
        if row["kind"] != found.kind or (row["profile"] or "") != found.profile:
            return False
        if found.folder:
            return row["mtime"] == found.mtime
        if (row["size"] != found.size or row["mtime"] != found.mtime
                or (row["part"] or "").startswith(NAME_ONLY) != found.remote):
            return False
        if row["inode"] and (row["device"], row["inode"]) != (found.device, found.inode):
            return False
        if found.remote or found.evicted:
            return True  # Never fetch cloud-only content to check a revision.
        if moved:
            # A rename changes ctime. Reuse vectors only after verifying the bytes.
            return bool(row["digest"] and content_fingerprint(str(found.path)) == row["digest"])
        if row["ctime_ns"] is None:
            # An older database has no change time. Recheck files modified since indexing.
            return found.stat.st_ctime_ns <= (row["indexed"] or 0) * 1_000_000_000
        return row["ctime_ns"] == found.stat.st_ctime_ns

    async def _scan(self) -> int:
        # Entries from the app sources (mail://..., note://...) are not the walk's to find or forget.
        def read_known():
            # On a connection of its own, off the event loop: with 107,000 files this read took 8 s, and through
            # the shared connection every scan (one every ten minutes, and one when a folder is added) stopped
            # the daemon answering for that long.
            with self.store.reader() as db:
                return {r["path"]: dict(r) for r in db.execute(
                    "SELECT path, kind, size, mtime, profile, device, inode, ctime_ns, indexed, digest, "
                    "(SELECT part FROM file_chunks c WHERE c.path = f.path LIMIT 1) AS part FROM files f "
                    "WHERE path NOT LIKE '%://%'")}
        known = await asyncio.to_thread(read_known)

        def walk():
            changed, seen, identities = [], set(), []
            # Older builds sampled three 64 KiB windows. Recheck the groups that
            # could have shared incorrect text, leaving singleton files alone.
            sampled = collections.Counter(r["digest"] for r in known.values()
                                          if r["ctime_ns"] is None and r["digest"] and r["size"] > 3 * 65536)
            files = 0
            for found in self.folders.walk():
                key = str(found.path)
                seen.add(key)
                files += not found.folder
                row = known.get(key)
                suspect = (row and row["ctime_ns"] is None and sampled[row["digest"]] > 1
                           and not found.remote and not found.evicted)
                if row and not suspect and self._matches(row, found):
                    if not row["inode"] and found.inode:
                        identities.append((found.device, found.inode, found.stat.st_ctime_ns, key))
                    continue
                changed.append(found)
            gone = {p for p in known if p not in seen}
            # A new path holding a file that is gone from its old path: the same file, moved or renamed.
            by_identity = {}
            for path in gone:
                row = known[path]
                if row["inode"]:
                    by_identity[(row["device"], row["inode"], row["size"], row["mtime"], row["kind"])] = path
            moves = []
            if by_identity:
                kept = []
                for found in changed:
                    key = str(found.path)
                    old = by_identity.get((found.device, found.inode, found.size, found.mtime, found.kind)) \
                        if known.get(key) is None and found.inode else None
                    if old and self._matches(known[old], found, moved=True):
                        moves.append((old, found))
                        del by_identity[(found.device, found.inode, found.size, found.mtime, found.kind)]
                        gone.discard(old)
                    else:
                        kept.append(found)
                changed = kept
            return changed, files, identities, gone, moves

        changed, files, identities, gone, moves = await asyncio.to_thread(walk)
        shared = self._sharing()            # a folder forgotten during the walk
        self._queue.extend(sorted((found for found in changed if shared(str(found.path))), key=priority))
        self._files = files
        if identities:
            with self.store.transaction():
                for identity in identities:
                    self.store.execute("UPDATE files SET device = ?, inode = ?, ctime_ns = ? WHERE path = ?", identity)
        moved = 0
        for old, found in moves:
            if self._move(old, found):
                moved += 1
            else:
                self._queue.appendleft(found)
                gone.add(old)
        if moved:
            self.audit.write("files.moved", count=moved)
        self._drop(list(gone))
        return len(gone)

    def _move(self, old: str, found: Found) -> bool:
        """A file at a new path takes over its pieces. Only its name is embedded again, and only when it
        changed (a file moved to another folder keeps the vector of its name)."""
        new = str(found.path)
        if not self._sharing()(new):
            return False
        try:
            with self.store.transaction():
                if self.store.one("SELECT 1 AS x FROM files WHERE path = ?", (new,)):
                    return False
                self.store.execute("UPDATE files SET path = ?, device = ?, inode = ?, ctime_ns = ? WHERE path = ?",
                                   (new, found.device, found.inode, found.stat.st_ctime_ns, old))
                self.store.execute("UPDATE file_chunks SET path = ? WHERE path = ?", (new, old))
                if os.path.basename(old) != found.path.name:
                    rows = self.store.query("SELECT id FROM file_chunks WHERE path = ? AND modality = 'name'", (new,))
                    ids = [r["id"] for r in rows]
                    self.vectors.remove(ids)
                    for chunk in ids:
                        self.store.execute("DELETE FROM file_chunks WHERE id = ?", (chunk,))
                    piece = self._name_piece(found)
                    row = self.store.execute(
                        "INSERT INTO file_chunks(path, part, text, embedding, code, modality, loc) VALUES (?, ?, ?, "
                        "NULL, NULL, 'name', NULL)", (new, piece.part, piece.text))
                    self.store.execute("INSERT OR REPLACE INTO file_names_src(id, text) VALUES (?, ?)",
                                       (row.lastrowid, Extractor.own_name(found.path, found.kind)))
            return True
        except Exception as exc:
            self.audit.write("files.move_failed", error=str(exc)[:200])
            return False

    async def _extractor(self) -> Extractor:
        capabilities = await self.embedder.capabilities() if self.embedder else set()
        return Extractor(self.media, doc_prefix=self.embedder.doc_prefix if self.embedder else "",
                         capabilities=capabilities,
                         media_on=self.embedder is not None and bool(self.config.get("files.media", True)),
                         ocr_on=bool(self.config.get("files.ocr", True)),
                         transcriber=self.transcriber if self.config.get("files.transcribe", False) else None)

    def _name_piece(self, found: Found, extractor: Extractor | None = None) -> Piece:
        extractor = extractor or Extractor(self.media, doc_prefix=self.embedder.doc_prefix if self.embedder else "")
        if found.folder:
            return extractor.folder_name(found.path, found.holds)
        return extractor.name(found.path, remote=found.remote, kind=found.kind)

    def _twin(self, digest: bytes, found: Found) -> list[Piece] | None:
        """The pieces of a file with these contents, read whole with this profile and kind, other than its name:
        what a copy of it holds too, so the copy need not be read and embedded again. None when there is none."""
        twin = self.store.one("SELECT path FROM files WHERE digest = ? AND kind = ? AND profile = ? AND error = '' "
                              "AND path != ? LIMIT 1", (digest, found.kind, found.profile, str(found.path)))
        if twin is None:
            return None
        rows = self.store.query("SELECT part, text, embedding, code, modality, loc FROM file_chunks WHERE path = ? "
                                "AND modality != 'name' ORDER BY id", (twin["path"],))
        return [Piece(r["part"], r["text"], None, r["modality"], r["loc"], copied=(r["embedding"], r["code"]))
                for r in rows]

    async def _index(self, batch: list[Found]) -> tuple[int, int]:
        # A file queued twice (a file event ahead of the walk that also found it) is read once: written twice it
        # broke the batch's transaction and lost the work on every file in it.
        unique: dict[str, Found] = {}
        for found in batch:
            unique.setdefault(str(found.path), found)
        batch = list(unique.values())
        if not batch:
            return 0, 0
        extractor = await self._extractor()
        reads = asyncio.Semaphore(PARALLEL_READS)

        async def read(found: Found) -> tuple[Found, list[Piece], str, bytes | None] | None:
            async with reads:
                if not self._sharing()(str(found.path)):
                    return None             # forgotten while queued: not read, nor downloaded from iCloud
                if found.folder:
                    return found, [extractor.folder_name(found.path, found.holds)], "", None
                if found.remote:
                    # Findable by its words at once; its name is embedded later (_embed_names), after
                    # what is on this Mac. A home folder can name 100,000 files that only iCloud holds.
                    return found, [dataclasses.replace(extractor.name(found.path, remote=True, kind=found.kind),
                                                       embed=None)], "", None
                digest = None
                try:
                    if found.evicted:
                        await self._download(found)
                    digest = await asyncio.to_thread(content_fingerprint, str(found.path))
                    twin = self._twin(digest, found) if digest else None
                    if twin is not None:
                        return found, [extractor.name(found.path, kind=found.kind), *twin], "", digest
                    return found, await extractor.pieces(found.path, found.kind, found.repo), "", digest
                except Skipped as exc:            # left out on purpose: still found by its name
                    return found, [extractor.name(found.path, kind=found.kind)], f"skipped: {exc}", digest
                except Exception as exc:          # the name is still worth finding
                    return found, [extractor.name(found.path, kind=found.kind)], str(exc)[:300], digest

        def changed_while_reading(group):
            # The fingerprint and extracted passages must belong to the same revision.
            # Do the stat calls off the event loop, once per batch.
            changed = set()
            for found, _, _, _ in group:
                if found.folder or found.remote or found.evicted:
                    continue
                try:
                    if file_identity(found.path.lstat()) == file_identity(found.stat):
                        continue
                except OSError:
                    pass
                changed.add(str(found.path))
            return changed

        # A failed media encoder must not roll back a batch of unrelated documents.
        # Commit text first, then use independent batches for each media encoder.
        partitions = {"text": []}
        for found in batch:
            kind = found.kind if self.embedder is not None and found.kind in MEDIA else "text"
            partitions.setdefault(kind, []).append(found)
        groups = [items[i:i + GROUP] for items in partitions.values() for i in range(0, len(items), GROUP)]
        upcoming = asyncio.gather(*map(read, groups[0]))
        done = failed = 0
        try:
            for number in range(len(groups)):
                if self.should_yield is not None and self.should_yield():
                    if upcoming is not None:
                        upcoming.cancel()
                        with contextlib.suppress(BaseException):
                            await upcoming
                    # Put remaining unprocessed items back at the front of the queue for the next pass.
                    shared = self._sharing()
                    for grp in reversed(groups[number:]):
                        for item in reversed(grp):
                            if shared(str(item.path)):
                                self._queue.appendleft(item)
                    break
                files = [file for file in await upcoming if file is not None]
                if changed := await asyncio.to_thread(changed_while_reading, files):
                    files = [item for item in files if str(item[0].path) not in changed]
                    self._drop(list(changed))
                    await self.changed(changed)
                # Read the next group while this one is embedded.
                upcoming = asyncio.gather(*map(read, groups[number + 1])) if number + 1 < len(groups) else None
                inputs = [piece.embed for _, pieces, _, _ in files for piece in pieces if piece.embed is not None]
                try:
                    vectors = await self.embedder.embed(inputs) if self.embedder is not None and inputs else []
                    if self.embedder is not None and len(vectors) != len(inputs):
                        raise httpx.DecodingError("Incomplete embedding response")
                except httpx.HTTPStatusError as exc:
                    if not files or files[0][0].kind not in MEDIA or not exc.response.is_server_error:
                        raise
                    # Leave the failed files uncommitted for the next scan. A different
                    # local encoder can still serve the remaining groups.
                    failed += len(files)
                    self.audit.write("files.media_unavailable", kind=files[0][0].kind, count=len(files),
                                     status=exc.response.status_code)
                    continue
                self._write(files, vectors)
                # A file skipped on purpose (generated code) is indexed by its name: it counts as done.
                done += sum(1 for found, _, error, _ in files
                            if not found.folder and (not error or error.startswith("skipped")))
                failed += sum(1 for _, _, error, _ in files if error and not error.startswith("skipped"))
        except httpx.HTTPError as exc:
            # The model is unreachable: leave the rest for the next pass rather than index it without vectors.
            if upcoming is not None:
                upcoming.cancel()
                with contextlib.suppress(BaseException):
                    await upcoming
            failed += sum(not item.folder for group in groups[number:] for item in group)
            self.audit.write("files.embedding_unavailable", error=str(exc)[:200])
        return done, failed

    def _write(self, files: list[tuple[Found, list[Piece], str, bytes | None]], vectors: list[list[float]]) -> None:
        stream = iter(vectors)
        added = []
        shared = self._sharing()
        with self.store.transaction():
            self._drop([str(found.path) for found, _, _, _ in files], transaction=False)
            for found, pieces, error, digest in files:
                kind = found.kind
                vectors_of = [next(stream, None) if piece.embed is not None else None for piece in pieces]
                if not shared(str(found.path)):
                    # Its folder was forgotten, or its source switched off, while it was read or embedded:
                    # written now, it came back to search after the owner took it away.
                    continue
                self.store.execute(
                    "INSERT INTO files(path, kind, size, mtime, indexed, chunks, error, digest, device, inode, "
                    "profile, holds, ctime_ns) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (str(found.path), kind, found.size, found.mtime, time.time(), len(pieces), error, digest,
                     found.device, found.inode, found.profile, " ".join(found.holds),
                     found.stat.st_ctime_ns if isinstance(found, Found) else None))
                for i, piece in enumerate(pieces):
                    if piece.average_of:
                        # A derived piece (the whole video): the mean of the file's pieces it names, normalized.
                        parts = [v for p, v in zip(pieces, vectors_of) if v and p.part.startswith(piece.average_of)]
                        vectors_of[i] = unit_mean(parts) if parts else None
                for piece, vector in zip(pieces, vectors_of):
                    if piece.copied is not None:
                        embedding, code = piece.copied
                    elif vector:
                        embedding, code = pack(vector), code_bytes(vector)
                    elif piece.modality == "name" and piece.embed is None and not found.remote and found.kind != "folder":
                        embedding, code = None, None       # a name written before its vector: embedded later
                    elif piece.embed is None and piece.modality == "name" and found.remote:
                        embedding, code = None, None       # likewise, after what is on this Mac
                    else:
                        embedding, code = NEVER, None      # keywords only
                    row = self.store.execute(
                        "INSERT INTO file_chunks(path, part, text, embedding, code, modality, loc) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)", (str(found.path), piece.part, piece.text, embedding, code,
                                                         piece.modality, piece.loc))
                    if piece.modality == "name":
                        own = getattr(found, "own_name", None) or Extractor.own_name(found.path, kind)
                        self.store.execute("INSERT OR REPLACE INTO file_names_src(id, text) VALUES (?, ?)",
                                           (row.lastrowid, own))
                    if code:
                        added.append((row.lastrowid, code, piece.modality, kind))
                        if vector:
                            self.vectors.learn(piece.modality, vector)
        if self.vectors.loaded:
            self.vectors.add(added)

    async def _index_sources(self, budget: int) -> tuple[int, int]:
        """Mail, Messages, Notes and Calendar entries: read through their sources, embedded and written like files."""
        items, gone = await self.sources.index_once(budget, float(self.config.get("files.sources_interval", 900) or 900))
        if gone:
            self._drop(gone)
        if not items:
            self.sources.stored()
            return 0, len(gone)
        for start in range(0, len(items), GROUP):
            group = items[start:start + GROUP]
            inputs = [piece.embed for item in group for piece in item.pieces if piece.embed is not None]
            try:
                vectors = await self.embedder.embed(inputs) if inputs else []
            except httpx.HTTPError as exc:
                self.audit.write("files.embedding_unavailable", error=str(exc)[:200])
                return start, len(gone)
            self._write([(item, item.pieces, "", None) for item in group], vectors)
        self.sources.stored()
        self.audit.write("files.sources_indexed", entries=len(items), removed=len(gone))
        return len(items), len(gone)

    async def _embed_names(self, limit: int) -> int:
        """Embed names written without a vector (files only iCloud holds, files renamed), a batch at a time."""
        if self.embedder is None:
            return 0
        rows = self.store.query("SELECT c.id, c.path, f.kind, f.holds FROM file_chunks c JOIN files f ON f.path = c.path "
                                "WHERE c.modality = 'name' AND c.code IS NULL AND c.embedding IS NULL LIMIT ?", (limit,))
        if not rows:
            return 0
        extractor = await self._extractor()
        inputs = []
        for row in rows:
            path = pathlib.Path(row["path"])
            if row["kind"] == "folder":
                inputs.append(extractor.folder_name(path, (row["holds"] or "").split()).embed)
            else:
                inputs.append(extractor.name(path, kind=row["kind"]).embed)
        wanted = [(row, text) for row, text in zip(rows, inputs) if text is not None]
        try:
            vectors = await self.embedder.embed([text for _, text in wanted]) if wanted else []
        except httpx.HTTPError as exc:
            self.audit.write("files.embedding_unavailable", error=str(exc)[:200])
            return 0
        added = []
        with self.store.transaction():
            for row, text in zip(rows, inputs):
                if text is None:
                    self.store.execute("UPDATE file_chunks SET embedding = ? WHERE id = ?", (NEVER, row["id"]))
            for (row, _), vector in zip(wanted, vectors):
                code = code_bytes(vector)
                # A name whose file was forgotten while it was embedded is gone: no code is kept for it.
                if not self.store.execute("UPDATE file_chunks SET embedding = ?, code = ? WHERE id = ? AND "
                                          "embedding IS NULL", (pack(vector), code, row["id"])).rowcount:
                    continue
                added.append((row["id"], code, "name", row["kind"]))
                self.vectors.learn("name", vector)
        if self.vectors.loaded:
            self.vectors.add(added)
        return len(rows)

    # ---- iCloud ---------------------------------------------------------------------

    async def _download(self, found: Found) -> None:
        """Asks iCloud for a file it alone holds and waits for its bytes."""
        if sys.platform != "darwin":
            return
        await self._brctl("download", str(found.path))
        began = time.monotonic()
        while time.monotonic() - began < DOWNLOAD_WAIT:
            try:
                if not in_cloud_only(os.stat(found.path)):
                    self._downloaded.append((str(found.path), time.monotonic(), 0))
                    return
            except OSError:
                break
            await asyncio.sleep(1.0)
        raise RuntimeError("iCloud did not bring the file in time")

    async def _release_downloads(self) -> None:
        """Gives back to iCloud the downloaded files whose reading was written EVICTION_DELAY ago, so the Mac's
        storage stays as it was; asked again a few times when one stays."""
        now = time.monotonic()
        due = [item for item in self._downloaded if now - item[1] >= EVICTION_DELAY]
        if not due:
            return
        self._downloaded = [item for item in self._downloaded if now - item[1] < EVICTION_DELAY]
        for path, since, attempts in due:
            ok = await self._brctl("evict", path)
            if not ok and attempts < 3:
                self._downloaded.append((path, now, attempts + 1))

    async def _brctl(self, verb: str, path: str) -> bool:
        try:
            proc = await asyncio.create_subprocess_exec("/usr/bin/brctl", verb, path, stdout=asyncio.subprocess.DEVNULL,
                                                        stderr=asyncio.subprocess.DEVNULL)
            await asyncio.wait_for(proc.wait(), 30)
            return proc.returncode == 0
        except (OSError, asyncio.TimeoutError):
            return False

    # ---- removal ---------------------------------------------------------------------

    def _drop(self, paths: list[str], transaction: bool = True) -> None:
        if not paths:
            return
        if transaction:
            # A transaction per 2,000 files: dropping 25,000 files (1.7 million pieces) in one filled the disk
            # with its write-ahead log.
            for start in range(0, len(paths), 2000):
                with self.store.transaction():
                    self._drop(paths[start:start + 2000], transaction=False)
            return
        for start in range(0, len(paths), 500):
            part = paths[start:start + 500]
            marks = ",".join("?" * len(part))
            self.vectors.remove(r["id"] for r in self.store.query(
                f"SELECT id FROM file_chunks WHERE path IN ({marks})", part))
            self.store.execute(f"DELETE FROM file_chunks WHERE path IN ({marks})", part)
            self.store.execute(f"DELETE FROM files WHERE path IN ({marks})", part)

    def _forget_outside(self) -> int:
        gone = [r["path"] for r in self.store.query("SELECT path FROM files WHERE path NOT LIKE '%://%'")
                if not self.folders.inside(r["path"])]
        self._drop(gone)
        return len(gone)

    async def changed(self, paths: set[str]) -> None:
        """File events: look at these paths again, ahead of everything else. A folder that appeared (moved in,
        unzipped, created) is walked on its own."""
        for raw in paths:
            path = pathlib.Path(raw)
            if path.is_dir():
                start = await asyncio.to_thread(self.folders.folder_start, path)
                if start is not None:
                    queued = {str(f.path) for f in self._queue}
                    fresh = [f for f in await asyncio.to_thread(lambda: list(self.folders.walk([start])))
                             if str(f.path) not in queued]
                    self._queue.extendleft(reversed(sorted(fresh, key=priority)))
                continue
            found = await asyncio.to_thread(self.folders.check, path) if path.is_file() else None
            if found is not None:
                self._queue.appendleft(found)
            elif not path.exists():
                self._drop([raw, str(path.parent.resolve() / path.name)])
        self.wake.set()

    async def run_forever(self) -> None:
        """Keep the index current for as long as the daemon runs."""
        if self.embedder is not None:
            await self.embedder.warm()
        await self.vectors.ready()
        watch: asyncio.Task | None = None
        watched: list[pathlib.Path] | None = None
        try:
            while True:
                roots = self.roots()
                if roots != watched:
                    if watch is not None:
                        watch.cancel()
                    watch = asyncio.create_task(self.watcher_run(roots)) if roots else None
                    watched = roots
                self.paused = await power.pause_reason(self.config)
                if not self.paused and self.should_yield is not None and self.should_yield():
                    self.paused = YIELD_REASON
                more = False
                # A shared folder or an enabled app source is work: with Messages on and no folder shared,
                # nothing was ever indexed.
                if (roots or self.sources.enabled()) and not self.paused:
                    try:
                        more = (await self.index_once())["more"]
                    except Exception as exc:  # keep indexing alive across a model restart
                        self.audit.write("files.index_error", error=str(exc)[:300])
                elif self._downloaded and not self.paused:
                    # Files fetched from iCloud are given back after the last folder was forgotten too.
                    async with self._lock:
                        await self._release_downloads()
                if more and not (self.should_yield is not None and self.should_yield()):
                    continue
                self.wake.clear()
                interval = float(self.config.get("files.scan_interval", 600) or 600)
                if self.paused == YIELD_REASON or (more and self.should_yield is not None and self.should_yield()):
                    interval = YIELD_CHECK
                elif self.paused or self._waiting or self._downloaded:  # notice the charger, and give files back
                    interval = PAUSE_CHECK
                elif self.watching:
                    interval *= 6          # events bring changes in; the walk only catches what they miss
                try:
                    await asyncio.wait_for(self.wake.wait(), interval)
                except asyncio.TimeoutError:
                    pass
        finally:
            if watch is not None:
                watch.cancel()
            await self.media.close()

    async def watcher_run(self, roots: list[pathlib.Path]) -> None:
        from .watch import Watcher
        self.watching = True
        try:
            self.watching = await Watcher(self.media).run(roots, self.changed)
        finally:
            self.watching = False

    # ---- search and status ---------------------------------------------------------

    def _permitted_results(self, rows: list[dict]) -> list[dict]:
        """Search can finish after an app was disabled, while its entries still exist on disk."""
        enabled = set(self.sources.enabled())
        return [row for row in rows if (source := is_source_path(row["path"])) is None or source in enabled]

    def _live_names(self, query: str, kind: str | None, limit: int, *, exact: bool = False) -> list[dict]:
        """Bounded name-only lookup during an indexing pause. Never hydrate, embed or store a file."""
        if not exact and len(query) > 2 and query[0] == query[-1] == '"':
            query = query[1:-1]
        if len(query) > 200 or any(char in query for char in '/\\:*?"'):
            return []
        words = set(re.findall(r"[^\W_]+", query.casefold()))
        if not words or kind == "folder":
            return []
        found = []
        roots = self.roots()
        todo = collections.deque(dict.fromkeys(roots))
        seen = set()
        complete = True
        remaining = 2000
        deadline = time.monotonic() + .25
        while todo and remaining > 0 and time.monotonic() < deadline:
            folder = todo.popleft()
            if folder in seen:
                continue
            seen.add(folder)
            try:
                if in_cloud_only(folder.lstat()) or folder.is_symlink():
                    continue
                with os.scandir(folder) as entries:
                    for entry in entries:
                        remaining -= 1
                        if remaining < 0 or time.monotonic() >= deadline:
                            complete = False
                            break
                        if entry.name.startswith(".") or entry.is_symlink():
                            continue
                        path = pathlib.Path(entry.path)
                        if entry.is_dir(follow_symlinks=False):
                            if len(todo) >= 48:
                                complete = False
                            elif self.folders.folder_start(path) and not in_cloud_only(path.lstat()):
                                todo.append(path)
                            continue
                        if exact and entry.name != query:
                            continue
                        if not entry.is_file(follow_symlinks=False) or not words <= set(
                                re.findall(r"[^\W_]+", entry.name.casefold())):
                            continue
                        item = self.folders.check(path)
                        if not item or in_cloud_only(item.stat) or (kind and kind != item.kind):
                            continue
                        try:
                            if self.resolve(str(path)) != path:
                                continue
                        except OSError:
                            continue
                        found.append({"path": str(path), "kind": item.kind, "size": item.stat.st_size,
                                      "snippet": "", "part": "filename only, not indexed"})
                        if len(found) >= min(max(limit, 1), 30):
                            return found
            except OSError:
                complete = False
                continue
        # A partial search can offer candidates but cannot establish a unique basename.
        return [] if exact and (todo or not complete) else found

    async def search(self, query: str, kind: str | None = None, limit: int = 8, typing: bool = False) -> list[dict]:
        results = self._permitted_results(await self.searcher.search(query, kind, limit, typing=typing))
        if not results and self.paused and not typing:
            results = await asyncio.to_thread(self._live_names, query, kind, limit)
        return results

    async def keywords(self, query: str, kind: str | None = None, limit: int = 8) -> list[dict]:
        """The instant answer while a question is typed: the word index alone, no model."""
        return self._permitted_results(await asyncio.to_thread(self.searcher.keywords, query, kind, limit))

    def listing(self, kind: str | None = None, limit: int = 20) -> list[dict]:
        """The most recently changed indexed files, for a search without a query."""
        rows = self.store.query("SELECT path, kind, size, mtime FROM files WHERE error = '' AND kind != 'folder' "
                                "AND (? IS NULL OR kind = ?) ORDER BY mtime DESC LIMIT ?",
                                (kind, kind, max(1, min(int(limit), 50))))
        return self._permitted_results([
            {"path": r["path"], "kind": r["kind"], "size": r["size"],
             "modified": datetime.datetime.fromtimestamp(r["mtime"]).strftime("%Y-%m-%d")} for r in rows])

    def status(self) -> dict:
        rows = self.store.query("SELECT kind, COUNT(*) AS n, SUM(error != '') AS failed FROM files GROUP BY kind")
        return {"roots": [str(r) for r in self.roots()], "model": self.embedder.model if self.embedder else None,
                "by_kind": {r["kind"]: {"files": r["n"], "failed": r["failed"] or 0} for r in rows},
                "chunks": (self.store.one("SELECT COUNT(*) AS n FROM file_chunks") or {}).get("n", 0),
                "in_memory": len(self.vectors), "queued": len(self._queue), "watching": self.watching,
                "paused": self.paused, "cloud_only_skipped": self.cloud_only,
                "waiting_for_power": len(self._waiting), "downloaded": len(self._downloaded),
                "sources": self.sources.status()}
