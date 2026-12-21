"""Mail, Messages, Notes and Calendar as entries in the file index."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import os
import pathlib
import shutil
import sqlite3
import tempfile
import time
import unittest
from unittest import mock

import httpx

from coderunner.agent.loop import RunContext
from coderunner.agent.tools import build_registry
from coderunner.core.audit import AuditLog
from coderunner.core.store import Store
from coderunner.files import Embedder, FileIndex, power
from coderunner.files.sources import APPLE_EPOCH, Sources, apple_seconds, attributed_text, is_source_path
from fakes import Svc
from test_files import fake_embed_server


def typedstream(text: str) -> bytes:
    """A message body as Messages stores it: an archived attributed string."""
    data = text.encode()
    length = bytes([len(data)]) if len(data) < 0x80 else b"\x81" + len(data).to_bytes(2, "little")
    return b"\x04\x0bstreamtyped\x81\xe8\x03\x84\x01@\x84\x84\x84\x12NSAttributedString\x00\x84\x84\x08NSObject" \
        b"\x00\x85\x92\x84\x84\x84\x08NSString\x01\x94\x84\x01+" + length + data + b"\x86\x84\x02iI\x01"


class FakeApps:
    """Mail, Notes and Calendar as a fake JavaScript-for-Automation runner."""

    def __init__(self):
        self.mail = {"inbox": [{"id": 1, "subject": "Your code is 123456", "sender": "bank@example.com",
                                "to": ["me@example.com"], "date": 1_700_000_000_000,
                                "content": "Use code 123456 to sign in. Rent is due on the 5th."},
                               {"id": 2, "subject": "Lisbon trip itinerary", "sender": "ana@example.com",
                                "to": ["me@example.com"], "date": 1_700_100_000_000,
                                "content": "Pena Palace entry is at 10:30 on Thursday, bring the tickets."}],
                     "sent": []}
        self.notes = [{"id": "x-coredata://1", "name": "Garlic planting", "folder": "Garden", "modified": 1_700_200_000_000,
                       "body": "Plant garlic in late October before the first frost."}]
        self.events = [{"id": "EV-1", "title": "Dentist", "start": 1_700_300_000_000, "end": 1_700_303_600_000,
                        "location": "Main St", "calendar": "Home", "notes": "Cleaning appointment"}]
        self.calls: list[tuple[str, list[str]]] = []

    async def __call__(self, script: str, args: list[str], app: str, timeout: float):
        self.calls.append((app, args))
        if app == "Mail" and "box.messages.id()" in script:
            return [[m["id"], m["date"]] for m in self.mail.get(args[0], [])]
        if app == "Mail":
            wanted = {int(i) for i in args[2:]}
            return [{k: v for k, v in m.items() if k != "to"} for m in self.mail.get(args[0], []) if m["id"] in wanted]
        if app == "Notes" and "notes.id()" in script:
            return [[n["id"], n["name"], n["modified"]] for n in self.notes]
        if app == "Notes":
            return [n for n in self.notes if n["id"] in set(args[1:])]
        if app == "Calendar":
            return list(self.events)
        raise AssertionError(app)


def messages_db(path: pathlib.Path) -> None:
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE handle(ROWID INTEGER PRIMARY KEY, id TEXT);
        CREATE TABLE chat(ROWID INTEGER PRIMARY KEY, chat_identifier TEXT, display_name TEXT);
        CREATE TABLE message(ROWID INTEGER PRIMARY KEY, text TEXT, attributedBody BLOB, date INTEGER,
                             is_from_me INTEGER, handle_id INTEGER);
        CREATE TABLE chat_message_join(chat_id INTEGER, message_id INTEGER);
    """)
    db.execute("INSERT INTO handle VALUES (1, '+15551234567')")
    db.execute("INSERT INTO chat VALUES (7, '+15551234567', '')")
    day = datetime.datetime(2026, 11, 2, 9, 0).timestamp()
    rows = [(1, "Is the car ready?", None, int((day - APPLE_EPOCH) * 1e9), 1, 1),
            (2, None, typedstream("Yes, the AC repair is done, come by after 3"), int((day + 600 - APPLE_EPOCH) * 1e9), 0, 1)]
    db.executemany("INSERT INTO message VALUES (?, ?, ?, ?, ?, ?)", rows)
    db.executemany("INSERT INTO chat_message_join VALUES (7, ?)", [(1,), (2,)])
    db.commit()
    db.close()


class SourceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.env = mock.patch.dict(os.environ, {"CODERUNNER_HOME": str(self.tmp / "home")})
        self.env.start()
        self.docs = self.tmp / "Documents"
        self.docs.mkdir()
        (self.docs / "notes.md").write_text("Dentist on Friday at 3pm.\n")
        # The policy, the index and the sources share one configuration, as in the daemon.
        self.svc = Svc({"files": {"roots": [str(self.docs)], "ocr": False, "cloud_file_mb": 0,
                                  "sources": ["mail", "messages", "notes", "calendar"]},
                        "connectors": {"enabled": ["mail", "notes", "calendar"]}})
        self.config = self.svc.config
        self.store = Store(":memory:")
        self.audit = AuditLog(self.tmp / "audit.jsonl")
        self.apps = FakeApps()
        messages_db(self.tmp / "chat.db")

    async def asyncTearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def index(self):
        transport, seen = fake_embed_server(("embedding",), "sha256:aaaa1111bbbb2222")
        embedder = Embedder("http://ollama/v1", "embeddinggemma-2", transport=transport)
        index = FileIndex(self.config, self.store, self.audit, embedder)
        index.sources = Sources(self.config, self.store, self.audit, embedder.doc_prefix, runner=self.apps,
                                messages_db=str(self.tmp / "chat.db"))
        return index, embedder, seen

    def test_message_bodies_and_dates_are_decoded(self):
        self.assertEqual(attributed_text(typedstream("Yes, done")), "Yes, done")
        self.assertEqual(attributed_text(typedstream("x" * 300)), "x" * 300)
        self.assertEqual(attributed_text(None), "")
        self.assertEqual(apple_seconds(0), 0.0)
        self.assertAlmostEqual(apple_seconds(5 * 10 ** 17), APPLE_EPOCH + 5e8, places=3)   # nanoseconds
        self.assertAlmostEqual(apple_seconds(1), APPLE_EPOCH + 1, places=3)             # older rows: seconds
        self.assertEqual(is_source_path("mail://inbox/4"), "mail")
        self.assertEqual(is_source_path("/Users/me/notes.md"), None)

    async def test_entries_are_indexed_found_and_read_under_the_rules(self):
        index, embedder, seen = self.index()
        while (await index.index_once())["more"]:
            pass
        paths = {r["path"]: r for r in self.store.query("SELECT path, kind FROM files")}
        self.assertEqual(paths["mail://inbox/2"]["kind"], "mail")
        self.assertEqual(paths["note://x-coredata://1"]["kind"], "note")
        self.assertEqual(paths["event://EV-1"]["kind"], "event")
        self.assertEqual(paths["message://7/2026-11-02"]["kind"], "message")
        # Codes are redacted before anything is indexed; the rest of the mail is searchable by its words.
        text = index.sources.text("mail://inbox/1")
        self.assertNotIn("123456", text)
        self.assertIn("Rent is due", text)
        self.assertIn("Pena Palace", index.sources.text("mail://inbox/2"))
        self.assertIn("AC repair is done", index.sources.text("message://7/2026-11-02"))
        found = await index.search("pena palace entry")
        self.assertEqual(found[0]["path"], "mail://inbox/2")
        self.assertEqual(found[0]["kind"], "mail")
        found = await index.search("garlic planting", kind="note")
        self.assertEqual([r["path"] for r in found], ["note://x-coredata://1"])
        self.assertEqual(index.status()["sources"]["indexed"], {"mail": 2, "messages": 1, "notes": 1, "calendar": 1})
        # Reading through the tools: the task then holds that source and has read third-party text.
        svc = self.svc
        svc.files = index
        registry = build_registry(svc)
        ctx = RunContext(conversation="s1")
        result = await registry.invoke("files_search", {"query": "pena palace"}, ctx)
        self.assertIn("mail://inbox/2", result)
        self.assertTrue({"files", "mail"} <= ctx.private_sources)       # every source among the results
        self.assertTrue(ctx.content_tainted)
        text = await registry.invoke("file_read", {"path": "mail://inbox/2"}, ctx)
        self.assertIn("bring the tickets", text)
        # A source whose connector is not enabled cannot be read, and is not indexed again.
        self.config.set("connectors.enabled", ["notes", "calendar"])
        denied = await registry.invoke("file_read", {"path": "mail://inbox/2"}, RunContext(conversation="s2"))
        self.assertIn("not allowed", denied)
        self.assertNotIn("mail", index.sources.enabled())
        self.assertFalse(await index.search("pena palace", kind="mail"))
        self.assertFalse(await index.keywords("pena", kind="mail"))
        self.assertFalse(index.listing(kind="mail"))
        await embedder.aclose()

    async def test_search_only_does_not_grant_tools_and_removal_revokes_it(self):
        index, embedder, _ = self.index()
        self.addAsyncCleanup(embedder.aclose)
        self.config.set("connectors.enabled", [])
        self.config.set("files.sources", [])
        index.sources.add("mail", search_only=True)
        self.assertEqual(index.sources.enabled(), ["mail"])
        self.assertEqual(self.config.get("connectors.enabled"), [])
        with mock.patch.object(index.sources, "_mail", side_effect=OSError("Permission needed")):
            await index.sources.index_once()
        self.assertEqual(index.sources.status()["errors"], {"mail": "Permission needed"})
        index.sources.add("mail", search_only=True)
        items, _ = await index.sources.index_once()
        self.assertTrue(items)
        self.assertFalse(index.sources.status()["errors"])
        index.sources.add("mail", search_only=True)
        await index.index_once()
        self.svc.files = index
        registry = build_registry(self.svc)
        path = "mail://inbox/2"
        ctx = RunContext(conversation="search-only")
        text = await registry.invoke("file_read", {"path": path}, ctx)
        self.assertIn("bring the tickets", text)
        self.assertTrue(ctx.content_tainted)
        self.assertIn("mail", ctx.private_sources)
        self.assertEqual(self.config.get("connectors.enabled"), [])
        index.remove_source("mail")
        self.assertFalse(await index.search("pena palace", kind="mail"))
        denied = await registry.invoke("file_read", {"path": path}, RunContext(conversation="removed"))
        self.assertIn("not an indexed source", denied)
        self.assertFalse(self.config.get("files.search_only"))
        index.sources.add("mail")
        self.assertEqual(index.sources.enabled(), [])

    async def test_sources_are_listed_at_once_on_a_machine_that_has_just_started(self):
        # The clock counts from boot: with "never listed" kept as time zero, nothing was listed for the first
        # quarter of an hour after a restart (and never in a container started for a test run).
        index, embedder, _ = self.index()
        try:
            with mock.patch("coderunner.files.sources.time.monotonic", return_value=30.0):
                items, _ = await index.sources.index_once()
                self.assertTrue(any(item.path.startswith("mail://") for item in items))
                again, _ = await index.sources.index_once()              # and then not again until it is due
                self.assertEqual(again, [])
        finally:
            await embedder.aclose()

    async def test_a_source_switched_off_while_its_entries_are_embedded_stays_off(self):
        # Messages switched off while a day of a conversation waited for the model: the entry was written after
        # its source's entries were dropped, and stayed in search.
        index, embedder, _ = self.index()
        await index.vectors.ready()
        real, entered, release = embedder.embed, asyncio.Event(), asyncio.Event()

        async def embed(inputs):
            if any("AC repair" in str(text) for text in inputs) and not release.is_set():
                entered.set()
                await release.wait()
            return await real(inputs)
        embedder.embed = embed
        passing = asyncio.create_task(index.index_once())
        await entered.wait()
        index.remove_source("messages")
        release.set()
        await passing
        self.assertEqual(self.store.query("SELECT path FROM files WHERE path LIKE 'message://%'"), [])
        self.assertEqual(self.store.query("SELECT path FROM file_chunks WHERE path LIKE 'message://%'"), [])
        ids = {r["id"] for r in self.store.query("SELECT id FROM file_chunks")}
        self.assertLessEqual(set(index.vectors.ids) - index.vectors.dead, ids)
        self.assertEqual(await index.keywords("AC repair"), [])
        self.assertTrue(self.store.one("SELECT 1 AS x FROM files WHERE path = 'mail://inbox/2'"))   # the others stay
        await embedder.aclose()

    async def test_incomplete_calendar_refresh_preserves_previous_entries(self):
        index, embedder, _ = self.index()
        self.addAsyncCleanup(embedder.aclose)
        while (await index.index_once())["more"]:
            pass
        self.apps.events = [{"title": "Missing identifier"}]
        index.sources._last.clear()
        await index.index_once()
        self.assertIn("calendar", index.sources.status()["errors"])
        self.assertIn("Dentist", index.sources.text("event://EV-1"))
        self.apps.events = []
        index.sources._last.clear()
        await index.index_once()
        self.assertNotIn("calendar", index.sources.status()["errors"])
        self.assertFalse(index.sources.text("event://EV-1"))

    async def test_changes_and_removals_follow_the_apps(self):
        index, embedder, seen = self.index()
        while (await index.index_once())["more"]:
            pass
        self.apps.mail["inbox"].pop(0)                        # a mail deleted
        self.apps.notes[0]["modified"] += 1000                 # a note edited
        self.apps.notes[0]["body"] = "Plant garlic in November this year."
        self.apps.events[0]["title"] = "Dentist (moved)"
        index.sources._last.clear()                            # the next pass lists the apps again
        result = await index.index_once()
        self.assertEqual((result["entries"], result["removed"]), (2, 1))
        self.assertIsNone(self.store.one("SELECT 1 AS x FROM files WHERE path = 'mail://inbox/1'"))
        self.assertIn("November", index.sources.text("note://x-coredata://1"))
        self.assertIn("(moved)", index.sources.text("event://EV-1"))
        # A source taken away forgets its entries.
        index.sources.remove("calendar")
        self.assertEqual(index.sources.chosen(), ["mail", "messages", "notes"])
        await embedder.aclose()

    async def test_messages_read_while_the_model_is_down_are_indexed_once_it_is_back(self):
        # The position in Messages was saved when the messages were read, before they were stored: a pass that
        # could not embed them left it at message 2, and every later pass read nothing.
        index, embedder, _ = self.index()
        real = embedder.embed

        async def down(inputs):
            raise httpx.ConnectError("the model is not running")
        embedder.embed = down
        await index.index_once()
        self.assertIsNone(self.store.one("SELECT 1 AS x FROM files WHERE path LIKE 'message://%'"))
        embedder.embed = real
        index.sources._last.clear()                            # the next listing is due
        while (await index.index_once())["more"]:
            pass
        self.assertIn("AC repair is done", index.sources.text("message://7/2026-11-02"))
        for path in ("mail://inbox/2", "note://x-coredata://1", "event://EV-1"):
            self.assertTrue(self.store.one("SELECT 1 AS x FROM files WHERE path = ?", (path,)), path)
        await embedder.aclose()

    async def test_messages_switched_off_and_on_again_are_indexed_from_the_start(self):
        index, embedder, _ = self.index()
        while (await index.index_once())["more"]:
            pass
        self.assertTrue(self.store.one("SELECT 1 AS x FROM files WHERE path = 'message://7/2026-11-02'"))
        index.remove_source("messages")
        self.assertIsNone(self.store.one("SELECT 1 AS x FROM files WHERE path LIKE 'message://%'"))
        index.sources.add("messages")
        index.sources._last.clear()
        while (await index.index_once())["more"]:
            pass
        self.assertIn("AC repair is done", index.sources.text("message://7/2026-11-02"))
        await embedder.aclose()


    async def run_briefly(self, index, until) -> None:
        """The background indexer, until `until()` holds or two seconds pass."""
        with mock.patch.object(power, "state", mock.AsyncMock(return_value=(False, 100, False))):
            running = asyncio.create_task(index.run_forever())
            for _ in range(200):
                if until():
                    break
                await asyncio.sleep(0.01)
            running.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await running

    async def test_messages_alone_are_indexed_in_the_background(self):
        # No folder shared, Messages on: the background indexer waited for a folder and indexed nothing.
        self.config.set("files.roots", [])
        self.config.set("files.sources", ["messages"])
        self.config.set("files.min_free_gb", 0)
        index, embedder, _ = self.index()
        await self.run_briefly(index, lambda: self.store.one("SELECT 1 AS x FROM files WHERE path LIKE 'message://%'"))
        self.assertIn("AC repair is done", index.sources.text("message://7/2026-11-02"))
        await embedder.aclose()

    async def test_files_fetched_from_icloud_are_given_back_after_the_last_folder_is_forgotten(self):
        self.config.set("files.roots", [])
        self.config.set("files.sources", [])
        self.config.set("files.min_free_gb", 0)
        index, embedder, _ = self.index()
        fetched = str(self.docs / "notes.md")
        index._downloaded.append((fetched, time.monotonic() - 1000, 0))
        brctl = mock.AsyncMock(return_value=True)
        with mock.patch.object(index, "_brctl", brctl):
            await self.run_briefly(index, lambda: not index._downloaded)
        brctl.assert_awaited_with("evict", fetched)
        await embedder.aclose()


if __name__ == "__main__":
    unittest.main()
