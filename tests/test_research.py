"""Research in parts, findings kept with their proof, finished files looked at, and unfamiliar sites checked."""

import asyncio
import csv
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import httpx

from coderunner.agent import RunContext
from coderunner.agent import research
from coderunner.agent.tools import slug_query
from coderunner.browser import sitecheck
from coderunner.server import tasks as tasks_module
from fakes import Svc, mac_memory
from test_gateway import FakeDaemon

_this_mac = mac_memory(18)          # two tasks at once, whatever machine runs the tests


def setUpModule():
    _this_mac.start()


def tearDownModule():
    _this_mac.stop()


def tools_by_name(svc):
    return {tool.name: tool for tool in research.research_tools(svc)}


class OutputsFolder(unittest.TestCase):
    def setUp(self):
        self.folder = pathlib.Path(tempfile.mkdtemp())
        patcher = mock.patch("coderunner.files.attached.outputs_dir", return_value=self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)


class FindingTests(OutputsFolder, unittest.IsolatedAsyncioTestCase):
    async def test_a_finding_is_verified_only_from_a_page_this_task_opened(self):
        record = tools_by_name(Svc())["record_finding"].handler
        ctx = RunContext(conversation="app:x", events=mock.Mock(task="t1"))
        ctx.trail = [{"action": "open", "url": "https://www.rbi.org.in/rates", "ok": True}]
        research.observe(ctx, "https://www.rbi.org.in/rates", "The repo rate is 5.5%.")
        said = await record({"claim": "repo rate", "value": "5.5%", "url": "https://www.rbi.org.in/rates",
                             "status": "verified"}, ctx)
        self.assertIn("1 verified", said)
        said = await record({"claim": "repo rate cut", "url": "https://news.example/rbi", "status": "verified"}, ctx)
        self.assertIn("Kept as reported", said)
        self.assertEqual([row["status"] for row in ctx.ledger], ["verified", "reported"])
        # Saying something does not exist needs where it was looked for; leaving one out needs why.
        self.assertIn("needs looked", await record({"claim": "a 2026 sequel", "status": "not_found"}, ctx))
        self.assertIn("needs how", await record({"claim": "a remake", "status": "excluded"}, ctx))
        await record({"claim": "a 2026 sequel", "status": "not_found", "looked": ["imdb.com", "the studio's site"]}, ctx)
        with open(self.folder / "sources-t1.csv", newline="") as kept:
            rows = list(csv.DictReader(kept))
        self.assertEqual([row["status"] for row in rows], ["verified", "reported", "not_found"])
        self.assertIn("5.5%", rows[0]["excerpt"])
        self.assertEqual(rows[0]["observation_id"], next(iter(ctx.observations)))
        self.assertEqual(rows[2]["looked"], "imdb.com; the studio's site")

    async def test_a_link_the_sandbox_put_at_the_sources_name_is_replaced_not_written_through(self):
        outside = self.folder.parent / f"{self.folder.name}-host-file"
        outside.write_text("the owner's file")
        (self.folder / "sources-t1.csv").symlink_to(outside)
        record = tools_by_name(Svc())["record_finding"].handler
        ctx = RunContext(conversation="app:x", events=mock.Mock(task="t1"))
        await record({"claim": "x", "status": "reported", "url": "https://a.example/"}, ctx)
        self.assertEqual(outside.read_text(), "the owner's file")
        self.assertFalse((self.folder / "sources-t1.csv").is_symlink())
        self.assertEqual([p.name for p in self.folder.iterdir()], ["sources-t1.csv"])     # no temp file left

    async def test_a_page_that_failed_to_load_does_not_verify_and_nothing_is_dropped(self):
        record = tools_by_name(Svc())["record_finding"].handler
        ctx = RunContext(conversation="app:x", events=mock.Mock(task="t1"))
        ctx.trail = [{"action": "open", "url": "https://gone.example/a", "ok": False}]
        self.assertIn("Kept as reported", await record({"claim": "x", "url": "https://gone.example/a",
                                                         "status": "verified"}, ctx))
        with mock.patch.object(research, "MAX_FINDINGS", 1):
            self.assertIn("nothing was dropped", await record({"claim": "y", "status": "reported"}, ctx))
        self.assertEqual(len(ctx.ledger), 1)

    async def test_a_part_keeps_its_findings_for_the_task_that_split_the_work(self):
        record = tools_by_name(Svc())["record_finding"].handler
        ctx = RunContext(conversation="slice:t1-1", events=mock.Mock(task="t2"))
        await record({"claim": "x", "status": "reported", "url": "https://a.example/"}, ctx)
        self.assertEqual(len(ctx.ledger), 1)
        self.assertEqual(list(self.folder.iterdir()), [])


class SplitTests(OutputsFolder, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        super().setUp()
        self.svc = Svc()
        self.daemon = FakeDaemon(self.svc)
        self.bus = tasks_module.EventBus(self.svc.store)
        self.tasks = tasks_module.Tasks(self.daemon, self.bus)
        self.svc.tasks = self.tasks
        self.split = tools_by_name(self.svc)["split_work"].handler
        self.at_once, self.most = 0, 0
        self.journals = []
        self.results = {}

        async def handle(channel, chat_id, text, origin="", events=None, task="", images=None):
            ctx = RunContext(conversation=f"{channel}:{chat_id}", origin=origin, events=events)
            events.run = ctx
            if channel == "app":
                ctx.request = "Films released in 2026 that were shot in India, by month"
                self.results[chat_id] = await self.split({"parts": self.parts}, ctx)
                self.parent_ctx = ctx
                return "merged"
            self.journals.append(events.journal)
            self.at_once += 1
            self.most = max(self.most, self.at_once)
            await asyncio.sleep(0.01)
            n = chat_id.rsplit("-", 1)[1]
            ctx.trail.append({"action": "open", "url": f"https://site{n}.example/list", "ok": True})
            ctx.ledger.append({"part": "", "claim": f"film {n}", "status": "verified",
                               "url": f"https://site{n}.example/list"})
            ctx.changes.append(f"Saved note {n}")
            self.at_once -= 1
            return f"found film {n}"
        self.daemon.handle_message = handle
        self.parts = [{"name": "Jan-Apr", "brief": "January to April"}, {"name": "May-Aug", "brief": "May to August"},
                      {"name": "Sep-Dec", "brief": "September to December"}]

    async def until_done(self, task_id):
        for _ in range(200):
            if self.tasks.get(task_id)["status"] in tasks_module.FINAL:
                return
            await asyncio.sleep(0.01)
        self.fail("the task did not end")

    async def test_parts_run_as_tasks_of_their_own_and_their_findings_come_back_together(self):
        parent = self.tasks.start("app:films", "films shot in India", "owner")
        await self.until_done(parent["id"])
        said = self.results["films"]
        for name, n in (("Jan-Apr", 1), ("May-Aug", 2), ("Sep-Dec", 3)):
            self.assertIn(f"## {name} (done; findings: 1 verified)\nfound film {n}", said)
        # Beside the task that split the work, two run at once on this computer: one part at a time.
        self.assertEqual(self.most, 1)
        self.assertEqual([row["part"] for row in self.parent_ctx.ledger], ["Jan-Apr", "May-Aug", "Sep-Dec"])
        self.assertIn("sources-" + parent["id"] + ".csv", said)
        # Their pages count as opened by the task that split it, so its answer may link them.
        self.assertIn("https://site2.example/list", [step["url"] for step in self.parent_ctx.trail])
        self.assertEqual(self.parent_ctx.changes, ["Saved note 1", "Saved note 2", "Saved note 3"])
        # Parts are not the owner's threads, are not named by the model and are not resumed alone.
        self.assertEqual([c["conversation"] for c in self.tasks.conversations()], ["app:films"])
        self.assertEqual(self.journals, [None, None, None])
        self.svc.llm = mock.Mock()
        with mock.patch.object(self.tasks, "_model_free", return_value=False):
            self.tasks._name_later("slice:abc-1")
        self.assertNotIn("slice:abc-1", self.tasks._untitled)

    async def test_taint_and_private_data_cross_both_ways_and_each_split_starts_fresh(self):
        seen = []

        async def handle(channel, chat_id, text, origin="", events=None, task="", images=None, tainted=False):
            ctx = RunContext(conversation=f"{channel}:{chat_id}", origin=origin, events=events)
            events.run = ctx
            if channel == "app":
                ctx.holds("mail")
                first = await self.split({"parts": self.parts[:2]}, ctx)
                await self.split({"parts": self.parts[:2]}, ctx)
                self.parent_ctx, self.results["films"] = ctx, first
                return "merged"
            seen.append((chat_id, set(getattr(events, "private_sources", set()))))
            ctx.taint()
            ctx.holds("calendar")
            return "part"
        self.daemon.handle_message = handle
        parent = self.tasks.start("app:films", "films", "owner")
        await self.until_done(parent["id"])
        self.assertEqual(len({chat for chat, _ in seen}), 4)          # four parts, four fresh threads
        # The first split's parts get what the task held; the second's also what the first parts brought back.
        self.assertEqual([sources for _, sources in seen], [{"mail"}] * 2 + [{"mail", "calendar"}] * 2)
        self.assertTrue(self.parent_ctx.content_tainted)
        self.assertEqual(self.parent_ctx.private_sources, {"mail", "calendar"})

    async def test_split_work_is_listed_before_the_task_runner_exists(self):
        svc = Svc()
        names = tools_by_name(svc)
        self.assertIn("split_work", names)
        self.assertTrue(names["split_work"].untrusted)
        self.assertIn("cannot be split here", await names["split_work"].handler(
            {"parts": self.parts}, RunContext(conversation="app:x")))

    async def test_with_no_room_beside_it_the_task_does_the_parts_itself(self):
        self.svc.config.set("agent.parallel_tasks", 1)
        parent = self.tasks.start("app:films", "films shot in India", "owner")
        await self.until_done(parent["id"])
        self.assertIn("Do the parts yourself", self.results["films"])

    async def test_a_part_cannot_split_again(self):
        ctx = RunContext(conversation="slice:abc-1", events=mock.Mock(task="t"))
        self.assertIn("cannot be split again", await self.split({"parts": self.parts}, ctx))

    async def test_stopping_the_task_stops_its_parts(self):
        gate = asyncio.Event()

        async def handle(channel, chat_id, text, origin="", events=None, task="", images=None):
            ctx = events.run = RunContext(conversation=f"{channel}:{chat_id}", origin=origin, events=events)
            if channel == "app":
                self.parent_ctx = ctx
                return await self.split({"parts": self.parts}, ctx)
            ctx.changes.append("Saved a note")
            await gate.wait()
            return "never"
        self.daemon.handle_message = handle
        parent = self.tasks.start("app:films", "films", "owner")
        await asyncio.sleep(0.05)
        parts = [row["id"] for row in self.svc.store.query("SELECT id FROM tasks WHERE conversation LIKE 'slice:%'")]
        self.assertEqual(len(parts), 3)
        self.tasks.cancel(parent["id"])
        await asyncio.sleep(0.05)
        self.assertEqual({self.tasks.get(p)["status"] for p in parts}, {"cancelled"})
        self.assertEqual(self.parent_ctx.changes, ["Saved a note"])     # the one part that had room to run


class FileCheckTests(OutputsFolder, unittest.IsolatedAsyncioTestCase):
    async def test_byte_count_alone_is_not_a_successful_format_check(self):
        (self.folder / "drawing.bin").write_bytes(b"data")
        svc = Svc()
        svc.sandbox = mock.Mock()
        svc.sandbox.start_session = mock.AsyncMock()
        svc.sandbox.execute = mock.AsyncMock(return_value={"stdout": json.dumps({
            "pages": 0, "images": [], "chars": 0, "problems": [], "details": {"bytes": 4}})})
        said = await tools_by_name(svc)["check_file"].handler({"name": "drawing.bin"}, RunContext("app:x"))
        self.assertNotIn("Basic checks passed", said)
        self.assertIn("Only the file size", said)
        self.assertNotIn("0 characters", said)

    async def test_a_finished_file_is_rendered_and_its_problems_said(self):
        (self.folder / "report.pdf").write_bytes(b"%PDF")
        svc = Svc()
        svc.vision = True
        svc.sandbox = mock.Mock()
        svc.sandbox.start_session = mock.AsyncMock()
        svc.sandbox.execute = mock.AsyncMock(return_value={"stdout": json.dumps({
            "name": "report.pdf", "pages": 3, "blank": [3], "images": ["AAAA", "BBBB"], "chars": 4200,
            "problems": ["placeholder or test data: lorem ipsum", "2 em dash(es)", "blank page(s): 3"]})})
        ctx = RunContext(conversation="app:x")
        said = await tools_by_name(svc)["check_file"].handler({"name": "report.pdf"}, ctx)
        self.assertTrue(said.startswith("File needs review."))
        self.assertNotIn("Basic checks passed", said)
        self.assertIn("3 page(s)", said)
        self.assertIn("lorem ipsum", said)
        self.assertIn("blank page(s): 3", said)
        self.assertEqual(len(ctx.images), 2)                # the model looks at the pages too
        code = svc.sandbox.execute.call_args.args[0]
        self.assertIn('"/app/uploads/outputs/report.pdf"', code)
        self.assertIn("not a file in the outputs folder",
                      await tools_by_name(svc)["check_file"].handler({"name": "../etc/passwd"}, ctx))

    async def test_the_check_asks_like_any_code_in_the_sandbox(self):
        (self.folder / "report.pdf").write_bytes(b"%PDF")
        svc = Svc()
        svc.sandbox = mock.Mock()
        svc.sandbox.execute = mock.AsyncMock()
        svc.policy.check = mock.AsyncMock(return_value=False)
        tool = tools_by_name(svc)["check_file"]
        self.assertTrue(tool.sandbox_output)
        self.assertIn("did not approve", await tool.handler({"name": "report.pdf"}, RunContext(conversation="app:x")))
        svc.sandbox.execute.assert_not_called()

    def test_the_check_script_finds_what_it_should_in_plain_text(self):
        path = self.folder / "notes.md"
        path.write_text("Lorem ipsum. It’s worth noting the total — TODO.\n")
        out = {}
        exec(compile(research.CHECK_SCRIPT, "check", "exec"), {"PATH": str(path), "__name__": "check",
                                                                 "print": lambda s: out.update(json.loads(s))})
        joined = " ".join(out["problems"])
        self.assertIn("lorem ipsum", joined)
        self.assertIn("todo", joined)
        self.assertIn("1 em dash", joined)


async def public(host):
    return False


class SiteCheckTests(unittest.IsolatedAsyncioTestCase):
    def test_names_that_imitate_a_brand(self):
        self.assertEqual(sitecheck.name_flags("www.nike.com", "Nike"), [])
        self.assertEqual(sitecheck.name_flags("amazon.co.in", "Amazon"), [])
        self.assertIn("rnyntra.com is spelled like Myntra but is not it", sitecheck.name_flags("rnyntra.com", "Myntra"))
        self.assertIn("amaz0n-deals.top is spelled like Amazon but is not it",
                      sitecheck.name_flags("amaz0n-deals.top", "Amazon"))
        self.assertIn('nike-outlet.com adds "outlet" to Nike\'s name', sitecheck.name_flags("nike-outlet.com", "Nike"))
        self.assertIn("it ends in .top, where fake shops are common", sitecheck.name_flags("shoes.top"))
        self.assertTrue(any("xn--" in flag for flag in sitecheck.name_flags("xn--pple-43d.com")))

    async def test_a_young_domain_that_sends_visitors_elsewhere_is_flagged(self):
        sitecheck._cache.clear()
        sitecheck._bootstrap = (0.0, [])
        created = "2026-11-20"

        def answer(request):
            url = str(request.url)
            if url == sitecheck.BOOTSTRAP:
                return httpx.Response(200, json={"services": [[["com"], ["https://rdap.example/"]]]})
            if url.startswith("https://rdap.example/domain/nike-sale.com"):
                return httpx.Response(200, json={"events": [{"eventAction": "registration", "eventDate": created}],
                                                 "entities": [{"roles": ["registrar"],
                                                               "vcardArray": ["vcard", [["fn", {}, "text", "Cheap Names."]]]}]})
            if request.url.host == "nike-sale.com":
                return httpx.Response(302, headers={"location": "https://pay-now.example/checkout"})
            return httpx.Response(200, text="ok")

        with mock.patch.object(sitecheck, "_age_days", return_value=11):
            result = await sitecheck.check("nike-sale.com", "Nike", transport=httpx.MockTransport(answer),
                                           private=public)
        said = sitecheck.report(result, "Nike")
        self.assertIn(f"Registered {created} (11 days ago) with Cheap Names.", said)
        self.assertIn("nike-sale.com -> pay-now.example", said)
        self.assertIn("its domain was registered 11 days ago", said)
        self.assertIn("it sends visitors on to pay-now.example", said)
        self.assertIn('adds "sale"', said)
        self.assertIn("UNVERIFIED", said)

    async def test_a_redirect_to_a_private_address_is_not_followed(self):
        sitecheck._cache.clear()

        def answer(request):
            if request.url.host == "shop.example":
                return httpx.Response(302, headers={"location": "http://192.168.1.1/admin"})
            if str(request.url) == sitecheck.BOOTSTRAP:
                return httpx.Response(200, json={"services": []})
            raise AssertionError(f"fetched {request.url}")
        result = await sitecheck.check("https://shop.example/", transport=httpx.MockTransport(answer), private=public)
        self.assertEqual(result["leads_to"]["error"], "it leads to a private or local address, or nowhere")

    async def test_a_name_that_resolves_to_the_local_network_or_is_blocked_is_not_opened(self):
        sitecheck._cache.clear()

        def answer(request):
            if str(request.url) == sitecheck.BOOTSTRAP:
                return httpx.Response(200, json={"services": []})
            raise AssertionError(f"fetched {request.url}")

        async def router(host):
            return host == "router.example"
        result = await sitecheck.check("https://router.example/", transport=httpx.MockTransport(answer), private=router)
        self.assertIn("private or local", result["leads_to"]["error"])
        sitecheck._cache.clear()
        result = await sitecheck.check("https://bad.example/", block=["*.example"],
                                       transport=httpx.MockTransport(answer), private=public)
        self.assertEqual(result["leads_to"]["error"], "it leads to a site you blocked")


class GuessedAddressTests(unittest.TestCase):
    def test_a_missing_article_address_becomes_a_search_for_it(self):
        self.assertEqual(slug_query("https://www.fortuneindia.com/features/beyond-the-menu-regional-food/123456"),
                         "site:fortuneindia.com beyond the menu regional food")
        self.assertEqual(slug_query("https://example.com/"), "")
        self.assertEqual(slug_query("https://example.com/p/12345"), "")


if __name__ == "__main__":
    unittest.main()
