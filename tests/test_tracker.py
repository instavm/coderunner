"""Outcomes looked at again after a task answered, and approvals the owner let expire asked about again."""

import asyncio
import time
import unittest
from unittest import mock

from coderunner.agent import RunContext
from coderunner.server import tracker as module
from coderunner.server.tracker import Tracker, spacing, tracker_tools
from fakes import Svc


def expired(what, at=None):
    return {"what": what, "at": time.time() if at is None else at}


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


class TrackerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.svc = Svc()
        self.clock = Clock()
        self.checks, self.said = [], []

        async def check(row, prompt):
            self.checks.append((row["id"], row["tries"], prompt))

        async def remind(conversation, text):
            self.said.append((conversation, text))
        self.tracker = Tracker(self.svc.store, check, remind, clock=self.clock)
        self.svc.tracker = self.tracker
        self.tool = tracker_tools(self.svc)[0].handler

    async def settle(self):
        for _ in range(3):
            await asyncio.sleep(0)

    def test_durations(self):
        self.assertEqual(spacing("2h"), 7200)
        self.assertEqual(spacing("in 30 minutes"), 1800)
        self.assertEqual(spacing("1d"), 86400)
        self.assertEqual(spacing("1m"), module.MIN_SPACING)
        self.assertEqual(spacing("90d"), module.MAX_SPACING)
        self.assertIsNone(spacing("tomorrow"))

    async def test_an_outcome_is_looked_at_when_due_and_closed_only_by_its_own_run(self):
        ctx = RunContext(conversation="app:refund", origin="owner")
        said = await self.tool({"what": "the Myntra refund of Rs 2,499 has reached the card",
                                "done_when": "the bank shows the credit", "check_in": "2h"}, ctx)
        self.assertIn("I'll check in 2h", said)
        (row,) = self.tracker.open("app:refund")
        self.assertEqual(await self.tracker.tick(), 0)              # not yet
        self.clock.t += 7200
        await self.tracker.tick()
        await self.settle()
        ((id, tries, prompt),) = self.checks
        self.assertEqual((id, tries), (row["id"], 1))
        self.assertIn("check whether the Myntra refund of Rs 2,499 has reached the card", prompt)
        self.assertIn("It is done when: the bank shows the credit", prompt)
        # Its run says nothing about the next look: it comes round at twice the spacing.
        self.assertEqual(self.tracker.get(row["id"])["due"], self.clock.t + 14400)
        run = RunContext(conversation="app:refund", origin=f"followup:{row['id']}")
        self.assertEqual(await self.tool({"check_in": "1d"}, run), "Next look in 1d.")
        self.assertEqual(self.tracker.get(row["id"])["due"], self.clock.t + 86400)
        self.assertEqual(await self.tool({"status": "done"}, run), "Closed.")
        self.assertEqual(self.tracker.get(row["id"])["status"], "done")
        self.assertEqual(self.tracker.open(), [])

    async def test_one_that_never_moves_is_let_go_with_a_way_back(self):
        id = self.tracker.open_check("app:pr", "the PR's checks are green", "", 600)
        for _ in range(module.MAX_CHECKS + 1):
            self.clock.t = self.tracker.get(id)["due"]
            await self.tracker.tick()
            await self.settle()
        self.assertEqual(len(self.checks), module.MAX_CHECKS)
        self.assertEqual(self.tracker.get(id)["status"], "gave_up")
        self.assertIn("I've stopped checking whether the PR's checks are green after 8 looks", self.said[-1][1])
        self.assertEqual(self.tracker.get(id)["spacing"], module.MAX_SPACING if 600 * 2 ** 8 > module.MAX_SPACING
                         else 600 * 2 ** 8)

    async def test_an_expired_approval_is_asked_about_later_less_often_then_let_go(self):
        self.tracker.ask("app:shoes", [expired("Click Place order on nike.com\nmore detail")])
        self.assertEqual(await self.tracker.tick(), 0)
        for after in module.ASK_SPACING:
            self.clock.t += after
            await self.tracker.tick()
        self.assertEqual([text for _, text in self.said], [
            'Still waiting for your OK: Click Place order on nike.com. Reply here ("go ahead") and I\'ll carry on, '
            'or leave it.'] * 2 + ['I\'ve stopped asking about: Click Place order on nike.com. Reply "go ahead" here '
                                   'any time to pick it up.'])
        self.assertEqual(self.tracker.open(), [])

    async def test_the_owner_writing_in_the_thread_ends_the_reminders(self):
        self.tracker.ask("app:shoes", [expired("Click Place order on nike.com")])
        self.tracker.ask("app:other", [expired("Send the email")])
        self.tracker.answered("app:shoes")
        self.clock.t += module.ASK_SPACING[0]
        await self.tracker.tick()
        self.assertEqual(self.said, [("app:other", 'Still waiting for your OK: Send the email. Reply here ("go '
                                                   'ahead") and I\'ll carry on, or leave it.')])

    async def test_an_approval_that_expired_before_the_owner_wrote_is_not_asked_about(self):
        before = time.time() - 5
        self.tracker.answered("app:shoes")              # they wrote while the run was still going
        self.tracker.ask("app:shoes", [expired("Click Pay", at=before), expired("Click Place order")])
        (row,) = self.tracker.open("app:shoes")
        self.assertEqual(row["what"], "Click Place order")      # only the one that expired after

    async def test_one_opened_after_reading_a_page_or_by_someone_else_is_asked_for_and_runs_untrusted(self):
        self.svc.policy.check = mock.AsyncMock(return_value=False)
        ctx = RunContext(conversation="app:deal", origin="owner")
        ctx.taint()
        self.assertIn("did not approve", await self.tool({"what": "the price drops", "check_in": "1d"}, ctx))
        self.assertEqual(self.tracker.open(), [])
        action = self.svc.policy.check.call_args.args[0]
        self.assertEqual((action.kind, action.tainted), ("schedule.create", True))
        self.svc.policy.check = mock.AsyncMock(return_value=True)
        other = RunContext(conversation="telegram:42", origin="telegram:someone", origin_is_owner=False)
        await self.tool({"what": "the parcel arrives", "check_in": "1d"}, other)
        (row,) = self.tracker.open("telegram:42")
        self.assertEqual((row["tainted"], row["owner"]), (1, 0))
        # The owner asking in their own thread needs no approval.
        self.svc.policy.check = mock.AsyncMock(side_effect=AssertionError("asked"))
        await self.tool({"what": "the build is green", "check_in": "1h"}, RunContext(conversation="app:ci", origin="owner"))
        self.assertEqual(self.tracker.open("app:ci")[0]["tainted"], 0)

    async def test_a_deleted_thread_takes_its_follow_ups_with_it(self):
        self.tracker.open_check("app:gone", "x", "", 600)
        self.tracker.ask("app:gone", [expired("Click")])
        self.tracker.forget("app:gone")
        self.assertEqual(self.tracker.open(), [])

    async def test_parts_and_bad_durations_open_nothing(self):
        self.assertIn("Error", await self.tool({"what": "x", "check_in": "soon"}, RunContext(conversation="app:x")))
        self.assertIn("Error", await self.tool({"what": "x", "check_in": "1h"}, RunContext(conversation="slice:a-1")))
        self.tracker.ask("slice:a-1", [expired("Click")])
        self.assertEqual(self.tracker.open(), [])


class DaemonHookTests(unittest.IsolatedAsyncioTestCase):
    async def test_an_untrusted_follow_up_runs_untrusted_and_as_whoever_opened_it(self):
        from coderunner.server.daemon import Daemon
        svc = Svc()
        daemon = Daemon.__new__(Daemon)
        daemon.svc, daemon.config = svc, svc.config
        daemon.handle_message = mock.AsyncMock(return_value="still on its way")
        sent = mock.AsyncMock()
        svc.channels = {"telegram": mock.Mock(send=sent)}
        await daemon._follow_up_check({"id": 3, "conversation": "telegram:42", "tainted": 1, "owner": 0}, "Follow-up")
        kwargs = daemon.handle_message.call_args.kwargs
        self.assertEqual((kwargs["origin"], kwargs["tainted"], kwargs["sender_is_owner"]), ("followup:3", True, False))
        sent.assert_awaited_once_with("42", "still on its way")


    async def test_expired_approvals_of_a_run_are_kept_and_an_owner_message_clears_them(self):
        from coderunner.server.daemon import Daemon
        svc = Svc()
        said = []

        async def remind(conversation, text):
            said.append(text)

        async def check(row, prompt):
            pass
        svc.tracker = Tracker(svc.store, check, remind)
        daemon = Daemon.__new__(Daemon)
        daemon.svc, daemon.config, daemon._locks = svc, svc.config, {}
        svc.config.set("models.chat", "test")

        class Agent:
            async def run(self, ctx, text, images=None):
                ctx.expired.append(expired("Click Pay on shop.example"))
                return "Stopped before paying."
        svc.agent = Agent()
        await daemon.handle_message("app", "pay", "buy it", origin="owner")
        (row,) = svc.tracker.open("app:pay")
        self.assertEqual((row["kind"], row["what"]), ("ask", "Click Pay on shop.example"))
        # A follow-up's own run is not the owner writing.
        svc.agent = type("Quiet", (), {"run": staticmethod(lambda ctx, text, images=None: asyncio.sleep(0, "ok"))})()
        await daemon.handle_message("app", "pay", "check", origin="followup:9")
        self.assertEqual(len(svc.tracker.open("app:pay")), 1)
        await daemon.handle_message("app", "pay", "go ahead", origin="owner")
        self.assertEqual(svc.tracker.open("app:pay"), [])



class TaskRunnerHookTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_talk_reply_ends_reminders_and_deleting_the_thread_ends_its_follow_ups(self):
        from coderunner.server import tasks as tasks_module
        from test_gateway import FakeDaemon
        svc = Svc()

        async def nothing(*args):
            pass
        svc.tracker = Tracker(svc.store, nothing, nothing)
        tasks = tasks_module.Tasks(FakeDaemon(svc), tasks_module.EventBus(svc.store))
        svc.store.execute("INSERT INTO tasks(id, conversation, prompt, status, reply, created, finished) "
                          "VALUES ('t1', 'app:shoes', 'buy', 'done', 'stopped', 1, 2)")
        svc.tracker.ask("app:shoes", [expired("Click Place order")])
        tasks.talked("app:shoes", "Okay.", heard="thanks, that's all")
        self.assertEqual(svc.tracker.open(), [])
        svc.tracker.open_check("app:shoes", "the refund", "", 600)
        self.assertTrue(tasks.delete_conversation("app:shoes"))
        self.assertEqual(svc.store.query("SELECT * FROM follow_ups"), [])

if __name__ == "__main__":
    unittest.main()
