"""Outcomes looked at again after a task answered, and approvals the owner let expire asked about again."""

import asyncio
import unittest

from coderunner.agent import RunContext
from coderunner.server import tracker as module
from coderunner.server.tracker import Tracker, spacing, tracker_tools
from fakes import Svc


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
        self.tracker.ask("app:shoes", ["Click Place order on nike.com\nmore detail"])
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
        self.tracker.ask("app:shoes", ["Click Place order on nike.com"])
        self.tracker.ask("app:other", ["Send the email"])
        self.tracker.answered("app:shoes")
        self.clock.t += module.ASK_SPACING[0]
        await self.tracker.tick()
        self.assertEqual(self.said, [("app:other", 'Still waiting for your OK: Send the email. Reply here ("go '
                                                   'ahead") and I\'ll carry on, or leave it.')])

    async def test_parts_and_bad_durations_open_nothing(self):
        self.assertIn("Error", await self.tool({"what": "x", "check_in": "soon"}, RunContext(conversation="app:x")))
        self.assertIn("Error", await self.tool({"what": "x", "check_in": "1h"}, RunContext(conversation="slice:a-1")))
        self.tracker.ask("slice:a-1", ["Click"])
        self.assertEqual(self.tracker.open(), [])


class DaemonHookTests(unittest.IsolatedAsyncioTestCase):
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
                ctx.expired.append("Click Pay on shop.example")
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


if __name__ == "__main__":
    unittest.main()
