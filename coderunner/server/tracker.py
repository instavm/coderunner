"""Outcomes the assistant keeps an eye on after a task has answered, so nothing it started is silently dropped.

Two kinds:

- check: something that happens later (a refund lands, a build goes green, a reply arrives, a price drops). The
  agent opens it with follow_up, saying what "done" looks like and when to look. When it is due, a run in the
  same thread looks at the real result, says where it stands, and either closes it (only once it saw it happen)
  or sets the next look. A run that sets none is looked at again later, at twice the last spacing; after
  MAX_CHECKS it stops and says how to pick it up.
- ask: an approval the owner let expire. The task went on without it; the owner is reminded after an hour, six
  hours and a day, then it is let go with a line on how to pick it up. Any message of theirs in the thread ends
  the reminders.

Follow-ups are not the owner's routines (agent/scheduler.py): they end, and nobody manages them by hand.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from typing import Awaitable, Callable

log = logging.getLogger("tracker")

FOLLOWUP = "followup:"          # the origin of a check's run: followup:<id>
TICK = 30.0
MAX_CHECKS = 8
FIRST_SPACING = 3600.0
MIN_SPACING = 5 * 60
MAX_SPACING = 30 * 86400
ASK_SPACING = (3600.0, 6 * 3600.0, 24 * 3600.0)
_DURATION = re.compile(r"(?:in\s+)?(\d{1,6})\s*(m|mins?|minutes?|h|hrs?|hours?|d|days?|w|weeks?)$")
_UNITS = {"m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}

CHECK = ("Follow-up ({n} of {most}): check whether {what}\n\n"
         "It is done when: {done_when}\n"
         "Look at the real result (the page, the build, the file, the inbox), not at what was promised. Then call "
         "follow_up: status done only if you saw it happen; otherwise check_in for the next look (later each time "
         "nothing moves). Tell me in one or two lines where it stands, with the figures.")
ASK = "Still waiting for your OK: {what}. Reply here (\"go ahead\") and I'll carry on, or leave it."
LET_GO = "I've stopped asking about: {what}. Reply \"go ahead\" here any time to pick it up."
GAVE_UP = ("I've stopped checking whether {what} after {n} looks. Ask me to \"check on it again\" here to pick it "
           "up.")


def spacing(text: str) -> float | None:
    """'2h', 'in 30m', '1 day' as seconds, within MIN_SPACING..MAX_SPACING; None if it is not a duration."""
    found = _DURATION.match(str(text or "").strip().lower())
    if not found:
        return None
    return float(min(MAX_SPACING, max(MIN_SPACING, int(found.group(1)) * _UNITS[found.group(2)[0]])))


def followup_id(origin: str) -> int | None:
    origin = str(origin or "")
    return int(origin[len(FOLLOWUP):]) if origin.startswith(FOLLOWUP) and origin[len(FOLLOWUP):].isdigit() else None


class Tracker:
    def __init__(self, store, check: Callable[[dict, str], Awaitable[None]],
                 remind: Callable[[str, str], Awaitable[None]], clock: Callable[[], float] = time.time):
        """check(row, prompt): run a check in the row's thread. remind(conversation, text): tell the owner there."""
        self.store, self._check, self._remind, self.now = store, check, remind, clock
        self.store.execute("""CREATE TABLE IF NOT EXISTS follow_ups (
            id INTEGER PRIMARY KEY, conversation TEXT, kind TEXT, what TEXT, done_when TEXT, due REAL,
            spacing REAL, tries INTEGER DEFAULT 0, status TEXT DEFAULT 'open', created REAL, closed REAL,
            tainted INTEGER DEFAULT 0, owner INTEGER DEFAULT 1)""")
        self._running: set[int] = set()
        self._heard: dict[str, float] = {}      # when the owner last wrote in each thread

    # ---- opening and closing ---------------------------------------------------------------------------------

    def open_check(self, conversation: str, what: str, done_when: str, after: float, *, tainted: bool = False,
                   owner: bool = True) -> int:
        """tainted: opened after reading untrusted content; owner: by the owner (not another person in a chat).
        Its runs start as untrusted as it was opened."""
        now = self.now()
        cur = self.store.execute(
            "INSERT INTO follow_ups(conversation, kind, what, done_when, due, spacing, created, tainted, owner) "
            "VALUES (?, 'check', ?, ?, ?, ?, ?, ?, ?)",
            (conversation, what[:300], done_when[:300], now + after, after, now, int(bool(tainted)), int(bool(owner))))
        return int(cur.lastrowid)

    def reschedule(self, id: int, after: float) -> None:
        self.store.execute("UPDATE follow_ups SET due = ?, spacing = ? WHERE id = ? AND status = 'open'",
                           (self.now() + after, after, id))

    def close(self, id: int, status: str = "done") -> None:
        self.store.execute("UPDATE follow_ups SET status = ?, closed = ? WHERE id = ? AND status = 'open'",
                           (status, self.now(), id))

    def ask(self, conversation: str, expired: list) -> None:
        """Approvals the owner let expire in this thread ({"what", "at"} each): reminded later, together. One that
        expired before the owner last wrote there is theirs already."""
        heard = self._heard.get(conversation, 0.0)
        what = [str(item.get("what") or "").strip().splitlines()[0][:160] for item in expired
                if isinstance(item, dict) and str(item.get("what") or "").strip() and float(item.get("at") or 0) > heard]
        if not what or conversation.startswith("slice:"):
            return
        self._close_asks(conversation)          # the latest ask replaces an older one
        now = self.now()
        self.store.execute(
            "INSERT INTO follow_ups(conversation, kind, what, done_when, due, spacing, created) "
            "VALUES (?, 'ask', ?, '', ?, ?, ?)", (conversation, "; ".join(dict.fromkeys(what))[:400],
                                                 now + ASK_SPACING[0], ASK_SPACING[0], now))

    def answered(self, conversation: str) -> None:
        """The owner wrote in the thread: what was waiting on them there is theirs now, including an approval that
        expired a moment ago in a run that has not ended yet."""
        self._heard[conversation] = time.time()
        self._close_asks(conversation)

    def forget(self, conversation: str) -> None:
        """The thread was deleted: nothing more is checked or said there."""
        self.store.execute("DELETE FROM follow_ups WHERE conversation = ?", (conversation,))

    def _close_asks(self, conversation: str) -> None:
        self.store.execute("UPDATE follow_ups SET status = 'answered', closed = ? WHERE conversation = ? "
                           "AND kind = 'ask' AND status = 'open'", (self.now(), conversation))

    def get(self, id: int) -> dict | None:
        return self.store.one("SELECT * FROM follow_ups WHERE id = ?", (id,))

    def open(self, conversation: str | None = None) -> list[dict]:
        if conversation is None:
            return self.store.query("SELECT * FROM follow_ups WHERE status = 'open' ORDER BY due")
        return self.store.query("SELECT * FROM follow_ups WHERE status = 'open' AND conversation = ? ORDER BY due",
                                (conversation,))

    # ---- when they are due ---------------------------------------------------------------------------------------

    async def tick(self) -> int:
        due = [row for row in self.store.query("SELECT * FROM follow_ups WHERE status = 'open' AND due <= ? "
                                               "ORDER BY due", (self.now(),)) if row["id"] not in self._running]
        for row in due:
            if row["kind"] == "ask":
                await self._ask_again(row)
            else:
                self._start(row)
        return len(due)

    async def _ask_again(self, row: dict) -> None:
        tries = int(row["tries"] or 0) + 1
        last = tries >= len(ASK_SPACING)
        if last:
            self.close(row["id"], "let_go")
        else:
            self.store.execute("UPDATE follow_ups SET tries = ?, due = ?, spacing = ? WHERE id = ?",
                               (tries, self.now() + ASK_SPACING[tries], ASK_SPACING[tries], row["id"]))
        with contextlib.suppress(Exception):
            await self._remind(row["conversation"], (LET_GO if last else ASK).format(what=row["what"]))

    def _start(self, row: dict) -> None:
        tries = int(row["tries"] or 0) + 1
        if tries > MAX_CHECKS:
            self.close(row["id"], "gave_up")
            asyncio.ensure_future(self._remind(row["conversation"], GAVE_UP.format(what=row["what"], n=MAX_CHECKS)))
            return
        # The next look, unless the run sets one: twice the last spacing, so a check that says nothing does not
        # come round as often.
        after = min(MAX_SPACING, max(MIN_SPACING, float(row["spacing"] or FIRST_SPACING) * 2))
        self.store.execute("UPDATE follow_ups SET tries = ?, due = ?, spacing = ? WHERE id = ?",
                           (tries, self.now() + after, after, row["id"]))
        prompt = CHECK.format(n=tries, most=MAX_CHECKS, what=row["what"], done_when=row["done_when"] or "it happened")
        self._running.add(row["id"])

        async def run() -> None:
            try:
                await self._check({**row, "tries": tries}, prompt)
            except Exception:
                log.exception("follow-up %s failed", row["id"])
            finally:
                self._running.discard(row["id"])
        asyncio.ensure_future(run())

    async def run_forever(self, interval: float = TICK) -> None:
        while True:
            try:
                await self.tick()
            except Exception:
                log.exception("follow-up tick failed")
            await asyncio.sleep(interval)


def tracker_tools(svc) -> list:
    from ..agent.tools import STR, Tool, _params

    async def follow_up(args, ctx):
        tracker = getattr(svc, "tracker", None)
        if tracker is None:
            return "Error: follow-ups are not available here."
        status = str(args.get("status") or "").strip().lower()
        current = followup_id(ctx.origin)
        if current is not None:                 # a check's own run: this follow-up
            if status in ("done", "dropped"):
                tracker.close(current, status)
                return "Closed." if status == "done" else "Dropped."
            after = spacing(args.get("check_in"))
            if after is not None:
                tracker.reschedule(current, after)
                return f"Next look in {args['check_in']}."
            return "Kept open; I'll look again later."
        what, done_when = str(args.get("what") or "").strip(), str(args.get("done_when") or "").strip()
        after = spacing(args.get("check_in"))
        if not what or after is None:
            return "Error: give what to check and check_in as a duration (30m, 2h, 1d)."
        if str(ctx.conversation).startswith("slice:"):
            return "Error: a part of a task does not open follow-ups; say it in your answer."
        steered = bool(ctx.tainted or not ctx.origin_is_owner)
        if steered:
            # As a routine: one asked for after reading untrusted content, or by someone else, is the owner's to
            # allow, and its runs stay untrusted.
            from ..safety.policy import Action
            summary = f"Check again in {args['check_in']} whether {what}" + (f" (done when: {done_when})"
                                                                              if done_when else "")
            if not await svc.policy.check(Action("schedule.create", f"in {args['check_in']}", summary,
                                                 {"what": what, "done_when": done_when}, tainted=True),
                                          origin=ctx.origin):
                return "Error: the owner did not approve this follow-up."
        tracker.open_check(ctx.conversation, what, done_when, after, tainted=steered, owner=ctx.origin_is_owner)
        return f"I'll check in {args['check_in']} and tell the owner here. Say so in your answer."

    return [Tool("follow_up", "Keep an eye on an outcome that happens later (a refund, a build, a reply, a delivery, "
                 "a price): what to check, done_when (what you must see), check_in (30m, 2h, 1d). In a follow-up's "
                 "own run: status done once you saw it happen, or check_in for the next look.",
                 _params({"what": STR, "done_when": STR, "check_in": STR,
                          "status": {"type": "string", "enum": ["done", "dropped", "open"]}}), follow_up)]
