"""Recurring and one-shot tasks the assistant runs on the owner's behalf.

Specs are small and human-readable (case-insensitive):

    every 30m                 fixed interval, minimum 5 minutes
    daily 08:00               every day at a wall-clock time
    daily 09:00,14:00,20:00   several times a day
    weekdays 09:00            Monday to Friday (also with several times)
    weekly mon 09:00          one day a week (also with several times)
    at 2026-12-24 18:00       once, at a local date and time
    in 2h                     once, after a delay

A repeating one can end: "every 10m for 1h", "every 1h until 22:00", "daily 08:00 until 2026-12-30". It is stored
with the date and time it ends, and after its last run it is off, as a one-shot is.

Wall-clock times are resolved in the owner's timezone so they stay put across
DST changes; with several times a day, the next run is the earliest one still
to come. Intervals and delays are elapsed time. Runs are at-most-once: a
schedule is claimed (next_run advanced or, for one-shots, disabled) before it
runs, so a crash or a concurrent tick never repeats it, and runs missed while
the daemon was off collapse into a single catch-up run.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import time
import unicodedata
from datetime import datetime, timedelta, tzinfo
from typing import Awaitable, Callable
from zoneinfo import ZoneInfo

RunTask = Callable[[dict], Awaitable[str]]
Deliver = Callable[[dict, str], Awaitable[None]]

MIN_INTERVAL = 5 * 60
MAX_DURATION = 3650 * 86400
MAX_TIMES = 24              # times in one day's list
USAGE = ("use one of: every 30m | daily 08:00 | daily 09:00,14:00,20:00 | weekdays 09:00 | weekly mon 09:00 | "
         "at 2026-12-24 18:00 | in 2h; a repeating one can end: every 10m for 1h | every 1h until 22:00 | "
         "daily 08:00 until 2026-12-30")

_UNITS = {"m": 60, "h": 3600, "d": 86400}
_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_CLOCK = re.compile(r"(?:at )?(\d{1,2}):(\d{2})")
_LENGTH = r"(\d{1,9}) ?(m|mins?|minutes?|h|hrs?|hours?|d|days?)"
_DURATION = re.compile(rf"(every|in) {_LENGTH}")
_DAILY = re.compile(r"(daily|weekdays) (.+)")
_WEEKLY = re.compile(r"weekly ([a-z]+) (.+)")
_AT = re.compile(r"at (\d{4})-(\d{1,2})-(\d{1,2})[ t](\d{1,2}):(\d{2})")
_ENDING = re.compile(r"(.+?),? (for|until) (.+)")
_FOR = re.compile(_LENGTH)
_UNTIL = re.compile(r"(?:(\d{4})-(\d{1,2})-(\d{1,2}))?(?:(?:^|[ t])(\d{1,2}):(\d{2}))?")


def _clock(hour: str, minute: str) -> tuple[int, int]:
    h, m = int(hour), int(minute)
    if h > 23 or m > 59:
        raise ValueError(f"invalid time {hour}:{minute}; use 24-hour HH:MM")
    return h, m


def _times(text: str, spec: str) -> tuple[tuple[int, int], ...]:
    """'09:00', '09:00,14:00, 20:00' or '09:00, 14:00 and 20:00': the day's times, in order, each once."""
    times = set()
    for part in re.split(r"\s*,\s*|\s+and\s+", text.strip()):
        m = _CLOCK.fullmatch(part)
        if not m:
            raise ValueError(f"unrecognised schedule {spec!r}; {USAGE}")
        times.add(_clock(m[1], m[2]))
    if len(times) > MAX_TIMES:
        raise ValueError(f"{spec!r} has too many times; at most {MAX_TIMES} a day")
    return tuple(sorted(times))


def _weekday(word: str) -> int:
    for index, name in enumerate(_DAYS):
        if len(word) >= 3 and name.startswith(word):
            return index
    raise ValueError(f"unknown weekday {word!r}; use mon, tue, wed, thu, fri, sat or sun")


def _split(spec: str) -> tuple[str, str, str]:
    """The rule, and how it ends: 'every 10m for 1h' is ('every 10m', 'for', '1h'), 'every 10m' has no end."""
    text = " ".join(str(spec or "").lower().split())
    m = _ENDING.fullmatch(text)
    return (m[1], m[2], m[3]) if m else (text, "", "")


def _ends(spec: str, now: datetime) -> datetime | None:
    """When a repeating spec ends, in now's timezone; None if it has no end. A length counts from now, a time of
    day is the next one, and a date without a time is that whole day."""
    rule, word, end = _split(spec)
    if not word:
        return None
    if rule.startswith(("in ", "at ")):
        raise ValueError(f"{spec!r} runs once, so it cannot end later; {USAGE}")
    if word == "for" and (m := _FOR.fullmatch(end)):
        seconds = int(m[1]) * _UNITS[m[2][0]]
        if not 0 < seconds <= MAX_DURATION:
            raise ValueError(f"{spec!r} needs a length from 1m to 3650d")
        # Up to the next whole minute, as it is stored: rounding down would lose the last run.
        return datetime.fromtimestamp(-(-(now.timestamp() + seconds) // 60) * 60, now.tzinfo)
    if word == "until" and (m := _UNTIL.fullmatch(end)):
        clock = _clock(m[4], m[5]) if m[4] else (23, 59)
        try:
            day = datetime(int(m[1]), int(m[2]), int(m[3])) if m[1] else datetime(now.year, now.month, now.day)
        except ValueError as exc:
            raise ValueError(f"invalid date in {spec!r}: {exc}") from None
        # fold=1 is the second of a repeated time: an hour's checks begun before the clocks go back are all made.
        at = day.replace(hour=clock[0], minute=clock[1], tzinfo=now.tzinfo, fold=1)
        if not m[1] and at.timestamp() <= now.timestamp():
            at += timedelta(days=1)
        return at
    raise ValueError(f"unrecognised end in {spec!r}; {USAGE}")


def _parse(spec: str) -> tuple:
    text = _split(spec)[0]
    if m := _DURATION.fullmatch(text):
        seconds = int(m[2]) * _UNITS[m[3][0]]
        if m[1] == "every" and seconds < MIN_INTERVAL:
            raise ValueError(f"{spec!r} is too frequent; the shortest interval is every 5m")
        if seconds <= 0:
            raise ValueError(f"{spec!r} needs a positive delay")
        if seconds > MAX_DURATION:
            raise ValueError(f"{spec!r} is too far out; the longest is 3650d")
        return m[1], seconds
    if m := _DAILY.fullmatch(text):
        return m[1], _times(m[2], spec)
    if m := _WEEKLY.fullmatch(text):
        return "weekly", _times(m[2], spec), _weekday(m[1])
    if m := _AT.fullmatch(text):
        try:
            return "at", datetime(*(int(part) for part in m.groups()))
        except ValueError as exc:
            raise ValueError(f"invalid date or time in {spec!r}: {exc}") from None
    raise ValueError(f"unrecognised schedule {spec!r}; {USAGE}")


def parse_spec(spec: str, now: datetime) -> datetime | None:
    """Next run strictly after now, in now's timezone; None for a one-shot in the past or a repeating one that
    has ended."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    rule, end = _parse(spec), _ends(spec, now)
    upcoming = _upcoming(rule, now)
    return None if upcoming and end and upcoming.timestamp() > end.timestamp() else upcoming


def _upcoming(rule: tuple, now: datetime) -> datetime | None:
    tz, after = now.tzinfo, now.timestamp()
    # Compare epoch seconds, never aware datetimes: same-tz comparison ignores
    # fold, which would misorder the repeated hour when DST ends.
    if rule[0] in ("every", "in"):
        return datetime.fromtimestamp(after + rule[1], tz)
    if rule[0] == "at":
        at = rule[1].replace(tzinfo=tz).timestamp()
        return datetime.fromtimestamp(at, tz) if at > after else None
    days = {"daily": range(7), "weekdays": range(5), "weekly": rule[2:]}[rule[0]]
    for offset in range(8):
        day = now.date() + timedelta(days=offset)
        if day.weekday() not in days:
            continue
        # fold=0 picks the first of a repeated time and shifts a skipped one
        # forward by the gap (02:30 on spring-forward day runs at 03:30), which
        # can put it after a later time of the same day: the earliest is taken.
        upcoming = [stamp for hour, minute in rule[1]
                    if (stamp := datetime(day.year, day.month, day.day, hour, minute, tzinfo=tz).timestamp()) > after]
        if upcoming:
            return datetime.fromtimestamp(min(upcoming), tz)
    raise AssertionError("unreachable: every weekly rule matches within 8 days")


def canonical(spec: str, now: datetime) -> str:
    """The spec as stored and shown: 'Daily at 9:00,20:00 and 14:00' is 'daily 09:00, 14:00, 20:00', and 'every 10m
    for 1h' names the date and time it ends. Raises ValueError for a spec that is not understood."""
    rule, end = _parse(spec), _ends(spec, now)
    text = _split(spec)[0] if end else " ".join(str(spec or "").split())
    if rule[0] in ("daily", "weekdays", "weekly"):
        times = ", ".join(f"{hour:02d}:{minute:02d}" for hour, minute in rule[1])
        text = f"weekly {_DAYS[rule[2]][:3]} {times}" if rule[0] == "weekly" else f"{rule[0]} {times}"
    return f"{text} until {end:%Y-%m-%d %H:%M}" if end else text


def first_run(spec: str, now: datetime) -> datetime:
    """The first run of a spec set up now. Raises ValueError when there would be none."""
    if upcoming := parse_spec(spec, now):
        return upcoming
    raise ValueError(f"{spec!r} ends before its first run" if _split(spec)[1] else f"{spec!r} is in the past")


def is_one_shot(spec: str) -> bool:
    return _parse(spec)[0] in ("at", "in")


def _interval(spec: str) -> int | None:
    rule = _parse(spec)
    return rule[1] if rule[0] == "every" else None


def _zone(name: str | None) -> tzinfo:
    if name:
        try:
            return ZoneInfo(name)
        except (KeyError, ValueError, OSError):
            raise ValueError(f"unknown timezone {name!r}; use an IANA name like Europe/Berlin") from None
    env = os.environ.get("TZ", "").lstrip(":")
    if env:
        try:
            return ZoneInfo(env)
        except (KeyError, ValueError, OSError):
            pass
    try:
        with open("/etc/localtime", "rb") as handle:
            return ZoneInfo.from_file(handle, key="localtime")
    except (OSError, ValueError):
        return datetime.now().astimezone().tzinfo  # fixed offset; no DST awareness


class Scheduler:
    @staticmethod
    def checked_reply(row: dict, reply: str, *, incomplete: bool, in_app: bool = False) -> str:
        """Incomplete watches must reach _run as failures, never as new observations."""
        if row.get("on_change") and incomplete:
            detail = "; see the task for details" if in_app else ""
            raise RuntimeError("could not verify the latest observation" + detail)
        return reply

    def __init__(self, store, audit, run_task: RunTask, deliver: Deliver, tz: str | None = None,
                 run_timeout: float | None = 900):
        self.store = store
        self.audit = audit
        self.run_task = run_task
        self.deliver = deliver
        self.tz = _zone(tz)
        self.run_timeout = run_timeout
        self._running: set[int] = set()

    def _now(self, now: datetime | None = None) -> datetime:
        if now is None:
            return datetime.now(self.tz)
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        return now.astimezone(self.tz)

    def canonical(self, spec: str) -> str:
        """The spec as it would be stored if set up now."""
        return canonical(spec, self._now())

    def add(self, name: str, spec: str, prompt: str, channel: str = "", chat_id: str = "", *,
            on_change: bool = False, now: datetime | None = None) -> dict:
        name, prompt = (name or "").strip(), (prompt or "").strip()
        current = self._now(now)
        spec = canonical(spec, current)
        if not name:
            raise ValueError("a schedule needs a name")
        if not prompt:
            raise ValueError("a schedule needs a prompt")
        next_run = first_run(spec, current)
        cursor = self.store.execute(
            "INSERT INTO schedules(name, spec, prompt, channel, chat_id, next_run, last_status, enabled, "
            "on_change, created, run_key) "
            "VALUES (?, ?, ?, ?, ?, ?, '', 1, ?, ?, hex(randomblob(16)))",
            (name, spec, prompt, channel or "", str(chat_id or ""), next_run.timestamp(),
             1 if on_change else 0, current.timestamp()),
        )
        row = self.get(cursor.lastrowid)
        self.audit.write("schedule.add", id=row["id"], name=name, spec=spec, channel=channel,
                         on_change=bool(on_change), next_run=next_run.isoformat())
        return row

    def get(self, id: int) -> dict | None:
        row = self.store.one("SELECT * FROM schedules WHERE id = ?", (id,))
        return {**row, "enabled": bool(row["enabled"]), "on_change": bool(row.get("on_change"))} if row else None

    def list(self) -> list[dict]:
        return [{**row, "enabled": bool(row["enabled"]), "on_change": bool(row.get("on_change"))}
                for row in self.store.query("SELECT * FROM schedules ORDER BY id")]

    def update(self, id: int, *, name: str | None = None, spec: str | None = None, prompt: str | None = None,
               on_change: bool | None = None, now: datetime | None = None) -> dict | None:
        """Change what is given; None leaves it. A new spec counts from now and switches the schedule back on (a
        one-shot that already ran is set again). Returns the schedule as it now is, or None if there is none."""
        row = self.get(id)
        if not row:
            return None
        changes: dict = {}
        if name is not None:
            changes["name"] = name.strip()
            if not changes["name"]:
                raise ValueError("a schedule needs a name")
        if prompt is not None:
            changes["prompt"] = prompt.strip()
            if not changes["prompt"]:
                raise ValueError("a schedule needs a prompt")
        if on_change is not None:
            changes["on_change"] = 1 if on_change else 0
        if spec is not None:
            current = self._now(now)
            spec = canonical(spec, current)
            next_run = first_run(spec, current)
            changes.update(spec=spec, next_run=next_run.timestamp(), enabled=1)
        if not changes:
            return row
        # An edited subject needs a new baseline, even if the first value happens
        # to match. A title or cadence change leaves the observation intact.
        if any(key in changes and changes[key] != row[key] for key in ("prompt", "on_change")):
            changes.update(last_run=None, last_success=None, last_status="", last_reply="", last_digest="",
                           run_key=os.urandom(16).hex())
        columns = ", ".join(f"{column} = ?" for column in changes)     # names from the fixed set above
        self.store.execute(f"UPDATE schedules SET {columns} WHERE id = ?", (*changes.values(), id))
        self.audit.write("schedule.update", id=id, fields=sorted(changes.keys() & {"spec", "name", "prompt", "on_change"}),
                         spec=changes.get("spec", row["spec"]),
                         **({"next_run": datetime.fromtimestamp(changes["next_run"], self.tz).isoformat()}
                            if "next_run" in changes else {}))
        return self.get(id)

    def remove(self, id: int) -> bool:
        removed = self.store.execute("DELETE FROM schedules WHERE id = ?", (id,)).rowcount > 0
        if removed:
            self.audit.write("schedule.remove", id=id)
        return removed

    def set_enabled(self, id: int, enabled: bool, *, now: datetime | None = None) -> bool:
        row = self.get(id)
        if not row:
            return False
        if enabled and not row["enabled"]:
            # Recompute from now so a stale next_run doesn't fire immediately.
            next_run = parse_spec(row["spec"], self._now(now))
            if next_run is None:
                raise ValueError(f"{row['spec']!r} is in the past; add a new schedule instead")
            self.store.execute("UPDATE schedules SET enabled = 1, next_run = ? WHERE id = ?", (next_run.timestamp(), id))
        elif not enabled:
            self.store.execute("UPDATE schedules SET enabled = 0, run_key = hex(randomblob(16)) WHERE id = ?", (id,))
        self.audit.write("schedule.enable" if enabled else "schedule.disable", id=id)
        return True

    async def tick(self, now: datetime | None = None) -> int:
        """Run every due schedule once, sequentially. Returns how many ran."""
        current = self._now(now)
        due = self.store.query(
            "SELECT id FROM schedules WHERE enabled = 1 AND next_run IS NOT NULL AND next_run <= ? "
            "ORDER BY next_run, id",
            (current.timestamp(),),
        )
        ran = 0
        for item in due:
            try:
                row = self._claim(item["id"], current)
                if row is None:
                    continue
                self._running.add(row["id"])
                try:
                    await self._run(row, current.timestamp())
                finally:
                    self._running.discard(row["id"])
                ran += 1
            except Exception as exc:  # bookkeeping failure; keep going with the rest
                self.audit.write("schedule.error", id=item["id"], error=f"{type(exc).__name__}: {exc}")
        return ran

    async def run_forever(self, interval: float = 20) -> None:
        while True:
            try:
                await self.tick()
            except Exception as exc:
                self.audit.write("schedule.error", error=f"{type(exc).__name__}: {exc}")
            await asyncio.sleep(interval)

    def _claim(self, id: int, current: datetime) -> dict | None:
        # No awaits in here: re-check and compare-and-swap happen atomically for
        # this event loop, and the SQL guard covers other processes.
        if id in self._running:
            return None  # still running from an earlier tick
        row = self.get(id)
        now_ts = current.timestamp()
        if not row or not row["enabled"] or row["next_run"] is None or row["next_run"] > now_ts:
            return None
        try:
            one_shot = is_one_shot(row["spec"])
            step = None if one_shot else _interval(row["spec"])
            if one_shot:
                next_run = None
            elif step:
                # Keep the interval's phase; skip (don't replay) missed slots.
                next_run = row["next_run"] + step * (int((now_ts - row["next_run"]) // step) + 1)
                if (end := _ends(row["spec"], current)) and next_run > end.timestamp():
                    next_run = None
            else:
                upcoming = parse_spec(row["spec"], current)
                next_run = upcoming.timestamp() if upcoming else None
        except ValueError as exc:
            self.store.execute("UPDATE schedules SET enabled = 0, last_status = ? WHERE id = ?", (f"error: {exc}", id))
            self.audit.write("schedule.invalid", id=id, spec=row["spec"], error=str(exc))
            return None
        claimed = self.store.execute(
            "UPDATE schedules SET next_run = ?, enabled = ? WHERE id = ? AND enabled = 1 AND next_run = ?",
            (next_run, 0 if next_run is None else 1, id, row["next_run"]),
        ).rowcount
        if not claimed:
            return None
        return {**row, "scheduled_for": row["next_run"], "next_run": next_run, "enabled": next_run is not None}

    @staticmethod
    def _reply_digest(text: str) -> str:
        """Ignore observation timestamps while preserving event times and multilingual replies."""
        norm = unicodedata.normalize("NFC", text).casefold()
        clock = r"\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:am|pm|utc|ist|pst|est))?\b"
        norm = re.sub(r"\b(?:last )?checked (?:at )?" + clock, "", norm)
        # A trailing price observation, e.g. '€329 at 10:00'. Keep 'departure at 10:00'.
        norm = re.sub(r"([₹$€£¥]\s*[\d.,]+ at )" + clock + r"(?=\s*[.!]?\s*$)", r"\1", norm)
        norm = " ".join(norm.replace("**", "").replace("`", "").split())
        # Compare exact, standalone currency values without floating point.
        # Do not collapse symbols into codes, exchange currencies, or remove
        # qualifications such as a billing period or a conditional discount.
        unit = r"(?:usd|gbp|eur|inr|cad|aud|nzd|jpy|chf|[$€£¥₹])"
        value = r"(?:0|[1-9]\d{0,16})(?:\.\d{1,2})?"
        if price := re.fullmatch(rf"({unit})\s*({value})|({value})\s*({unit})", norm):
            whole, _, fraction = (price[2] or price[3]).partition(".")
            norm = f"{price[1] or price[4]} {whole}.{fraction.ljust(2, '0')}"
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]

    async def _run(self, row: dict, started: float) -> None:
        clock, stage = time.monotonic(), "run"
        text = ""
        digest = str(row.get("last_digest") or "")
        saved_reply = str(row.get("last_reply") or "")
        # A complete stored reply can be compared across normalization upgrades.
        if digest and saved_reply and len(saved_reply) < 1200:
            digest = self._reply_digest(saved_reply)
        try:
            text = await asyncio.wait_for(self.run_task(row), self.run_timeout)
            text = "" if text is None else str(text)
            # A check may finish after a pause, edit or removal. SQLite can
            # even reuse a deleted routine's numeric ID for another routine.
            current = self.get(row["id"])
            if not current or current["run_key"] != row["run_key"]:
                return
            if text.strip():
                new_digest = self._reply_digest(text)
                if row.get("on_change") and digest and new_digest == digest:
                    status = "unchanged"
                    self.audit.write("schedule.unchanged", id=row["id"], name=row["name"])
                else:
                    stage = "delivery"
                    await asyncio.wait_for(self.deliver(row, text), self.run_timeout)
                    digest = new_digest
                    saved_reply = text[:1200]
                    status = "changed" if row.get("on_change") else "ok"
            else:
                status = "no_result" if row.get("on_change") else "ok"
        except Exception as exc:
            reason = f"timed out after {self.run_timeout}s" if isinstance(exc, asyncio.TimeoutError) else (
                str(exc) or type(exc).__name__)
            status = f"error: {reason}" if stage == "run" else f"error: delivery failed: {reason}"
        status = status[:500]
        success = started if status in ("unchanged", "changed", "ok") and text.strip() else None
        saved = self.store.execute(
            "UPDATE schedules SET last_run = ?, last_status = ?, last_digest = ?, last_reply = ?, "
            "last_success = COALESCE(?, last_success) WHERE id = ? AND run_key = ?",
            (started, status, digest, saved_reply, success, row["id"], row["run_key"]),
        )
        if not saved.rowcount:
            return
        self.audit.write("schedule.run", id=row["id"], name=row["name"], status=status,
                         seconds=round(time.monotonic() - clock, 3))
