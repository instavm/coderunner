"""Readable dates beside raw time values in what a tool returned.

Many apps, exports and web APIs give a time as seconds or milliseconds since 1970. A small model cannot turn
1726692643 into a day, so "the mails from this month" is a guess. The number is kept, as a later call may need it.
"""

from __future__ import annotations

import re
from datetime import datetime

MOST = 400          # values given a date in one result
# A named field with a 10-digit (seconds) or 13-digit (milliseconds) value. The name must say it is a time: other
# long numbers are ids, phone numbers and amounts.
_FIELD = re.compile(
    r"""(?P<name>(?<![A-Za-z0-9_])[A-Za-z_]*(?:time|date|created|updated|modified|sent|received|expir(?:es|y)|due|start|end"""
    r"""|_at|_on|_utc|ts)[A-Za-z_]*)(?P<close>\\?["'])?(?P<gap>\s{0,3}[=:]\s{0,3})(?P<quote>\\?["'])?"""
    r"""(?P<value>[1-4]\d{9}(?:\d{3})?(?:\.\d{1,9})?)(?![\d.]|\w)(?!\s*\()""", re.I)
_WORD_END = re.compile(r"""[\s"'<>()\[\]{}]""")
_NOT_TIME = re.compile(r"(?:id|ids|count|size|bytes|number|no|total|phone|code|zone)$", re.I)


def add(text: str) -> str:
    """The text with a local date after each raw time value. JSON stays JSON."""
    left = [MOST]

    def dated(m: re.Match) -> str:
        whole = m["value"].split(".")[0]
        seconds = int(whole) / (1000 if len(whole) == 13 else 1)
        if not left[0] or _NOT_TIME.search(m["name"]) or not 1e9 <= seconds < 4.2e9:
            return m[0]
        before = _WORD_END.split(m.string[max(0, m.start() - 2000):m.start()])[-1]
        if "?" in before or "/" in before:      # part of a link, which must stay as it is
            return m[0]
        left[0] -= 1
        value = f"{m['value']} ({datetime.fromtimestamp(seconds).astimezone().strftime('%a %Y-%m-%d %H:%M %Z')})"
        # A bare number in JSON becomes a string, so a reader of the result can still parse it.
        if m["close"] == '"' and not m["quote"] and ":" in m["gap"]:
            value = f'"{value}"'
        return m[0][:m.start("value") - m.start()] + value

    return _FIELD.sub(dated, text)
