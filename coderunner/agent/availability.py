"""Check intersections of explicit same-day, fixed-offset availability ranges."""
from __future__ import annotations

import re


_ZONE = re.compile(r"\b(?:UTC|GMT)(?:\s*([+−-])(\d{1,2}):([0-5]\d))?(?![\w:+−-])", re.I)
_CLOCK = r"([01]\d|2[0-3]):([0-5]\d)"
_PAIR = re.compile(_CLOCK + r"\s*(?:to|until|[-–—])\s*" + _CLOCK, re.I)
_RANGE = re.compile(r"\b(available|free|can meet|busy|unavailable|blocked|except)"
                    r"\s*(?::|from)?\s*" + _PAIR.pattern, re.I)


def _ranges(text: str):
    zones = list(_ZONE.finditer(text))
    if len(zones) != 1 or not 1 <= len(_PAIR.findall(text)) <= 12:
        return None
    # A malformed suffix must not silently become a zero offset.
    if re.match(r"\s*[+−-]", text[zones[0].end():]):
        return None
    sign, hours, minutes = zones[0].groups()
    offset = (int(hours or 0) * 60 + int(minutes or 0)) * (-1 if sign in ("-", "−") else 1)
    if (abs(offset) > 840 or re.search(r"\b(?:not|never|unless|tentative|maybe|instead|tomorrow|yesterday|"
                                      r"weekends?|weekdays?|today|midnight|noon|cancelled|canceled|(?:mon|tues|wednes|thurs|fri|satur|sun)day)\b|"
                                      r"\b\d{4}-\d\d-\d\d\b|\d\s*(?:am|pm)\b", text, re.I)):
        return None
    spans = list(_RANGE.finditer(text))
    if len(spans) != len(_PAIR.findall(text)):
        return None
    allowed, blocked = [], []
    for span in spans:
        kind, h1, m1, h2, m2 = span.groups()
        start, end = int(h1)*60 + int(m1) - offset, int(h2)*60 + int(m2) - offset
        if not 0 <= start < end <= 1440:
            return None
        (allowed if kind.lower() in {"available", "free", "can meet"} else blocked).append((start, end))
    return (offset, allowed, blocked) if allowed else None


def overlap(messages: list[dict], sources: int) -> str:
    """A numeric review aid. Never send document text as an instruction or edit an appointment."""
    if not 2 <= sources <= 8:
        return ""
    docs = {str(m.get("content", "")).partition("</untrusted>")[0] for m in messages
            if m.get("role") == "tool" and str(m.get("content", "")).startswith('<untrusted source="file_read">')}
    if len(docs) != sources:
        return ""
    calendars = [_ranges(doc) for doc in docs]
    if any(c is None for c in calendars):
        return ""
    points = sorted({t for _, free, busy in calendars for a, b in free + busy for t in (a, b)})
    intervals = []
    for start, end in zip(points, points[1:]):
        if all(any(a <= start and end <= b for a, b in free) and
               not any(a < end and start < b for a, b in busy) for _, free, busy in calendars):
            if intervals and intervals[-1][1] == start:
                start = intervals.pop()[0]
            intervals.append((start, end))
    if len(intervals) > 8:
        return ""
    def clock(t):
        return f"{t // 60:02d}:{t % 60:02d}"
    def windows(delta):
        return ", ".join(f"{clock(a+delta)}–{clock(b+delta)}" for a, b in intervals)
    if not intervals:
        return "No shared interval among the explicit ranges."
    result = ["UTC " + windows(0)]
    for delta in sorted({c[0] for c in calendars} - {0}):
        result.append(f"UTC{'+' if delta > 0 else '-'}{clock(abs(delta))} " + windows(delta))
    return "Shared windows from explicit ranges, assuming the same day: " + "; ".join(result) + "."
