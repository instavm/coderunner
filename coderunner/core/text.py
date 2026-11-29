"""Text that can always be sent: no half of an emoji left on its own.

A page script that cuts text with JavaScript's slice counts UTF-16 units, so it can cut an emoji in two. JSON
carries the half as an escape (\\ud83c), Python decodes it to a lone surrogate, and encoding it as UTF-8 later
fails: a model request with one stopped the whole task. A lone half becomes U+FFFD; whole pairs stay as they are.
"""
from __future__ import annotations

import re
from typing import Any

# A UTF-16 surrogate written as a JSON escape: the only way one reaches Python from a page.
ESCAPED = re.compile(rb"\\u[dD][89abcdefABCDEF]")
_LONE = re.compile(r"[\ud800-\udfff]")


def clean_str(text: str) -> str:
    if text.isascii() or not _LONE.search(text):
        return text
    # A high and low half side by side are one character, decoded whole; a half alone is replaced.
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def clean(value: Any) -> Any:
    """value with every string in it cleaned (dicts, lists and tuples walked); unchanged values are returned as
    they are, so a clean message costs a scan and no copy."""
    if isinstance(value, str):
        return clean_str(value)
    if isinstance(value, dict):
        pairs = [(clean(k), clean(v)) for k, v in value.items()]
        if all(k is a and v is b for (k, v), (a, b) in zip(pairs, value.items())):
            return value
        return dict(pairs)
    if isinstance(value, list):
        items = [clean(v) for v in value]
        return value if all(a is b for a, b in zip(items, value)) else items
    if isinstance(value, tuple):
        items = tuple(clean(v) for v in value)
        return value if all(a is b for a, b in zip(items, value)) else items
    return value


def loads_clean(frame: bytes | str, loads) -> Any:
    """loads(frame), cleaned only when the frame carries an escaped surrogate (screenshots and the rest pass
    straight through)."""
    message = loads(frame)
    raw = frame if isinstance(frame, bytes) else frame.encode("utf-8", "surrogatepass")
    return clean(message) if ESCAPED.search(raw) else message
