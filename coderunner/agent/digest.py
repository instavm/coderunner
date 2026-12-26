"""What a task keeps of a tool result it lets go, and of the pages it has read.

When the conversation fills up, old results are cut (loop._trim). A result cut to nothing lost the prices and
facts it held: on the owner's server a 27B went back to the same product pages again and again (one five times,
another four) for figures it had read. So a cut result keeps its key lines in its place, picked without a model
call: a page's address and title and its lines with prices, ratings, dates, sizes, headings and the request's
own words; other output its first and last lines and those with numbers. The same key lines answer a page the
task opens again while the conversation still holds its reading (Readings); once that reading is cut, the page's
whole text kept from it is given back, once. Neither when the model asks for it fresh or acted on it."""

from __future__ import annotations

import ast
import json
import math
import re
import urllib.parse
from collections import Counter
from typing import Callable

from ..browser.page import CELL_GAP, ELEMENT, cut_address
from ..connectors.redact import LINK_MASK, private_browser_url

PAGE_CHARS = 400            # key lines kept of one page (its address and title come on top)
OUTPUT_CHARS = 400          # of other output (a shell's, a script's)
LINE_CHARS = 160            # one line at most
# Of a list item's link, its whole path when it fits: 3 of 10 result addresses on a captured results page ran
# past 60 characters (up to 75), and cut there mid-path they do not open.
LINK_KEPT = 100
HEADINGS = 3                # headings kept, the first ones: what the page is and its main parts
SHORT_MONEY = 30            # a price line this short takes the line before it (the item it is the price of)
TAG = re.compile(r'^<untrusted source="([\w.-]+)">$')
END = "</untrusted>"
MARK = re.compile(r"^\[(?:page read at|output of) step \d+, (?:cut to its key lines|cut short|let go)\]$")
SHORT_CHARS = 150           # of a digest cut again, when the digests together pass their share
MOST = 3600                 # a result longer than this is never taken for a digest, whatever its second line says
INDEX_CHARS = MOST - OUTPUT_CHARS - 400  # leave space for the source, step, row count and table marker
VALUE_CHARS = 80            # a table's value at most: a city, a date, a street address, never a description
ROW = "#"                   # numbers the rows of a list that has no reference of its own
HEADER = re.compile(r"^(tab|url|title|navigated|note|list|dialog|new_tabs|closed_tabs|picked|tab_note|opened_instead|loaded|changed|matches): ?(.*)$")
CURRENCY = r"(?:rs|inr|usd|eur|gbp|aed|aud|cad|sgd|jpy|cny|chf|dollars?|euros?|rupees?|pounds?)"
MONEY = re.compile(rf"[₹$€£¥]\s?\d|\d\s?[₹$€£¥]|\b{CURRENCY}\b\.?\s?\d|\d[\d,.]*\s?{CURRENCY}\b|\d\s?/-", re.I)
RATING = re.compile(r"\b\d(?:[.,]\d)?\s?(?:/\s?(?:5|10)\b|out of (?:5|10)\b|stars?\b)|\b(?:rated|rating|ratings|"
                    r"reviews?|score)\b\D{0,12}\d|\d[\d,.]*\s?(?:ratings|reviews)\b", re.I)
MONTHS = (r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
          r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
DATE = re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s(?:{MONTHS})\b|\b(?:{MONTHS})\.?\s\d{{1,2}}\b|\b(?:19|20)\d\d-\d\d-\d\d\b|"
                  r"\b\d{1,2}[/.]\d{1,2}[/.]\d{2,4}\b|\b\d{1,2}:\d\d\b|\b(?:mon|tues?|wed(?:nes)?|thu(?:rs)?|fri|"
                  r"sat(?:ur)?|sun)(?:day)?\b", re.I)
SIZE = re.compile(r"\b\d+(?:[.,]\d+)?\s?(?:kg|g|gm|grams?|lbs?|oz|mg|ml|l|litres?|liters?|gb|tb|mb|mm|cm|km|inch(?:es)?|"
                  r"ft|mah|wh|w|hz|mp|nights?|days?|hours?|hrs?|mins?|minutes?|sq\.?\s?ft|bhk)\b", re.I)
DIGIT = re.compile(r"\d")
JUNK = re.compile(r"^(?:\[(?:menu|footer)\b|…|\.\.\.)")
STOP = frozenset("a an and are as at be by can for from get how i in is it me my of on or show tell that the this "
                 "to was what when where which who why will with you your find give list best".split())
# Parameters that only say where a click came from: dropped from a page's address, so the same page opened from
# two links is one page (the lists of browsers' clean-link features; no site's own parameters).
TRACKING = re.compile(r"^(?:utm_\w+|gclid|gclsrc|dclid|fbclid|msclkid|yclid|twclid|igshid|srsltid|mc_cid|mc_eid|_ga|"
                      r"_gl|_hsenc|_hsmi|ref|ref_|ref_src|referrer|spm|trk|si|cmpid)$", re.I)
LONG_VALUE = 40             # as tools._short_address cuts a page's address, so both sides compare alike


def request_words(text: str) -> frozenset[str]:
    """The words of a request that a line about it would carry: names, models, places, not filler."""
    return frozenset(w for w in re.findall(r"[^\W_]+", (text or "").lower()) if len(w) >= 3 and w not in STOP)


def match_weights(blocks: list[str], words: frozenset[str]) -> list[float]:
    """Give specific matches more weight than field names repeated in most results."""
    hits = [request_words(block) & words for block in blocks]
    frequency = Counter(word for group in hits for word in group)
    return [sum(1 / frequency[word] for word in sorted(group)) for group in hits]


def normal_url(url: str) -> str:
    """A page's address as one key: no fragment, no tracking parameters, no "www.", no trailing slash, the
    parameters in order and long values cut as the page header cuts them."""
    url = str(url or "").strip()
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return url
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return url.split("#")[0].rstrip("/")
    host = parts.netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    query = []
    for piece in parts.query.split("&"):
        if not piece:
            continue
        name, sep, value = piece.partition("=")
        if TRACKING.match(name):
            continue
        value = value.rstrip("…")[:LONG_VALUE]
        query.append(f"{name}={value}" if sep else name)
    return urllib.parse.urlunsplit(("https" if parts.scheme == "https" else "http", host,
                                    parts.path.rstrip("/"), "&".join(sorted(query)), ""))


def is_cut(text: str) -> bool:
    """A result already cut to its key lines (or to nothing, as before digests)."""
    if not isinstance(text, str) or len(text) > MOST:
        return False
    if text.endswith("take a new snapshot if you need it]\n" + END):
        return True
    lines = text.split("\n", 2)
    return any(MARK.match(line) for line in lines[:2])


def _clean(line: str) -> str:
    """A page line without its element number (stale once the page has moved on) or its role word."""
    line = " ".join(line.split())
    match = ELEMENT.match(line)
    if match:
        name = ""
        if match.group(3):
            try:
                name = str(json.loads(match.group(3)))
            except ValueError:
                name = match.group(3).strip('"')
        line = (name + line[match.end():]).strip()
    elif line.startswith("- ") or line.startswith("* "):
        line = line[2:]
    return line


def _shorten(line: str) -> str:
    if len(line) <= LINE_CHARS:
        return line
    if " -> " in line:                       # a list item's link is what opens it again
        text, link = line.rsplit(" -> ", 1)
        link = cut_address(link, LINK_KEPT)
        return text[:max(40, LINE_CHARS - len(link) - 5)].rstrip() + "… -> " + link
    return line[:LINE_CHARS - 1].rstrip() + "…"


def _score(line: str, words: frozenset[str], page: bool) -> int:
    score = 3 * bool(MONEY.search(line)) + 2 * bool(RATING.search(line)) + 2 * bool(DATE.search(line))
    score += bool(SIZE.search(line))
    if words:
        score += min(3, len(words & set(re.findall(r"[^\W_]+", line.lower()))))
    if not page and not score and DIGIT.search(line):
        score = 1
    return score


def _pick(lines: list[str], words: frozenset[str], page: bool, limit: int, keep: set[int]) -> list[str]:
    """The highest scoring lines within `limit` characters, without repeats, in the order the page has them;
    the lines in `keep` first."""
    cleaned: list[tuple[int, str, int]] = []
    headings = 0
    previous = ""
    heads: dict[int, tuple[int, str]] = {}  # a table row's index: its table's first row (index, line)
    table: tuple[int, str, int] | None = None   # the table being read: its first row's index and line, its width
    for index, raw in enumerate(lines):
        line = _clean(raw) if page else " ".join(raw.split())
        if not line or JUNK.match(line) or not re.search(r"[^\W_]", line):
            continue
        if page and CELL_GAP in line and not ELEMENT.match(raw.strip()):     # a link named "Title | Site" is no row
            width = line.count(CELL_GAP)
            if table and table[2] == width:
                heads[index] = table[:2]
            else:
                table = (index, _shorten(line), width)
        else:
            table = None
        score = _score(line, words, page)
        if page and line.startswith("#"):
            if headings < HEADINGS:
                score += 2 if headings == 0 else 1
            headings += 1
        named = len(re.findall(r"[^\W\d_]{2,}", line)) >= 2
        bare = not re.search(r"[^\W\d_]", re.sub(rf"\b{CURRENCY}\b", "", line, flags=re.I))
        if page and score and MONEY.search(line) and len(line) < SHORT_MONEY and bare and previous:
            shown = f"{previous[:80]} — {line}"
        else:
            shown = line
        if index in keep:
            score += 100
        if score:
            cleaned.append((score, _shorten(shown), index))
        if line.startswith("#") or table:
            previous = ""                       # a price under a heading is the heading's, which is kept
        elif named:
            previous = line
    chosen, seen, used = [], set(), 0

    def key(text: str) -> str:
        return re.sub(r"[\W_]+", " ", text.lower()).strip()

    for _, line, index in sorted(cleaned, key=lambda item: (-item[0], item[2])):
        if key(line) in seen:
            continue
        # A table row comes with its table's first row (its column names), or not at all.
        head = heads.get(index)
        extra = [head] if head and key(head[1]) not in seen else []
        if used + sum(len(text) + 1 for _, text in extra + [(index, line)]) > limit:
            continue
        for at, text in extra + [(index, line)]:
            seen.add(key(text))
            chosen.append((at, text))
            used += len(text) + 1
    return [line for _, line in sorted(chosen)]


_OUTCOMES = {"status", "state", "success", "ok", "completed", "pending"}
_ALERTS = {"notifications", "error", "errors", "warning", "warnings"}


def _field_role(key: str) -> str:
    """Compare record fields across naming conventions without renaming the stored keys."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key).lower()


def _reference(role: str) -> bool:
    return role == "id" or role.endswith("_id")


def indexed_field(value: dict) -> str | None:
    """Recognize an offset page whose records are keyed by consecutive absolute positions."""
    if len(value) != 3 or not {"range", "total"} <= value.keys():
        return None
    key, = value.keys() - {"range", "total"}
    span, total, items = value["range"], value["total"], value[key]
    if (key.lower() in _ALERTS or key == "metadata" or not isinstance(items, dict)
            or not isinstance(span, list) or len(span) != 2 or not all(type(n) is int for n in (*span, total))
            or not 0 <= span[0] < span[1] <= total or len(items) != span[1] - span[0]
            or any(k != str(span[0] + i) for i, k in enumerate(items))):
        return None
    return key


def _record_json(obj) -> str:
    # Decoding JSON can reintroduce an escaped closing trust boundary.
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _printed_record(text: str) -> dict | None:
    """The fields of one record a tool printed as Python does, Invoice(id='7', total=20.5): plain values only."""
    if not re.match(r"[A-Za-z_]\w{0,60}\([A-Za-z_]\w{0,60}=", text):
        return None
    try:
        call = ast.parse(text, mode="eval").body
        if not isinstance(call, ast.Call) or call.args or any(k.arg is None for k in call.keywords):
            return None
        return {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return None


def _labelled_rows(rows: list) -> list[dict]:
    """Some tools render each record as one string: labelled lines, or the record as Python prints it."""
    records = []
    for item in rows:
        if not isinstance(item, str) or len(item) > 12000:
            return []
        fields = _printed_record(item.strip())
        if fields is not None:
            if len(fields) < 2 or _ALERTS.intersection(map(_field_role, fields)) or (
                    records and list(fields) != list(records[0])):
                return []
            records.append(fields)
            continue
        fields = {}
        for line in item.strip().splitlines():
            label, sep, value = line.partition(":")
            if not sep or not re.fullmatch(r"[A-Za-z][A-Za-z0-9 _-]{0,47}", label.strip()):
                return []
            key = _field_role(re.sub(r"[ _-]+", "_", label.strip()))
            if key in fields or key in _ALERTS:
                return []
            fields[key] = value.strip()
        # Do not interpret arbitrary notes, nested records or a mix of schemas
        # as one table. The original samples remain inside the untrusted block.
        if len(fields) < 2 or (records and list(fields) != list(records[0])):
            return []
        records.append(fields)
    return records


def _keyed_records(value: dict) -> list[dict]:
    """The records of an object that holds each under its reference: {"a7": {...}, "b2": {...}}, all alike."""
    items = list(value.values())
    if len(items) < 3 or any(_field_role(key) in _ALERTS | _OUTCOMES for key in value):
        return []
    records = items if all(isinstance(v, dict) for v in items) else _labelled_rows(items)
    if not records or any(r.keys() != records[0].keys() for r in records):
        return []
    if not records[0] or _ALERTS.intersection(map(_field_role, records[0])):
        return []
    ids = [key for key in records[0] if _reference(_field_role(key))]
    if any(all(r[key] == name for name, r in zip(value, records)) for key in ids):
        return records
    # With another reference inside, which one names the record is not known.
    return [] if ids else [{"id": key, **record} for key, record in zip(value, records)]


def _identified_rows(items: list) -> list[dict]:
    """Keep labelled values together only when each record has an unambiguous reference."""
    records = _labelled_rows(items)
    if not records:
        return []
    # A reference some records leave empty (the message a mail answers) is not what names the record.
    keys = [key for key in records[0] if _reference(key) and all(r[key] is not None for r in records)]
    if len(keys) != 1:
        return []
    key = keys[0]
    if any(type(record[key]) not in (int, str) for record in records):
        return []
    ids = {record[key] for record in records}
    if len(ids) != len(records) or not all(0 < len(str(value)) <= 64 for value in ids):
        return []
    return records


def _comparison_columns(rows: list[dict], common: set[str], labels: list[str], words: frozenset[str]) -> list[str]:
    """Keep short requested fields and their grouping values without losing a row's status."""
    if not words:
        return []
    keys = set().union(*(row.keys() for row in rows))
    # Match labels case-insensitively while preserving the original JSON keys.
    context = _OUTCOMES | {"unit", "units", "currency", "currency_code", "currencycode"}
    qualifiers = {key for key in keys if key.lower() in context}
    if any(key.lower() in _ALERTS for key in keys) or not qualifiers <= common:
        return []

    def scalar(value):
        return (type(value) in (int, bool) or isinstance(value, float) and math.isfinite(value)
                or isinstance(value, str) and 0 < len(value) <= 48)

    fields = set()
    terms = words | {w[:-1] for w in words if len(w) > 3 and w.endswith("s")}
    for key in common.difference(labels):
        tokens = request_words(_field_role(key))
        if not tokens or not all(scalar(row[key]) for row in rows):
            continue
        if tokens <= terms or any(isinstance(r[key], str) and r[key].lower() in words for r in rows):
            fields.add(key)
    if not fields or not all(scalar(r[k]) for k in qualifiers for r in rows):
        return []
    return sorted(fields | qualifiers)


def _same_everywhere(rows: list[dict]) -> dict:
    """The short values every record of a page shares, worth saying once and not in every row."""
    return {k: v for k, v in rows[0].items() if type(v) in (str, int, float, bool) and v != ""
            and len(str(v)) <= 48 and all(k in r and type(r[k]) is type(v) and r[k] == v for r in rows)}


def _short_columns(rows: list[dict], common: set[str], used: list[str], words: frozenset[str]) -> list[str]:
    """The other fields whose values are all short: those the request names or gives a value of, then the smallest
    first. None when a warning or a status that does not fit would be left out of sight beside them."""
    if any(key.lower() in _ALERTS for row in rows for key in row):
        return []

    def short(value):
        return (value is None or type(value) in (int, bool) or isinstance(value, float) and math.isfinite(value)
                or isinstance(value, str) and len(value) <= VALUE_CHARS)

    fields = {k for k in common.difference(used) if all(short(r[k]) for r in rows)
              and any(r[k] not in (None, "") for r in rows)}
    context = _OUTCOMES | {"unit", "units", "currency", "currency_code", "currencycode"}
    needed = {k for row in rows for k in row if k.lower() in context} - set(used)
    if not needed <= fields:
        return []
    fields -= _same_everywhere(rows).keys() - needed
    size = {k: sum(len(_record_json(r[k])) for r in rows) for k in fields}

    def asked(key):
        return bool(request_words(_field_role(key).replace("_", " ")) & words) or any(
            (said := request_words(str(r[key]))) and said <= words for r in rows)

    return sorted(needed) + sorted(fields - needed, key=lambda k: (not asked(k), size[k], k))


def _numbered(rows: list[dict]) -> list[dict]:
    return [{ROW: n, **r} for n, r in enumerate(rows, 1)]


def _record_index(rows: list, budget: int, words: frozenset[str] = frozenset()) -> str:
    """Every record of a page in one table: its reference and name, then as many of its short fields as fit, those
    asked for first. Which one matters next isn't known at trim time. Empty when not every record fits."""
    if budget < 60 or not 3 <= len(rows) <= 64:
        return ""
    if isinstance(rows[0], str):
        rows = _labelled_rows(rows)
    if not rows or not all(isinstance(r, dict) for r in rows):
        return ""
    common = set(rows[0]).intersection(*(r.keys() for r in rows[1:]))
    # Recognize column roles across naming conventions, but keep each
    # original key for lookup and output. Never merge aliases or mistake
    # an ordinary word ending in "id" for a reference.
    fields = {_field_role(k): k for k in common}
    if len(fields) != len(common):
        return ""
    ids = [k for name, k in fields.items() if name.endswith("_id") and all(r[k] is not None for r in rows)]
    key = fields.get("id") or (ids[0] if len(ids) == 1 else None)
    labels = ("name", "display_name", "full_name", "title", "label", "subject")
    label = next((fields[k] for k in labels if k in fields), None)
    names = [label] if label else [fields[k] for k in ("first_name", "last_name") if k in fields]
    if key:
        if any(type(r[key]) not in (int, str) or r[key] == ""
               or not all(isinstance(r[k], str) for k in names) for r in rows):
            return ""
    elif "path" in common and all(isinstance(r["path"], str) and r["path"].strip() for r in rows):
        # A basename alone can point to several different files. Keep exact
        # paths as a complete table or leave the index out altogether.
        key, names = "path", []
    elif ROW in common:         # a table written here, or a part of one
        key = ROW
        if any(type(r[key]) is not int for r in rows):
            return ""
    elif not any(_reference(_field_role(k)) or k == "path" for r in rows for k in r) and all(
            isinstance(r[k], str) for k in names for r in rows):
        key, rows = ROW, _numbered(rows)
        common = common | {ROW}
    else:
        return ""
    if len({r[key] for r in rows}) != len(rows):
        return ""
    columns = [key, *names]

    def table(fields):
        return "Index: " + _record_json([fields, *[[r[k] for k in fields] for r in rows]])

    base = table(columns)
    if len(base) > budget:
        return ""
    extra = _comparison_columns(rows, common, columns, words)
    if extra and len(table(columns + extra)) > budget:
        extra = []
    others = [k for k in _short_columns(rows, common, columns, words) if k not in extra]
    needed = [k for k in others if k.lower() in _OUTCOMES or k.lower().startswith(("unit", "currency"))]
    if len(table(columns + extra + needed)) <= budget:
        extra += needed
        for k in others[len(needed):]:
            if len(table(columns + sorted([*extra, k]))) <= budget:
                extra.append(k)
    # References alone say nothing about the records.
    return table(columns + sorted(extra)) if extra or names or key == "path" else ""


def _page_position(envelope, value, recut: bool) -> str:
    if not isinstance(envelope, dict):
        return ""
    page = envelope.get("pagination", envelope)
    if not isinstance(page, dict):
        return ""
    state = {}
    for key in ("first_unseen_offset", "next_offset", "next_cursor", "next_page_token"):
        if type(page.get(key)) in (int, str) and page[key] != "":
            state[key] = page[key]
            break
    # The page's own next offset may point into an already read range.
    # Keep the first gap and its uncertainty even through a second trim.
    if state and page.get("total_unknown") is True:
        state["total_unknown"] = True
    cursor = state.copy()
    if cursor and (page if recut else envelope).get("changes_beyond_visible_rows") is True:
        state["changes_beyond_visible_rows"] = True
        if len(_record_json(state)) <= 110:
            cursor = state.copy()
    if type(page.get("omitted_files")) is int and page["omitted_files"] > 0:
        state["omitted_files"] = page["omitted_files"]
    if page.get("snippets_omitted") is True:
        state["snippets_omitted"] = True
    if not recut or not state:
        for key in ("distinct_pages", "all_offsets_returned", "has_more"):
            if type(page.get(key)) in (int, bool):
                state[key] = page[key]
        metadata = page if recut or isinstance(value, list) else value.get("metadata") if isinstance(value, dict) else None
        if isinstance(metadata, dict):
            ranges = [v for k, v in metadata.items() if k == "range" or k.endswith("_range")]
            if len(ranges) == 1 and isinstance(ranges[0], list) and len(ranges[0]) == 2:
                if all(type(n) is int for n in ranges[0]):
                    state["range"] = ranges[0]
    text = _record_json(state)
    if len(text) > 110 and cursor:
        # Optional coverage details must not evict a usable continuation.
        text = _record_json(cursor)
    return "Pagination: " + text if state and len(text) <= 110 else ""


def _index_rows(line: str) -> list[dict]:
    """The records of a table written here, to choose from again on a second trim."""
    if len(line) > INDEX_CHARS:
        return []
    try:
        columns, *data = json.loads(line.removeprefix("Index: "))
        if not isinstance(columns, list) or not all(isinstance(k, str) for k in columns):
            return []
        rows = [dict(zip(columns, values, strict=True)) for values in data]
    except (ValueError, TypeError, RecursionError):
        return []
    # Only use complete tables in the format we write. Re-encoding also
    # checks unique identifiers, column names, value types and tag escaping.
    if _record_index(rows, len(line), request_words(" ".join(columns))) != line:
        return []
    return rows


def _index_matches(line: str, words: frozenset[str]) -> list[dict]:
    """Recover a newly relevant ID before dropping an index on a second trim."""
    return [row for row in _index_rows(line) if any(request_words(str(v)) & words for v in row.values())]


def index_excerpt(block: str, words: frozenset[str]) -> str:
    """Keep the page position and complete index in preference to unrelated sample rows."""
    if "\nIndex: [[" not in block or not is_cut(block):
        return block
    lines = block.split("\n")
    if not TAG.match(lines[0]) or lines[-1] != END:
        return block
    return "\n".join(line for line in lines if not line.startswith("Rows: all ")
                     and (not line.startswith(("{", '"')) or request_words(line) & words))


_BASELINE = "Baseline only. Earlier state unknown."
_CHANGED = "New or changed: "
_COUNTS = re.compile(r"New or changed: ([0-9]{1,3})\. Previous rows not returned: ([0-9]{1,3})\.")


_ROWS = re.compile(r"Rows: (?:all|[0-9]{1,3} of) ([0-9]{1,3})[.,]")


def _rows_note(shown: int, total: int, brief: bool, left_out: list[str] | None = None,
               same: dict | None = None) -> str:
    """What a shortened list no longer shows. A model that read a page of ten contacts and was left with two of
    them, unsaid, told its owner that nobody lived in the city the other eight lived in."""
    if shown < total:
        return f"Rows: {shown} of {total}." + ("" if brief else (
            " The others are left out: read them again before saying something is not there."))
    note = f"Rows: all {total}, short fields only."
    for text in ("Same in all: " + _record_json(same) if same else "", "Left out: " + _record_json(left_out) if left_out else ""):
        note += f" {text}." if text and len(text) <= 140 else ""
    return note


def _single_result(envelope: dict) -> bool:
    """Only ignore transport metadata, never a status or warning beside the result."""
    extra = envelope.keys() - {"result", "clock"}
    return not extra or (
        extra == {"unchanged_since_previous_read", "repeat_count"}
        and envelope["unchanged_since_previous_read"] is True
        and type(envelope["repeat_count"]) is int and envelope["repeat_count"] > 0
    )


def _record_lines(body: list[str], words: frozenset[str], limit: int, *, recut: bool = False,
                  index_chars: int = 0) -> list[str]:
    """Keep a page's cursor and relevant records when a tool returned one long JSON line."""
    lines = []
    changed = set()
    total = 0
    try:
        if recut and body:
            # A digest is a sample. Keep the original counts, even when only
            # some changed rows survived the first cut.
            counts = _COUNTS.fullmatch(body[0])
            if body[0] == _BASELINE or counts:
                if counts and max(map(int, counts.groups())) > 512:
                    return []
                lines.append(body[0])
                body = body[1:]
            page = {}
            if body and body[0].startswith("Pagination: "):
                page = json.loads(body[0].removeprefix("Pagination: "))
                body = body[1:]
            if body and (counted := _ROWS.match(body[0])):
                total = int(counted[1])
                body = body[1:]
            index = body[0] if body and body[0].startswith("Index: [[") else ""
            rows = []
            for line in (body[1:] if index else body):
                if line.startswith(_CHANGED):
                    if not counts or len(changed) >= int(counts[1]):
                        return []
                    changed.add(len(rows) + 1)
                    line = line.removeprefix(_CHANGED)
                rows.append(json.loads(line))
            if index:
                for item in _index_rows(index):
                    key = next(iter(item))
                    if not any(isinstance(r, dict) and r.get(key) == item[key] for r in rows):
                        rows.append(item)
            envelope = {"pagination": page, "result": rows}
        elif len(body) == 1 and body[0].startswith(("{", "[")) and len(body[0]) <= 128_000:
            envelope = json.loads(body[0])
        else:
            return []
    except (ValueError, RecursionError):
        return []
    if isinstance(envelope, dict) and any(key.lower() in _ALERTS for key in envelope):
        return []
    value = envelope.get("result", envelope) if isinstance(envelope, dict) else envelope
    if isinstance(value, str):
        # A detail view may return a single labelled record rather than
        # a page. Do not discard a warning or a status outside that record.
        if not _single_result(envelope):
            return []
        rows = _identified_rows([value])
    elif isinstance(value, dict):
        if field := indexed_field(value):
            # The range describes the rows. It isn't the list of records.
            items = list(value[field].values())
            rows = _identified_rows(items) or [
                {key: item} if not isinstance(item, dict) else item for key, item in value[field].items()]
        elif keyed := _keyed_records(value):
            rows = keyed
        else:
            lists = [v for v in value.values() if isinstance(v, list)]
            if any(key.lower() in _ALERTS for key in value):
                return []
            if not lists and all(not isinstance(v, dict) for v in value.values()):
                # A single receipt can put a long description before the ID and
                # outcome. Never drop a conflicting outer status or warning.
                if value is not envelope and not _single_result(envelope):
                    return []
                if not any(role in _OUTCOMES or _reference(role) for role in map(_field_role, value)):
                    return []
                rows = [value]
            elif len(lists) == 1:
                rows = lists[0]
            else:
                return []
    else:
        rows = value
    if not isinstance(rows, list) or not 0 < len(rows) <= 512:
        return []

    if isinstance(rows[0], str) and any(isinstance(r, str) and len(r) >= limit for r in rows):
        # An excerpt around a match can lose the identifier at the start
        # or the outcome at the end. Rank whole fields just as for JSON.
        rows = _identified_rows(rows) or rows

    comparison = envelope.get("compared_with_previous_read") if isinstance(envelope, dict) else None
    if isinstance(comparison, dict):
        count = comparison.get("new_or_changed_count")
        missing = comparison.get("previous_rows_not_returned")
        positions = comparison.get("new_or_changed_row_numbers")
        if comparison.get("baseline") is True:
            lines.append(_BASELINE)
        elif (type(count) is int and 0 <= count <= len(rows) and type(missing) is int and 0 <= missing <= 512
              and isinstance(positions, list) and len(positions) == min(count, 32)
              and all(type(n) is int and 1 <= n <= len(rows) for n in positions)
              and len(set(positions)) == len(positions)):
            changed = set(positions)
            lines.append(f"New or changed: {count}. Previous rows not returned: {missing}.")
        else:
            return []
    cursor = _page_position(envelope, value, recut)
    if cursor:
        lines.append(cursor)
    remaining = limit - sum(len(s) + 1 for s in lines)
    if remaining < 0:
        return []
    candidates = []
    for i, row in enumerate(rows):
        if not isinstance(row, (dict, str)):
            continue
        prefix = _CHANGED if i + 1 in changed else ""
        space = remaining - len(prefix)
        if isinstance(row, dict):
            # Prefer stable identifiers and fields matching the request. Keep
            # whole scalar values only, never a partial number or identifier.
            roles = {key: _field_role(key) for key in row}
            if len(set(roles.values())) != len(roles) or _ALERTS.intersection(roles.values()):
                continue
            fields = [(k, v) for k, v in row.items() if type(v) in (str, int, float, bool)]

            def priority(item):
                k, v = item
                role = roles[k]
                return (role in _OUTCOMES, _reference(role), role == "path", len(request_words(str(v)) & words),
                        len(request_words(role) & words), role in ("name", "title", "label"))

            kept = {}
            ranked_fields = sorted(fields, key=priority, reverse=True)
            for k, v in ranked_fields:
                if len(_record_json({**kept, k: v})) <= min(LINE_CHARS, space - 1):
                    kept[k] = v
            # A single lookup has no other rows competing for the remaining
            # space. Keep additional whole fields without displacing the
            # reference, outcome, or matches selected in the first pass.
            if len(rows) == 1 and space - 1 > LINE_CHARS:
                for k, v in ranked_fields:
                    if k not in kept and len(_record_json({**kept, k: v})) < space:
                        kept[k] = v
            # Keep the reference with its outcome even after a second cut.
            ids = [k for k, v in fields if _reference(roles[k])]
            if len(ids) == 1 and ids[0] not in kept:
                continue
            if not kept or any(role in _OUTCOMES and k not in kept for k, role in roles.items()):
                continue
            row = kept
        line = _record_json(row)
        if isinstance(row, str) and len(line) + 1 > space:
            # Excerpt prose at a matching word. Never shorten a structured identifier.
            hit = next((m for m in re.finditer(r"[^\W_]+", row) if m[0].lower() in words), None)
            if not hit:
                continue
            start = max(0, hit.start() - 32)
            end = start + min(LINE_CHARS, space - 6)
            if end < hit.end():
                continue
            line = _record_json(("…" if start else "") + row[start:end] + ("…" if end < len(row) else ""))
        if len(line) + 1 <= space:
            candidates.append((i, line))
    # Score only the evidence, without generated change labels. Changed
    # rows come first and ties retain their source order.
    weights = match_weights([line for _, line in candidates], words) if words else [0] * len(candidates)
    ranked = [(i + 1 not in changed, -weight, i, line) for (i, line), weight in zip(candidates, weights)]
    chosen = []
    for unchanged, _, i, line in sorted(ranked):
        if not unchanged:
            line = _CHANGED + line
        if len(line) + 1 <= remaining:
            chosen.append((i, line))
            remaining -= len(line) + 1
    total = max(total, len(rows))
    if len(chosen) == total or total == 1:
        return lines + [line for _, line in sorted(chosen)]
    index = _record_index(rows, index_chars, words) if len(rows) == total else ""
    if index:
        columns = json.loads(index.removeprefix("Index: "))[0]
        records = _labelled_rows(rows) if isinstance(rows[0], str) else rows
        same = {k: v for k, v in _same_everywhere(records).items() if k not in columns}
        note = _rows_note(total, total, False, [k for k in records[0] if k not in columns and k not in same], same)
        # A complete table counts itself. What it leaves out is said when there is room for it too.
        lines += [note, index] if len(note) + 1 + len(index) <= index_chars else [index]
        # Beside the table a sample is worth its room only for what was asked, or for what changed.
        chosen = [(i, line) for i, line in chosen
                  if i + 1 in changed or request_words(line) & words and not (
                      line.startswith("{") and json.loads(line).keys() <= set(columns))]
        if columns[0] == ROW and ROW not in records[0]:
            # Its number ties a sample to its row in the table, so a second cut does not count it twice.
            space, numbered = sum(len(line) + 1 for _, line in chosen) + remaining, []
            for i, line in chosen:
                mark = _CHANGED if line.startswith(_CHANGED) else ""
                line = mark + _record_json({ROW: i + 1, **json.loads(line.removeprefix(mark))})
                if len(line) + 1 <= space:
                    numbered.append((i, line))
                    space -= len(line) + 1
            chosen = numbered
    elif chosen or lines:
        # The count takes its room from the least relevant samples, never from the best one.
        def fits(brief):
            return len(_rows_note(len(chosen), total, brief)) < remaining

        brief = recut or limit <= SHORT_CHARS
        while not fits(brief) and len(chosen) > 1:
            remaining += len(chosen.pop()[1]) + 1
        # One long row can fill a second cut. The short count is said all the same.
        if fits(brief) or fits(True) or not changed:
            lines.append(_rows_note(len(chosen), total, not fits(brief) or brief))
    return lines + [line for _, line in sorted(chosen)]


def without_read_notes(text: str) -> str:
    """Keep the original result intact when retiring per-turn reminders."""
    if not text.startswith('<untrusted source="') or "\n</untrusted>\nNote: " not in text:
        return text
    result, _, notes = text.partition("\n</untrusted>\n")
    if (TAG.fullmatch(result.partition("\n")[0]) and all(line.startswith("Note: ") for line in notes.split("\n"))
            and END not in result and END not in notes):
        return result + "\n" + END
    return text


def digest(text: str, step: int, words: frozenset[str] = frozenset(), short: bool = False,
           *, index_chars: int = 0) -> str:
    """A tool result cut to its key lines, marked as such, inside the same untrusted tag as the result was.
    short: fewer of them (a digest cut again, when the digests together pass their share)."""
    text = without_read_notes(text)
    lines = text.split("\n")
    tag = TAG.match(lines[0]) if lines else None
    source = tag.group(1) if tag else ""
    body = [line for line in (lines[1:] if tag else lines) if not MARK.match(line)]
    if tag and body and body[-1].strip() == END:
        body = body[:-1]
    how = "cut short" if short else "cut to its key lines"
    if source.startswith("browser_"):
        headers, rest = browser_headers(body)
        url, title = headers.get("url", ""), headers.get("title", "")
        # Do not promote metadata-looking lines from the page or nested batch steps.
        rest = [line for line in rest if not HEADER.match(line)]
        kept = _pick(rest, words, True, SHORT_CHARS if short else PAGE_CHARS, set())
        if not kept:
            kept = [_shorten(_clean(line)) for line in rest if _clean(line) and not JUNK.match(_clean(line))][:2]
        out = [f"[page read at step {step}, {how}]"]
        out += [f"url: {url}"] if url else []
        out += [f"title: {title[:60 if short else 100]}"] if title else []
        out += kept
    else:
        limit = SHORT_CHARS if short else OUTPUT_CHARS
        # Keep the continuation inside the source wrapper. The ordinary line
        # picker drops ellipses, which would otherwise strand the unseen tail.
        continuation = []
        if tag and body and re.fullmatch(
                r"…\[truncated [0-9]{1,6} characters\. Continue via read_result with cursor=[a-f0-9]{12}\.[0-9]{1,6}\]",
                body[-1]):
            continuation = [body.pop()]
            limit -= len(continuation[0]) + 1
        extra = 0 if short else min(INDEX_CHARS, index_chars, len(text) // 2)
        kept = _record_lines(body, words, limit, recut=short and is_cut(text), index_chars=extra) if tag else []
        if not kept:
            if short and is_cut(text):
                # Never present a truncated table as a complete set of IDs.
                body = [line for line in body if not line.startswith("Index: [[")]
            filled = [i for i, line in enumerate(body) if line.strip()]
            n = 1 if short else 2
            kept = _pick(body, words, False, limit, set(filled[:n] + filled[-n:]))
        out = [f"[output of step {step}, {how}]"] + kept + continuation
    return "\n".join(([lines[0]] if tag else []) + out + ([END] if tag else []))


def cut_level(text: str) -> int:
    """How far a result was cut: 0 not at all, 1 to its key lines, 2 short, 3 to its address (or to nothing,
    as before digests)."""
    if not is_cut(text):
        return 0
    head = text.split("\n", 2)[:2]
    if any(line.endswith(", cut short]") for line in head):
        return 2
    return 1 if any(line.endswith(", cut to its key lines]") for line in head) else 3


def let_go(text: str, step: int) -> str:
    """A short digest let go too, when even those pass their share: its address is what is left."""
    lines = text.split("\n")
    tag = lines[0] if TAG.match(lines[0]) else ""
    url = next((line for line in lines if line.startswith("url: ")), "")
    kind = "page read at" if tag.startswith('<untrusted source="browser_') else "output of"
    return "\n".join(filter(None, [tag, f"[{kind} step {step}, let go]", url, END if tag else ""]))


# ---- pages read in this task -----------------------------------------------

REVISIT = ("You read this page at step {step}; here is what it said (the browser stayed where it was). Open it "
           "with fresh=true if it may have changed or you need to act on it.")
# A page whose reading was cut to its key lines (or let go with a compaction) is given back whole once, from the
# text kept of it: answered with its key lines alone, a model that opened one news release four times had a table
# row's figure without its column and never saw the paragraph under the table, and re-opening it gave the same
# key lines again. Once only, and only while the conversation no longer holds that text, so a model going round
# the same page (one product page five times on the owner's server) costs one page of room, not one per visit.
GIVEN_AGAIN = ("\nNote: this is the page as you read it at step {step}, given again whole from what was kept (the "
               "browser stayed where it was). Open it with fresh=true if it may have changed or you need to act on it.")
KEY_LINES_ONLY = ("\nThese are only its key lines. For a detail they do not show, open it with fresh=true, then "
                  "browser_find searches it and browser_snapshot start=<text> reads on from a line.")
TEXT_PAGES = 30             # pages whose whole text is kept for that, the latest
TEXT_CHARS = 250_000        # and characters of it in all; the oldest go first and are answered with key lines
TIMES_GIVEN = 1             # a reading given back whole at most this many times
ACTIONS = frozenset({"browser_click", "browser_type", "browser_select", "browser_press", "browser_batch",
                     "browser_scroll"})
# Actions that, made in place, may change a site's other pages (a cart); typing and scrolling change only the page.
SITE_CHANGES = frozenset({"browser_click", "browser_select", "browser_press", "browser_batch"})
READS = frozenset({"browser_open", "browser_snapshot", "browser_back"})
ELSEWHERE = frozenset({"browser_task", "browser_handoff"})      # someone else moved the browser on
SNAPSHOT_GAP = 2            # a snapshot of a page read in the step just before is a look again (still loading)


def _cache_address(address: str) -> str:
    # A display abbreviation cannot distinguish two long IDs with a shared prefix.
    if not address or address == LINK_MASK or "…" in address:
        return ""
    query = address.partition("?")[2].partition("#")[0]
    if any(len(piece.partition("=")[2]) > LONG_VALUE for piece in query.split("&")):
        return ""
    return normal_url(address)


def _host(url: str) -> str:
    return urllib.parse.urlsplit(url).netloc if "://" in url else ""


def browser_headers(lines: list[str]) -> tuple[dict[str, str], list[str]]:
    """Only the leading metadata belongs to the browser. A page can print its own url: or tab: lines."""
    start = 1 if lines and TAG.match(lines[0]) else 0
    end = len(lines) - 1 if start and lines[-1] == END else len(lines)
    headers = {}
    while start < end:
        match = HEADER.match(lines[start])
        if not match or match[1] in headers:
            break
        headers[match[1]] = match[2].strip()
        start += 1
    return headers, lines[start:end]


class Readings:
    """The pages one task has read, by address, with the step, key lines and whole text of the latest reading. A
    page the model acted on (typed, clicked, filtered there) is never answered from here: it may have changed. A
    change made in place (one that did not move to another page: a filter, an add-to-cart button) lets go of what
    was read of the same site before it, since its other pages (a cart) may show it."""

    def __init__(self, words: frozenset[str] = frozenset()):
        self.words = words
        self.pages: dict[str, tuple[int, str]] = {}
        self.texts: dict[str, str] = {}     # the whole text of a reading, the oldest first (TEXT_PAGES, TEXT_CHARS)
        self.given: dict[str, int] = {}     # times a reading was given back whole (TIMES_GIVEN)
        self.acted: set[str] = set()
        self.alias: dict[str, str] = {}     # an address asked for and the one it ended at (a redirect)
        self.current = ""
        self.tab_urls: dict[str, str] = {}
        self.displaced: dict[str, str] = {}
        self.snapshot_ready = False
        # How the last call was answered: "" not from here, "short" key lines while its reading is above,
        # "whole" its whole text given back, "key_lines" key lines while its whole text is not above.
        self.answered = ""

    def new_request(self, words: frozenset[str]) -> None:
        """A new owner message may ask for a fresh reading of the same address.
        Keep the current location and pages acted on, but never serve a prior
        turn's snapshot instead of executing the model's next read.
        """
        self.words = words
        self.pages.clear()
        self.texts.clear()
        self.given.clear()
        self.alias.clear()
        self.displaced.clear()
        self.snapshot_ready = False
        self.answered = ""

    def kept(self, name: str, args: dict, step: int, held: Callable[[str], bool] | None = None) -> str:
        """For a call that would read a page this task has read and not acted on since: what it said, or "".
        held(text) says whether the conversation still holds a result that starts with that text unchanged (not
        cut to key lines, not let go); without it the conversation is taken to hold it. While it does, the answer
        is the page's key lines and the step it was read at; once it does not, the page's whole text, once
        (TIMES_GIVEN), then its key lines and how to get a detail."""
        self.answered = ""
        if not isinstance(args, dict) or args.get("fresh") is True:
            return ""
        if name == "browser_find":
            return self._find_displaced(args)
        if name == "browser_open":
            url = _cache_address(str(args.get("url") or ""))
        elif name == "browser_snapshot" and not args.get("start") and not args.get("more"):
            # Only the broker can validate a named tab and switch focus for subsequent calls.
            if "tab" in args or not self.snapshot_ready:
                return ""
            url = self.current
        else:
            return ""
        page = self.alias.get(url, url)
        if not url or url in self.acted or page in self.acted or page not in self.pages:
            return ""
        at, said = self.pages[page]
        if name == "browser_snapshot" and step - at < SNAPSHOT_GAP:
            return ""
        short = REVISIT.format(step=at) + "\n" + said
        text = self.texts.get(page, "")
        if not text or held is None or held(text):
            self.answered = "short"
            return short
        if self.given.get(page, 0) < TIMES_GIVEN:
            self.given[page] = self.given.get(page, 0) + 1
            self.answered = "whole"
            return text + GIVEN_AGAIN.format(step=at)
        self.answered = "key_lines"
        return short + KEY_LINES_ONLY

    def _find_displaced(self, args: dict) -> str:
        """Search text already read in this turn when the tab limit closed its tab."""
        tab, query = args.get("tab"), args.get("text")
        if not isinstance(tab, str) or not isinstance(query, str) or not query.strip():
            return ""
        url = self.displaced.get(tab)
        if not url or url in self.acted or url not in self.texts or url not in self.pages:
            return ""
        # No post-page instructions, controls, or stale refs. Verify the handle
        # too, since a second tab can have the same normalized URL.
        original, end, _ = self.texts[url].partition(END)
        headers, lines = browser_headers(original.splitlines())
        if (not end or headers.get("tab") != tab or private_browser_url(headers.get("url", ""))
                or not original.startswith(('<untrusted source="browser_open">', '<untrusted source="browser_snapshot">'))):
            return ""
        needle = query.strip().casefold()
        hits = [i for i, line in enumerate(lines) if needle in line.casefold()]
        if not hits:
            return ""  # A partial reading cannot establish absence.
        indices = sorted({j for i in hits[:3] for j in range(i, min(i + 9, len(lines)))})
        excerpt = "\n".join(re.sub(r"^(?:\+ )?\[\d+\] ", "", lines[j]) for j in indices)
        self.answered = "previous_find"
        return (f"Tab {tab} closed at the tab limit. Matches in the earlier reading at step {self.pages[url][0]} "
                "(not a live search). Reopen with fresh=true to act or check for changes.\n"
                '<untrusted source="previous_reading">\n' + excerpt[:1800] + "\n" + END)

    def _keep(self, url: str, step: int, result: str) -> None:
        """Keep both the summary and the full reading under the final address."""
        self.pages[url] = (step, digest(result, step, self.words))
        self.texts.pop(url, None)
        self.given.pop(url, None)               # a new reading may be given back whole again
        self.texts[url] = result
        total = sum(len(text) for text in self.texts.values())
        while self.texts and (len(self.texts) > TEXT_PAGES or total > TEXT_CHARS):
            oldest = next(iter(self.texts))
            total -= len(self.texts.pop(oldest))

    def _forget(self, url: str) -> None:
        for asked, landed in list(self.alias.items()):
            if landed == url or asked == url:
                del self.alias[asked]
        self.pages.pop(url, None)
        self.texts.pop(url, None)
        self.given.pop(url, None)

    def lost_focus(self) -> None:
        """A failed navigation or handoff may have changed the active tab or its content."""
        self.new_request(self.words)
        self.current = ""
        self.tab_urls.clear()

    def record(self, name: str, args: dict, result: str, step: int) -> None:
        """After a browser call that worked: where the browser is now, and what it read there."""
        if name in ELSEWHERE or name == "browser_batch":
            # A batch can touch several pages. Its nested text is not a single page header.
            self.lost_focus()
            return
        if not name.startswith("browser_") or name == "browser_tabs":
            return
        headers, body = browser_headers(result.split("\n"))
        if name == "browser_open":
            for closed in re.findall(r"\b[mt]\d+\b", headers.get("closed_tabs", "")):
                previous = self.tab_urls.pop(closed, "")
                if previous in self.texts:
                    self.displaced[closed] = previous
            while len(self.displaced) > TEXT_PAGES:
                self.displaced.pop(next(iter(self.displaced)))
        address = headers.get("url", "")
        url = _cache_address(address)
        tab = headers.get("tab") or str(args.get("tab") or "").strip()
        before = self.tab_urls.get(tab, "") if tab else self.current
        moved = bool(url) and url != before
        self.snapshot_ready = False
        if name in ACTIONS:
            if not before:
                # Unknown tab, e.g. a newly opened popup. Do not guess which page changed.
                self.lost_focus()
            else:
                self.acted.add(before)
                self._forget(before)
                if not moved and name in SITE_CHANGES:
                    host = _host(before)
                    for other in self.pages.keys() | self.alias.keys():
                        if _host(other) == host:
                            self._forget(other)
        self.current = url or (before if name in ACTIONS and not address else "")
        if tab:
            self.displaced.pop(tab, None)
            self.tab_urls[tab] = self.current
        asked = _cache_address(str(args.get("url") or "")) if name == "browser_open" else ""
        if asked and asked != url:
            # A new redirect (including a masked one) supersedes the old route.
            self._forget(asked)
        if not url:
            return
        whole = (name in READS or (name in ACTIONS and moved)) and any(line.strip() for line in body)
        if name == "browser_snapshot" and (args.get("start") or args.get("more")):
            whole = False                       # a part of the page: the whole reading stays
        if not whole:
            if name == "browser_open":
                self._forget(url)
            return
        self.snapshot_ready = True
        if url not in self.acted:
            self.alias.pop(url, None)
            if asked and asked != url and asked not in self.acted:
                self.alias[asked] = url
            self._keep(url, step, result)
