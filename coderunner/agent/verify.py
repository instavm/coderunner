"""Deterministic pre-flight answer verification and surgical single-pass repair.

Local models often complete 90% of a multi-step task accurately and then stumble on the final reply:
- Dropping links to pages they actually opened, or citing a URL from a site they never opened.
- Forgetting an explicit deliverable asked by the user (a comparison table, a recommendation,
  a currency symbol, or answering in the language the user requested).
- Skipping run_python for arithmetic/totals when the prompt asked for it.
- Writing a vague stub ("the results are at the top of the page") instead of extracting the items.

Every check here is fast, deterministic, general-purpose, and zero-cost when the answer is already
complete. When a defect is caught, at most ONE append-only repair turn runs (preserving KV cache).
"""

from __future__ import annotations

import calendar
from collections import Counter
import json
import os
import re
from datetime import date, timedelta
from decimal import Decimal
import urllib.parse
from typing import Iterable

from ..connectors.redact import private_browser_url
from .calendar_math import period, shift
from .digest import normal_url, request_words
from .recovery import PageRecord, is_search_url, reg_host

URL_RE = re.compile(r"https?://[^\s<>()\[\]\"']+")
CURRENCY_CODE = r"(?:USD|EUR|GBP|INR|JPY|CAD|AUD|NZD|HKD|SGD|MXN|CHF|CNY|BRL|ZAR|SEK|NOK|DKK)"
MONEY_RE = re.compile(
    r"(?:₹|Rs\.?|INR|MUR|US\$|\$|USD|€|EUR|£|GBP|¥|JPY|CHF|R\$)\s?\d[\d,.]*|"
    r"\d[\d,.]*\s?(?:rupees|INR|MUR|USD|dollars|euros|€|EUR|£|GBP|¥|円|JPY|yen|CHF)",
    re.I,
)
TABLE_ASK_RE = re.compile(
    r"\b(?:in a table|as a table|give a table|comparison table|als tabelle|en un tableau|en una tabla|em uma tabela)\b|表で",
    re.I,
)
# A request for a choice between options. "Tell me which" alone is not one: "tell me which shop I spent the most
# at" asks for a fact, and an answer told to add a recommendation gave advice on cutting spending that nobody asked for.
RECOMMEND_ASK_RE = re.compile(
    r"\b(?:recommend one|recommend\b|which one to get|which is cheapest|which is better value|"
    r"which is best|best value|which day is best|empfiehl(?:e)?\s+einen|mais barat[oa]|say which is cheapest)\b",
    re.I,
)
RECOMMEND_HAS_RE = re.compile(
    r"\b(?:recommend|pick|best\s+(?:choice|value|option|buy|bet|day|fit)|cheapest|lowest\s+price|"
    r"go\s+with|choose|my\s+choice|get\s+the|I.d\s+(?:get|buy|take|go)|better\s+value|"
    r"empfehl|meine\s+wahl|am\s+besten|tipp|günstigste|mais\s+barat|menor\s+preço|mais\s+em\s+conta|"
    r"better\s+option|top\s+pick|clear\s+winner)\b",
    re.I,
)
PRICE_ASK_RE = re.compile(
    r"\b(?:price|prices|cost|costs|rent|loyer|nightly|fee|fees|fare|fares|total|budget|preis|preise|precio|preço)\b|料金",
    re.I,
)
_MONTH = r"(?:jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)[a-z]*"
# Numbers that say when or how long, never how much.
WHEN_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:t\d{2}:\d{2})?\b|\b\d{1,2}:\d{2}\b|\b(?:19|20)\d{2}\b|"
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?(?:\s*[–-]\s*\d{{1,2}})?\s+(?:of\s+)?{_MONTH}\b|\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?\b|"
    r"\b\d{1,2}(?:st|nd|rd|th)\b|\b\d+[\s-]*(?:a\.?m|p\.?m|(?:second|minute|min|hour|hr|day|night|week|month|year)s?)\b",
    re.I,
)
MULTI_LINK_ASK_RE = re.compile(
    r"\b(?:link(?:s)?\s+(?:for|to)\s+each|each\s+with\s+(?:a|its)\s+link|with\s+(?:the\s+|their\s+)?links|"
    r"mit\s+(?:den\s+)?links|avec\s+(?:le\s+|les\s+)?liens?|com\s+os\s+links|source\s+link\s+for\s+each|"
    r"from\s+(?:two|three|2|3)\s+(?:different\s+)?(?:sites|sources|shops|retailers|review\s+sites)|"
    r"compare\s+three|find\s+three|find\s+two|three\s+\w+.*link)\b|リンク",
    re.I,
)
MULTI_COUNT_RE = re.compile(r"\b(?:three|3|drei|trois|três|tres)\b|3本", re.I)
TWO_COUNT_RE = re.compile(r"\b(?:two|2|zwei|deux|dois|duas|dos)\b|2つ", re.I)

PYTHON_EXPLICIT_RE = re.compile(r"\b(?:with|using|use|in)\s+python\b", re.I)
CALC_ASK_RE = re.compile(
    r"\b(?:what.?s\s+the\s+total|estimated\s+total|total\s+for\s+all|per\s+month\s+and\s+per\s+year|"
    r"work\s+out\s+(?:the|what)|effective\s+rate|share\s+of\s+monthly|best\s+value\s+per\s+square\s+foot|"
    r"until\s+what\s+date|anniversary|counting\s+any\s+extended|how\s+many\s+days\s+(?:until|between)|notice\s+period)\b",
    re.I,
)
DATE_ARITH_RE = re.compile(
    r"\b(?:adds?\s+\d+\s*(?:years?|yrs?|months?|weeks?|days?)|"
    r"\d+[- ]?(?:year|yr|month)s?\s+(?:warranty|extended|cover|coverage|after|later|before|notice|extension)|"
    r"extended\s+(?:warranty|cover|by\s+\d+)|plus\s+\d+\s*(?:years?|months?|days?))\b",
    re.I,
)
STUB_PHRASES_RE = re.compile(
    r"\b(?:are\s+at\s+the\s+top\s+of\s+the\s+results|sont\s+en\s+haut\s+des\s+résultats|"
    r"results?\s+(?:are\s+)?displayed\s+on\s+the\s+page|shown\s+at\s+the\s+top|"
    r"you\s+can\s+see\s+them\s+on\s+the\s+page|listed\s+on\s+the\s+page)\b",
    re.I,
)
GAVE_UP_RE = re.compile(
    r"\b(?:I\s+)?(?:couldn.?t|could\s+not|was\s+unable\s+to|wasn.?t\s+able\s+to|did\s+not\s+manage\s+to|"
    r"was\s+blocked|can.?t|cannot)\s+(?:complete|finish|do|find|get|reach|load|open|confirm|verify)|"
    r"^I\s+had\s+to\s+stop|^I\s+stopped\s+after|^I\s+got\s+stuck",
    re.I | re.M,
)

# Explicit response-language directives and lightweight language detectors.
def _word_count(pattern: str, text: str) -> int:
    return len(re.findall(rf"\b(?:{pattern})\b", text, re.I))


# The prose of an answer, for telling its language: no code, no links (their text is mostly a name or a title),
# no bare addresses, no quoted text (an English title or a page's own words), no table pipes.
PROSE_DROP = (
    re.compile(r"```.*?```", re.S),
    re.compile(r"`[^`\n]*`"),
    re.compile(r"!?\[[^\]\n]*\]\([^)\s]*\)"),
    URL_RE,
    re.compile(r"\"[^\"\n]{1,80}\"|“[^”\n]{1,80}”|„[^“”\n]{1,80}[“”]|«[^»\n]{1,80}»"),
)
SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+|\s*\n\s*")
# Short words common in English prose and in none of the four languages below ("a", "on", "as", "no", "do", "in",
# "an", "was", "also", "so" and "me" are words there too).
ENGLISH_PROSE = ("the|and|of|to|for|with|from|that|this|these|those|is|are|were|be|been|it|its|you|your|they|their|"
                 "there|at|but|not|only|which|what|have|has|had|will|would|can|could|should|than|then|each|more|"
                 "if|by|about|after|before|into|just|here")


def _prose(text: str) -> str:
    for pattern in PROSE_DROP:
        text = pattern.sub(" ", text)
    return text.replace("|", " ")


def _latin_language(words: str, least: int):
    """The check of an answer in a language written in Latin letters: at least `least` of its common short words
    in the prose, no more English function words than its own, and no English paragraph after it. A Portuguese
    request got an English answer whose few Portuguese words (two place names, "mesmo site") passed a count of the
    language's words alone."""
    def ok(text: str) -> bool:
        prose = _prose(text)
        own, english = _word_count(words, prose), _word_count(ENGLISH_PROSE, prose)
        if own < least or english > own:
            return False
        # Whole sentences in English (a German table, then an English paragraph) are a reply half in English.
        total = english_words = 0
        for sentence in SENTENCE_END.split(prose):
            size = len(re.findall(r"[^\W\d_]+", sentence))
            total += size
            if size >= 5:
                en, mine = _word_count(ENGLISH_PROSE, sentence), _word_count(words, sentence)
                if en >= 3 and en > 2 * mine:
                    english_words += size
        return english_words * 4 < total
    return ok


GERMAN_WORDS = ("und|mit|für|ist|nicht|der|die|das|den|dem|des|bei|auf|ein|eine|einen|einem|einer|liegt|kostet|"
                "unter|im|zum|zur|vom|von|zu|sich|es|sie|ich|wir|du|auch|nur|noch|oder|aber|wenn|wird|sind|hat|"
                "haben|nach|bis|aus|ab|keine|kein|sehr|mehr|dann|dort|hier|ohne|über|schon|wie|gibt|kann|kannst|"
                "alle|um|uhr|pro|inkl|bzw")
FRENCH_WORDS = ("avec|pour|dans|est|sont|le|la|les|des|du|une|et|au|aux|sur|par|mois|voici|de|un|il|elle|ce|cette|"
                "ces|qui|que|en|pas|vous|votre|vos|nous|je|mon|ma|mes|ou|mais|très|aussi|peut|être|avez|tout|tous|"
                "leur|sans|entre|chez|selon|depuis|à|été|ont|son|sa|ses|bien|moins")
SPANISH_WORDS = ("con|para|por|sale|llega|el|los|las|del|una|que|es|y|de|la|lo|un|en|se|su|sus|al|más|muy|pero|"
                 "como|está|están|son|hay|tiene|desde|hasta|entre|sin|sobre|también|cada|este|esta|estos|estas|"
                 "mi|tu|te|ya|o|precio|salida|llegada|día|hora")
PORTUGUESE_WORDS = ("não|é|mais|com|para|os|da|uma|que|em|são|preço|de|dos|das|o|um|na|nos|nas|ao|aos|se|seu|sua|"
                    "mas|como|está|estão|tem|têm|há|já|até|também|muito|cada|este|esta|esse|essa|você|pelo|pela|"
                    "entre|sem|sobre|ou|foi|ser|pode|só|saída|chegada|ônibus|dia|hora|opção|opções|mesmo|menos")

LANG_CHECKS = (
    (re.compile(r"\bantworte\s+auf\s+deutsch\b|\bauf\s+deutsch\b", re.I),
     "German (auf Deutsch)",
     _latin_language(GERMAN_WORDS, 3)),
    (re.compile(r"\bréponds?\s+en\s+fran[çc]ais\b|\ben\s+fran[çc]ais\b", re.I),
     "French (en français)",
     _latin_language(FRENCH_WORDS, 3)),
    (re.compile(r"\bresponde\s+en\s+español\b|\ben\s+español\b", re.I),
     "Spanish (en español)",
     _latin_language(SPANISH_WORDS, 3)),
    (re.compile(r"\bresponda\s+em\s+portugu[êe]s\b|\bem\s+portugu[êe]s\b", re.I),
     "Portuguese (em português)",
     _latin_language(PORTUGUESE_WORDS, 3)),
    (re.compile(r"日本語で"),
     "Japanese (日本語)",
     lambda t: len(re.findall(r"[\u3040-\u30ff]", t)) >= 4),
)


ENGLISH_WORDS = "the|and|of|to|with|for|is|in|on|my|me|an|what|which|from|find|show|give|tell"
KANA_RE = re.compile(r"[\u3040-\u30ff]")


def request_language(request: str) -> tuple[str, object] | None:
    """(name, check) of the language a request asks for: said outright ("auf Deutsch"), or else the one it is
    written in, since a person who writes in German expects the answer in German. None for English."""
    for ask_re, lang_name, ok_fn in LANG_CHECKS:
        if ask_re.search(request):
            return lang_name, ok_fn
    if len(KANA_RE.findall(request)) >= 4:
        return LANG_CHECKS[4][1], LANG_CHECKS[4][2]
    if _word_count(ENGLISH_WORDS, request) > 1:
        return None
    words = {"German (auf Deutsch)": "und|mit|für|ist|nicht|der|die|das|den|dem|bei|auf|ein|eine|ich|mir|mein|meinen|als|am|jeder",
             "French (en français)": "avec|pour|dans|est|sont|le|la|les|des|du|une|et|au|aux|sur|par|je|mon|ma|mes",
             "Spanish (en español)": "con|para|por|el|los|las|del|una|que|es|y|mi|mis|desde|hasta",
             "Portuguese (em português)": "não|é|mais|com|para|os|da|uma|que|em|são|meu|minha|até|do"}
    scores = {name: _word_count(pattern, request) for name, pattern in words.items()}
    best = max(scores, key=scores.get)
    if scores[best] < 3 or list(scores.values()).count(scores[best]) > 1:
        return None
    return next((name, ok_fn) for _, name, ok_fn in LANG_CHECKS if name == best)


def strict_rows(request: str) -> bool:
    """Explicit delimited output without a competing request for explanation or citations."""
    return ("|" in request and bool(re.search(
        r"\b(?:(?:reply|answer|respond|return|output|give)\b[^.\n]{0,140}\b(?:only|exactly|no explanation)"
        r"|(?:give|return|reply|respond|answer|output|show)(?: me)?(?: with)? just"
        r"|just (?:give|return|reply|output))\b", request, re.I))
        and not re.search(r"\b(?:explain|show (?:the |your )?(?:work|calculation)|sources?|citations?|cite|links?|urls?|"
                          r"markdown table)\b", request, re.I))


def _omitted_unit(request: str, text: str) -> bool:
    """A literal unit after a numeric placeholder is part of the output contract."""
    if not strict_rows(request):
        return False
    template = request.split("|")
    for line in text.replace("*", "").splitlines():
        fields = line.split("|")
        if len(fields) != len(template):
            continue
        for i, (label, field) in enumerate(zip(template, fields)):
            # Only infer the shape. The value and unit must come from the evidence.
            prefix = r"\b" if i == 0 else r"^\s*"
            suffix = r"(?=\s*(?:[.;\n]|$))" if i == len(fields) - 1 else r"\s*$"
            if (re.search(prefix + r"N\s+[a-zA-Z]{1,20}" + suffix, label)
                    and re.fullmatch(r"[+-]?\d+(?:[,.]\d+)*", field.strip())):
                return True
    return False


def _repeated_gap(request: str, row: str, note: str) -> bool:
    """An unlinked note must only restate the one value and the requested absence."""
    fields = [field.strip().casefold() for field in row.replace("*", "").split("|")]
    values = [field for field in fields if re.search(r"\d", field)]
    if len(fields) != 2 or len(values) != 1 or values[0] not in note.casefold() or "\n" in note:
        return False
    labels = re.search(r"([\w -]{1,60})\s*\|\s*([\w -]{1,60})", request.casefold())
    gap = re.search(r"\bno ((?:[\w-]+ ){1,5}?)(?:listed|shown|stated|provided|on the (?:page|table|record))\b",
                    note.casefold())
    if not gap or not labels or request.count("|") != 1:
        return False
    missing_label = labels[2 if fields[0] == values[0] else 1].split()
    if not missing_label or missing_label[-1] not in gap[1].split():
        return False
    # Unknown content words might qualify the result. A repeated number alone
    # doesn't justify removing a different unit, an exception or a new fact.
    words = set(re.findall(r"\w+", re.sub(r"\bbut there['’]s no\b", "no", note.casefold())))
    known = set(re.findall(r"\w+", (URL_RE.sub("", request) + " " + row).casefold()))
    neutral = set("the a an and for in on to with my your i shows show gives lists listed shown stated provided "
                  "page record row entry table no is was searched checked found none".split())
    return words <= known | neutral


_CLOCK = r"(?:[01]\d|2[0-3]):[0-5]\d"


def _time_limit(request: str) -> tuple[str, str] | None:
    limits = re.findall(rf"\b(after|before) ({_CLOCK})\b(?!\s*[ap]\.?m)", request.lower())
    return limits[0] if len(limits) == len(re.findall(_CLOCK, request)) == 1 else None


def _checked_exclusion(request: str, rows: str, prose: str) -> str:
    """Recognize a rejection of a different, provably out-of-window option."""
    limit = _time_limit(request)
    if not limit:
        return prose
    direction, cutoff = limit
    rejected = re.search(rf"\(([^()\n]{{1,90}}) at ({_CLOCK}),? is (before|after) ({_CLOCK}) "
                         r"and (?:doesn['’]t|does not) qualify\)", prose, re.I)
    if rejected:
        if rejected[4] != cutoff or rejected[3].lower() == direction.lower():
            return prose
    else:
        rejected = re.search(
            rf"(?:^|(?<=[.!?])\s+)([^.!?;\n]{{1,70}}?) (?:departs|starts|leaves|begins) (?:at )?({_CLOCK}),? "
            r"so it (?:doesn['’]t|does not) qualify(?=[.!](?:\s|$)|$)", prose, re.I)
    if not rejected:
        return prose
    if not (rejected[2] < cutoff if direction.lower() == "after" else rejected[2] > cutoff):
        return prose
    # A selected option in this aside could be a contradiction. Keep it visible.
    def compact(s: str) -> str:
        return "".join(s.casefold().replace("*", "").split())

    excluded = compact(rejected[1])
    if any(compact(field) in excluded for line in rows.splitlines() for field in line.split("|")):
        return prose
    return prose[:rejected.start()] + rejected[1] + prose[rejected.end():]


def _confirms_row(request: str, rows: str, note: str) -> bool:
    """A trailing self-check may repeat an existing row. Never apply a correction from prose."""
    if re.search(r"\b(?:no|not|except|unless|but|wrong|incorrect|instead|or|changed)\b|https?://", note, re.I):
        return False
    if not re.search(r"\b(?:as (?:shown|listed|stated)|matches (?:the )?(?:row|result)|"
                     r"what I (?:used|wrote|listed)) above[.!]?$", note, re.I):
        return False
    # Only a matching time window can account for an extra clock reading.
    text = note.casefold().replace("*", "")
    if limit := _time_limit(request):
        direction, cutoff = limit
        text = text.replace(f"{direction} {cutoff}", "")
        at = re.search(rf"\bat ({_CLOCK})\b", text)
        if at and (at[1] > cutoff if direction == "after" else at[1] < cutoff):
            text = text[:at.start()] + text[at.end():]
    neutral = set("wait confirming checking correcting my the row result on is which what i used wrote "
                  "listed above as shown stated matches".split())
    for row in rows.casefold().replace("*", "").splitlines():
        fields = [f.strip() for f in row.split("|")]
        if len(fields) < 2 or not all(fields) or not any(re.search(r"\d", f) for f in fields):
            continue
        remainder = text
        for field in sorted(fields, key=len, reverse=True):
            if field not in remainder:
                break
            remainder = remainder.replace(field, " ", 1)
        else:
            known = set(re.findall(r"\w+", URL_RE.sub("", request).casefold() + " " + row))
            if not re.search(r"\d|[₹$£€¥]", remainder) and set(re.findall(r"\w+", remainder)) <= known | neutral:
                return True
    return False


def _repeated_templates(request: str, rows: str, prior: str) -> bool:
    """A separate template for each named row, in order. Never infer an omitted row."""
    cells = [[cell.strip() for cell in line.split("|")] for line in rows.splitlines()]
    if len(cells) < 2 or sum(len(row) - 1 for row in cells) != request.count("|"):
        return False
    labels = [row[0].casefold() for row in cells]
    if len(set(labels)) != len(labels):
        return False
    remaining = request.casefold()
    if any(len(label) > 80 for label in labels):
        return False
    # A single paragraph may contain the working for several labelled decisions.
    # Split only at the next requested label, never before a correction in prose.
    boundary = r"(?<=[.!?;])\s+(?=(?:" + "|".join(map(re.escape, labels)) + r")\s*:)"
    working = re.sub(boundary, "\n", prior.replace("*", ""), flags=re.I)
    for row, label in zip(cells, labels):
        if len(row) < 2 or not all(row):
            return False
        match = re.search(r"(?<!\w)" + re.escape(label) + r"\s*\|", remaining)
        if not match or "|" in remaining[:match.start()]:
            return False
        remaining = remaining[match.end():]
        for _ in row[2:]:
            _, sep, remaining = remaining.partition("|")
            if not sep:
                return False
        # A date presented as the outcome for this label must agree with the
        # row. Earlier dates in the same working may be intermediate steps.
        if len(row) == 2 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", row[1]):
            for line in working.splitlines():
                if re.match(r"^\s*[-•]?\s*" + re.escape(label) + r"\s*:", line, re.I):
                    dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", line)
                    if dates and dates[-1] != row[1]:
                        return False
    return True


def _weekday_column(request: str, rows: str) -> str:
    """Use just the requested weekday when the echoed date is uniquely verifiable."""
    if "weekday" not in request.lower():
        return rows
    fields = request.split("|")
    columns = [i for i, field in enumerate(fields) if re.search(
        (r"(?:^|:\s*|\bas\s+)" if i == 0 else r"^\s*") + r"weekday\s*\.?$", field, re.I)]
    if len(columns) != 1:
        return rows
    index = columns[0]
    result = []
    for row in rows.splitlines():
        parts = row.split("|")
        if len(parts) != len(fields):
            return rows
        value = parts[index].strip()
        weekday = value.partition(" ")[0].removesuffix(",")
        # Expand only the standalone short form of a day supplied in full
        # by the user, subject to the same calendar check as an echoed date.
        short = value in calendar.day_abbr and not re.search(r"\b(?:abbreviat\w*|short forms?)\b", request, re.I)
        if short:
            weekday = calendar.day_name[list(calendar.day_abbr).index(value)]
        if weekday not in calendar.day_name:
            return rows
        if weekday != value:
            dates = re.findall(rf"\b{weekday} (\d{{1,2}}) ([A-Za-z]+) (\d{{4}})\b", request)
            if len(dates) != 1:
                return rows
            day, month, year = dates[0]
            try:
                stamp = date(int(year), list(calendar.month_name).index(month), int(day))
            except ValueError:
                return rows
            written = value.replace(f"{weekday}, ", f"{weekday} ", 1)
            # Both full and abbreviated month names must agree with the
            # unique date in the request. Never discard a conflicting year.
            valid = {f"{weekday} {day} {name}{suffix}"
                     for name in (month, calendar.month_abbr[stamp.month]) for suffix in ("", " " + year)}
            if calendar.day_name[stamp.weekday()] != weekday or (not short and written not in valid):
                return rows
            parts[index] = parts[index].replace(value, weekday)
        result.append("|".join(parts))
    return "\n".join(result)


def _confirmed_breakdown(request: str, rows: str, note: str) -> bool:
    """Recognize redundant, arithmetically consistent working after explicit total rows."""
    if len(note) > 2000 or not re.search(r"\btotals?\b", request, re.I) or re.search(
            r"\b(?:no|not|extra|excluding|except|unless|but|wrong|incorrect|instead|or|changed|"
            r"additional|excluded|pending|however|correction|only if)\b|https?://", note, re.I):
        return False
    lines = _weekday_column(request, rows).splitlines()
    rest = re.sub(r"^(?:details|working|breakdown|calculations?):\s*", "", note, flags=re.I)
    # Check the labels in order and recompute each positive monetary sum.
    # Permit a displayed subtotal only when it equals the preceding product.
    for line in lines:
        *fields, total = [part.strip() for part in line.split("|")]
        if not fields or not all(fields) or not re.fullmatch(r"[$£€₹]\d[\d,]{0,15}(?:\.\d{1,2})?", total):
            return False
        label = r"\s+".join(map(re.escape, fields))
        match = re.match(label + r"\s*:?\s+(.*?)(?:[.;](?:\s+|$)|\n|$)", rest, re.I)
        if not match:
            return False
        rest = rest[match.end():]
        work = match[1].removeprefix("is ")
        pieces = re.split(r",?\s+(?:\+|plus)\s+", work, flags=re.I)
        if len(pieces) < 2 or not pieces[-1].endswith("= " + total):
            return False
        pieces[-1] = pieces[-1].removesuffix("= " + total).rstrip()
        amount = re.escape(total[0]) + r"((?:\d{1,3}(?:,\d{3})+|\d{1,12})(?:\.\d{1,2})?)"
        value = Decimal(0)
        for piece in pieces:
            # Named charges may precede or follow their amount. Only accept
            # labels from the request, never a new fee or condition.
            charge = re.fullmatch(r"((?:[^\W\d_]+ ){0,5})([₹$£€].*?)( [^\W\d_]+)?", piece)
            if charge and request_words(charge[1] + (charge[3] or "")) <= request_words(request):
                piece = charge[2]
            term = re.fullmatch(amount + r"(?: per \w+)?(?:\s*[×*]\s*(\d{1,6})(?:\s*=\s*" + amount + r")?)?", piece)
            if not term:
                return False
            subtotal = Decimal(term[1].replace(",", "")) * int(term[2] or 1)
            if term[3] and subtotal != Decimal(term[3].replace(",", "")):
                return False
            value += subtotal
        if value != Decimal(total[1:].replace(",", "")):
            return False
    if not rest:
        return True
    # Only allow one collective confirmation of the original constraints.
    if not re.fullmatch(r"(?:Both|All) [^.!?;]+[.]?", rest, re.I):
        return False
    known = request_words(request) | {"both", "are", "all"}
    extras = request_words(rest) - known
    return (not re.search(r"[₹$£€%]|\b(?:less|more|earlier|later|than|without|except|require\w*|subject|"
                          r"owe|change\w*|separate\w*|differ\w*|plus|fees?|tax\w*)\b", rest, re.I)
            and set(re.findall(r"\d+(?::\d+)?", rest)) <= set(re.findall(r"\d+(?::\d+)?", request))
            and len(request_words(rest) & request_words(request)) >= 3 and len(extras) <= 2)


def repeated_choice(request: str, answer: str) -> str:
    """Keep a standalone selection repeated after working in a text-only reply.

    Require a value already in both the question and the working. Never infer a
    choice from prose or remove a qualification to fit a requested format.
    """
    body, gap, value = answer.strip().rpartition("\n\n")
    if (not gap or len(value) > 160 or not re.fullmatch(r"[\w -]+(?:, [\w -]+)*", value)
            or not re.search(r"\b(?:reply|return|respond|output) (?:with )?(?:only|just)\b", request, re.I)
            or re.search(r"\b(?:explain|reasoning|why|include|steps|justify|show|quote|verbatim)\b", request, re.I)
            or not re.match(r"(?:let me check|checking|constraints?\b|comparing|evaluating)\b", body, re.I)
            or evidence_qualifiers(body) or URL_RE.search(body)
            or re.search(r"[?€$£₹¥/]|\b(?:warning|caution|unsafe|risk|conflict\w*|except|however|"
                         r"missing|ambiguous|probably|maybe|if|unless|might|may|instead|but|only if|"
                         r"invalid|impossible|contradict\w*|disagree\w*|reject\w*)\b", body, re.I)):
        return answer
    choices = value.split(", ")
    if len(choices) > 1 and not re.search(r"\bcommas?\b", request, re.I):
        return answer
    if len(choices) == 1 and (len(value.split()) > 5 or not re.search(
            rf"(?<!\w){re.escape(value)} (?:works|fits|qualifies|is eligible|is available)\.?$", body, re.I)):
        return answer
    if not all(re.search(rf"(?<!\w){re.escape(item)}(?!\w)", request, re.I) for item in choices):
        return answer
    if not re.search(rf"(?<!\w){re.escape(value)}(?!\w)", body, re.I):
        return answer
    return value


_AMOUNT = r"((?:\d{1,3}(?:,\d{3})+|\d{1,12})(?:\.\d{1,2})?)"
_MONEY_SUM = re.compile(r"([$£€₹]) *" + _AMOUNT + r" *([+−-]) *\1 *" + _AMOUNT + r" *= *\1 *" + _AMOUNT
                        + r"(?!\d|[.,]\d| *[+−*/×%-])")
_MONEY_EQUATION = re.compile(
    r"([$£€₹]) *" + _AMOUNT + r"((?: *[+−-] *\1 *" + _AMOUNT + r"){1,15}) *= *\1 *" + _AMOUNT
    + r"(?!\w|[.,]\d| *[=+−*/×%-])")


def _total_cells(request: str, answer: str) -> str:
    """Keep the supplied result of a checked equation in an explicit total column."""
    if "=" not in answer or re.search(r"\b(?:breakdown|working|equations?|formulas?|calculations?)\b", request, re.I):
        return answer
    fields = _row_template(request).split("|")
    columns = [i for i, label in enumerate(fields) if re.fullmatch(
        r"[₹$£€]?\s*(?:(?:group|grand|final|overall) )?total(?: (?:price|cost))?", label.strip(), re.I)]
    if len(columns) != 1:
        return answer
    index = columns[0]
    currency = fields[index].strip()[0]
    result = []
    for line in answer.splitlines(keepends=True):
        parts = line.split("|")
        if len(parts) != len(fields) or not all(part.strip() for part in parts):
            return answer
        cell = parts[index].strip()
        if "=" in cell:
            if (len(cell) > 80 or not (match := _MONEY_SUM.fullmatch(cell))
                    or (currency in "₹$£€" and match[1] != currency)
                    or any(len(match[i]) > 22 for i in (2, 4, 5)) or equation_check(cell)):
                return answer
            parts[index] = parts[index].replace(cell, cell.partition("=")[2].strip())
        result.append("|".join(parts))
    return "".join(result)


def price_order_conflict(request: str, answer: str) -> bool:
    """Check explicit rankings of comparable amounts without assuming the amounts are right."""
    if not strict_rows(request) or re.search(
            r"\b(?:except|unless|within|per category|group by|do not sort|not (?:the )?(?:cheapest|lowest|highest))\b",
            request, re.I):
        return False
    order = re.findall(r"\b(cheapest|lowest|highest|most expensive)(?: (?:total|cost|price))? first\b", request, re.I)
    if len(order) != 1:
        return False
    fields = _row_template(request).split("|")
    prices = [(i, field.strip()) for i, field in enumerate(fields)
              if re.fullmatch(r"[₹$£€¥]?\s*(?:(?:group|grand|final|overall) )?(?:price|cost|total)(?: (?:price|cost))?",
                              field.strip(), re.I)]
    if len(prices) != 1:
        return False
    column, label = prices[0]
    currency = label[0] if label[0] in "₹$£€¥" else ""
    amounts = []
    for row in _total_cells(request, answer).strip().splitlines():
        parts = [cell.strip() for cell in row.split("|")]
        if len(parts) != len(fields) or not all(parts):
            return False
        match = re.fullmatch(r"([₹$£€¥])\s*(\d{1,3}(?:,\d{3})+|\d+)(\.\d{1,2})?", parts[column])
        if not match or (currency and currency != match[1]):
            return False
        currency = match[1]
        amounts.append(Decimal(match[2].replace(",", "") + (match[3] or "")))
    return amounts != sorted(amounts, reverse=order[0].lower() in ("highest", "most expensive"))


def requested_rows(request: str, answer: str) -> str:
    """Keep a single already formatted block for an explicit pipe-delimited output contract.

    Never construct values or discard complete rows, caveats or conflicting arithmetic.
    """
    if "|" not in answer or not strict_rows(request):
        return answer
    return _total_cells(request, _requested_block(request, answer))


def _requested_block(request: str, answer: str) -> str:
    # Preserve all rows while removing Markdown paragraph spacing between consecutive data lines.
    lines = [line for line in answer.splitlines() if line.strip()]
    count = re.search(r"\b(?:exactly|only) (\w+) (?:lines|rows)\b", request, re.I)
    numbers = "zero one two three four five six seven eight nine ten".split()
    # A literal field list sometimes gets echoed as a header even for a single result.
    # Only remove the exact label and optional Markdown divider. Preserve notes and partial rows.
    if not count and len(lines) in (2, 3) and not re.search(r"\b(?:header|heading|column names)\b", request, re.I):
        header, *middle, row = lines
        labels = header.split("|")
        cells = row.split("|")
        if (len(labels) == len(cells) == request.count("|") + 1
                and all(re.fullmatch(r"[a-zA-Z][a-zA-Z /-]*", label.strip()) for label in labels)
                and re.search(r"\b(?:only|just (?:give|return|reply|output)) (?:me )?" + re.escape(header.strip())
                              + r"(?=[.,\s]|$)", request, re.I)
                and (not middle or (middle[0].count("|") == len(labels) - 1 and all(
                    re.fullmatch(r":?-{3,}:?", col.strip()) for col in middle[0].split("|"))))
                and all(cell.strip() for cell in cells) and row.strip() != header.strip()):
            return row
    # A template repeated verbatim above the exact number of complete
    # data rows is a heading. Never drop an extra data row or a caveat.
    if count and not re.search(r"\b(?:header|heading|column names)\b", request, re.I):
        block = re.split(r"\n[ \t]*\n+", answer.strip())[-1]
        heading, *data = block.splitlines()
        total = len(data)
        if (total and count[1].lower() in {str(total), numbers[total] if total < len(numbers) else ""}
                and heading == _row_template(request)
                and all(line.count("|") == heading.count("|") and all(cell.strip() for cell in line.split("|"))
                        for line in data)):
            answer = answer.rstrip()[:-len(block)] + "\n".join(data)
            lines = [line for line in answer.splitlines() if line.strip()]
    expected = numbers[len(lines)] if len(lines) < len(numbers) else str(len(lines))
    if (count and len(lines) > 1 and count[1].lower() in {str(len(lines)), expected}
            and all(line.count("|") == request.count("|") for line in lines)):
        return _weekday_column(request, "\n".join(lines))
    if "\n\n" not in answer:
        return _weekday_column(request, answer)

    def missing_field(rows: str) -> bool:
        return any(re.fullmatch(r"(?:not (?:listed|known|stated|given|provided|available|specified|shown)|"
                                r"unknown|unavailable|none|missing)", field.strip(), re.I)
                   and field.strip().casefold() in request.casefold()
                   for line in rows.replace("*", "").splitlines() for field in line.split("|"))

    def figures(text: str) -> list[str]:
        return re.findall(r"\d+(?:[.,:/-]\d+)*", URL_RE.sub("", text))

    blocks = re.split(r"\n[ \t]*\n+", answer.strip())
    if (len(blocks) >= 2 and "|" in blocks[-2] and "|" not in blocks[-1]
            and (_confirms_row(request, blocks[-2], blocks[-1])
                 or _confirmed_breakdown(request, blocks[-2], blocks[-1]))):
        blocks[-2:] = [blocks[-1], blocks[-2]]
    # A source note can follow the row too. Only remove it when it repeats the
    # stated figures and the user's explicit missing-field marker, with no new value.
    if len(blocks) == 2 and "|" in blocks[0] and "|" not in blocks[1]:
        row, note = blocks
        note = URL_RE.sub("", note)
        if ((URL_RE.search(blocks[1]) or _repeated_gap(request, row, note))
                and missing_field(row) and figures(row) and figures(row) == figures(note)
                and re.search(r"\b(?:no|not|absent|unknown|unavailable)\b", note, re.I)
                and not re.search(r"\b(?:but|however|except|extra|additional|unless|instead|caution|warning)\b", note, re.I)):
            blocks.reverse()
    # Keep source notes if requested. Otherwise accept only a labelled trailing source block.
    notes = ""
    if len(blocks) > 1 and re.match(r"\*{0,2}sources?\*{0,2}:", blocks[-1], re.I):
        notes = blocks.pop()
    if len(blocks) == 1 and not notes:
        return answer
    rows = blocks.pop()
    prior = "\n".join([*blocks, notes]).strip()
    # An interrupted first row can precede an explicit restart. Ignore its delimiters
    # only when the same key occurs in a complete replacement block. Keep its text
    # in all the caveat and arithmetic checks below.
    if count and blocks and "|" in blocks[0] and "\n" not in blocks[0]:
        fragment = blocks[0].split("|")
        data = rows.splitlines()
        size = len(data)
        key = fragment[0].strip()
        if (key and len(fragment) == request.count("|") + 1
                and re.search(r"(?:…|\.{3})\s*(?:let me|I['’]ll) (?:restart|start over|restate|try again)"
                              r"(?: carefully)?[.!]?$", fragment[-1], re.I)
                and count[1].lower() in {str(size), numbers[size] if size < len(numbers) else ""}
                and sum(line.partition("|")[0].strip() == key for line in data) == 1
                and all(line.count("|") == request.count("|") and all(c.strip() for c in line.split("|"))
                        for line in data)):
            prior = prior.replace("|", " ", len(fragment) - 1)
    # "It doesn't affect the ranking" is a resolved comparison. Keep all
    # other negations (especially "doesn't list" and "didn't check") visible.
    risk_text = re.sub(r"\b(?:it|that|this) (?:doesn['’]t|does not) (?:change|affect) "
                       r"(?:the|my) (?:answer|result|ranking|order|choice|total)\s*(?=[.!]|$)", "", prior, flags=re.I)
    # A confirmation that the assistant respected an explicit stop point
    # is not a gap. Match only the same unconditional action, never a missed
    # read, a conditional exception or a conflicting follow-up.
    for veto in re.finditer(r"(?:^|[.!?]\s+)(?:do not|don['’]t|never) "
                            r"(?:(start|begin) (?:a |the )?)?"
                            r"(booking|checkout|payment|purchase|reservation|order|send|submit|post|book|buy|pay)"
                            r"(?=[.!](?:\s|$)|$)", request, re.I):
        verb, action = veto.groups()
        if len(re.findall(rf"\b{action}\b", request, re.I)) != 1:
            continue
        stop = (rf"{verb} (?:any |a |the )?{action}" if verb else rf"{action}(?: it| anything)?")
        risk_text = re.sub(rf"\bI (?:didn['’]t|did not) {stop}(?=[.!](?:\s|$)|$)", "", risk_text, flags=re.I)
    # An already grouped quantity skips the preceding scaling operation. Only resolve
    # an elliptical "I don't" when the same count is explicit in both clauses.
    risk_text = re.sub(
        r"\b((?:I|we) (?:multiply|divide) by ([1-9]\d*)\. [^.!?;\n]{1,90}\ball \2 (?:[\w-]+ ){0,3}[\w-]+, "
        r"so (?:I|we)) don['’]t(?=\.(?:\s|$))", r"\1", risk_text, flags=re.I)
    # Keep warnings about missing evidence unless the only gap is explicitly
    # named in the note and represented by the requested marker in the row.
    repeated = re.sub(r",? (?:so )?(?:this|that|the) (?:field|value|entry) is missing[.!]?$",
                      "", prior, flags=re.I)
    if (repeated != prior and missing_field(rows) and figures(rows) == figures(prior)
            and _repeated_gap(request, rows, repeated)):
        risk_text = repeated
    # The month in a written date is not a modal verb. Keep "may change" and similar caveats.
    risk_text = re.sub(r"\b(?:[1-9]|[12]\d|3[01]) May\b(?=,|[.!]| (?:19|20)\d{2}\b|$)|"
                       r"\bMay (?=(?:[1-9]|[12]\d|3[01])(?:,|[.!]| (?:19|20)\d{2}\b|$))", "", risk_text)
    risk_text = _checked_exclusion(request, rows, risk_text)
    if ("|" in prior or "```" in answer or equation_check(prior) or year_chain_check(prior) or re.search(
            r"\b(?:assum\w+|unless|unable|unverified|uncertain|estimate\w*|approximate\w*|incomplete|"
            r"couldn.t|can.t|cannot|could not|failed|missing|might|may|conflict\w*|warning|caution|"
            r"error|problem|unclear|(?:did|was|is|have|has|do|does)n.t|not (?:verify|confirm|verified|"
            r"confirmed|sure|available|enough|found|able|checked)|insufficient|denied|refused|instead)\b", risk_text, re.I)):
        return answer
    # The discarded prose may be the only indication that a value isn't known.
    # An explicit missing-field marker can carry the gap, never a new price or date.
    missing = missing_field(rows)
    qualifiers = evidence_qualifiers(prior)
    if qualifiers and (qualifiers != {"missing"} or not missing or len(rows.splitlines()) != 1):
        # In a multi-row answer the marker could refer to a different record.
        return answer
    if missing and set(figures(prior)) - set(figures(rows)):
        return answer
    if _repeated_templates(request, rows, prior):
        return rows
    fields = request.count("|") + 1
    for row in rows.splitlines():
        parts = row.split("|")
        if len(parts) != fields or not all(part.strip() for part in parts):
            return answer
    return _weekday_column(request, rows)


# A reply may name a related option's term while saying the requested detail is unknown.
# Use the same incomplete-answer signal as the final response, plus statements about the source.
_UNAVAILABLE = re.compile(
    r"\b(?:not (?:shown|listed|specified|stated|provided|given|available|published|disclosed)|"
    r"(?:lists?|gives?|provides?|shows?|states?) no|"
    r"(?:does not|doesn['’]t|did not|didn['’]t|do not|don['’]t) "
    r"(?:explicitly )?(?:list|show|state|mention|include|provide|specify|give|say|find)|"
    r"(?:unable to|cannot|can['’]t|could not|couldn['’]t) (?:see|locate|establish|determine))\b", re.I)
_ACCESS_BARRIER = re.compile(
    r"\b(?:captcha|password|sign[ -]?in|log[ -]?in|(?:permission|access) (?:was |is )?denied|"
    r"requires? (?:payment|approval)|do not click|don['’]t click|without clicking)\b", re.I)
_PERIOD = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"[ -](?:consecutive[ -]|calendar[ -])?(hour|day|week|month|year)s?\b", re.I)


def evidence_qualifiers(text: str) -> set[str]:
    """English qualifications that a presentation-only edit must preserve."""
    text = URL_RE.sub("", text).replace("*", "")
    found = set()
    if (_UNAVAILABLE.search(text) or GAVE_UP_RE.search(text) or re.search(
            r"\b(?:unknown|unavailable|unspecified|undisclosed|not (?:posted|confirmed|verified|known)|"
            r"no (?:[\w-]+ ){0,5}(?:(?:is|was|are|were) )?(?:given|shown|listed|posted|provided|stated))\b",
            text, re.I)):
        found.add("missing")
    if re.search(r"\b(?:estimat(?:e|ed|es)|approx(?:imate(?:ly)?)?|roughly|about(?=\s+[$€£₹¥]?\d))\b", text, re.I):
        found.add("estimate")
    if re.search(r"\b(?:unverified|uncertain|unconfirmed|unclear|assuming|assumption|tentative|possibly)\b", text, re.I):
        found.add("uncertain")
    return found


def _durations(text: str) -> set[tuple[str, str]]:
    numbers = "zero one two three four five six seven eight nine ten eleven twelve".split()
    return {(str(numbers.index(n)) if n in numbers else n, unit) for n, unit in _PERIOD.findall(text.lower())}


def more_results(request: str, page: str) -> tuple[str, int] | None:
    """One numbered continuation control. Keep page-authored wording out of instructions."""
    if _ACCESS_BARRIER.search(request) or re.search(
            r"\b(?:visible (?:results|items)|first page only|(?:do not|don['’]t) (?:open|load|navigate))\b",
            request, re.I):
        return None
    from ..browser.page import continuation
    return continuation(page)


def unread_page_nudge(request: str, answer: str, messages: Iterable[dict], trail: Iterable[dict]) -> str:
    """A draft identifies an unvisited reference for a requested fact. Never promote page text to instructions."""
    if (_ACCESS_BARRIER.search(request + "\n" + answer)
            or re.search(r"\b(?:only|solely|without|avoid|skip|ignore|exclude|except)\b|"
                         r"\b(?:never|do not|don['’]t) (?:browse|open|visit|follow|check|use|click|read)\b", request, re.I)):
        return ""
    roots = {_citation_key(_clean_url(u)) for u in URL_RE.findall(request) if _source_url(u)}
    if not roots:
        return ""
    seen = {_citation_key(v["url"]) for v in trail if v.get("url")}
    # Require a concrete gap and matching user vocabulary in the same part of the answer.
    words = set(re.findall(r"[^\W\d_]{4,}", URL_RE.sub("", request).casefold()))
    words -= {"from", "this", "that", "what", "when", "page", "site", "check", "read", "find", "with", "website"}
    gaps = [line.casefold() for line in answer.splitlines()
            if (_UNAVAILABLE.search(line) or re.search(r"\b(?:still missing|not (?:yet )?(?:opened|checked|read)|"
                                                       r"could not find|couldn['’]t find)\b", line, re.I))
            and words.intersection(re.findall(r"[^\W\d_]{4,}", URL_RE.sub("", line).casefold()))]
    if not gaps:
        return ""
    for message in messages:
        if message.get("role") != "tool":
            continue
        raw = str(message.get("content") or "")
        if not raw.startswith(('<untrusted source="browser_open">', '<untrusted source="browser_snapshot">')):
            continue
        header, _, body = raw.partition("</untrusted>")[0].partition("\n\n")
        url = next((line[5:] for line in header.splitlines() if line.startswith("url: ")), "")
        if not _source_url(url) or _citation_key(url) not in seen:
            continue
        for label, path in re.findall(r'^\[\d+\] link "([^"\n]{4,64})" -> (\S+)$', body, re.M):
            # A short navigation label may also be an ordinary verb or noun
            # ("that doesn't help"). Require a reference to the control.
            name = re.escape(label.casefold())
            mention = rf"(?<!\w){name}(?!\w)"
            if " " not in label:
                mention = (rf"(?:{mention} (?:page|section|tab|link|menu|button)\b|"
                           rf"(?:open|visit|click|follow|see|check) (?:the )?{mention}|"
                           rf'["“\[]{name}["”\]])')
            if not any(re.search(mention, gap) for gap in gaps):
                continue
            if path.endswith("…") or not path.startswith(("/", "https://", "http://")):
                continue
            try:
                dest = _citation_key(urllib.parse.urljoin(url, path))
            except ValueError:
                continue
            if (dest in seen or private_browser_url(path) or not _source_url(dest)
                    or not any((_citation_key(url) == root or url.startswith(root + "/"))
                               and dest.startswith(root + "/") for root in roots)):
                continue
            return ("Your draft names an unread linked page for a requested fact that is still missing. "
                    "If permitted, use browser_open for that read-only reference on the specified site. "
                    "Do not search elsewhere, submit anything, or retry denied access. Keep all completed "
                    "parts and their sources. If the fact is still unavailable, say so. Answer each part "
                    "once with just the requested facts, sources and material caveats.")
    return ""


def disclosure_nudge(request: str, answer: str, messages: list[dict]) -> str:
    """Offer one read-only lookup when an answer is unsupported and details are still collapsed."""
    if _ACCESS_BARRIER.search(request) or _ACCESS_BARRIER.search(answer):
        return ""
    # A draft may contain a plausible winner while admitting the comparison
    # isn't finished. Only suggest pagination on the most recent tool result.
    if (re.search(r"\bI (?:still )?need (?:to (?:check|inspect|verify|see)|(?:that|the) last one)\b", answer, re.I)
            and re.search(r"\b(?:hidden|remaining|unseen|more results)\b", answer, re.I)):
        latest = next((str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "tool"), "")
        if more_results(request, latest):
            return ("Your draft says the comparison needs another check. If within the request, use only a safe "
                    "read-only results expansion to check the remaining options. Do not submit, change anything "
                    "or retry a denied action. If still uncertain, explain the limitation. Otherwise give only "
                    "the requested answer in its original format. The draft was not shown.")
    duration = re.search(r"\b(?:validity|valid for|how long|duration|expires?)\b", request, re.I)
    missing = GAVE_UP_RE.search(answer) or _UNAVAILABLE.search(answer)
    if not duration and not missing:
        return ""
    pages = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "tool")
    # Later snapshots supersede obsolete states. A previously opened panel is not a reason to retry.
    panels, labels = {}, {}
    for ref, label, state in re.findall(r'^\[(\d+)\] button "([^"\n]+)" (collapsed|expanded)\s*$', pages, re.M):
        panels[ref] = state
        labels[ref] = label
    if "collapsed" not in panels.values():
        return ""
    # A side observation about an unlisted alternative must not send a
    # complete multi-part answer back to an unrelated panel. For a long
    # response, require a connection between the missing fact and a control.
    if not duration and not GAVE_UP_RE.search(answer) and len(answer) >= 400:
        def terms(text):
            return set(re.findall(r"[a-z]{4,}", text.lower())) - {
                "that", "this", "from", "page", "more", "details", "show", "about", "with", "listed", "does"}
        # "The price is per person, but parking is not listed" does not
        # justify opening the price panel. Match the unavailable clause.
        clauses = re.split(r"[.!?;\n]|,\s+(?:and|but|while|whereas|yet)\s+", answer, flags=re.I)
        omitted = " ".join(c for c in clauses if _UNAVAILABLE.search(c))
        if not terms(omitted).intersection(terms(" ".join(labels[r] for r, state in panels.items() if state == "collapsed"))):
            return ""
    stated = _durations(answer)
    if not stated.difference(_durations(pages)):
        if not missing:
            return ""
        # A verified duration plus an aside about some other missing field is
        # not a reason to reopen unrelated panels. Keep explicit duration gaps.
        if duration and stated and "expanded" in panels.values() and not GAVE_UP_RE.search(answer):
            clauses = re.split(r"[.!?\n]+", answer)
            if not any(_UNAVAILABLE.search(c) and re.search(
                    r"\b(?:valid\w*|how long|duration|expir\w*|term|period|lasts?|days?|hours?|months?|years?)\b", c, re.I)
                       for c in clauses):
                return ""
    return ("Check the requested item's own collapsed details, even if a different option or overview "
            "was already visible. Use the relevant page's numbered disclosure button with browser_click "
            "only if it safely reveals information. Do not submit, change anything, retry denied actions "
            "or guess. If the detail is still unavailable, say so and omit the unverified value. "
            "The draft was not shown. Give a complete standalone answer without referring to an earlier reply.")


def line_comparison(request: str) -> bool:
    return (bool(re.search(r"\b(?:(?:one|a separate) line (?:per|for each)|each .{1,32} on (?:a separate|its own) line)\b",
                           request, re.I))
            and not re.search(r"\b(?:explain|show (?:the |your )?(?:work\w*|calculation\w*)|"
                              r"start with|begin with|summary first|step by step|preamble)\b", request, re.I))


def comparison_lines(request: str, draft: str) -> str:
    """Split two labelled values and a conclusion without rewriting facts or deferring a queued turn."""
    if (not line_comparison(request) or not re.search(r"\b(?:difference|gap|elapsed|apart)\b", request, re.I)
            or evidence_qualifiers(draft) or _ACCESS_BARRIER.search(draft)):
        return draft
    line, sep, rest = draft.partition("\n")
    # The conclusion may already occupy its own line. Join only that boundary
    # for matching, preserving the punctuation of both values and all sources.
    if re.match(r"(?:The )?(?:difference|gap|elapsed time)\b", rest, re.I):
        conclusion, sep, rest = rest.partition("\n")
        line += " " + conclusion
    if len(line) > 600 or (rest.strip() and not re.match(r"\s*\*{0,2}sources?\b", rest, re.I)):
        return draft
    # Match plain labels only. Leave lists, links, code and unlabelled prose for review.
    row = r"([^\W\d_][\w ’'()-]{0,48}:[^:;|\x60\[\]]{1,140}?)"
    parts = re.fullmatch(row + r"(?:, and |; |(?<=\.) )" + row + r" ((?:The )?(?:difference|gap|elapsed time)\b.+)", line, re.I)
    if not parts:
        return draft
    first, second, conclusion = parts.groups()
    if (not second.endswith(".") or first.partition(":")[0].casefold() == second.partition(":")[0].casefold()
            or not all(re.search(r"\d", value) for value in (first.partition(":")[2], second.partition(":")[2], conclusion))):
        return draft
    return "\n".join(parts.groups()) + sep + rest


def citation_line_nudge(request: str, draft: str) -> str:
    """Review extra content in explicitly formatted rows with a separate citation."""
    if (not re.search(r"\b(?:only|exactly) \w+ (?:lines|rows)\b", request, re.I)
            or not re.search(r"\b(?:cite|citation|source)\b[^.\n]{0,55}\b(?:line|row)\b", request, re.I)
            or evidence_qualifiers(draft) or _ACCESS_BARRIER.search(draft)):
        return ""
    *rows, last = draft.rstrip().split("\n")
    if not URL_RE.search(last):
        return ""
    prose = re.sub(r"\[[^\]\n]+\]\(https?://[^)\n]+\)", "", last)
    amount = r"[$£€₹¥]\s*[−-]?\d"
    if re.search(amount, URL_RE.sub("", prose)):
        issue = "The citation line includes additional amounts."
    elif (re.search(r"\blabel\s*:\s*[$£€₹¥]\s*amount\b", request, re.I)
          and re.search(r"\b(?:no|without) (?:working|explanation|calculations?)\b", request, re.I)
          and not re.search(r"\b(?:may|might|could|unless|if|estimated|approximately?|subject to|depending on|"
                            r"except|excludes?|uncertain|unconfirmed|varies)\b", " ".join(rows), re.I)):
        # A note can violate a value-only template even when it adds no second price.
        # Ask for a review rather than deleting material that may qualify the amount.
        price = r"[+−-]?\s*[$£€₹¥]\s*[+−-]?\s*\d+(?:[.,'’\u00a0\u202f ]\d+)*"
        values = [row.partition(":")[2].replace("*", "").strip() for row in rows]
        repeated = any(len(re.findall(amount, URL_RE.sub("", row))) > 1 for row in rows)
        if not repeated and not any(re.match(price, value) and not re.fullmatch(price, value) for value in values):
            return ""
        issue = ("A data row includes extra text or working. Give just one amount after each requested label. "
                 "End the line immediately after the amount, without a parenthetical note.")
    else:
        return ""
    return (issue + " Check the values against the requested rows. "
            "Give the requested rows in order, then just the citation on its own line without repeated "
            "figures or working. Preserve necessary qualifications. Use the evidence already read. "
            "The draft was not shown.")


def conflicting_selection(draft: str) -> bool:
    """A time explicitly ruled out as the winner is later presented as the winner."""
    if "not " not in draft.lower() or ":" not in draft:
        return False
    rejected = set()
    for line in re.split(r"[.!?]\s+|\n", URL_RE.sub("", draft).replace("*", "")):
        pick = re.search(r"\b(cheapest|fastest|earliest|latest|best|winner)\b[^.!?]{0,65}?\bis\b", line, re.I)
        if not pick or re.search(r"\b(?:next|second|not)\s*$", line[:pick.start()], re.I):
            continue
        detail = line[pick.end():]
        clock = r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b"
        criterion = pick[1].casefold()
        if (time := re.search(clock, detail)) and (criterion, time[0]) in rejected and not re.search(
                r"\b(?:not|except|excluding|before|after)\b", detail[:time.start()], re.I):
            return True
        rejected.update((criterion, t) for t in re.findall(r"\bnot (?:at )?(" + clock + r")", detail, re.I))
    return False


def _row_template(request: str) -> str:
    template = re.search(r"(?:\bas\s+|:\s*)([\w ₹$£€¥%/-]+(?:\|[\w ₹$£€¥%/-]+)+)\.?\s*$", request, re.I)
    if template and len(template[1]) <= 120 and template[1].count("|") == request.count("|"):
        return template[1].strip()
    return ""


def row_reminder(request: str) -> str:
    """Preserve the owner's output contract when reviewing a draft for a different issue."""
    if not strict_rows(request):
        return ""
    template = _row_template(request)
    fields = " Use exactly these fields: " + template + "." if template else ""
    count = re.search(r"\b(?:exactly|only) (\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten) "
                      r"(?:lines|rows)\b", request, re.I)
    rows = "exactly " + count[1] if count else "only the requested"
    return (" If evidence is missing or inconsistent, state the uncertainty. Otherwise start with the first "
            f"data row and return {rows} pipe-separated rows." + fields +
            " No working, introduction, extra labels or explanation.")


def unit_scope_nudge(request: str, draft: str) -> str:
    """Ask for a scope check without stripping an actual conflict from the answer."""
    if (not strict_rows(request) or "|" not in draft or not re.search(r"\bconflict\w*\b", draft, re.I)
            or not re.search(r"\b(?:per|each) [a-z]+\b", draft, re.I)
            or not re.search(r"\b(?:for all \d+|(?:whole|entire) group|for the group)\b", draft, re.I)):
        return ""
    return ("Privately recheck the totals using the evidence already read. Separate offers can use "
            "different price units. Apply each offer's own basis. The draft was not shown." + row_reminder(request))


def comparison_nudge(request: str, draft: str) -> str:
    """Detect a leading summary, repeated rows or merged items before a requested difference."""
    if (not line_comparison(request) or not re.search(r"\b(?:difference|apart|elapsed|gap)\b", request, re.I)
            or evidence_qualifiers(draft) or _ACCESS_BARRIER.search(draft) or " " not in draft):
        return ""
    lines = [line.strip() for line in draft.splitlines() if line.strip()
             and not re.match(r"\s*(?:\*{0,2}sources?\b|https?://)", line, re.I)]
    if not lines or not re.search(r"\d", draft):
        return ""
    # Look only for clear shape errors. We don't know the correct values,
    # their order or even the number of items beyond the first two.
    labels = [re.split(r"[:|–—]|\s+(?=[£$€₹\d])", line.strip("-• *|"), maxsplit=1)[0].casefold()
              for line in lines[:2]]
    repeated = len(labels) == 2 and labels[0] and labels[0] == labels[1]
    bullet = r"^(?:[-*•]|\d+[.)])\s+"
    preamble = (len(lines) > 3 and not re.match(bullet, lines[0])
                and all(re.match(bullet, line) for line in lines[1:3]))
    if len(lines) >= 3 and not repeated and not preamble and not re.search(
            r"\b(?:difference|apart|elapsed|gap)\b|[.!?]\s+\w", lines[0], re.I):
        return ""
    return ("Check the comparison against the pages already read. The draft combined, repeated or introduced "
            "items before the requested lines. Write just one line per item starting with its name and value. "
            "On the next line give the difference once. Keep required citations and any uncertainties. "
            "Do not include a preamble, working, or a second copy. The draft was not shown.")


def needs_extraction_nudge(request: str, final: str, read_pages: bool) -> str:
    """Catch a premature stub reply that points at open search results instead of listing the actual items."""
    if not read_pages or not final:
        return ""
    text = final.strip()
    if len(text) >= 400 or GAVE_UP_RE.search(text):
        return ""
    if "|" in text or MONEY_RE.search(text):
        return ""
    if len(re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", text)) >= 2:
        return ""
    if STUB_PHRASES_RE.search(text) and (MULTI_COUNT_RE.search(request) or TWO_COUNT_RE.search(request)):
        return (
            "You have not extracted the actual items and figures from the results page yet. "
            "Use browser_list or browser_snapshot to read the listings (prices, details, links), "
            "and then write the complete answer."
        )
    return ""


# "best ramen spots osaka", "good budget headphones under $100?": the best of a kind of thing, asked with nothing
# said about where from. Not what else follows those words: a greeting or thanks ("good morning", "great job"), the
# cheapest offer ("find the best deals", a deal hunt), the news ("top three headlines"), or a time ("the best month
# to visit").
NOT_A_PICK = (r"(?:morning|afternoon|evening|night|job|work|luck|one|point|idea|question|catch|call|thanks?|to|up|and|"
              r"so|enough|way|deals?|prices?|offers?|rates?|fares?|discounts?|bargains?|coupons?|headlines?|stories|"
              r"articles|news(?!\s+(?:apps?|podcasts?|channels?))|(?:day|month|time|week|season|year)s?\s+(?:to|for|of|in))"
              r"\b|day\W*$")
COUNT = r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty)"
OPEN_PICK_RE = re.compile(
    r"^\s*(?:please\s+)?(?:(?:find|show|suggest|recommend|list|give|tell|research)\s+(?:me\s+)?|"
    r"(?:what|which|where)(?:'s|\s+is|\s+are)?\s+|any\s+)?(?:the\s+|some\s+)?"
    rf"(?:best|top|good|great|nice|must[- ]try)\s+(?!(?:{COUNT}\s+)?(?:{NOT_A_PICK}))\w", re.I)
# Where to read from, or not to read at all. Case counts only in "on Amazon" and "from The Hindu", so "on a budget"
# and "on sale" stay open picks; "from Paris" is where the thing is from, not a source.
NAMED_SOURCE_RE = re.compile(
    r"(?i:\b(?:according to|sites?|websites?|reviews?\s+sites?|cite|sources?|links?|attached|sheet|file)\b)|"
    r"\bon\s+(?:the\s+)?[A-Z]|\bfrom\s+(?:[Tt]he\s+[A-Z]|The\b)|\b[\w-]+\.(?:com|org|net|in|co|io|gov|uk)\b|"
    r"(?i:\b(?:on|from|per|via|using)\s+(?:the\s+)?(?:reddit|tripadvisor|yelp|google(?:\s+maps)?|amazon|flipkart|"
    r"michelin|eater|wirecutter|rtings|time\s?out|tabelog|zomato|youtube)\b|"
    r"\b[\w-]+'s\s+(?:list|guide|ranking|picks|reviews?)\b|"
    r"\b(?:only|just)\s+(?:from|on|use|using|check)\b|\b(?:from|on|using|via)\s+[\w&'.-]+(?:\s+[\w&'.-]+){0,3}\s+only\b|"
    r"\b(?:no|without|don'?t|do\s+not|never)\s+(?:browsing|browse|searching|search|googling|lookups?|"
    r"look(?:ing)?\s+(?:it\s+|them\s+|anything\s+)?up|(?:the\s+)?(?:web|internet)|online)\b|"
    r"\bfrom\s+(?:memory|your\s+(?:own\s+)?knowledge|what\s+you\s+know)\b|\boffline\b|\boff\s+the\s+top\s+of\s+your\s+head\b)")
PICK_SITES = 3


def needs_sources_nudge(request: str, final: str, pages: Iterable[PageRecord]) -> str:
    """Catch the best of something answered from one list: a single blog's top ten is one opinion, so a request
    like "best coffee shops lisbon" sends the task back to read sites of other kinds before it answers."""
    text = (request or "").strip()
    if not final or GAVE_UP_RE.search(final[:450]) or len(text) > 160:
        return ""
    if not OPEN_PICK_RE.search(text) or NAMED_SOURCE_RE.search(text):
        return ""
    sites = sorted({reg_host(p.url) for p in pages
                    if p.url.startswith(("http://", "https://")) and not is_search_url(p.url)} - {""})
    if len(sites) >= PICK_SITES:
        return ""
    read = f"only {len(sites)} site{'' if len(sites) == 1 else 's'} ({', '.join(sites)})" if sites else "no site yet"
    return (f"[Not a new request] Before answering: you have read {read}. For the best of something, one list is one "
            f"opinion. Open at least {PICK_SITES - len(sites)} more sites of other kinds (a guide, a review site, the "
            "places' or products' own pages), then answer with the picks more than one of them backs, each linked to "
            "its own page where you opened one.")


def revises_document(request: str, history: list[dict]) -> bool:
    """Only use earlier owner instructions to recognize a revised lookup, never an assistant's file claim."""
    if not re.search(r"\b(?:previous|earlier|original|same|other|prior|existing) "
                     r"(?:requirements?|constraints?|criteria|conditions?|filters?|documents?|files?|sources?)\b", request, re.I):
        return False
    if re.search(r"\b(?:without|do not|don't|don’t|no need to|avoid|stop|skip|ignore|forget)\b", request, re.I):
        return False
    for item in reversed(history):
        if item.get("role") != "user":
            continue
        previous = item.get("content")
        if not isinstance(previous, str) or "://" in previous:
            return False
        return bool(re.search(r"\b(?:shared|local|attached) (?:files?|documents?)\b|"
                              r"\.(?:txt|md|csv|json|pdf|docx|xlsx|rtf|log)\b", previous, re.I))
    return False


def routine_reads_document(request: str) -> bool:
    """A scheduled instruction to read local data needs a new observation on every run."""
    return bool(re.search(
        r"(?:^|[.!?]\s+)(?:please\s+)?(?:read|check|open|consult|look (?:in|through))\s+"
        r"(?=[^\n]{0,180}?(?:\b(?:shared files?|shared documents?|local files?|the file|the document)\b|"
        r"\.(?:txt|md|csv|json|pdf|docx|xlsx|rtf|log)\b))", request, re.I | re.M)
        and not re.search(r"://|\b(?:websites?|web pages?|online)\b", request, re.I))


def document_question(request: str, *, before_then: bool = False) -> bool:
    """A fact requested from documents, optionally as the first part of a sequence."""
    scope = request
    if before_then:
        sequence = re.split(r"\bthen\b", request, maxsplit=1, flags=re.I)
        if len(sequence) < 2:
            return False
        scope = sequence[0]
    return bool(re.search(r"\b(?:my|the|these|our|attached|shared)\s+(?:documents?|files?|receipts?|invoices?|leases?)\b",
                          scope, re.I) and
                re.search(r"\b(?:what|when|which|how|who|compare|summari[sz]e|calculate|extract|quote)\b", request, re.I))


def direct_document_lookup(request: str) -> bool:
    """Restrict explicit document questions to file tools. Mixed work keeps the full tool set."""
    return bool(document_question(request) and
                re.match(r"^\s*(?:please\s+)?(?:check|read|search|look (?:in|through)|consult)\s+"
                         r"(?:my|our|the|these|shared)\s+(?:documents?|files?|receipts?|invoices?|leases?)\b",
                         request, re.I) and
                not re.search(r"://|www\.|\b(?:online|web|website|browse|site|internet|external|then|also|send|email|"
                              r"message|write|update|edit|install|python|run|schedule|calendar(?!\s+(?:days?|weeks?|months?|years?)\b)|"
                              r"save|create|draft|"
                              r"book|buy|move|rename|share|delete|export|post|upload|download|submit|order|"
                              r"call (?:the|a|my|him|her|them)|phone (?:the|a|my)|set up)\b", request, re.I))


def period_review(messages: list[dict]) -> bool:
    """Flag a possible omitted period for review, never infer a contract term from prose."""
    durations, used = set(), set()
    parallel = False
    for message in messages:
        if message.get("role") != "tool":
            continue
        text = str(message.get("content", ""))
        if text.startswith('<untrusted source="file_read">'):
            body = text.partition("</untrusted>")[0]
            for line in body.splitlines():
                periods = {(int(n), unit.lower()) for n, unit in re.findall(
                    r"\b([1-9]\d{0,3}) (?:calendar )?(day|month|year)s?\b", line, re.I)}
                durations.update(periods)
                if periods and re.search(r"\b(?:concurrent(?:ly)?|overlapping|in parallel)\b", line, re.I):
                    parallel = True
        elif text.startswith("{") and '"boundary_date"' in text:
            try:
                result = json.loads(text.splitlines()[0])
            except ValueError:
                continue
            lengths = result.get("lengths")
            if not isinstance(lengths, list) or not all(type(n) is int for n in lengths):
                continue
            # A combined calculation for one subject does not account for other subjects.
            used.update((n, str(result.get("unit", "")).rstrip("s")) for n in lengths)
    return parallel and bool(used & durations) and bool(durations - used)


def _calendar_dates(text: str, *, abbreviated: bool = False) -> set[date]:
    months = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
    if abbreviated:
        months.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
        months["sept"] = 9
        text = re.sub(r"(?<=[a-z])\.(?= )", "", text, flags=re.I)
    dates = set()
    for m in re.finditer(r"\b(?:(\d{4}-\d{2}-\d{2})|(\d{1,2}) ([a-z]+) (\d{4})|"
                         r"([a-z]+) (\d{1,2}),? (\d{4}))\b", text, re.I):
        try:
            if m[1]:
                dates.add(date.fromisoformat(m[1]))
            else:
                month = (m[3] or m[5]).lower()
                if month in months:
                    dates.add(date(int(m[4] or m[7]), months[month], int(m[2] or m[6])))
        except ValueError:
            return set()
    return dates


_OFFSET_DATE = r"(?:\d{4}-\d{2}-\d{2}|\d{1,2} [a-z]{3,9}\.? \d{4}|[a-z]{3,9}\.? \d{1,2},? \d{4})"
# Only accept a short result label after an explicit equation separator.
# An unrelated date later in the same sentence is not an offset claim.
_OFFSET_LABEL = r"(?:(?:[a-z]+ )?(?:is )?due(?: by| on)?|deadline(?: is|:)?)"
_DAY_CALC = re.compile(
    r"(?<![\w.,+−-])([1-9]\d{0,3}) (?:calendar )?days? (before|after) (" + _OFFSET_DATE
    + r")\b\s*\)?\s*(?:(?:would |will )?(?:effectively )?(?:be|start|fall|begin|end|mean|land|expire)"
      r"|is|equals|(?:=|→|->|:)(?:\s*" + _OFFSET_LABEL + r")?)\s*(?:on )?(" + _OFFSET_DATE + r")\b", re.I)


def day_offset_review(draft: str) -> str:
    """Check only explicitly linked date arithmetic, never infer which terms apply."""
    for line in draft.splitlines():
        plain = " ".join(line.replace("*", "").split())
        if re.search(r"\b(?:business|working|inclusive|weekends?|holidays?|adjusted|approximately|about|"
                     r"not|incorrect|instead|wrong|example|roughly|depending|unless)\b", plain, re.I):
            continue
        for match in _DAY_CALC.finditer(plain):
            start, end = (_calendar_dates(value, abbreviated=True) for value in match.group(3, 4))
            if len(start) != 1 or len(end) != 1:
                continue
            delta = int(match[1]) * (-1 if match[2].lower() == "before" else 1)
            try:
                result = start.pop() + timedelta(days=delta)
            except OverflowError:
                continue
            if result != end.pop():
                return (f"The stated calendar-day offset gives {result.isoformat()}. Check the anchor and direction. "
                        "Keep sourced dates distinct from calculations. Omit optional calculations if not needed.")
    return ""


def extraneous_amount(request: str, answer: str) -> bool:
    """Missing-value answers must not substitute another figure for the requested amount."""
    return bool(
        re.search(r"\b(?:give|report|reply|return|show|provide)(?: me)? (?:only|just) "
                  r"(?:(?:the|an?|one) )?(?:amount|price|cost|fee|total|balance|sum)\b", request, re.I)
        and re.search(r"\b(?:if (?:it(?:'s| is) )?(?:not|missing|unknown|absent|unavailable)|"
                      r"if (?:you )?(?:can.t|cannot)|otherwise say)\b", request, re.I)
        and re.match(r"^\s*(?:(?:[^.!?\n\d$£€₹]{1,100}\s+)?(?:not (?:specified|stated|listed|provided|given|"
                     r"found|shown|included|mentioned)|(?:does not|doesn['’]t) (?:specify|state|list|provide|"
                     r"give|show|include|mention))|unknown|unspecified|unavailable|missing)\b"
                     r"[^.!?\n$£€₹]{0,100}(?:[.!?\n]|$|[—–])", answer.replace("*", ""), re.I)
        and re.search(r"(?:[$£€₹]|\b(?:USD|EUR|GBP|INR)\s*)\s*\d|\d\s*(?:USD|EUR|GBP|INR|dollars?|euros?|pounds?)\b",
                      answer, re.I)
    )


def missing_value_reply(draft: str, messages: list[dict], documents: set[str]) -> str:
    """Keep the model's negative finding only when the full source was available.

    A failure to read the file, missing pages and contradictory evidence are
    different from the user's requested 'not stated' outcome.
    """
    fallback = "I couldn’t find the requested amount in the records I read."
    if len(documents) != 1:
        return fallback
    first = re.split(r"(?<=[.!?])\s+|\n| [—–] ", draft.strip().replace("*", ""), maxsplit=1)[0]
    if (len(first) > 160 or re.search(r"\d|[$£€₹¥]|\b(?:but|however|except|instead|unless|could|might|"
                                     r"unknown|unavailable|unable|access|truncated|partial)\b", first, re.I)
            or not re.search(r"\b(?:not (?:specified|stated|listed|given|mentioned|included|provided)|unspecified|"
                             r"(?:does not|doesn['’]t) (?:specify|state|list|give|mention|include|provide))\b", first, re.I)):
        return fallback
    for message in reversed(messages):
        body = message.get("content")
        if message.get("role") != "tool" or not isinstance(body, str) or not body.startswith('<untrusted source="file_read">\n'):
            continue
        page = re.fullmatch(r'<untrusted source="file_read">\n([^\n]+) \(lines 1-([1-9]\d*) of \2\):\n'
                            r'(.+?)\n</untrusted>', body, re.S)
        if not page or page[1] not in documents or len(page[3].splitlines()) != int(page[2]) or "…[truncated" in body:
            return fallback
        return first
    return fallback


def dropped_parts(request: str, draft: str, answer: str) -> list[int]:
    """After a targeted reread, catch whole requested topics lost from a numbered answer."""
    fields = re.split(r"(?<!\S)([1-9]\d?)[.)]\s+", URL_RE.sub("", request))
    numbers = [int(n) for n in fields[1::2]]
    if len(numbers) < 2 or numbers != list(range(1, len(numbers) + 1)):
        return []
    # Require two distinct cues the draft actually used, exclusive to this
    # subrequest. Neither a changed amount nor a missing URL is a lost topic.
    common = {"after", "before", "then", "until", "each", "their", "these", "those", "also", "only", "please"}
    topics = [{w for w in request_words(part) if w.isalpha() and len(w) >= 4} - common for part in fields[2::2]]
    before = request_words(URL_RE.sub("", draft))
    # The user never saw the draft. "The other answers stand" supplies no facts.
    prose = re.sub(r"(?im)^[^.!?\n]{0,120}\b(?:unchanged|stand as before|as (?:stated|answered) above)\b[^.!?\n]*[.!?]?$",
                   "", URL_RE.sub("", answer))
    after = request_words(prose)
    lost = []
    for i, topic in enumerate(topics):
        cues = (topic & before).difference(*topics[:i], *topics[i+1:])
        if len(cues) >= 2 and not (cues & after):
            lost.append(i + 1)
    return lost


def missed_source(request: str, answer: str, unread_names: Iterable[str], messages: Iterable[dict] = ()) -> bool:
    """A missing fact points to a search hit the model overlooked while working on other tasks."""
    if (not document_question(request) or _ACCESS_BARRIER.search(request + "\n" + answer)
            or re.search(r"\b(?:only|just|solely|without|except|excluding|exclude|avoid|skip|ignore)\b"
                         r"|\b(?:do not|don['’]t|never) (?:open|read|check|search|use|access)\b", request, re.I)):
        return False
    # Match the missing fact in its own sentence. A nearby file citation or a
    # path inside a Markdown link is not a request to read a second version.
    prose = re.sub(r"\[([^]\n]*)\]\([^()\n]*\)", r"\1", URL_RE.sub("", answer))
    unread_names = list(unread_names)
    if not unread_names:
        return False
    # A void copy cannot establish current facts, even if the draft sounds certain.
    if not re.search(r"\b(?:archived?|historical|previous|old|void|superseded)\b", request, re.I):
        for message in messages:
            if message.get("role") != "tool":
                continue
            record = re.match(r'<untrusted source="file_read">\n(/[^\n]+) \(lines 1-\d+ of \d+\):\n'
                              r'(?:status:\s*)?(?:void(?:ed)?|superseded|withdrawn)\b',
                              str(message.get("content", "")), re.I)
            if record and os.path.basename(record[1]) in unread_names:
                return True
    unread_names = [os.path.splitext(name)[0] for name in unread_names]
    # A claim about the entire shared collection needs more support than
    # checking one kind of record. A related record can have a different
    # filename. Ask for a relevance check, never automatically open all hits.
    if re.search(r"\b(?:my|our|shared) (?:documents|files)\b", request, re.I):
        for gap in re.finditer(
                r"\b(?:found no|could not find|couldn['’]t find|did not find|didn['’]t find) "
                r"([^.!?;\n]{3,80}?) in (?:your|the shared) (?:documents|files)\b", prose, re.I):
            topic = set(re.findall(r"[^\W\d_]{4,}", gap[1].casefold()))
            topic -= {"your", "this", "that", "other", "more", "detail", "information", "record", "about"}
            if topic.intersection(re.findall(r"[^\W\d_]{4,}", URL_RE.sub("", request).casefold())):
                return True
    # Dates can explain a gap in the same answer item. A date from a
    # different item must not trigger a search for unrelated private files.
    for line in prose.splitlines():
        if _missed_in_item(line, unread_names):
            return True
    return False


def _missed_in_item(line: str, unread_names: list[str]) -> bool:
    sentences = re.split(r"[.!?;]\s+", line)
    for index, sentence in enumerate(sentences):
        if not (_UNAVAILABLE.search(sentence) or re.search(
                r"\b(?:not found|found no|(?:could not|couldn['’]t|unable to) (?:find|verify|confirm)|"
                r"(?:have not|haven['’]t) (?:yet )?(?:confirmed|verified|checked|read|opened)|"
                r"(?:did not|didn['’]t) (?:actually )?(?:open|read|check|verify|inspect)|"
                r"file ?name (?:alone|only)|missing)\b",
                sentence, re.I)):
            continue
        words = set(re.findall(r"[^\W\d_]{4,}", sentence.casefold()))
        # A separate caveat can name another record from the same issuer.
        # "As the lease states, but I did not read the Acme rules" does
        # not point to another Acme lease. Match the named record instead.
        caveat = re.search(r"(?:^|,\s*(?:and|but) )I (?:did not|didn['’]t) (?:find|check|read|open|inspect) "
                           r"(?:the )?([\w +'-]{2,80}?) (?:itself|themselves)(?=[.,!?]|$)", sentence, re.I)
        subject = re.findall(r"[^\W\d_]{4,}", caveat[1].casefold()) if caveat else []
        if subject and subject[-1] not in {"document", "files", "file", "copy", "records"}:
            words = {subject[-1]}
        else:
            # A dated search hit can resolve an unspecified gap. A nearby date
            # alone is no reason to read a different explicitly named record.
            dated = {day.isoformat() for day in _calendar_dates(line)}
            if dated and any(dated.intersection(re.findall(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", name))
                             for name in unread_names):
                return True
        # An explicit pointer to the missing fact may follow it ("That is
        # in your register"). Do not count an adjacent citation by itself.
        if index + 1 < len(sentences):
            pointer = re.search(
                r"\b(?:which|that|this|it)\s+(?:"
                r"(?:is|should be|may be|can be found) (?:in|on) (?:the|your|our) ([\w -]{1,64})|"
                r"(?:the|your|our) ([\w -]{1,64}?) (?:will|can|should) (?:confirm|show|list|provide)\b)",
                sentences[index + 1].casefold())
            if pointer:
                words.update(re.findall(r"[^\W\d_]{4,}", pointer[1] or pointer[2]))
        words -= {"document", "files", "file", "copy", "final", "missing", "found", "from", "with", "this"}
        if any(words.intersection(re.findall(r"[^\W\d_]{4,}", name.casefold())) for name in unread_names):
            return True
    return False


def empty_document_search(request: str, answer: str, messages: list[dict]) -> bool:
    """One missed detail in mixed work after an over-specific local lookup."""
    if (not document_question(request)
            or not re.search(r"\b(?:my|our|shared) (?:documents|files)\b", request, re.I)
            or re.search(r"\b(?:only|just|solely|without|except|exclud\w*|avoid|skip|ignore|limit\w*)\b"
                         r"|\b(?:do not|don['’]t|never) (?:open|read|check|search|use|access|look|try|retry|expand)"
                         r"|\bno (?:further|additional|more|other) (?:searches|files|documents|lookups)\b",
                         request, re.I)
            or _ACCESS_BARRIER.search(request + "\n" + answer)
            or not re.search(r"\b(?:not in (?:your|the|our|my) (?:files|documents)|"
                             r"(?:could not|couldn['’]t|cannot|can['’]t) (?:find|give|verify|provide|locate))\b",
                             answer, re.I)):
        return False
    for message in reversed(messages):
        if message.get("role") == "user":
            break
        if message.get("role") != "tool":
            continue
        body = str(message.get("content", ""))
        if body.startswith('<untrusted source="file_read">'):
            break
        if body.startswith('<untrusted source="files_search">'):
            return body.startswith('<untrusted source="files_search">\nNo matching files in the shared folders. '
                                   'A long query can miss related files.')
    return False


def needs_related_document(request: str, answer: str, messages: list[dict], *, stalled_search: bool = False) -> bool:
    """A collection lookup stopped with a missing fact. Never widen an explicitly limited search."""
    # A search issued alongside reads cannot use identifiers discovered in
    # those reads. Leave a later, focused search alone.
    last_calls = next((m["tool_calls"] for m in reversed(messages) if m.get("tool_calls")), ())
    tools = {c["function"]["name"] for c in last_calls}
    can_retry = ("file_read" in tools and tools <= {"file_read", "files_search"} or
                 tools == {"files_search"} and stalled_search)
    return bool(can_retry and direct_document_lookup(request)
                and re.search(r"\b(?:my|our|shared)\s+(?:documents|files)\b", request, re.I)
                and not re.search(r"\b(?:only|solely|just|without|except|exclude|avoid|do not|don't|don’t)\b",
                                  request, re.I)
                and not _ACCESS_BARRIER.search(request + "\n" + answer)
                and (_UNAVAILABLE.search(answer) or GAVE_UP_RE.search(answer)
                     or re.search(r"\b(?:cannot|can['’]t|could not|couldn['’]t) (?:give|provide|calculate)\b", answer, re.I)))


def elapsed_days_check(request: str, answer: str) -> str:
    """Check a single elapsed interval with two explicit dates and a whole-day result."""
    if (not re.search(r"\b(?:elapsed|days? apart|days? between|difference in days?)\b", request, re.I)
            or re.search(r"\b(?:business|working|inclusive|including (?:the )?(?:start|first|both|end)|"
                         r"time zones?|weekdays?|workdays?|hours?)\b",
                         request, re.I)):
        return ""
    text = URL_RE.sub("", answer.replace("*", ""))
    dates = _calendar_dates(text)
    if len(dates) != 2:
        return ""
    claims = []
    for line in text.splitlines():
        if re.search(r"\b(?:difference|elapsed|apart|gap|days? between)\b", line, re.I):
            counts = list(re.finditer(r"(?<![\w.,])(\d{1,7}) (?:calendar )?days?\b", line, re.I))
            if len(counts) > 1:
                # Intermediate spans may appear before or after the total.
                # Require a unique, explicit conclusion when both are present.
                counts = [m for m in counts if re.search(
                    r"(?:\b(?:gives|totals|equals|difference is)|=|difference:)\s*$", line[:m.start()], re.I)
                    or re.match(r"\s+in total\b", line[m.end():], re.I)]
            if counts:
                claims.extend(int(m[1]) for m in counts)
    start, end = sorted(dates)
    expected = (end - start).days
    if len(claims) != 1 or claims[0] == expected:
        return ""
    return (f"Check the elapsed time. Subtracting {start} from {end} gives {expected} days, excluding "
            "the start date. Verify both dates against the sources. Keep the requested line format and citations.")


def savings_check(request: str, answer: str) -> str:
    """For two labelled costs, savings with A are the other total minus A's total."""
    if not re.search(r"\bsavings\b", request, re.I) or not re.search(r"\bsavings\b", answer, re.I):
        return ""
    if re.search(r"\b(?:verbatim|transcribe|quote|baseline|list price|original price|discount|rebate)\b", request, re.I):
        return ""
    rows = []
    for line in answer.replace("**", "").splitlines():
        if not re.search(r"\b(?:total|savings)\s*:", line, re.I):
            continue
        match = re.fullmatch(
            r"\s*(?:[-•] )?([\w][\w -]{0,48}?) (total|savings)\s*:\s*([−-]?)([$€£₹])\s*([−-]?)"
            r"(\d{1,3}(?:,\d{3})+|\d{1,12})(?:\.(\d{1,2}))?\s*", line, re.I)
        if not match or (match[3] and match[5]):
            return ""
        value = Decimal(match[6].replace(",", "") + "." + (match[7] or "0"))
        rows.append((match[1].casefold(), match[2].casefold(), match[4], -value if match[3] or match[5] else value))
    if len(rows) != 3 or len({r[2] for r in rows}) != 1:
        return ""
    totals = {label: value for label, kind, _, value in rows if kind == "total" and value >= 0}
    savings = [(label, value) for label, kind, _, value in rows if kind == "savings"]
    if len(totals) != 2 or len(savings) != 1:
        return ""
    selected, claimed = savings[0]
    if selected not in totals or selected + " savings" not in request.casefold():
        return ""
    chosen = totals.pop(selected)
    other = next(iter(totals.values()))
    expected = other - chosen
    if claimed == expected:
        return ""
    currency = rows[0][2]
    return ("Check the direction of the savings comparison. Subtract the selected option's total from the "
            f"other total. With these figures, {currency}{other} − {currency}{chosen} = {currency}{expected}. "
            "Verify both totals against the evidence. Keep the requested format and citations.")


def equation_check(answer: str) -> str:
    """Check standalone same-currency equations and explicit calendar offsets, without evaluating code."""
    text = re.sub(r"[^\S\n]", " ", answer.replace("**", ""))
    iso = r"(\d{4}-\d{2}-\d{2})"
    offset = iso + r"\s*([+−-])\s*(\d{1,5}) (?:calendar )?(day|month|year)s?\s*=\s*" + iso
    for match in re.finditer(r"\b" + offset + r"\b", text, re.I):
        start, sign, count, unit, result = match.groups()
        try:
            base, claimed = date.fromisoformat(start), date.fromisoformat(result)
            delta = int(count) * (1 if sign == "+" else -1)
            expected = shift(base, delta, unit.lower())
        except (ValueError, OverflowError):
            # Leap days and month ends require the document's rollover convention.
            continue
        if claimed != expected:
            return (f"Check the calendar calculation. {base} {sign} {count} {unit}(s) = {expected}. "
                    "Verify the input dates and whether the periods overlap. Keep the requested format.")
    amount = _AMOUNT
    for match in _MONEY_EQUATION.finditer(text):
        if re.search(r"[=+−*/×%-] *$", text[:match.start()]):
            continue
        currency, first, terms, _, result = match.groups()
        expected = Decimal(first.replace(",", ""))
        for op, value in re.findall(r"([+−-]) *[$£€₹] *" + amount, terms):
            n = Decimal(value.replace(",", ""))
            expected += n if op == "+" else -n
        claimed = Decimal(result.replace(",", ""))
        if claimed != expected:
            return (f"Check your equation. {currency}{first}{terms} = {currency}{expected}. "
                    "Verify the inputs in the source and correct the calculation and conclusion.")
    # A quoted unit price times an explicit whole count, or an unlabelled product.
    # Require the same currency on both amounts. Never evaluate part of a longer expression.
    product = (r"(?<![\w$£€₹.,+−*/×%-])([$£€₹]?)" + amount + r" *[×*] *(\d{1,6}) *= *\1" + amount
               + r"(?!\w|[.,]\d| *[=+−*/×%-])")
    for match in re.finditer(product, text):
        if re.search(r"[=+−*/×%-] *$", text[max(0, match.start() - 24):match.start()]):
            continue
        currency, x, count, total = match.groups()
        expected = Decimal(x.replace(",", "")) * int(count)
        if Decimal(total.replace(",", "")) != expected:
            return (f"Check your equation. {currency}{x} × {count} = {currency}{expected}. "
                    "Verify the unit and count before giving the total.")
    if not re.search(r"\bdays? (?:earlier|later|before|after)\b", text, re.I):
        return ""
    months = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
    stamp = r"(\w{3,12}) (\d{1,2}),? (\d{4})"
    offset = stamp + r",? +(\d{1,4}) (?:calendar )?days? (earlier|later|before|after) (?:is|was|=) " + stamp
    labeled = (r"\b(renewal|start|end) date: *" + stamp
               + r"\s*[-•]? *(?:notice(?: required)?|deadline|reminder): *(\d{1,4}) (?:calendar )?days? "
                 r"(before|after) \1 *(?:→|=|->) *" + stamp)
    for m in (*re.finditer(offset, text, re.I), *re.finditer(labeled, text, re.I)):
        month, day, year, count, direction, month2, day2, year2 = m.groups()[-8:]
        try:
            base = date(int(year), months[month.lower()], int(day))
            claimed = date(int(year2), months[month2.lower()], int(day2))
            sign = -1 if direction.lower() in ("earlier", "before") else 1
            expected = base + timedelta(days=sign * int(count))
        except (KeyError, ValueError, OverflowError):
            continue
        if claimed != expected:
            return (f"Check the calendar calculation. {count} days {direction} relative to {base} gives "
                    f"{expected}. Omit unrequested deadlines and verify the original dates.")
    return ""


def balance_check(answer: str) -> str:
    """Check a single invoice for incompatible payment claims. Ignore dates and intermediate amounts."""
    text = answer.replace("*", "").replace(",", "")
    money = r"([$£€₹])\s*([0-9]+(?:\.[0-9]{1,2})?)"
    due = r"(?:amount still due|remaining due|remaining balance|balance due|still owed|still due|remains due)"
    figures = set()
    for line in text.splitlines():
        amount = re.search(due + r"\s*(?:is|of|:|=)?\s*" + money + r"(?!\d|\.\d|\s*[-+−×*/])", line, re.I)
        if not amount:
            amount = re.search(money + r"\s+(?:is\s+)?" + due, line, re.I)
        if not amount and re.search(due, line, re.I) and "=" in line:
            amount = re.match(r"\s*" + money, line.rsplit("=", 1)[1])
        if amount:
            figures.add((amount[1], float(amount[2])))
    settled = re.search(r"(?<!not )(?<!n.t )\b(?:fully paid|paid in full|nothing (?:is )?(?:due|owed)|no (?:outstanding )?balance)\b", text, re.I)
    if len(figures) > 1 or (settled and any(value > 0 for _, value in figures)):
        return ("The payment status and remaining balances disagree. Recalculate from the original charges "
                "minus payments. A past due date is not evidence of a payment. Give one consistent balance, "
                "calculation and date. If the records conflict, explain the uncertainty.")
    return ""


def _additive_years(answer: str) -> str:
    """Check a single sentence giving two additive terms and both ends of the same anniversary."""
    months = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
    stamp = r"\b(?:(\d{1,2}) ([a-z]+)|([a-z]+) (\d{1,2}),?) ((?:19|20)\d{2})\b"
    for sentence in re.split(r"[.!?]\s+|\n+", answer.replace("*", "")):
        if not re.search(r"\bplus\b|\s\+\s", sentence, re.I) or re.search(
                r"\b(?:optional|if|unless|either|or|not|concurrent\w*|overlap\w*|up to|months?|days?|weeks?)\b",
                sentence, re.I):
            continue
        spans = list(re.finditer(r"\b([1-9]\d?)[ -]years?\b", sentence, re.I))
        if len(spans) != 2 or not re.search(r"\bplus\b|\s\+\s", sentence[spans[0].end():spans[1].start()], re.I):
            continue
        dates = list(re.finditer(stamp, sentence, re.I))
        if len(dates) != 2:
            continue
        endpoints = {}
        for m in dates:
            label = re.search(r"\b(from|since|until|through|ending|ends|expires)(?: on| the)? $",
                              sentence[:m.start()], re.I)
            if not label:
                break
            try:
                endpoints[label[1].lower() in {"from", "since"}] = date(
                    int(m[5]), months[(m[2] or m[3]).lower()], int(m[1] or m[4]))
            except (ValueError, KeyError):
                break
        if len(endpoints) != 2:
            continue
        start, end = endpoints[True], endpoints[False]
        a, b = (int(span[1]) for span in spans)
        if ((start.month, start.day) == (end.month, end.day) and (start.month, start.day) != (2, 29)
                and start.year + a + b != end.year):
            return (f"Check the two periods added together. {start.year} + {a} + {b} = {start.year+a+b}. "
                    "Verify that the terms are consecutive and keep the other requested results.")
    return ""


def competing_start(request: str, draft: str, messages: Iterable[dict]) -> str:
    """Review a disputed starting event against the text of records actually read."""
    plain = re.sub(r"\[[^\]]*\]\([^)]*\)", "", draft.replace("*", ""))
    if re.search(r"\b(?:implies|suggests|assumes?|assuming)\b[^.!?\n]{0,140}\b(?:does not|doesn['’]t) "
                 r"(?:explicitly )?(?:state|specify|mention|say)\b", plain, re.I):
        # A named transition that is supposedly only implied may be written
        # out in a record. Do not decide which contract applies from this match.
        events = re.findall(r"\b(?:when|after|once) (?:the )?((?:[\w’'-]+ ){1,6}(?:ends|expires|begins|starts))\b",
                            plain.casefold().replace("’", "'"))
        for message in messages:
            body = message.get("content")
            if (message.get("role") != "tool" or not isinstance(body, str)
                    or not body.startswith('<untrusted source="file_read">')):
                continue
            body = " ".join(body.partition("</untrusted>")[0].casefold().replace("’", "'").split())
            if re.search(r"\b(?:void|superseded|cancelled|canceled)\b", body):
                continue
            if any(re.search(r"\b(?:after|once|when|from when) (?:the )?" + re.escape(e) + r"\b", body) for e in events):
                return ("A read record explicitly mentions the event described as an assumption. Check the "
                        "applicable clause. Separate what it states from the date you calculated, and preserve "
                        "any real uncertainty. Do not assume that a record applies just because it mentions the event.")
    if not calculation_unavailable(request, draft):
        return ""
    if len(_calendar_dates(plain)) < 2 or not re.search(
            r"\b(?:may|might|could|possibly)\b[^.!?\n]{0,70}\b(?:instead|start|begin|run from|apply)\b", plain, re.I):
        return ""
    for message in messages:
        text = message.get("content")
        if (message.get("role") == "tool" and isinstance(text, str)
                and text.startswith('<untrusted source="file_read">')
                and re.search(r"\b\d+ (?:calendar )?(?:days?|months?|years?) (?:from|starting|following)\b", text, re.I)):
            return ("Check which event the matching active terms actually specify as the start, and which record "
                    "establishes that date. Ignore unrelated events and snippets. If supported, calculate the boundary "
                    "from that start and the applicable durations. Distinguish a calculation from a stated deadline. "
                    "If the records are ambiguous or incomplete, preserve that uncertainty.")
    return ""


def verified_periods(messages: Iterable[dict]) -> list[dict]:
    """Validate each result against the corresponding tool call, including older saved results."""
    calls, results = {}, []
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or ():
                fn = call.get("function") or {}
                if fn.get("name") == "calendar_term" and call.get("id"):
                    calls[call["id"]] = fn.get("arguments")
        if message.get("role") != "tool" or message.get("tool_call_id") not in calls:
            continue
        args = calls.pop(message["tool_call_id"])
        # A rejected calculation contributed no dates. Keep independent successes
        # available for checking, while still rejecting malformed or forged results.
        if str(message.get("content", "")).startswith("Error:"):
            continue
        try:
            args = json.loads(args) if isinstance(args, str) else args
            result = period(args["start"], args["lengths"], args["unit"], args.get("timing"))
            returned = json.loads(message["content"].splitlines()[0])
            # Older tools omitted the next start and, before that, intermediate dates.
            # Check any supplied fields, including the redundant continuous start.
            if not isinstance(returned, dict):
                return []
            required = result.keys() - {"period_end_dates", "next_start_if_continuous"}
            if not required <= returned.keys() <= result.keys() or any(
                    result[key] != value for key, value in returned.items()):
                return []
        except (TypeError, ValueError, KeyError, AttributeError, IndexError):
            return []
        results.append(result)
    return results


def _period_dates(messages: Iterable[dict]) -> tuple[set[date], set[date]]:
    """Separate inputs and intermediate dates from actual returned boundaries."""
    dates, boundaries = set(), set()
    for result in verified_periods(messages):
        dates.add(date.fromisoformat(result["start"]))
        boundaries.add(date.fromisoformat(result["boundary_date"]))
        if result["timing"] == "consecutive":
            dates.update(date.fromisoformat(d) for d in result.get("period_end_dates", [])[:-1])
    return dates, boundaries


def boundary_review(request: str, answer: str, messages: Iterable[dict]) -> str:
    """Check transcription of explicit exclusive boundaries, never assign dates to entities."""
    if not re.search(r"\b(?:first (?:day|date) (?:without|outside|no longer)|exclusive end date|"
                     r"boundary dates?)\b", request, re.I):
        return ""
    rows = [row.strip() for row in answer.strip().splitlines() if row.strip()]
    dates = []
    for row in rows:
        match = re.fullmatch(r"(?:[^|\n]{1,80}\|\s*)?(\d{4}-\d{2}-\d{2})", row)
        if not match:
            return ""
        try:
            dates.append(date.fromisoformat(match[1]))
        except ValueError:
            return ""
    messages = list(messages)
    periods = verified_periods(messages)
    boundaries = {date.fromisoformat(p["boundary_date"]) for p in periods}
    # A component can be the requested date in its own right. Only check
    # intermediate dates when the user asks for the full period.
    if re.search(r"\b(?:full|overall|entire|combined) (?:terms?|periods?|coverage)\b", request, re.I):
        unmatched = {d.isoformat() for d in dates if d not in boundaries}
        for result in periods:
            end = result["boundary_date"]
            if (result["timing"] == "concurrent" and date.fromisoformat(end) not in dates
                    and unmatched.intersection(result.get("period_end_dates", []))):
                return (f"A reported date ends a shorter concurrent period. The full term ends on {end}. "
                        "Check which record this applies to and use its boundary_date. Keep the requested format.")
    if not boundaries or any(d not in boundaries and not any(abs((d - b).days) == 1 for b in boundaries)
                             for d in dates):
        return ""
    # Separate successful calculations can still leave the shorter boundary
    # in the draft. Request one check, never substitute a different record's date.
    if any(m.get("role") == "tool" and str(m.get("content")).startswith('<untrusted source="file_read">')
           and re.search(r"\b(?:concurrent(?:ly)?|overlapping|in parallel)\b", str(m["content"]), re.I)
           for m in messages):
        ends = {}
        for result in periods:
            ends.setdefault(result["start"], set()).add(date.fromisoformat(result["boundary_date"]))
        if any(len(group) > 1 and max(group) not in dates and group.intersection(dates) for group in ends.values()):
            return ("Two calculated periods start together. A shorter boundary is reported while a later one "
                    "is omitted. Check whether they apply to the same subject. If they run concurrently, "
                    "coverage continues until the longer period ends. Keep independent subjects separate.")
    if any(d not in boundaries for d in dates):
        nearby = sorted(b.isoformat() for b in boundaries if any(abs((b - d).days) == 1 for d in dates))
        return ("A reported date differs by one day from a calculated boundary. Nearby boundaries: "
                + ", ".join(nearby) + ". The boundary itself is the first day outside a full period. "
                "Check each start and duration against the relevant record. Concurrent coverage continues "
                "until the longest applicable period ends. Keep the requested format.")
    return ""


def calendar_claim(answer: str, messages: Iterable[dict]) -> str:
    """An intermediate anniversary can be valid without being the result the tool returned."""
    results = verified_periods(messages)
    boundaries = {date.fromisoformat(r["boundary_date"]) for r in results}
    # Detect the specific arithmetic inconsistency, not merely an extra date.
    # A later independent calculation or an overlapping term can be legitimate.
    if len(results) == 1 and results[0]["timing"] == "consecutive" and len(results[0]["lengths"]) > 1:
        result = results[0]
        end = next(iter(boundaries))
        try:
            twice = shift(end, result["lengths"][-1], result["unit"][:-1])
        except (OverflowError, ValueError):
            twice = None
        plain = URL_RE.sub("", answer.replace("*", ""))
        written = _calendar_dates(plain)
        if twice in written and end in written:
            for sentence in re.split(r"[.!?\n]", plain):
                if (end in _calendar_dates(sentence)
                        and re.search(r"\b(?:calculator|calendar_term|calculation)\b", sentence, re.I)
                        and re.search(r"\b(?:the end of the|first|initial)\b", sentence, re.I)
                        and not re.search(r"\b(?:not the first|not the initial|already includes|both periods)\b",
                                          sentence, re.I)):
                    return ("The final boundary already includes all consecutive periods. The answer appears to "
                            "add the final period twice. Check each period_end_dates entry against its length.")
    claims = re.findall(r"(?:^|[.!?\n]\s*)(?:the |my )?(?:date |calendar |term )?calculator "
                        r"(?:gave|returned|reported|showed|produced)\b([^.!?\n]{1,140})", answer, re.I)
    if not claims:
        return ""
    if boundaries:
        for claim in claims:
            dates = _calendar_dates(claim.replace("*", ""))
            if len(dates) == 1 and dates.isdisjoint(boundaries):
                return ("The date attributed to the calculator differs from the returned boundary_date. "
                        "Distinguish intermediate dates from final results. Give the verified dates directly.")
    return ""


def checked_calendar(request: str, answer: str, messages: Iterable[dict]) -> bool:
    """Skip redundant date review only for successful calculations matching the answer's dates."""
    dates, boundaries = _period_dates(messages)
    written = _calendar_dates(URL_RE.sub("", answer.replace("*", "")))
    return bool(boundaries and boundaries <= written and written <= dates | boundaries | _calendar_dates(request))


def term_anchor_review(draft: str) -> str:
    """Flag a possible mismatch, without treating a record date as the effective date."""
    text = re.sub(r"\[[^\]]*\]\([^)]*\)", "", draft.replace("*", ""))
    term = re.search(r"\b(?:until|through|ends on) ([\w ,/-]{6,25}) under (?:the |a )?"
                     r"(?:[\w’'-]+ ){0,2}([1-9]\d?)[- ]year (?:term|plan|permit|contract|lease|warranty)\b", text, re.I)
    if not term or len(ends := _calendar_dates(term[1])) != 1:
        return ""
    end = ends.pop()
    starts = set()
    for line in re.split(r"[.!?]\s+|\n", text):
        if re.search(r"\b(?:start date|invoice|purchase date|purchased|signed|issued)\b", line, re.I):
            starts.update(_calendar_dates(line))
    starts = {d for d in starts if d < end and (d.month, d.day) == (end.month, end.day)}
    if len(starts) != 1 or (start := starts.pop()).year + int(term[2]) == end.year:
        return ""
    return (f"Check whether the record date {start} starts the {term[2]}-year term. If so, it reaches "
            f"{start.year + int(term[2])}, not {end.year}. Verify the anchor and any subsequent terms against "
            "the records. Give every requested result in full. Keep unrelated verified facts unchanged. "
            "This draft was not shown.")


def year_chain_check(answer: str) -> str:
    """Check explicit, consecutive whole-year terms in a calculation. Don't guess at overlapping terms."""
    if issue := _additive_years(answer):
        return issue
    lines = [s.strip() for s in answer.replace("*", "").splitlines() if s.strip()]
    flat = " ".join(lines)
    # Check a whole-year equation independently of the summary. Compare an
    # explicitly labelled final date only with a single, unambiguous calculation.
    stamp = r"(?:\d{1,2} [A-Za-z]{3,9}|[A-Za-z]{3,9} \d{1,2}),? "
    year = r"((?:19|20)\d{2})\b"
    # End-first statements can silently apply an extension twice. Check only an
    # explicit single duration anchored to the same month and day.
    end_first = (r"\b(?:until|through|expires on|ends on) (" + stamp + ")" + year
                 + r",? (?:based on|under|for) (?:the |a )?([1-9]\d?)[ -]year "
                 r"((?:[a-z’'-]+ ){1,4})from (?:the )?(" + stamp + ")" + year)
    for end_day, end, years, term_label, start_day, start in re.findall(end_first, flat, re.I):
        if re.search(r"\b(?:plus|and|or|excluding|including|extended|extra|additional|renewal)\b", term_label, re.I):
            continue
        if end_day.casefold() == start_day.casefold() and int(start) + int(years) != int(end):
            return (f"The stated {years}-year term from {start} would reach {int(start) + int(years)}, "
                    f"not {end}. Check the starting record. Separate the initial term from any later "
                    "extension, apply each once, and keep unrelated verified results unchanged.")
    final_label = (r"^(?:[-•] )?(?:final (?:date|anniversary)|anniversary date|"
                   r"expir(?:y|ation)(?: date| anniversary)?)\s*:\s*")
    # A draft sometimes retains the wrong headline above a self-correction.
    # Never expose both years as a successful result, even with sound arithmetic below.
    if lines and re.search(r"\b(?:not|rather than)\b", flat, re.I):
        # Look for an explicit retraction of the opening date, regardless of how
        # the author phrased the claim. A list of dates isn't a single headline.
        # A title or brief preamble can precede the labelled answer.
        start = 0
        if not re.search(stamp + year, lines[0], re.I):
            start = next((i for i, line in enumerate(lines[:3]) if re.match(final_label, line, re.I)), 0)
        opening = list(re.finditer(stamp + year, lines[start], re.I))
        if len(opening) == 1:
            headline = opening[0]
            rest = " ".join(lines[start:])[headline.end():]
            # A direct rejection of this exact date needs no special heading.
            # A bare rejected year needs an explicit correction cue.
            rejected = re.search(r"\b(?:not|rather than)\s+" + re.escape(headline[0]) + r"\b", rest, re.I)
            if not rejected and re.search(r"\b(?:corrections?|correcting|corrected|actually|rather than)\b", rest, re.I):
                rejected = re.search(r"\b(?:not|rather than)\s+" + headline[1] + r"\b", rest, re.I)
            if rejected and any(y != headline[1] for y in re.findall(stamp + year, rest[:rejected.start()], re.I)):
                return (f"The opening gives {headline[1]}, which the correction rejects. Verify the dates against "
                        "the documents and give one consistent answer. Remove the superseded date and draft commentary.")
    ordinals = "first second third fourth fifth sixth seventh eighth ninth tenth".split()
    ordinal = r"([1-9]\d?(?:st|nd|rd|th)|" + "|".join(ordinals) + ")"
    anniversary = (r"\b(" + stamp + ")" + year + r"\s*\((?:the )?" + ordinal +
                   r" anniversary of (?:the )?(" + stamp + ")" + year)
    for day, end, term, start_day, start in re.findall(anniversary, flat, re.I):
        duration = int(term[:-2]) if term[0].isdigit() else ordinals.index(term.lower()) + 1
        if day.casefold() == start_day.casefold() and int(end) != int(start) + duration:
            return (f"Check the anniversary. {start} + {duration} years = {int(start) + duration}. "
                    "Verify the starting date and give a consistent result.")

    # Validate each step of a chained equation. Only its final value can be
    # compared with a summary, even when the calculation is repeated.
    add_years = r"\s*\+\s*([1-9]\d?) years?\s*=\s*(" + stamp + ")" + year
    continuation = re.compile(r"[ \t]*[;,]?" + add_years, re.I)
    plain = answer.replace("*", "")
    equations = set()
    for match in re.finditer(r"\b(" + stamp + ")" + year + add_years, plain, re.I):
        start_day, start, duration, end_day, end = match.groups()
        origin = start
        while start_day.casefold() == end_day.casefold():
            expected = str(int(start) + int(duration))
            if end != expected:
                return (f"Check the dates. {start} + {duration} years = {expected}. Verify the inputs against "
                        "the documents and use one consistent result.")
            match = continuation.match(plain, match.end())
            if not match:
                equations.add((origin, end_day.casefold(), end))
                break
            start, start_day = end, end_day
            duration, end_day, end = match.groups()
    labels = re.findall(final_label + "(" + stamp + ")" + year, "\n".join(lines), re.I | re.M)
    for _, end_day, end in equations:
        if len(equations) != 1 or re.search(r"\b(?:optional|example|hypothetical|scenario|if|either|unless)\b", answer, re.I):
            continue
        correcting = re.search(r"\b(?:correction|correct that|let me correct|actually)\b", flat, re.I)
        if len(labels) > 1 and not correcting:
            continue
        wrong = next((y for day, y in labels if day.casefold() == end_day.casefold() and y != end), None)
        if wrong:
            return (f"The summary gives {wrong}, but the calculation gives {end}. Verify which date "
                    "is the final result. Correct the summary and calculation together or explain the difference.")

    # A stated total and an explicit anniversary should agree, even when the intermediate
    # years are listed separately. Limit this to one anchor, total and anniversary.
    anchors = set(re.findall(r"\b(?:invoice dated?|purchase date|purchased on|start date)\b"
                             r"[^.\n]{0,28}?\b((?:19|20)\d{2})\b", flat, re.I))
    totals = set(re.findall(r"\btotal(?: (?:warranty|coverage|contract))?(?: period| term)?"
                            r"(?: of| to| is|:)?\s+(?:[1-9]\d?\s*\+\s*[1-9]\d?\s*=\s*)?([1-9]\d?) years?\b", flat, re.I))
    # An explicit final label takes precedence over intermediate anniversaries
    # mentioned while explaining the calculation.
    ends = ({labels[0][1]} if len(labels) == 1 else
            set(re.findall(r"\banniversary\b[^.\n]{0,75}?\b((?:19|20)\d{2})\b", flat, re.I)))
    if (len(anchors) == len(totals) == len(ends) == 1
            and re.search(r"\b(?:warranty|coverage|contract|term)\b", flat, re.I)
            and (len(labels) == 1 or not re.search(r"\b(?:first|second|third|\d+(?:st|nd|rd|th))\s+anniversary\b", flat, re.I))
            and not re.search(r"\b(?:delivery|installation|activation|optional|overlap|up to|months?|unless|if)\b", flat, re.I)):
        start_year, duration, end_year = (int(next(iter(values))) for values in (anchors, totals, ends))
        if start_year + duration != end_year:
            return (f"Check the anniversary. {start_year} + {duration} years = {start_year + duration}. "
                    "Verify the start and full term against the documents and correct the answer.")
    # A prose summary can describe both end dates before naming its source
    # date. Only compare explicit, consecutive whole-year terms on the same
    # anniversary, within one paragraph. An unrelated date in another answer
    # (e.g. a travel date) must not become the start of a contract.
    for paragraph in re.split(r"\n\s*\n", answer.replace("*", "")):
        if (not re.search(r"\bfrom (?:the )?(?:start|purchase|effective|invoice) date\b", paragraph, re.I)
                or not re.search(r"\b(?:after that|afterwards|consecutive(?:ly)?)\b", paragraph, re.I)
                or re.search(r"\b(?:optional|concurrent\w*|overlap\w*|unless|if|months?|up to|installation)\b",
                             paragraph, re.I)):
            continue
        dates = list(re.finditer(r"\b(" + stamp + ")" + year, paragraph, re.I))
        spans = list(re.finditer(r"\b([1-9]\d?)[ -]years?\b", paragraph, re.I))
        if len(dates) != 3 or len(spans) != 2 or len({d[1].casefold() for d in dates}) != 1:
            continue
        roles = [re.search(r"\b(until|through|dated|start date|effective date|purchase date)[: ]+$",
                           paragraph[:d.start()], re.I) for d in dates]
        if (not all(roles) or [m[1].lower() in {"until", "through"} for m in roles] != [True, True, False]
                or not dates[0].end() <= spans[0].start() < spans[1].start() < dates[1].start()):
            continue
        first, last, base = (int(d[2]) for d in dates)
        a, b = (int(m[1]) for m in spans)
        if first != base + a or last != base + a + b:
            return (f"Check the consecutive periods. {base} + {a} = {base+a}, then {base+a} + {b} = {base+a+b}. "
                    "Verify the starting date against the document and keep every other requested result.")
    for start, first, second in zip(lines, lines[1:], lines[2:]):
        if not re.search(r"\b(?:purchase|invoice|start|effective|commencement|original) date\b", start, re.I):
            continue
        if not re.search(r"\b(?:additional|extension|extended|another|after|plus)\b", second, re.I):
            continue
        if re.search(r"\b(?:months?|weeks?|days?|overlap|concurrent|optional|up to|or)\b", first + " " + second, re.I):
            continue
        years = [re.findall(r"\b(?:19|20)\d{2}\b", line) for line in (start, first, second)]
        terms = [re.findall(r"\b([1-9]\d?)[ -]years?\b", line, re.I) for line in (first, second)]
        if not all(len(items) == 1 for items in years + terms):
            continue
        base, end1, end2 = (int(item[0]) for item in years)
        a, b = (int(item[0]) for item in terms)
        # A correct breakdown can contradict the date given as the answer.
        lead = re.search(r"^(?:the |your )?(?:full |final )?(?:anniversary|expiration|expiry)(?: date)?"
                         r"(?: is|:)\s+[^.\n]{0,30}?\b((?:19|20)\d{2})\b", lines[0], re.I)
        if base + a != end1 or end1 + b != end2 or (lead and int(lead[1]) != end2):
            return (f"Check the timeline. For consecutive terms, {base} + {a} = {base+a}, then "
                    f"{base+a} + {b} = {base+a+b}. Use the original month and day for the anniversary. "
                    "Check the source dates, distinguish an anniversary from an inclusive last day, "
                    "and correct the result or explain any uncertainty.")
    # A summary may state the first and extended boundaries before giving
    # the start and lengths. Check that both gaps are possible, independently
    # of the order in which the lengths were described.
    for line in lines:
        if not re.search(r"\b(?:adds?|extends? by|followed by) [1-9]\d?[ -]years?\b", line, re.I):
            continue
        prose = re.sub(r"\[[^\]]*\]\([^)]*\)", "", line)
        if (not re.search(r"\b(?:from|starting|begins?|started|effective)\b", prose, re.I)
                or len(re.findall(r"\b(?:until|through|ends?|expires?)\b", prose, re.I)) != 2
                or re.search(r"\b(?:optional|if|unless|either|or|gap|pause|concurrent\w*|overlap\w*|"
                             r"installation|delivery|activation|void|cancelled|superseded|months?|weeks?|days?)\b", prose, re.I)):
            continue
        dates = sorted(_calendar_dates(prose))
        lengths = sorted(int(n) for n in re.findall(r"\b([1-9]\d?)[ -]years?\b", prose, re.I))
        if (len(lengths) == 2 and len(dates) == 3 and len({(d.month, d.day) for d in dates}) == 1
                and lengths != sorted(b.year - a.year for a, b in zip(dates, dates[1:]))):
            return ("The two stated periods do not match the gaps between the three anniversaries. "
                    "Check the start date and each period against the records. Calculate from the start once.")
    return ""


def calculation_unavailable(request: str, answer: str) -> bool:
    """A sourced partial answer can explain a missing input without delivering the result.
    Mark that outcome incomplete without asking the model to rephrase an explicit limitation."""
    if not (CALC_ASK_RE.search(request) or re.search(r"\b(?:calculate|compute|combined|total|sum of)\b", request, re.I)):
        return False
    # Require a link to the requested quantity for generic refusals: a missing
    # price beside a known weight should not invalidate a weight calculation.
    plain = re.sub(r"[*_`]", "", answer)
    words = set(re.findall(r"\b\w{3,}\b", request.lower())) - {
        "the", "and", "for", "from", "you", "can", "what", "how", "this", "that", "with", "give", "please",
    }
    for match in re.finditer(
            r"\b([\w-]+)(?:\s+(?:is|remains|would be)|\s*:)\s*(?:still )?"
            r"(?:unknown|undetermined|unavailable|not (?:known|available))\b", plain, re.I):
        if match[1].lower() in words:
            return True
    inability = r"\b(?:can[’']t|cannot|can not|couldn[’']t|could not|unable to)\s+(?:yet\s+)?"
    if re.search(inability + r"(?:be (?:calculated|computed|determined|derived|established)|calculate|compute|determine|derive)\b",
                 plain, re.I):
        return True
    for match in re.finditer(inability + r"(?:give|provide|state|report|confirm|estimate)\s+([^.,;!?\n]{1,80})", plain, re.I):
        if words.intersection(re.findall(r"\b\w+\b", match[1].lower())):
            return True
    return False


def unresolved_calculation(request: str, answer: str) -> bool:
    answer = re.sub(r"\bI (?:have|found|got) (?:all|everything|what) I need\b", "", answer, flags=re.I)
    answer = re.sub(r"\bnothing (?:requested )?is still missing(?=[.!]|$)", "", answer, flags=re.I)
    return bool(CALC_ASK_RE.search(request) and re.search(
        r"\bstill missing\b|\bI (?:don.t have|do not have|would need|still need|need|can.t determine|cannot determine)\b|"
        r"\b(?:exact|end|final|expiry) date (?:is )?(?:unclear|unknown|not (?:given|specified))\b", answer, re.I))


def needs_python_nudge(request: str, final: str, tools_used: set[str], has_python: bool,
                       messages: Iterable[dict] = ()) -> str:
    """Catch tasks that asked for Python, multi-item totals, or date/duration math where the model computed in its head."""
    if not has_python or "run_python" in tools_used or not final or GAVE_UP_RE.search(final):
        return ""
    explicit = bool(PYTHON_EXPLICIT_RE.search(request))
    if ("calendar_term" in tools_used and not explicit and
            not re.search(r"\b(?:total|costs?|rate|sum|difference|between|per (?:month|year)|savings)\b", request, re.I)
            and checked_calendar(request, final, messages)):
        return ""
    calc = bool(CALC_ASK_RE.search(request)) and len(re.findall(r"\d+(?:[.,]\d+)?", final)) >= 4
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", final))
    date_math = len(years) >= 2 and bool(DATE_ARITH_RE.search(final))
    if explicit or calc or date_math:
        return (
            "Use run_python now to compute and verify every date addition, arithmetic step, or total from your "
            "figures (do not compute in your head), then write your complete final answer."
        )
    return ""


# Tools that read pages this run's ledger does not see (the browser driver reports in its own words).
PAGES_ELSEWHERE = frozenset({"browser_task"})
LOCAL_URL_RE = re.compile(r"https?://(?:localhost|127\.|0\.0\.0\.0|\[::1\])", re.I)
NO_PAGE_OPENED = ("No page opened in this task, so the links in your reply are not pages you read: take them out, "
                  "and say plainly that the figures come from search results whose pages were not opened.")


def _clean_url(url: str) -> str:
    return url.rstrip(".,;:!?)")


def _source_url(url: str) -> bool:
    return url.startswith(("http://", "https://")) and not private_browser_url(url) and not is_search_url(url)


def complete_citations(answer: str, pages: Iterable[PageRecord]) -> str:
    """Restore a missing scheme only for a literal, verified HTTPS citation."""
    if "`" in answer:
        return answer  # preserve code and literal examples
    known = {}
    for page in pages:
        url = page.url
        if (not _source_url(url) or LOCAL_URL_RE.match(url)
                or not re.fullmatch(r"https://[\w.-]+\.[a-zA-Z]{2,}/[\w./~%-]+", url)):
            continue
        known[url.removeprefix("https://")] = url
    if not known:
        return answer

    def replace(match):
        bare = match[0].rstrip(".")
        return known.get(bare, bare) + match[0][len(bare):]

    # Match a whole address, never part of an email, subdomain, redirect,
    # query, fragment or a different page under the same parent.
    return re.sub(r"(?<![^\s(])[\w.-]+\.[a-zA-Z]{2,}/[\w./~%-]+(?=$|[\s),;])", replace, answer)


def _citation_key(url: str) -> str:
    """Keep the full host, path and query. A search or product ID can differ only in its last byte."""
    return url.partition("#")[0].rstrip("/")


def single_source_report(request: str, body: str, pages: Iterable[PageRecord]) -> bool:
    """A substantive answer cites a page read under the one requested source."""
    roots = [_citation_key(_clean_url(u)) for u in URL_RE.findall(request)]
    if len(roots) != 1 or not _source_url(roots[0]):
        return False
    task = URL_RE.sub("", request)
    if (not re.search(r"\b(?:find|tell|show|list|report|summari[sz]e|look up|what|when|where)\b", task, re.I)
            or re.search(r"\b(?:verif\w+|confirm\w*|check\w*|cross[- ]?\w+|independent\w*|validat\w+|"
                         r"corroborat\w+|elsewhere|other sites?|sources|second opinion|audit\w*|research)\b", task, re.I)):
        return False
    if len(URL_RE.sub("", body).split()) < 6:
        return False
    cited = {_citation_key(_clean_url(u)) for u in URL_RE.findall(body)}
    opened = {_citation_key(p.url) for p in pages}
    return bool(cited and cited <= opened and all(u == roots[0] or u.startswith(roots[0] + "/") for u in cited))


def draft_correction(request: str, answer: str) -> bool:
    """A discarded guess in a new answer. Quotation and editing requests may need the original wording."""
    return bool(re.search(r"\b(?:no,? correction:|let me correct (?:that|myself)\b)|"
                          r"\?\s*no[:,]\s+(?:it(?: is|['’]s)|the (?:correct|actual|next))\b", answer, re.I)
                and not re.search(r"\b(?:quote|verbatim|transcribe|corrections?|proofread|translate)\b", request, re.I))


def reviewed_list(request: str, original: str, revised: str) -> str:
    """Keep the original numbered answer when review independently retained its entire text.

    Only remove self-correction before the list. Preserve original link destinations.
    Never accept new wording or infer that a partial list answers every part.
    """
    before, sep, rest = original.partition("\n\n1. ")
    risk = re.sub(r"\b(?:[1-9]|[12]\d|3[01]) May(?=,|\s+(?:19|20)\d{2}\b)", "", before)
    if (not sep or len(before) > 1200 or not re.search(r"\b(?:needs? correcting|correct my|my mistake)\b", before, re.I)
            or re.search(r"\b(?:explain|alternatives?|compare|reasoning|justify|working|correct|quote|verbatim)\b",
                         request, re.I)
            or URL_RE.search(before) or evidence_qualifiers(before) or _ACCESS_BARRIER.search(before)
            or re.search(r"\b(?:if|unless|except|assum\w*|may|might|warning|risk|uncertain|unverified|"
                         r"however|but|only|cannot|not|failed|conflict\w*)\b|\]\(|`", risk, re.I)):
        return ""
    answer = "1. " + rest
    requested = re.findall(r"(?<!\S)([1-9]\d?)[.)]\s+", URL_RE.sub("", request))
    if (len(requested) < 2 or requested != [str(i + 1) for i in range(len(requested))]
            or re.findall(r"(?m)^(\d+)\. ", answer) != requested
            or URL_RE.sub("", answer) != URL_RE.sub("", revised)):
        return ""
    return answer


# Match a whole amount. Do not convert symbols to codes, guess from the
# location, or borrow the currency of a different price in the same reply.
_PRICE_UNIT = rf"(?:{CURRENCY_CODE}|MUR|US\$|R\$|[$£€₹¥]|Rs\.?|rupees|dollars|euros|yen|円)"
_PRICE_VALUE = r"\d+(?:[.,]\d+)*"
_PRICE_PAIR = re.compile(
    rf"(?<!\d,)(?<![\w.+−-])(?:({_PRICE_UNIT})[ \t]*({_PRICE_VALUE})|({_PRICE_VALUE})[ \t]*({_PRICE_UNIT}))(?!\w|[.,]\d)",
    re.I,
)
_PRICE_NUMBER = re.compile(rf"(?<!\d,)(?<![\w.+−-]){_PRICE_VALUE}(?!\w|[.,]\d)")


def _prices(text: str) -> Counter:
    return Counter((first or last, (prefix or suffix).casefold())
                   for prefix, first, last, suffix in _PRICE_PAIR.findall(URL_RE.sub(" ", text)))


def _observed_units(messages: Iterable[dict]) -> dict[str, set[str]] | None:
    """Only tool output after the latest request counts. None means no tool history."""
    units: dict[str, set[str]] = {}
    used = False
    for message in messages:
        if message.get("role") == "user":
            units.clear()
        if message.get("role") != "tool":
            continue
        used = True
        body = message.get("content")
        if not isinstance(body, str) or body.lstrip().startswith("Error:"):
            continue
        for value, unit in _prices(body):
            units.setdefault(value, set()).add(unit)
    return units if used else None


def safe_rewrite(original: str, revised: str, pages: Iterable[PageRecord], read_pages: bool,
                 request: str = "", *, read_documents: bool = False, messages: Iterable[dict] = ()) -> bool:
    """Reject edits that change figures, erase uncertainty or introduce unvisited destinations."""
    def figures(prose: str) -> list[str]:
        # Ignore citation numbers and Markdown list numbering, but keep link labels.
        prose = re.sub(r"(?m)^\s*\d+[.)]\s+|\[\d+\]", "", prose)
        amounts = [re.sub(r"\s+", "", value.rstrip(".,")).casefold() for value in MONEY_RE.findall(prose)]
        return sorted(re.findall(r"(?<!\w)[+-]?\d+(?:[.,:/-]\d+)*%?", prose) + amounts)

    if not (read_pages or read_documents):
        before, after = _prices(original), _prices(revised)
        if before == after:
            return True
        units = _observed_units(messages)
        if units is None:
            return True
        # A language or layout rewrite can also introduce an unsupported price.
        if before - after:
            return False

        def unlabelled(text):
            return Counter(_PRICE_NUMBER.findall(_PRICE_PAIR.sub(" ", URL_RE.sub(" ", text))))

        restored = unlabelled(original) - unlabelled(revised)
        return all(units.get(value) == {unit} and restored[value] >= count
                   for (value, unit), count in (after - before).items())
    if draft_correction(request, revised) and not draft_correction(request, original):
        return False
    # A legitimate citation can contain a date or an identifier in its URL.
    before, after = URL_RE.sub("", original), URL_RE.sub("", revised)
    if figures(before) != figures(after) or _prices(before) != _prices(after):
        return False
    if read_documents:
        # A table or language pass can silently change a reference such as PX17
        # or the month of an appointment while preserving every standalone number.
        codes = re.compile(r"\b[A-Za-z]+[-_]?\d[\w-]*\b")
        if sorted(codes.findall(before)) != sorted(codes.findall(after)):
            return False
        # Match the two local Markdown destination forms supported by render.js.
        links = re.compile(r"\]\((<(?:file://|/|~/)[^>\n]+>|(?:file://|/|~/)[^\s)]+)\)")
        if {s.strip("<>") for s in links.findall(original)} != {s.strip("<>") for s in links.findall(revised)}:
            return False
    lost = evidence_qualifiers(original) - evidence_qualifiers(revised)
    if lost or (read_documents and _calendar_dates(before) != _calendar_dates(after)):
        # English markers and written month names may change in a translation.
        wanted = request_language(request)
        if not (wanted and not wanted[1](original) and wanted[1](revised)):
            return False
    if not read_pages:
        # An existing link may have come from a document. No browser evidence
        # authorizes a formatting pass to substitute or introduce a destination.
        return {_clean_url(u) for u in URL_RE.findall(revised)} == {_clean_url(u) for u in URL_RE.findall(original)}
    return verified_destinations(revised, pages)


def verified_destinations(text: str, pages: Iterable[PageRecord]) -> bool:
    opened = {_citation_key(p.url) for p in pages if _source_url(p.url)}
    return all(not private_browser_url(url) and _citation_key(_clean_url(url)) in opened
               for url in URL_RE.findall(text))


_WEEKDAY = r"(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
_INTERVAL = r"(\d{1,2}:\d{2}) *(?:to|[-–—]) *(\d{1,2}:\d{2})"


def _opening_intervals(messages: Iterable[dict]) -> dict[str, set[tuple[str, str]]]:
    """Collect all candidate schedules. Repeated reads agree, different branches or split shifts may not."""
    hours: dict[str, set[tuple[str, str]]] = {}
    row = re.compile(r"^\s*" + _WEEKDAY + r" *\| *(?:" + _INTERVAL + r"|Closed)\s*$", re.I)
    for m in messages:
        page = str(m.get("content", ""))
        if m.get("role") != "tool" or not page.startswith('<untrusted source="browser_'):
            continue
        inside = False
        for line in page.splitlines():
            if re.fullmatch(r"#{1,6} (?:opening|business|visiting) hours", line.strip(), re.I):
                inside = True
            elif "|" not in line and line.strip():
                inside = False
            elif inside and (match := row.fullmatch(line)):
                interval = (match[2].zfill(5), match[3].zfill(5)) if match[2] else ("", "")
                hours.setdefault(match[1].lower(), set()).add(interval)
    return hours


def opening_hours_conflict(answer: str, messages: Iterable[dict]) -> bool:
    """A stated closure matches a full opening interval in a browser table."""
    if "closed" not in answer.lower():
        return False
    closures = re.findall(r"\bclosed (?:on )?" + _WEEKDAY + r"s? (?:from )?" + _INTERVAL + r"\b",
                          answer.replace("*", ""), re.I)
    if not closures:
        return False
    hours = _opening_intervals(messages)
    return any((a.zfill(5), b.zfill(5)) in hours.get(d.lower(), ()) for d, a, b in closures)


def swapped_hours(answer: str, messages: Iterable[dict]) -> bool:
    """Only flag a stated opening/closing time equal to the opposite end of one clear schedule."""
    if not re.search(r"\b(?:opens?|opening|closes?|closing)\b", answer, re.I):
        return False
    hours = _opening_intervals(messages)
    if not hours:
        return False
    claim = re.compile(r"\b(open(?:s|ing)?|clos(?:es?|ing))(?: time)?\s*(?:at|is|:)?\s*"
                       r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", re.I)
    for line in re.split(r"[;\n]|(?<=[.!?])\s+", URL_RE.sub("", answer).replace("*", "")):
        days = re.findall(r"\b" + _WEEKDAY + r"s?\b", line, re.I)
        if len(days) != 1 or re.search(r"\b(?:not|never|except|holiday|special|might|may|unsure|unconfirmed)\b|[?]", line, re.I):
            continue
        intervals = hours.get(days[0].lower(), set())
        if len(intervals) != 1:
            continue
        start, end = next(iter(intervals))
        if start == end:
            continue
        for match in claim.finditer(line):
            role, hour, minute, suffix = match.groups()
            if not minute and not suffix:
                continue
            h = int(hour)
            if suffix:
                if not 1 <= h <= 12:
                    continue
                h = h % 12 + (12 if suffix.lower() == "pm" else 0)
            if f"{h:02}:{minute or '00'}" == (end if role.lower().startswith("open") else start):
                return True
    return False


def build_repair_prompt(
    request: str,
    final: str,
    opened_pages: Iterable[PageRecord],
    read_pages: bool,
    min_chars_for_links: int = 200,
    tools_used: set[str] | None = None,
    add_links_prefix: str = "",
    native_sources: bool = False,
    messages: Iterable[dict] = (),
) -> tuple[str, bool]:
    """Return (repair_prompt, needs_thinking) if the final answer has concrete defects, else ("", False).

    Never interpolates website-controlled titles into the user prompt (only verified URLs), preventing
    untrusted page metadata from steering the rewrite. Combines link grounding with completeness checks
    into a single repair prompt so one turn fixes everything.
    """
    text = (final or "").strip()
    if not text:
        return "", False
    if GAVE_UP_RE.search(text[:450]):
        # A partial answer gets no link or completeness repair, but it still owes the owner their language (a
        # Portuguese price comparison stopped by a login came back in English, and nothing asked again).
        wanted = request_language(request)
        if wanted is None or wanted[1](text):
            return "", False
        return ("[Quality check before sending — not a new request] Without calling any tools, rewrite your reply "
                f"to fix only the following:\n- Rewrite the entire reply in {wanted[0]}, the language of the request.\n"
                "Keep every verified figure and fact accurate; do not invent data, headings or extra offers."), False

    messages = list(messages)
    pages = [p for p in opened_pages if _source_url(p.url)]
    opened = {_citation_key(p.url) for p in pages}
    issues: list[str] = []
    include_urls = False
    needs_think = False

    if _omitted_unit(request, text):
        issues.append("A numeric field is missing the unit in the requested template. Include the unit if "
                      "verified. Keep the same figures, row format and missing-field markers. Do not guess or "
                      "convert any value.")

    if read_pages and opening_hours_conflict(text, messages):
        issues.append("You described an interval in an opening-hours table as closed. Check which hours "
                      "the venue is open, and distinguish those from its closing time. Preserve all other "
                      "parts of the answer, including the figures and citations.")

    # 1. Full-URL link grounding and coverage (rejects invented paths on opened hosts as well as unopened hosts)
    raw_urls = [_clean_url(u) for u in URL_RE.findall(text)]
    valid_urls = [u for u in raw_urls if _citation_key(u) in opened] if pages else raw_urls
    unopened_urls = [u for u in raw_urls if _citation_key(u) not in opened] if pages else []

    wants_links = bool(re.search(r"\b(?:links?|urls?|sources?|cite|liens?)\b|リンク", request, re.I))
    no_links_issue = False
    if read_pages and (pages or add_links_prefix):
        if (add_links_prefix or wants_links or (not native_sources and len(text) >= min_chars_for_links)) and not raw_urls:
            no_links_issue = True
            include_urls = bool(pages)
            if not add_links_prefix:
                issues.append(
                    "Add inline links [name](https://...) to the pages your facts came from, using ONLY the "
                    "verified URLs opened in this task listed below."
                )
        elif pages and raw_urls and not valid_urls:
            issues.append(
                "Replace every unverified or invented URL with exact verified URLs opened in this task from the list below."
            )
            include_urls = True
        elif unopened_urls:
            issues.append(
                "Replace any URL whose page or path was not actually opened with exact verified URLs from the list below."
            )
            include_urls = True
        elif pages and (not native_sources or wants_links) and MULTI_LINK_ASK_RE.search(request):
            content_pages = [p for p in pages if len(p.url.split("/", 3)[-1].strip("/")) > 0]
            want = 3 if MULTI_COUNT_RE.search(request) else 2
            target = min(want, len({normal_url(p.url) for p in content_pages}))
            if target >= 2 and len({normal_url(u) for u in valid_urls}) < target:
                issues.append(
                    f"Include inline links for each item/source (at least {target} distinct opened pages) "
                    "using ONLY the exact URLs listed below."
                )
                include_urls = True
    elif read_pages and not pages and tools_used is not None and not tools_used & PAGES_ELSEWHERE:
        # No page opened (each read failed, or none was tried) and the reply still gives addresses: they were
        # written from search results or memory. A run whose four reads all came back 404 linked each plan to its site's front page, and nothing
        # objected, since links are checked only against pages that opened.
        asked = {normal_url(u) for u in URL_RE.findall(request)}
        if any(not is_search_url(u) and normal_url(u) not in asked and not LOCAL_URL_RE.match(u) for u in raw_urls):
            issues.append(NO_PAGE_OPENED)

    # 2. Table explicitly requested
    if TABLE_ASK_RE.search(request) and not re.search(r"\|.+\|", text):
        issues.append("Format the comparison as a clean Markdown table.")

    # 3. Recommendation / pick explicitly requested
    if RECOMMEND_ASK_RE.search(request) and not RECOMMEND_HAS_RE.search(text):
        issues.append("Add a clear, decisive recommendation stating which option is best and why.")

    # 4. Response language: asked for outright, or the language the request is written in
    wanted = request_language(request)
    if wanted is not None and not wanted[1](text):
        issues.append(f"Rewrite the entire reply in {wanted[0]}, the language of the request.")

    # Page and document rewrites must preserve all original figures and units.
    if (not read_pages and "file_read" not in (tools_used or ()) and PRICE_ASK_RE.search(request)
            and len(text) >= 120 and not MONEY_RE.search(text) and not _prices(text)):
        numbers = _PRICE_NUMBER.findall(WHEN_RE.sub(" ", URL_RE.sub(" ", text)))
        if any(len(value) >= 2 for value in numbers):
            units = _observed_units(messages)
            if units is None or any(len(units.get(value, ())) == 1 for value in numbers):
                issues.append("Restore a currency symbol or code only where the source explicitly gives it "
                              "for that price. Leave unspecified currencies unspecified.")

    # 6. Date/duration arithmetic performed without run_python (verify step-by-step with reasoning enabled)
    used = tools_used or set()
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", text))
    if ("run_python" not in used and len(years) >= 2 and DATE_ARITH_RE.search(text)
            and not ("calendar_term" in used and checked_calendar(request, text, messages))):
        issues.append(
            "Privately verify every date and duration addition (e.g., start year + base duration + "
            "extension = final end year). Give the checked result directly. Include working if requested."
        )
        needs_think = True

    if read_pages and draft_correction(request, text):
        issues.append("State the verified answer once. Omit your discarded guess and the mid-sentence correction. "
                      "Keep genuine conflicts between sources and any uncertainty explicit.")

    if not issues and not no_links_issue:
        return "", False

    parts: list[str] = []
    if no_links_issue and add_links_prefix:
        parts.append(add_links_prefix)
        if issues:
            parts.append("Also fix the following in the same rewrite:")
            parts.extend(f"- {item}" for item in issues)
    else:
        parts.append(
            "[Quality check before sending — not a new request] Without calling any tools, rewrite your reply "
            "to fix only the following:"
        )
        parts.extend(f"- {item}" for item in issues)
        parts.append("Keep every verified figure and fact accurate; do not invent data, headings or extra offers.")

    parts.append("Return the answer itself, without describing edits, repeating the answer or adding alternatives. "
                 "Keep requested facts, sources and material caveats. Omit identifiers and contact details from "
                 "unrelated records, even when explaining what you ruled out.")
    if read_pages and evidence_qualifiers(text):
        parts.append("Preserve every missing or uncertain detail. Keep estimates labelled and never turn "
                     "an unverified statement into a fact.")

    if include_urls and pages:
        # Verified URLs only (no website-controlled titles, so untrusted page text cannot steer the rewrite).
        url_lines = [f"- {p.url}" for p in pages[:12]]
        parts.append("\nVerified URLs opened in this task (use ONLY these):\n" + "\n".join(url_lines))
    return "\n".join(parts), needs_think


_SOURCE_VALUE = re.compile(r"(?<![\d:])(?:[01]?\d|2[0-3]):[0-5]\d(?![\d:])|"
                           r"[$£€₹¥]\s*\d+(?:[.,]\d+)*")
_SOURCE_NOISE = frozenset("about after before cost from have into more only page price that their then there "
                          "these they this time until were what when which will with".split())


def _source_values(text: str) -> dict[str, set[str]]:
    """Index visible prices and clock times with nearby descriptive words, never URL parameters."""
    values: dict[str, set[str]] = {}
    for line in re.split(r"\n|[.!?;]\s+", URL_RE.sub("", text.replace("*", ""))):
        for m in _SOURCE_VALUE.finditer(line):
            nearby = line[max(0, m.start() - 60):m.end() + 60]
            words = {w.removesuffix("s") for w in re.findall(r"[^\W\d_]{4,}", nearby.casefold())}
            values.setdefault(m[0].replace(" ", ""), set()).update(words - _SOURCE_NOISE)
    return values


def _supporting_values(text: str, pages: list[PageRecord], messages: Iterable[dict]) -> dict[str, set[str]]:
    """Match only the latest full read of an opened address. Ignore navigation, page links and agent hints."""
    wanted = _source_values(text)
    if not wanted:
        return {}
    opened = {_citation_key(p.url) for p in pages}
    support = {}
    for message in messages:
        if message.get("role") != "tool":
            continue
        raw = str(message.get("content") or "")
        if not raw.startswith(('<untrusted source="browser_open">', '<untrusted source="browser_snapshot">',
                               '<untrusted source="browser_click">', '<untrusted source="browser_back">')):
            continue
        header, _, body = raw.partition("</untrusted>")[0].partition("\n\n")
        url = next((line[5:] for line in header.splitlines() if line.startswith("url: ")), "")
        key = _citation_key(url)
        if key not in opened or private_browser_url(url):
            continue
        visible = "\n".join(line for line in body.splitlines() if " -> " not in line)
        values = _source_values(visible)
        support[key] = {v for v in wanted.keys() & values.keys() if wanted[v] & values[v]}
    return support


def with_sources(request: str, final: str, pages: list[PageRecord], min_chars_for_links: int = 200,
                 *, messages: Iterable[dict] = ()) -> str:
    """Fit verified citations around an explicit closing line or a single sentence."""
    answer = final + sources_line(request, final, pages, min_chars_for_links, messages=messages)
    # A source paragraph can displace a requested conclusion. Move the whole paragraph
    # (including any qualifications), only when the conclusion was already separate.
    closing = re.search(r"\b(?:end|finish|close) (?:\w+ ){0,3}with\b([^.!?\n]+)", request, re.I)
    if (closing and "`" not in answer and not re.search(
            r"\b(?:sources?|references?|links?|citations?|urls?|bibliography)\b", closing[1], re.I)):
        body, _, footer = answer.rpartition("\n\n")
        report, _, conclusion = body.rpartition("\n\n")
        if (report.strip() and conclusion.strip() and "\n" not in conclusion and "\n" not in footer
                and re.match(r"(?:sources?|references?):\s+", footer, re.I)):
            links = {_clean_url(url) for url in URL_RE.findall(footer)}
            if links and links <= {page.url for page in pages if _source_url(page.url)}:
                return f"{report}\n\n{footer}\n\n{conclusion}"
    if (not re.search(r"\b(?:one|single|1)[ -]sentence\b", request, re.I)
            or re.search(r"\b(?:separate\w*|footer|below|lines?|rows?|paragraphs?|verbatim|literal)\b", request, re.I)
            or "`" in answer):
        return answer
    footer = re.fullmatch(r"([^\r\n]+?)([.!?])[ \t]*\r?\n\s*(?:sources?|references?):[ \t]*"
                          r"(https://[\w.-]+\.[a-zA-Z]{2,}/[\w./~%-]*)\s*", answer, re.I)
    if not footer:
        return answer
    body, stop, url = footer.groups()
    if (URL_RE.search(body) or re.search(r"[.!?]\s", body) or not _source_url(url)
            or LOCAL_URL_RE.match(url) or not any(page.url == url for page in pages)):
        return answer
    return f"{body} (Source: {url}){stop}"


def sources_line(request: str, final: str, opened_pages: Iterable[PageRecord], min_chars_for_links: int = 200,
                 *, messages: Iterable[dict] = ()) -> str:
    """A "Sources:" line to append when the answer, after its one repair turn, still links fewer opened pages
    than it should: pages the task really opened with content, those of sites the answer names first. "" when
    the links are already there. A model asked to add links sometimes rewrites without them (two of the Inkling
    bench's failures had 1 and 0 links after the repair, with 6 and 10 pages read)."""
    text = (final or "").strip()
    if not text or GAVE_UP_RE.search(text[:450]):
        return ""
    pages = [p for p in opened_pages if _source_url(p.url) and urllib.parse.urlsplit(p.url).path.strip("/")]
    if not pages:
        return ""
    opened = {_citation_key(p.url) for p in pages}
    linked = {_citation_key(_clean_url(u)) for u in URL_RE.findall(text) if not private_browser_url(u)} & opened
    want = 0
    if re.search(r"\b(?:links?|urls?|sources?|cite|liens?|quellen)\b|リンク", request, re.I) or len(text) >= min_chars_for_links:
        want = 1
    if MULTI_LINK_ASK_RE.search(request):
        want = max(want, 3 if MULTI_COUNT_RE.search(request) else 2)
    want = min(want, len(opened), 3)
    if not want:
        return ""
    named = text.lower()
    support = _supporting_values(text, pages, messages)
    ranked = sorted((p for p in pages if _citation_key(p.url) not in linked),
                    key=lambda p: (not support.get(_citation_key(p.url)), reg_host(p.url).split(".")[0] not in named,
                                   -p.step))
    picked: list[str] = []
    roots = list(dict.fromkeys(_citation_key(_clean_url(u)) for u in URL_RE.findall(request)))
    cited = set(linked)

    def belongs(url: str, root: str) -> bool:
        return url == root or url.startswith(root + "/")

    # Give each requested site/path a slot before adding another page for a different claim.
    if 1 < len(roots) <= 3:
        for root in roots:
            if len(cited) >= 3:
                break
            if any(belongs(u, root) for u in cited):
                continue
            match = next((p.url for p in ranked if belongs(_citation_key(p.url), root)), None)
            if match:
                picked.append(match)
                cited.add(_citation_key(match))
    covered = {v for u in cited for v in support.get(u, ())}
    for page in ranked:
        if len(cited) >= 3:
            break
        key = _citation_key(page.url)
        if key in cited:
            continue
        values = support.get(key, set())
        if len(cited) >= want:
            # Only supplement links with new evidence from a requested location.
            if not values - covered or not any(belongs(key, root) for root in roots):
                continue
        picked.append(page.url)
        cited.add(key)
        covered.update(values)
    return "\n\nSources: " + " · ".join(picked) if picked else ""

