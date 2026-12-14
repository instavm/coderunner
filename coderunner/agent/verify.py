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

import re
import urllib.parse
from typing import Iterable

from .digest import normal_url
from .recovery import PageRecord, is_search_url, reg_host

URL_RE = re.compile(r"https?://[^\s<>()\[\]\"']+")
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
    r"until\s+what\s+date|counting\s+any\s+extended|how\s+many\s+days\s+(?:until|between)|notice\s+period)\b",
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


def needs_python_nudge(request: str, final: str, tools_used: set[str], has_python: bool) -> str:
    """Catch tasks that asked for Python, multi-item totals, or date/duration math where the model computed in its head."""
    if not has_python or "run_python" in tools_used or not final or GAVE_UP_RE.search(final):
        return ""
    explicit = bool(PYTHON_EXPLICIT_RE.search(request))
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


def _url_path_key(url: str) -> tuple[str, str]:
    """(registrable_host, normalized_path) for matching opened pages ignoring fragments/tracking params."""
    parts = urllib.parse.urlsplit(url)
    return reg_host(url), parts.path.rstrip("/") or "/"


def _is_opened_url(url: str, opened_norms: set[str], opened_paths: set[tuple[str, str]]) -> bool:
    """True only when `url` matches an actually opened URL (full normalized URL or exact host+path)."""
    if normal_url(url) in opened_norms:
        return True
    return _url_path_key(url) in opened_paths


def build_repair_prompt(
    request: str,
    final: str,
    opened_pages: Iterable[PageRecord],
    read_pages: bool,
    min_chars_for_links: int = 200,
    tools_used: set[str] | None = None,
    add_links_prefix: str = "",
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

    pages = [p for p in opened_pages if p.url.startswith(("http://", "https://")) and not is_search_url(p.url)]
    opened_norms = {normal_url(p.url) for p in pages}
    opened_paths = {_url_path_key(p.url) for p in pages}
    issues: list[str] = []
    include_urls = False
    needs_think = False

    # 1. Full-URL link grounding and coverage (rejects invented paths on opened hosts as well as unopened hosts)
    raw_urls = [_clean_url(u) for u in URL_RE.findall(text)]
    valid_urls = [u for u in raw_urls if _is_opened_url(u, opened_norms, opened_paths)] if pages else raw_urls
    unopened_urls = [u for u in raw_urls if not _is_opened_url(u, opened_norms, opened_paths)] if pages else []

    wants_links = bool(re.search(r"\b(?:links?|urls?|sources?|cite|liens?)\b|リンク", request, re.I))
    no_links_issue = False
    if read_pages and (pages or add_links_prefix):
        if (add_links_prefix or wants_links or len(text) >= min_chars_for_links) and not raw_urls:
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
        elif pages and MULTI_LINK_ASK_RE.search(request):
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

    # 5. Prices with currency
    if PRICE_ASK_RE.search(request) and len(text) >= 120 and re.search(r"\b\d{2,}", text) and not MONEY_RE.search(text):
        issues.append("Include the explicit currency symbol or code (e.g., $, €, £, ₹, ¥, R$) on every price.")

    # 6. Date/duration arithmetic performed without run_python (verify step-by-step with reasoning enabled)
    used = tools_used or set()
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", text))
    if "run_python" not in used and len(years) >= 2 and DATE_ARITH_RE.search(text):
        issues.append(
            "Carefully verify every date and duration addition step by step (e.g., start year + base duration + "
            "extension = final end year) and fix any arithmetic error."
        )
        needs_think = True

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

    if include_urls and pages:
        # Verified URLs only (no website-controlled titles, so untrusted page text cannot steer the rewrite).
        url_lines = [f"- {p.url}" for p in pages[:12]]
        parts.append("\nVerified URLs opened in this task (use ONLY these):\n" + "\n".join(url_lines))
    return "\n".join(parts), needs_think


def sources_line(request: str, final: str, opened_pages: Iterable[PageRecord], min_chars_for_links: int = 200) -> str:
    """A "Sources:" line to append when the answer, after its one repair turn, still links fewer opened pages
    than it should: pages the task really opened with content, those of sites the answer names first. "" when
    the links are already there. A model asked to add links sometimes rewrites without them (two of the Inkling
    bench's failures had 1 and 0 links after the repair, with 6 and 10 pages read)."""
    text = (final or "").strip()
    if not text or GAVE_UP_RE.search(text[:450]):
        return ""
    pages = [p for p in opened_pages if p.url.startswith(("http://", "https://")) and not is_search_url(p.url)
             and urllib.parse.urlsplit(p.url).path.strip("/")]
    if not pages:
        return ""
    norms = {normal_url(p.url) for p in pages}
    paths = {_url_path_key(p.url) for p in pages}
    linked = {normal_url(u) for u in (_clean_url(u) for u in URL_RE.findall(text)) if _is_opened_url(u, norms, paths)}
    want = 0
    if re.search(r"\b(?:links?|urls?|sources?|cite|liens?|quellen)\b|リンク", request, re.I) or len(text) >= min_chars_for_links:
        want = 1
    if MULTI_LINK_ASK_RE.search(request):
        want = max(want, 3 if MULTI_COUNT_RE.search(request) else 2)
    want = min(want, len(norms), 3)
    if len(linked) >= want:
        return ""
    named = text.lower()
    ranked = sorted((p for p in pages if normal_url(p.url) not in linked),
                    key=lambda p: (reg_host(p.url).split(".")[0] not in named, -p.step))
    picked: list[str] = []
    for page in ranked:
        if normal_url(page.url) not in {normal_url(u) for u in picked}:
            picked.append(page.url)
        if len(linked) + len(picked) >= want:
            break
    return "\n\nSources: " + " · ".join(picked) if picked else ""

