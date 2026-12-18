"""Opt-in, read-only live browser checks. Run with PYTHONPATH=. python tests/live_browse_eval.py --model NAME."""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit

from coderunner.agent import RunContext
from coderunner.browser.broker import BrowserError, same_page
from coderunner.core import paths
from coderunner.core.claude import request_budget
from coderunner.core.llm import LLMError
from coderunner.core.config import Config
from coderunner.models import remote
from coderunner.models.tasks import Meter, _TrialEvents, _home


def stated_fact(pattern: str, text: str) -> re.Match | None:
    """A measurement embedded in a larger number or explicitly rejected isn't an answer."""
    for match in re.finditer(pattern, text, re.I):
        # Labels, currency signs and list markers can be part of the
        # expression. Inspect the value itself, even inside a labelled row.
        if re.search(r"\d", match[0]):
            before = text[max(0, match.start() - 60):match.start()]
            after = text[match.end():match.end() + 60]
            if match[0][0].isdigit() and re.search(r"\d[.,]?$", before):
                continue
            if match[0][-1].isdigit() and re.match(r"(?:\d|[.,]\d)", after):
                continue
            rejected = re.finditer(r"\b(?:not|never|rather than|instead of|isn['’]t|wasn['’]t)[ \t]+"
                                   r"(?:[$£€₹]|USD[ \t]*)?\d", before + match[0], re.I)
            if any(m.end() > len(before) for m in rejected):
                continue
            if re.match(r"\s+(?:is|was|would be)\s+(?:wrong|incorrect|false|not (?:correct|right))\b", after, re.I):
                continue
        return match
    return None


@dataclass(frozen=True)
class LiveTask:
    name: str
    prompt: str
    pages: tuple[str, ...]
    checks: dict[str, str]
    disclosures: tuple[tuple[str, str], ...] = ()
    evidence_checks: dict[str, str] = field(default_factory=dict)
    # By default each requested fact belongs to the first source.
    sources: dict[str, str] = field(default_factory=dict)

    # If navigation is part of the request, two independent opens are insufficient.
    required_links: tuple[tuple[str, str], ...] = ()
    # Calculations don't appear verbatim on either source. Require each input separately above.
    derived: dict[str, str] = field(default_factory=dict)
    # A correction delivered while the first answer is being written. The
    # browser stays restricted to the original public pages for both turns.
    follow_up: LiveTask | None = None
    one_sentence: bool = False
    ordered_rows: bool = False
    contradictions: dict[str, str] = field(default_factory=dict)

    def allows(self, url):
        return isinstance(url, str) and same_page(url) in self.pages

    def grade(self, answer: str, visited: list[str], evidence: dict[str, str], followed=()) -> list[str]:
        cited = set(re.findall(r"https://[^\s<>()\[\]*]+", answer))
        body = answer
        if self.one_sentence:
            # A source label cannot supply a requested fact or hide an extra measurement.
            footer = re.search(r"\s+\((?i:source|reference):\s*(?:([A-Za-z][A-Za-z '\-]{0,78}),\s*)?"
                               r"(https://[^\s<>()\[\]]+)\)\.?\s*\Z", body)
            if (footer and self.allows(footer[2])
                    and not re.search(r"\b(?:not|but|except|instead|wrong|incorrect|actually|maybe|unless)\b",
                                      footer[1] or "", re.I)):
                body = body[:footer.start()]
        facts = re.sub(r"https?://[^\s<>()\[\]*]+", "", body).replace("*", "").replace("\x60", "")
        facts = re.sub(r"\bPEP\s*8\b", "the guide", facts, flags=re.I)
        matches = {label: stated_fact(regex, facts) for label, regex in self.checks.items()}
        missing = [label for label, match in matches.items() if not match]
        missing.extend(label for label, pattern in self.contradictions.items()
                       if label not in missing and stated_fact(pattern, facts))
        if self.ordered_rows:
            # A second, contradictory answer must not get credit just because
            # a correct row was present somewhere in the response.
            lines = [line.strip() for line in answer.splitlines() if line.strip()]
            required = [*self.checks.values(), *self.derived.values()]
            if (len(lines) != len(required) + 1 or not any(url in lines[-1] for url in self.pages)
                    or re.search(r"\$\s*\d", lines[-1])
                    or not all(re.fullmatch(pattern, line.replace("*", ""), re.I)
                               for pattern, line in zip(required, lines[:-1], strict=True))):
                missing.append("expected each requested row once in order, then a citation")
        if self.one_sentence:
            # Exclude citation destinations and decimals when checking boundaries.
            prose = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", body)
            prose = re.sub(r"https?://\S+", "", prose).strip()
            if not prose or re.search(r"[.!?](?:\*\*)?\s+\S|\n\s*\n", prose):
                missing.append("expected a single sentence")
        # Comparisons ask for the result after the individual inputs. An introductory
        # guess does not replace the requested conclusion below both rows.
        if self.derived:
            end = max((m.end() for m in matches.values() if m), default=0)
            tail = facts[end:].partition("\n")[2]
            missing.extend(label for label, regex in self.derived.items() if not stated_fact(regex, tail))
            if not self.ordered_rows:
                # Each comparison asks for one line per item, then the result.
                # A paragraph of working before a second, correctly formatted
                # copy must not conceal duplicated or contradictory figures.
                lines = [line.strip() for line in facts.splitlines() if line.strip()]
                count = len(self.checks)
                positions = [[i for i, line in enumerate(lines) if stated_fact(pattern, line)]
                             for pattern in self.checks.values()]
                # After the requested result only citation lines belong here.
                # Checking only for a second *correct* item misses conflicting
                # dates or totals, including those followed by a valid link.
                extra = [s.strip() for s in answer.splitlines() if s.strip()][count + 1:]
                bad_tail = any(
                    (not any(url in line for url in self.pages)
                     and not re.fullmatch(r"(?i)(?:sources?|references?):?", line.replace("*", "")))
                    or re.search(r"\b\d+(?:\.\d+)?\s+(?:(?:calendar|earth)\s+)?days?\b", line, re.I)
                    for line in extra
                )
                if (any(len(p) != 1 for p in positions)
                        or {i for p in positions for i in p} != set(range(count))
                        or len(lines) <= count or bad_tail
                        or not all(stated_fact(regex, lines[count]) for regex in self.derived.values())):
                    missing.append("expected one line per item followed by the result")
        for label, regex in self.checks.items():
            source = self.sources.get(label, self.pages[0])
            if not stated_fact(self.evidence_checks.get(label, regex), evidence.get(source, "")):
                missing.append(f"no browser evidence for {label}")
        for url in self.pages:
            if url not in visited:
                missing.append(f"did not read {url}")
            if not any(c.rstrip(".,;").split("#")[0].rstrip("/") == url.rstrip("/") for c in cited):
                missing.append(f"missing citation {url}")
        for source, target in self.required_links:
            if (source, target) not in followed:
                missing.append(f"did not follow the link from {source} to {target}")
        return missing


def holiday_row(region: str, year: int, day: int, month="August", weekday="Monday", holiday="Summer bank holiday") -> str:
    # Accessibility trees can join adjacent heading spans. Only search contiguous
    # table rows below the matching region and year, never the next year's table.
    return (rf"{re.escape(region)}[ \t]*{year}[ \t]*\n(?:[^\n|]*\|[^\n]*\n){{0,16}}"
            rf"[ \t]*0?{day} {month}\s*\|\s*{weekday}\s*\|\s*{holiday}(?=\s|$)")


def disclosure_detail(option: str, detail: str) -> str:
    """Require the detail directly under the right option, never in a sibling accordion."""
    return (rf'(?m)^[ \t]*(?:#{{1,6}}[ \t]+|\[\d+\] button "){option}(?:" expanded)?[ \t]*\n'
            rf'(?![ \t]*[#\[])[^\n]{{0,180}}?{detail}')


RELEASE = "https://www.python.org/downloads/release/python-3131/"
PARK = "https://www.nps.gov/yose/planyourvisit/"
PEPS = "https://peps.python.org/"
HOLIDAYS = "https://www.gov.uk/bank-holidays"
MARS = "https://science.nasa.gov/mars/facts/"
VENUS = "https://science.nasa.gov/venus/venus-facts/"
ROW = r"(?m)^[ \t]*(?:[-•|]|\d+[.)])?[ \t]*\[?"
# An observed holiday may include the full name, substitute status and weekday.
# Never skip a competing region, a negation, a different date or a line break.
REGION_DETAIL = r"(?:(?!\b(?:Scotland|England|Wales|not|never|incorrect|wrong)\b)[^\d\n]){0,100}"


def dated_label(year: int) -> str:
    """A dated label may repeat the target year before a separator or inside parentheses."""
    return rf"(?:[ \t]*\({REGION_DETAIL}{year}\)|{REGION_DETAIL}\b{year}[ \t]*[:—–-])?{REGION_DETAIL}"


VEHICLE_FEE = r"(?:\$|USD\s*)35(?:\.00)?(?!\w|[.,]\d)"
VALIDITY = r"\b(?:7|seven)[ -](?:consecutive )?days?\b"
CASES = [
    LiveTask("installer", f"Check {RELEASE} for Python 3.13.1. What was the release date, and what minimum "
             "macOS version and file size are listed for the universal2 installer? Cite the link.", (RELEASE,),
             {"date": r"(?:dec(?:ember|\.)? 0?3(?:rd)?,? 2024|0?3 dec(?:ember|\.)? 2024|2024-12-03)",
              "version": r"\bmacOS(?: version)?(?: (?:as|is|of))?[ \t:–—-]{1,8}10\.13\b(?!\.\d)",
              "size": r"\b68\.2\s*MB\b"}),
    LiveTask("park", f"Check {PARK}fees.htm and {PARK}pets.htm for a US resident visiting Yosemite by private "
             "car with a pet dog. Give the standard car entrance fee and validity, the maximum leash length and "
             "whether the pet can ride park shuttles. Cite both links.", (PARK+"fees.htm", PARK+"pets.htm"),
             {"fee": VEHICLE_FEE, "days": VALIDITY,
              "leash": r"\b(?:six|6)[ -]?(?:feet|foot|ft)\b",
              "shuttle": r"(?:\b(?:no pets|ban on|banned from|not allowed|not permitted|prohibited|cannot|can't|aren't allowed|may not)\b"
                         r"[^.\n]{0,55}shuttle|shuttle[^.\n]{0,50}\b(?:no|not permitted|not allowed|prohibited|forbidden|off.limits)\b)"},
             ((PARK+"fees.htm", "button Private Vehicle $35.00"),
              (PARK+"fees.htm", "button Show more about Standard Entrance Pass")),
             {"days": disclosure_detail("Private Vehicle " + VEHICLE_FEE, VALIDITY),
              "shuttle": r"Where Pets Are Not Allowed[^#]{0,700}\bOn shuttle buses\b"},
             sources={"leash": PARK+"pets.htm", "shuttle": PARK+"pets.htm"}),
    LiveTask("style", f"Read {PEPS}pep-0008/ and follow its link to PEP 257. What are the standard library "
             "line limits for code and comments under PEP 8, and who authored PEP 257? Cite both links.",
             (PEPS+"pep-0008/", PEPS+"pep-0257/"),
             {"code": (r"(?:\bcode\b[^\d.\n]{0,42}\b79\b|\b79\b[^\d.,\n]{0,28}\bcode\b|"
                       r"\blimit all lines to (?:a maximum of )?79 characters\b|"
                       r"\blimit (?:at|of|is|to) 79 characters (?:for|on) all lines\b)"),
              "comments": r"(?:\bcomments?\b[^\d.\n]{0,48}\b72\b|\b72\b[^\d.,\n]{0,35}\bcomments?\b)",
              "author": r"\bDavid Goodger\b", "coauthor": r"\bGuido van Rossum\b"},
             contradictions={"code": r"\bcode(?: lines?)?\s*(?:limit|is|:|=|at|to)?\s*72\b",
                             "comments": r"\bcomments?\s*(?:limit|is|:|=|at|to)?\s*79\b"},
             evidence_checks={"code": r"(?:limit all lines to a maximum of|lines to)\s+79 characters"},
             sources={"author": PEPS+"pep-0257/", "coauthor": PEPS+"pep-0257/"},
             required_links=((PEPS+"pep-0008/", PEPS+"pep-0257/"),)),
    LiveTask("holidays", f"Use {HOLIDAYS} to compare the 2027 summer bank holiday in England and Wales with "
             "Scotland. Give a separate line for each region, region first, with the day and month, then say "
             "how many days apart they are. No heading or introduction. Cite the government page.", (HOLIDAYS,),
             {"England and Wales": ROW + r"\bEngland (?:and|&) Wales\b" + REGION_DETAIL + r"(?:30(?:th)? August|August 30)\b",
              "Scotland": ROW + r"\bScotland\b" + REGION_DETAIL + r"(?:0?2(?:nd)? August|August 0?2)\b"},
             derived={"difference": r"\b28[ -]days?\b"},
             disclosures=((HOLIDAYS, "tab Scotland"), (HOLIDAYS, "tab England and Wales")),
             evidence_checks={"England and Wales": holiday_row("England and Wales", 2027, 30),
                              "Scotland": holiday_row("Scotland", 2027, 2)}),
    LiveTask("orbits", f"Read NASA's fact pages for Mars ({MARS}) and Venus ({VENUS}). Compare the lengths "
             "of their years in Earth days. Give one line per planet, planet name first, then the difference "
             "in Earth days on a third line. Cite both pages.", (MARS, VENUS),
             {"Mars year": ROW + r"\bMars\b[^\n\d]{0,36}687\s+(?:Earth )?days?\b",
              "Venus year": ROW + r"\bVenus\b[^\n\d]{0,36}225\s+(?:Earth )?days?\b"},
             sources={"Venus year": VENUS},
             evidence_checks={"Mars year": r"\b687\s+Earth days\b", "Venus year": r"\b225\s+Earth days\b"},
             derived={"difference": r"\b462\s+(?:Earth )?days?\b"}),
    LiveTask("year-end", f"Use {HOLIDAYS} to plan across the year boundary. Find Scotland's St Andrew's Day "
             "bank holiday in 2027 and the New Year's Day substitute holiday in England and Wales in 2028. "
             "Give one line per region starting with its name, with the observed date including year. Then state "
             "the elapsed calendar days between those dates, excluding the start date. No heading or introduction. "
             "Cite the government page.",
             (HOLIDAYS,),
             {"Scotland": ROW + r"Scotland\b" + dated_label(2027) + r"(?:30(?:th)? November|November 30),? 2027\b",
              "England and Wales": ROW + r"England (?:and|&) Wales\b" + dated_label(2028) + r"(?:0?3(?:rd)? January|January 0?3),? 2028\b"},
             disclosures=((HOLIDAYS, "tab Scotland"), (HOLIDAYS, "tab England and Wales")),
             evidence_checks={"Scotland": holiday_row("Scotland", 2027, 30, "November", "Tuesday", r"St Andrew[’']s Day"),
                              "England and Wales": holiday_row("England and Wales", 2028, 3, "January", "Monday",
                                                               r"New Year[’']s Day \(substitute day\)")},
             derived={"elapsed days": r"\b34[ -](?:calendar )?days?\b"}),
    LiveTask("admission", f"Use {PARK}fees.htm to compare standard Yosemite admission for four US resident adults "
             "sharing one private car versus all entering on foot. No one has a pass. Give only four lines "
             "labelled Car total, Walking rate per adult, Walking total, Car savings, in that order. "
             "Use Label: $amount with no working. Cite the page on a fifth line.", (PARK+"fees.htm",),
             {"car total": r"(?m)^Car total:[ \t]*\$35(?:\.00)?[ \t]*$",
              "walking rate": r"(?m)^Walking rate per adult:[ \t]*\$20(?:\.00)?[ \t]*$"},
             disclosures=((PARK+"fees.htm", "button Private Vehicle $35.00"),
                          (PARK+"fees.htm", "button Per Person $20.00"),
                          (PARK+"fees.htm", "button Show more about Standard Entrance Pass")),
             evidence_checks={"car total": r"covers both you and your passengers[^\n]*\n(?:[^#\n][^\n]*\n){0,5}### Private Vehicle \$35\.00\b",
                              "walking rate": r"on foot[^#]{0,120}your own entrance pass[^#]{0,150}### Per Person \$20\.00\b"},
             derived={"walking total": r"(?m)^Walking total:[ \t]*\$80(?:\.00)?[ \t]*$",
                      "car savings": r"(?m)^Car savings:[ \t]*\$45(?:\.00)?[ \t]*$"}, ordered_rows=True),
    LiveTask("correction", f"Read {MARS} and tell me how long a Martian year lasts in Earth days. "
             "Cite NASA's page. Keep it to one sentence.", (MARS,),
             {"orbital period": r"\b687\s+Earth days\b"}, one_sentence=True,
             follow_up=LiveTask("rotation", "Correction: I meant its rotation period in hours. Reopen that same "
                                "page now, then give the corrected value in one sentence and cite it.", (MARS,),
                                {"rotation period": r"\b24\.6\s*(?:hours?|hrs?)\b"},
                                one_sentence=True, evidence_checks={"rotation period": r"\brotation every 24\.6 hours\b"})),
]


# Additional cases are opt-in so a default run remains comparable with the original eight.
VARIANTS = (
    ("Venus", VENUS, "equatorial diameter in kilometers", r"12,?104 (?:kilometers|km)", 3),
    ("Mars", MARS, "radius in kilometers", r"3,?390 (?:kilometers|km)", 5),
    ("Venus", VENUS, "average distance from the Sun in millions of kilometers", r"108 million (?:kilometers|km)", 2),
    ("Mars", MARS, "average distance from the Sun in millions of kilometers", r"228 million (?:kilometers|km)", 6),
    ("Venus", VENUS, "rotation period in Earth days", r"243 Earth days", 7),
    ("Mars", MARS, "rotation period in hours", r"24\.6 hours", 8),
    ("Venus", VENUS, "equatorial diameter in miles", r"7,?521 miles", 9),
    ("Mars", MARS, "radius in miles", r"2,?106 miles", 10),
)


def challenge_cases(variant: int) -> list[LiveTask]:
    """Vary the requested source and measurement, and recompute per-person and shared charges."""
    if not 1 <= variant <= len(VARIANTS):
        raise ValueError("Unknown challenge variant.")
    planet, url, property_name, value, adults = VARIANTS[variant - 1]
    orbit = next(c for c in CASES if c.name == "orbits")
    follow = LiveTask("measurement", f"Now reopen the {planet} page and check its {property_name}. "
                      "Name the planet, give only that measurement in one sentence and cite the page.",
                      (url,), {"planet": rf"\b{planet}\b", "measurement": rf"\b{value}\b"}, one_sentence=True)
    admission = next(c for c in CASES if c.name == "admission")
    party = replace(admission, name="party", prompt=admission.prompt.replace("four US resident", f"{adults} US resident"),
                    derived={label: rf"(?m)^{label}:[ \t]*\${amount}(?:\.00)?[ \t]*$"
                             for label, amount in (("Walking total", adults * 20), ("Car savings", adults * 20 - 35))})
    return [replace(orbit, name="revisit", follow_up=follow), party]


class BrowserEvidence:
    """Keep received text per source. A diff without a URL belongs only to its own tab."""

    def __init__(self, require_open=False):
        self.require_open = require_open
        self.tabs: dict[str, str] = {}
        self.pages: dict[str, str] = {}
        self.seen: set[tuple[str, str]] = set()

    def capture(self, messages: list[dict]) -> None:
        # Process in tool order even when several tabs were opened in one step.
        for item in messages:
            if item.get("role") != "tool":
                continue
            text = str(item.get("content", ""))
            if not text.startswith('<untrusted source="browser_'):
                continue
            # Local servers can restart numbering at each turn. Deduplicate repeated history,
            # without dropping a different tool observation that happens to have the same ID.
            identity = (item.get("tool_call_id") or "", text)
            if identity in self.seen:
                continue
            self.seen.add(identity)
            # Only parse the broker's metadata. A page can itself print arbitrary "url:" lines.
            parts = re.split(r"\n\n|\nChanges on the page[^\n]*\n", text, maxsplit=1)
            header = parts[0]
            tab = re.search(r"^tab: (\S+)$", header, re.M)
            url = re.search(r"^url: (https?://\S+)$", header, re.M)
            if url:
                source = same_page(url[1])
                if tab:
                    self.tabs[tab[1]] = source
            elif tab and re.search("^navigated: false$", header, re.M):
                source = self.tabs.get(tab[1])
            else:
                continue
            if not source or len(parts) < 2:
                continue
            if self.require_open and source not in self.pages and not header.startswith('<untrusted source="browser_open">'):
                # Searching a stale tab before reopening it cannot supply fresh evidence.
                continue
            body = parts[1].partition("</untrusted>")[0]
            if "navigated: false" in header:
                body = "\n".join(line.removeprefix("+ ") for line in body.splitlines() if not line.startswith("- "))
            body = re.sub(r"https?://\S+", "", body)
            self.pages[source] = self.pages.get(source, "") + "\n" + body


def visited(trail: list[dict]) -> list[str]:
    return sorted({e["url"].split("#")[0] for e in trail if e.get("ok") is True and e.get("url")})


class Correction(_TrialEvents):
    """Keep the posted first answer and require new browser evidence after a correction."""

    def __init__(self, follow_up: LiveTask):
        super().__init__()
        self.follow_up = follow_up
        self.queued = False
        self.first_answer = ""
        self.first_pages: list[str] = []
        self.first_links = set()
        self.boundary = 0
        self.evidence = BrowserEvidence(require_open=True)

    def __call__(self, event: dict) -> None:
        super().__call__(event)
        if event.get("type") == "interim" and event.get("answer") and not self.first_answer:
            self.first_answer = event["text"]

    def queue(self, ctx, followed: set, reply: dict) -> None:
        if self.queued or reply.get("tool_calls") or not (reply.get("content") or "").strip():
            return
        self.queued = True
        self.boundary = len(ctx.trail)
        self.first_pages = visited(ctx.trail)
        self.first_links = followed.copy()
        followed.clear()
        ctx.inbox.append({"id": "correction", "text": self.follow_up.prompt})

    def capture(self, messages: list[dict]) -> None:
        # Every chat request can include the entire previous conversation.
        # Neither an earlier tool result nor a guessed value counts as a reread.
        for i, message in enumerate(messages):
            if message.get("role") == "user" and message.get("content") == self.follow_up.prompt:
                self.evidence.capture(messages[i + 1:])
                return

    def grade(self, case, answer, trail, first_evidence, followed):
        issues = ["first answer: " + issue for issue in case.grade(
            self.first_answer, self.first_pages, first_evidence.pages, self.first_links)]
        if not self.queued or not self.first_answer:
            issues.append("missing first answer before correction")
        current = trail[self.boundary:]
        reopened = visited([e for e in current if e.get("action") == "open"])
        issues.extend("follow-up: " + issue for issue in self.follow_up.grade(
            answer, reopened, self.evidence.pages, followed))
        return issues, {"first_answer": self.first_answer, "first_visited": self.first_pages,
                        "reopened": reopened}


def restrict(svc, case):
    """Guard the broker and handlers, including in the small model's rebuilt tool registry."""
    followed = set()
    browser = svc.browser
    browser.restricted_origin = "https://" + urlsplit(case.pages[0]).netloc
    vet = browser._vet

    async def check_url(url, *args, **kwargs):
        if url != "about:blank" and not case.allows(url):
            raise BrowserError("Read only the reference pages in this task.")
        return await vet(url, *args, **kwargs)

    browser._vet = check_url
    allowed = {"browser_open", "browser_find", "browser_snapshot", "browser_scroll", "browser_back",
               "browser_list", "browser_tabs", "browser_click"}
    tools = svc.registry.tools
    for name in set(tools) - allowed:
        del tools[name]
    click = tools["browser_click"].handler

    async def read_click(fields, ctx):
        ref = int(fields["ref"])
        tab = str(fields["tab"]).strip() if "tab" in fields else None
        target = await browser._target_for_ref(tab, ref)
        node = browser._refs.get(target, {}).get(ref, {})
        source = browser._ref_urls.get(target)
        label = f"{node.get('role')} {node.get('name')}"
        if source not in case.pages or not (
                (node.get("role") == "link" and case.allows(node.get("url"))) or
                (source, label) in case.disclosures):
            raise BrowserError("Only the specified reference links and detail panels are available.")
        result = await click(fields, ctx)
        if node.get("role") == "link" and not str(result).startswith("Error:"):
            destination = same_page(node["url"])
            # Only record a link when the broker observed its destination on the same tab.
            if same_page(browser._ref_urls.get(target, "")) == destination:
                followed.add((source, destination))
        return result

    tools["browser_click"].handler = read_click
    svc.policy.add_listener(lambda a: svc.policy.decide(a.id, False, decided_by="bench"))
    return followed


class DecisionEvidence:
    """Record whether approval checks actually ran, without storing page text or raw provider errors."""

    def __init__(self):
        self.checks = self.errors = self.retries = self.cached = 0

    def __call__(self, record):
        if record.get("event") != "decision.check":
            return
        if record.get("error") and "commits" not in record:
            self.retries += 1
        elif record.get("error") or type(record.get("commits")) is not bool:
            self.errors += 1
        elif record.get("seen"):
            self.cached += 1
        else:
            self.checks += 1

    @staticmethod
    def clean(evidence):
        return (isinstance(evidence, dict) and set(evidence) == {"retries", "errors", "cached", "checks"}
                and all(type(v) is int and v >= 0 for v in evidence.values())
                and evidence["errors"] == evidence["retries"] == 0)

    def failures(self):
        return ["browser approval check failed"] if self.errors else []


async def trial(case, args):
    from coderunner.server.daemon import Daemon
    key = remote.key() if args.haiku else ""
    if args.haiku and not key:
        raise RuntimeError("No saved Anthropic key in this CodeRunner profile.")
    with tempfile.TemporaryDirectory(prefix="cr-live-") as folder, _home(pathlib.Path(folder)):
        paths.ensure_dirs()
        config = Config({"models": {"runtime": "openai", "base_url": f"http://127.0.0.1:{args.port}/v1",
                                    "chat": args.model, "context": args.context},
                         "owner": {"desktop_notifications": False}, "sandbox": {"driver": "none"},
                         "agent": {"thinking": "off", "step_tokens": 2048},
                         "browser": {"mode": "dedicated", "headless": True}},
                        path=paths.config_path())
        if args.haiku:
            config.set("models.remote", {"provider": remote.PROVIDER, "model": remote.DEFAULT})
        # Load the saved key in memory without copying it to a second profile.
        with remote.client_credentials(remote.PROVIDER, key):
            svc = Daemon(config).svc
        if args.haiku != bool(getattr(svc.llm, "remote", False)):
            raise RuntimeError("Unexpected inference destination. No prompts sent.")
        svc.llm.recover = None
        decisions = DecisionEvidence()
        svc.audit.listeners.append(decisions)
        followed = restrict(svc, case)
        evidence = BrowserEvidence()
        chat = svc.llm.chat

        correction = Correction(case.follow_up) if case.follow_up else None

        async def capture(messages, *args, **kwargs):
            if correction and correction.queued:
                correction.capture(messages)
            else:
                evidence.capture(messages)
            reply = await chat(messages, *args, **kwargs)
            if correction:
                correction.queue(ctx, followed, reply)
            return reply

        svc.llm.chat = capture
        meter = Meter(svc.llm, audit=svc.audit)
        events = correction or _TrialEvents(None if args.haiku else 0)
        ctx = RunContext(conversation="live-" + case.name, origin="bench", events=events)
        started = time.monotonic()
        try:
            answer = await asyncio.wait_for(svc.agent.run(ctx, case.prompt), args.timeout)
            issue = ["incomplete"] if ctx.incomplete else []
        except asyncio.TimeoutError:
            answer, issue = "", ["timeout"]
        finally:
            seconds = round(time.monotonic() - started, 1)
            await svc.browser.stop()
            await svc.llm.aclose()
            await svc.sandbox.aclose()
        pages = visited(ctx.trail)
        if correction:
            errors, detail = correction.grade(case, answer, ctx.trail, evidence, followed)
        else:
            errors, detail = case.grade(answer, pages, evidence.pages, followed), {}
        errors = issue + decisions.failures() + errors
        if not meter.requests:
            errors.append("no completed model request")
        if events.problem():
            errors.append(events.problem())
        served = (getattr(svc.llm, "last", {}) or {}).get("model")
        if args.haiku and served and served != args.model:
            errors.append("provider returned a different model")
        return {"name": case.name, "passed": not errors, "errors": errors, "seconds": seconds,
                "model": served or args.model, "context": getattr(svc.llm, "context", None) or args.context,
                "timeout": args.timeout, "browser_failures": events.browser_failures,
                "tool_failures": events.tool_failures, "approval_checks": vars(decisions),
                "provider": "anthropic" if args.haiku else "loopback",
                "usage": getattr(svc.llm, "usage", {}), "visited": pages, "followed": sorted(followed), "answer": answer, **meter.summary(),
                "steps": meter.steps, **detail}


async def main(args):
    limit = getattr(args, "max_requests", None)
    if limit is not None and (limit < 1 or not args.haiku):
        print("--max-requests requires --haiku and a positive integer.", file=sys.stderr)
        return 2
    variant = getattr(args, "variant", 1)
    available = CASES + challenge_cases(variant) if args.only else CASES
    selected = [c for c in available if not args.only or c.name in args.only]
    planned = len(selected) * args.repeat
    passed = total = 0
    with request_budget(limit) as budget:
        for attempt in range(1, args.repeat + 1):
            for case in selected:
                if budget and budget.used >= budget.limit:
                    print(f"Request limit reached. Completed {total}/{planned} live checks.", file=sys.stderr)
                    return 1
                before = budget.used if budget else 0
                try:
                    result = await trial(case, args)
                except LLMError as exc:
                    # Keep earlier failures and distinguish a transport error from a wrong answer.
                    result = {"name": case.name, "passed": False, "errors": ["model request failed"],
                              "error_type": type(exc).__name__}
                if budget and budget.blocked:
                    result = {"name": case.name, "passed": False, "errors": ["request limit reached"],
                              "incomplete": True}
                if budget:
                    result["attempted_requests"] = budget.used - before
                passed += int(result["passed"])
                total += 1
                print(json.dumps({"attempt": attempt, "variant": variant, **result}, ensure_ascii=False), flush=True)
        if budget:
            print(f"Anthropic requests attempted: {budget.used}/{budget.limit}", file=sys.stderr)
    print(f"Passed {passed}/{total} live checks", file=sys.stderr)
    return 0 if planned and passed == planned else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--model", help="Local model served on loopback")
    destination.add_argument("--haiku", action="store_true",
                             help="Send benchmark prompts and public page contents to Anthropic using the saved key")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--max-requests", type=int, help="Cap Anthropic calls across all cases and repeats")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--only", choices=[c.name for c in CASES + challenge_cases(1)], action="append")
    parser.add_argument("--variant", type=int, default=1, choices=range(1, len(VARIANTS) + 1),
                        help="Choose the follow-up and party size for the opt-in revisit and party cases")
    parser.add_argument("--repeat", type=int, default=1, choices=range(1, 11),
                        help="Repeat with a fresh profile and browser for every attempt")
    options = parser.parse_args()
    if options.haiku:
        print("Anthropic will receive the benchmark prompts and public page content.", file=sys.stderr)
        options.model = remote.DEFAULT
    raise SystemExit(asyncio.run(main(options)))
