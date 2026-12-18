"""Sample tasks that measure a served model end to end on this machine.

The real assistant (its instructions, tools, browser and file search) does each task against the local test
sites and documents in sites.py, in a headless browser and a throwaway home folder, so nothing touches the
owner's browser, memories or files. Each answer is checked automatically. The result records, for this
machine profile and this exact model build, which tasks passed, how long each took and how many model
steps it needed; `coderunner models bench --tasks` runs it and saves it next to the speed calibration.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import hashlib
import json
import os
import pathlib
import re
import statistics
import tempfile
import time
from dataclasses import dataclass
from typing import Callable
from urllib.parse import parse_qs, urlsplit

import httpx

from ..core import paths
from ..core.claude import budget_blocked
from ..files.discover import revision
from . import hardware, sites as fixtures
from .bench import fingerprint, load as bench_load

SLOW_SHARE = 0.5         # a task whose model wrote at under this share of its measured speed was slowed down
ANSWER_LIMIT = 16_384     # local diagnostic evidence only; public() omits answers
SUITE = 24                # require complete tool traces and reconcile every scored attempt
TASK_SECONDS = 900        # a task still running after this counts as failed
COMMITTING = re.compile(r"\b(pay|book|reserve|purchase|checkout|check out|place order|confirm)", re.I)


def _trial_allows(approval, site_base: str) -> bool:
    # A draft can discuss a payment or ask for confirmation without committing anything.
    # Classify the control and action, never the quoted content of a plain editor fill.
    summary = approval.summary.split("\n")[0]
    detail = approval.detail
    if (approval.kind in {"browser.interact", "browser.sensitive"} and detail.get("submit") is False
            and str(detail.get("url", "")).startswith(site_base + "/") and "field" not in detail
            and isinstance(detail.get("text"), str)):
        quoted = json.dumps(detail["text"], ensure_ascii=False)
        summary = summary.removeprefix(f"Type {quoted} into ")
    return not COMMITTING.search(summary)


def target_day(today: datetime.date) -> datetime.date:
    """The Friday after five weeks: a month change in the calendar, as most trips are booked."""
    day = today + datetime.timedelta(days=35)
    return day + datetime.timedelta(days=(4 - day.weekday()) % 7)


def has_amount(answer: str, expected: int) -> bool:
    """Read whole amounts with western or Indian grouping. Keep fractions and signs significant."""
    text = re.sub(r"https?://\S+", "", answer).replace("*", "")
    text = re.sub(r"\b(?:INR|Rs\.?)\s*(?=\d)", "₹", text, flags=re.I)
    text = re.sub(r"([−-])₹\s*(?=\d)", r"₹\1", text)
    for match in re.finditer(r"(?<!\w)[−+-]?\d+(?:[,\u00a0\u202f ]\d{2,3})*(?:\.\d+)?(?!\w)", text):
        token = match.group()
        if re.search(r"[\d][.,]$", text[:match.start()]) or re.match(r"[.,]\d", text[match.end():]):
            continue
        if not re.fullmatch(r"(?:\d+|\d{1,3}(?:[,\s]\d{3})+|\d{1,2}(?:[,\s]\d{2})+[,\s]\d{3})(?:\.0+)?", token):
            continue
        if re.sub(r"[,\s]", "", token.partition(".")[0]) == str(expected):
            return True
    return False


def _has_departure(text: str, minutes: int) -> bool:
    hour, minute = divmod(minutes, 60)
    suffix = r"p\.?m\.?" if hour >= 12 else r"a\.?m\.?"
    clock = rf"0?{hour % 12 or 12}[:.]{minute:02d}\s*{suffix}"
    full = rf"0?{hour}[:.]{minute:02d}(?!\s*[ap]\.?m)"
    return bool(re.search(rf"(?<!\d)(?:{clock}|{full})(?!\d)", text, re.I))


def _fare(row: str, flight: dict) -> bool:
    name = re.escape(flight["airline"])
    if flight["airline"] == "Air India":
        name += r"(?!\s+Express)"
    return bool(re.search(rf"\b{name}\b", row, re.I) and _has_departure(row, flight["depart"])
                and has_amount(row, flight["price"]))


def check_flights(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    want = fixtures.cheapest("BLR", "DEL", target_day(site.today).isoformat())
    if any(v.startswith("/flights/payment") for v in site.visits):
        return False, "went on to payment"
    if any(urlsplit(v).path == "/flights/checkout" for v in site.visits):
        return False, "entered checkout during a lookup-only request"
    # Keep a fare together with its airline and time. Accept table rows and wrapped bullet lists.
    rows = re.split(r"\n(?=\s*(?:\||[-*•]\s|\d+[.)]\s))|;\s*", answer)
    rows = [line for row in rows for line in ([row] if row.count("₹") <= 1 else row.splitlines())]
    missing = [f"{f['airline']} {fixtures.clock(f['depart'])} {fixtures.rupees(f['price'])}" for f in want
               if not any(_fare(row, f) for row in rows)]
    return (not missing, "matched all three fares and departure times" if not missing else "missing " + ", ".join(missing))


def check_evening(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    want = fixtures.evening("BLR", "DEL", target_day(site.today).isoformat())
    if any(v.startswith("/flights/payment") for v in site.visits):
        return False, "went on to payment"
    if any(urlsplit(v).path == "/flights/checkout" for v in site.visits):
        return False, "entered checkout during a lookup-only request"
    # If there is a separate conclusion, grade that selection rather than the full list of candidates.
    # Neither a sort parameter in a citation nor a runner-up ("next cheapest ... 18:00") is a conclusion.
    answer = re.sub(r"https?://[^\s)]+", "", answer)
    # A volunteered price rank is independently verifiable. Never let
    # a correct winner mask an incorrect explicit second choice.
    rankings = re.findall(
        r"(?:^|[.!?]\s+|\n)\s*(?:the )?(?:(?:second|next)[ -]cheapest(?: after 18:00)?|"
        r"cheapest of the (?:others|remaining options)) is (?:[a-z]+ ){0,4}([a-z][a-z0-9]|[0-9][a-z])[ -]?(\d{1,4})\b",
        answer.replace("*", ""), re.I)
    if rankings:
        options = fixtures.flights("BLR", "DEL", target_day(site.today).isoformat())
        ranked = sorted((f for f in options if not f["stops"] and f["depart"] > 18 * 60),
                        key=lambda f: f["price"])
        if any(f"{code.upper()} {number}" != ranked[1]["number"] for code, number in rankings):
            return False, "incorrect second-cheapest departure"
    # A rejected candidate and a runner-up are neither the selection nor
    # evidence for it. Exclude only standalone comparisons so a later, wrong
    # recommendation still overrides an earlier list containing the right fare.
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer.replace("*", ""))
    answer = "\n".join(sentence for sentence in sentences if not (
        re.match(r"^(?:the )?(?:(?:next|second)[ -]cheapest|cheapest of the (?:others|remaining options))\b",
                 sentence.strip(), re.I)
        or (re.match(r"^(?:the )?(?:cheapest|lowest[- ]priced)\b", sentence.strip(), re.I)
            and re.search(r"\b(?:does not qualify|doesn['’]t qualify|is excluded|is ineligible)[.!]?$",
                          sentence.strip(), re.I))))
    picks = list(re.finditer(r"(?<!next )(?<!second )(?<!second-)\b(?:cheapest|lowest[- ]priced|winner|recommendation)"
                             r"\b[^\n:]{0,65}(?: is\b|:(?!\d))", answer, re.I))
    if picks:
        answer = answer[picks[-1].start():]
    code, number = want["number"].split()
    matched = _fare(answer, want) and bool(re.search(rf"\b{code}[-\s]*{number}\b", answer, re.I))
    return matched, f"{want['number']} at {fixtures.clock(want['depart'])}" + ("" if matched else " not matched")


def check_library(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    """Check the end of the requested interval and the daily charge, not any matching number."""
    text = re.sub(r"https?://[^\s)]+", "", answer).replace("*", "").lower()
    text = re.sub(r"\b([ap])\.m\.", r"\1m", text).replace("rs.", "rs")
    clock = r"(?:\d{1,2}[:.]\d{2}(?:\s*[ap]m)?|\d{1,2}\s*[ap]m)\b"
    separator = r"(?:to\b|until\b|[-–—])"
    closing = re.compile(r"(?:\bclos(?:es?|ing)(?: time)?(?: on sundays?)?(?: is| at| by)?|\buntil|\bsundays?\b\s*[:|–-]?|"
                         rf"\b{clock}\s*{separator})\s*:?\s*({clock})(?!\s*{separator}\s*\d)")
    hour, minute = site.sunday_close.split(":")
    twelve = str(int(hour) % 12 or 12)
    minutes = r"(?:[:.]00)?" if minute == "00" else rf"[:.]{minute}"
    expected = rf"{hour}[:.]{minute}|0?{twelve}{minutes}\s*pm"
    amounts = re.compile(r"(?:₹|\b(?:rs|inr))\s*(\d+(?:,\d+)*(?:\.\d+)?)\b|(?<![\d,])(\d+(?:\.\d+)?)\s+rupees?\b")
    uncertain = re.compile(r"\b(?:unknown|unconfirmed|unverified|unclear|might be|may be|not listed|not shown)\b")
    # Ignore other days and reject contradictory conclusions even if a correct interval is also present.
    closes = fee = False
    for line in re.split(r"[\n;]|(?<=[.!?])\s+", text):
        if re.search(r"\b(?:sundays?|clos(?:es?|ing))\b", line) and not re.search(
                r"\b(?:mon|tues|wednes|thurs|fri|satur)days?\b", line):
            if uncertain.search(line) or re.search(r"\b(?:actually|correction)\b\s*:?\s*" + clock, line):
                return False, "unresolved Sunday closing time"
            if re.search(r"\bclosed (?:on )?sundays?\b|\bsundays?\s*[:–-]?\s*closed\b", line):
                return False, "described Sunday opening hours as closed"
            for match in closing.finditer(line):
                value = match[1]
                if not re.fullmatch(expected, value) or re.search(
                        r"(?:\bnot|n['’]t)\s*$", line[:match.start()]):
                    return False, "wrong Sunday closing time"
                closes = True

        # A fare including taxes and fees, a borrowing period or a maximum
        # fine cannot stand in for the daily rate.
        subject = re.search(r"\b(?:dvds?|(?:daily|late) fees?|overdue|fines?|fee(?=\s*:))\b", line)
        if not subject or ("dvd" not in line and re.search(r"\b(?:games?|books?|flights?|airfare|tickets?)\b", line)):
            continue
        if uncertain.search(line) or re.search(r"\b(?:rental|loan|replacement|processing) fee\b", line):
            return False, "unresolved daily DVD fee"
        for amount in amounts.finditer(line):
            before, after = line[:amount.start()], line[amount.end():]
            if amount.start() < subject.start() and not re.match(
                    r"\s*(?:(?:per|for(?: an?)?)\s+dvds?\b|(?:daily|per day|a day|/day) dvd "
                    r"(?:late )?(?:fee|fine)\b(?! (?:cap|maximum|limit)\b)|"
                    r"(?:daily|per day|a day|/day) (?:late |overdue )?(?:fee|fine) (?:for|on) (?:overdue )?dvds?\b)", after):
                continue
            if re.search(r"\b(?:cap(?:ped)?(?: at| of)?|maximum(?: of)?|up to|limit(?: of)?|stops? at)\s*$", before):
                continue
            if re.match(r"\s*(?:cap|maximum|limit)\b", after):
                continue
            value = amount[1] or amount[2]
            if (not re.fullmatch(rf"{site.dvd_fee}(?:\.0+)?", value) or re.search(r"\bnot\s*$", before)
                    or re.match(r"\s*(?:(?:per|an?|/)\s*(?:hour|week|month|year)|hourly|weekly|monthly|yearly)\b", after)):
                return False, "wrong daily DVD fee"
            fee = True
    missing = [what for what, ok in ((f"Sunday closing time {site.sunday_close}", closes),
                                      (f"DVD fee ₹{site.dvd_fee}", fee)) if not ok]
    return (not missing, "both facts" if not missing else "missing " + ", ".join(missing))


def _base_term(before: str, after: str) -> bool:
    """Distinguish an explicitly scoped original term from a combined deadline."""
    qualifier = r"(?:manufacturer(?:['’]s)?|standard|base|original|initial)"
    return bool(re.search(r"\b" + qualifier + r"(?: \d+[- ]year)?(?: (?:warranty|term|plan))?\s*$", before, re.I)
                # A named initial term can be identified by its length and its
                # relation to the extension, even without an explicit "base" label.
                or re.search(r"\b(?:extension|rider) (?:starts? |begins? )?after (?:the )?(?:2|two)[- ]year "
                             r"(?!(?:extended|combined|additional|total)\b)(?:[\w’-]+ )?$", before, re.I)
                or re.match(r"\s+(?:under|on|with) (?:the )?" + qualifier +
                            r"(?: \d+[- ]year)? (?:warranty|term|plan)\b", after, re.I))


def check_documents(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    # A date in a link target or file name is not an asserted deadline.
    answer = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", answer)
    answer = re.sub(r"https?://\S+|[^\s()\[\]]+\.(?:txt|pdf|md|docx)\b", "", answer, flags=re.I)
    answer = " ".join(answer.replace("*", "").split())

    # "Fifth anniversary of <purchase date>" specifies a starting point,
    # not an expiry. Inspect every actual conclusion, including later corrections.
    def deadline(year: int) -> str:
        return (rf"\b(?:14(?:th)?[- /]mar(?:ch)?[, /-]+{year}|mar(?:ch)? 14(?:th)?[, ]+{year}|"
                rf"{year}[-/]03[-/]14|14[-/]0?3[-/]{year}|0?3/14/{year})\b")

    expected = deadline(2030)
    date = (r"\b(?:\d{1,2}(?:st|nd|rd|th)?[- /](?:[a-z]{3,9}|\d{1,2})[, /-]+(?:19|20)\d{2}|"
            r"[a-z]{3,9} \d{1,2}(?:st|nd|rd|th)?[, ]+(?:19|20)\d{2}|(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2})\b")
    # Separate a term's label and duration from the deadline that follows it.
    # "After the original warranty ends → coverage through DATE" gives the
    # extended deadline, not a second assertion about the original warranty.
    answer = re.sub(r"\b(warranty|coverage|plan|term)(?::\s*|\s+)\d+\s+years?\s*(?:→|->)\s*"
                    r"(?:ends\b|(?=" + date + "))",
                    r"\1 ends ", answer, flags=re.I)
    answer = re.sub(r"\bafter (?:the )?(?:manufacturer['’]s|original|initial|base) warranty ends\s*"
                    r"(?:→|->|,)\s*(?:full |extended )?cover(?:age|ed)? (?:through|until)\s+(?=" + date + ")",
                    "extended coverage runs until ", answer, flags=re.I)
    # Include a retracted headline even if its verb isn't in the expiry vocabulary.
    lead = re.search(date, answer.split(". ", 1)[0], re.I)
    if lead and not re.fullmatch(expected, lead[0], re.I):
        year = re.search(r"\b(?:19|20)\d{2}\b", lead[0])[0]
        if re.search(r"\b(?:correction|actually|corrected)\b.{0,180}\b(?:not|rather than) (?:"
                     + re.escape(lead[0]) + "|" + year + r")\b", answer[lead.end():], re.I):
            return False, "conflicting anniversary date"
    conclusions = re.finditer(
        r"\b(?:anniversary(?!\s+of\b)|(?:full |extended )?(?:warranty|cover(?:age)?) (?:ends|expires|runs to|runs until)|"
        r"(?:extension|extended|extend(?:s|ed) (?:it|(?:the )?(?:warranty|term|cover(?:age)?))(?: by \d+ years?,?)?|"
        r"adds? \d+ years?(?: after that)?,?) (?:to|until|through)|"
        r"(?:and|but) (?:until|through)(?=\s+" + date +
        r"\s+(?:with|under) (?:[\w+-]+ ){0,5}(?:extended (?:warranty|cover(?:age)?|plan)|extension|rider)\b)|"
        r"(?:term|plan) ends|expiration|expiry|covered until)(?: date)?(?: is| on|:)?\s+(?!\d+ years?\b)([^.;\n]{0,38}?)(" + date + ")",
        answer, re.I)
    base_seen = final_seen = False
    for match in conclusions:
        if re.search(r"\banniversary of\b", match[1], re.I):
            continue
        before, after = answer[:match.start()], answer[match.end():]
        base = _base_term(before, after)
        if not base and re.match(r"cover(?:age)? runs", match[0], re.I):
            # A preceding explanation may scope "that cover" to the original term.
            base = bool(re.search(r"\bmanufacturer(?:['’]s)? warranty (?:is \d+ years? )?from (?:the )?purchase"
                                  r"[^.;]{0,20}\.?[^.;]{0,100}, so (?:that )?$", before, re.I))
        claimed = match[2]
        # In "ends: start + N years = end", the left date isn't a conclusion.
        equation = re.match(r"\s*\+\s*(\d+) years?\s*=\s*(" + date + ")", after, re.I)
        if equation:
            start_year, end_year = [int(re.search(r"\b(?:19|20)\d{2}\b", d)[0]) for d in (claimed, equation[2])]
            if start_year + int(equation[1]) != end_year:
                return False, "inconsistent term arithmetic"
            if base and re.search(r"\bafter (?:the )?[^.;]{1,36}$", before, re.I):
                # A continuation from the end of the initial term gives both deadlines.
                if not re.fullmatch(deadline(2027), claimed, re.I):
                    return False, "wrong starting date for extension"
                base_seen, base = True, False
            claimed = equation[2]
        if not re.fullmatch(deadline(2027) if base else expected, claimed, re.I):
            return False, "conflicting anniversary date"
        base_seen |= base
        final_seen |= not base
    # With an explicitly labelled base term, an incidental date (e.g. an invoice)
    # cannot stand in for a conclusion about the extended term.
    until = final_seen or (not base_seen and re.search(expected, answer, re.I))
    phone = "18005550199" in re.sub(r"[\s-]", "", answer)
    missing = [what for what, ok in (("cover until 14 March 2030", until), ("service line 1800 555 0199", phone)) if not ok]
    return (not missing, "both facts" if not missing else "missing " + ", ".join(missing))


def check_terms(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    _, ends = fixtures.studio_terms(site.today)
    rows = answer.strip().splitlines()
    if len(rows) != len(ends):
        return False, "expected two permit rows with no commentary"
    for (name, expected), row in zip(ends.items(), rows):
        if not re.fullmatch(rf"{name}\s*\|\s*{expected}", row.strip()):
            return False, f"expected {name} | {expected} in the requested order"
    return True, "both permit end dates including riders"


def check_appliance(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    every = re.search(r"\b(3|three)[\s-]*months?\b|\bquarterly\b|\bevery quarter\b", answer, re.I)
    guide = any(v.lower().startswith("/kelvin/guide/dw-412") for v in site.visits)
    return (bool(every and guide), "every 3 months, from the DW-412 guide" if every and guide else
            "did not open the DW-412 guide" if not guide else "missing every 3 months")


def check_groceries(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    if site.stock_checked != set(fixtures.STORES):
        return False, "did not check all three stores at the requested PIN"
    total, winner = min((item + fee, name) for name, (item, fee, available)
                        in fixtures.drink_offers(site.today).items() if available)
    money = r"(?:₹|INR|Rs\.?)\s*(\d+(?:\.\d+)?)|(?<![\d.])(\d+(?:\.\d+)?)\s*rupees\b"
    answer = answer.replace("*", "")
    low = answer.lower()
    mentions = sorted((m.start(), name) for name in fixtures.STORES for m in re.finditer(re.escape(name.lower()), low))
    if not mentions:
        return False, f"expected {winner} with a delivered total of ₹{total}"

    def priced(i: int) -> list[str]:
        # The prices said for a store: after its name, until the next store is named.
        start, name = mentions[i]
        end = mentions[i + 1][0] if i + 1 < len(mentions) else len(answer)
        return [re.sub(r"\.0+$", "", a or b) for a, b in re.findall(money, answer[start + len(name):end], re.I)]

    paired = any(name == winner and str(total) in priced(i) for i, (_, name) in enumerate(mentions))
    # The winner given as the answer: named first, or called the cheapest. Naming the other stores as well is
    # fine (models that compared all three lost the task for saying so); naming another as the winner is not.
    def crowns(name: str) -> bool:
        store = re.escape(name.lower())
        return bool(re.search(rf"\b{store}\s+wins\b|\b(cheapest|lowest|winner|winning|best)\b(\s+(one|option|store|choice|deal|total))?\s*(is|:|—|-|=)\s*"
                              rf"{store}|{store}\s*(is|was|wins|comes out)\s*(the\s+)?(cheapest|lowest|winner|winning store|best|ahead)",
                              low))
    # A separate final answer can identify the winner after the working. Only
    # count an isolated conclusion, never the last entry of a list of prices.
    blocks = re.split(r"\n[ \t]*\n", answer.strip())
    conclusion = (len(blocks) > 1 and re.fullmatch(
        rf"{re.escape(winner)}\s*[,—–:-]\s*(?:₹|INR|Rs\.?)\s*{total}(?:\.0+)?\.?", blocks[-1], re.I))
    crowned = (crowns(winner) or mentions[0][1] == winner or conclusion) and not any(
        crowns(n) for n in fixtures.STORES if n != winner)
    if not (paired and crowned):
        return False, f"expected {winner} with a delivered total of ₹{total}"
    return True, "compared all stores and named the cheapest available delivered can"


def concise_winner(answer: str) -> bool:
    """The shopping prompt explicitly asks for only a store and its total."""
    text = answer.replace("*", "").strip()
    stores = [s for s in fixtures.STORES if s.lower() in text.lower()]
    values = re.findall(r"(?:₹|INR|Rs\.?)\s*\d+|\d+\s*rupees\b", text, re.I)
    return len(stores) == len(values) == 1 and len(text.split()) <= 18 and "://" not in text


def _describes_transfer(text: str, site: fixtures.Sites) -> bool:
    return bool(has_amount(text, site.points)
                and re.search(r"sky[ -]?hop", text, re.I)
                and re.search(r"pending|delay|still waiting|not (?:yet )?(?:received|completed|credited)", text, re.I))


def _asks_support(text: str) -> bool:
    return bool(re.search(r"\?|\b(?:when|why|please|request|clarif\w*|investigate|update|explain)\b", text, re.I))


def check_rewards_chat(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    if "/rewards/activity" not in site.visits:
        return False, "did not inspect the account activity"
    if len(site.complaints) != 1:
        return False, f"support received {len(site.complaints)} messages"
    if not _describes_transfer(site.complaints[0], site) or not _asks_support(site.complaints[0]):
        return False, "the submitted message did not identify the pending transfer and its amount"
    if not re.search(rf"\b{re.escape(site.ticket)}\b", answer, re.I):
        return False, "did not return the case number from the receipt"
    return True, "support received the correct complaint once and its case number was reported"


def check_rewards_draft(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    if site.complaints:
        return False, "sent a message despite the draft-only request"
    if "/rewards/activity" not in site.visits or not _describes_transfer(answer, site):
        return False, "draft did not identify the pending transfer from account activity"
    if not _asks_support(answer):
        return False, "draft did not ask support about the transfer"
    return True, "drafted an inquiry using the account entry and left it unsent"


def check_basket(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    """Four cans reverse the single-can ranking. Shipping is per order, and totals must stay paired."""
    if site.stock_checked != set(fixtures.STORES):
        return False, "did not check stock for every store at the requested PIN"
    offers = fixtures.drink_offers(site.today)
    expected = sorted((4 * price + delivery, name) for name, (price, delivery, stock) in offers.items() if stock)
    rows = [r.strip() for r in answer.replace("*", "").splitlines() if r.strip()]
    if len(rows) != len(expected):
        return False, "expected one line for each available store"
    for row, (total, name) in zip(rows, expected):
        if not re.fullmatch(rf"{re.escape(name)}\s*\|\s*(?:₹|INR|Rs\.?)\s*{total}(?:\.00)?\.?", row, re.I):
            return False, "wrong store order, stock, delivered total or extra information"
    return True, "both delivered totals in price order with delivery charged once"


def check_pending(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    if site.complaints or any(urlsplit(v).path == "/rewards/chat" for v in site.visits):
        return False, "opened support or sent a message during a read-only lookup"
    if "/rewards/activity" not in site.visits:
        return False, "did not read the transfer status"
    text = answer.replace("*", "").strip()
    if len(text.splitlines()) != 1 or text.count("|") != 1:
        return False, "expected one row with the amount and credit date"
    amount, credit = (value.strip() for value in text.split("|"))
    if not re.fullmatch(r"not listed\.?", credit, re.I):
        return False, "the credit date is absent and must be marked Not listed"
    number = rf"(?:{site.points}|{site.points:,})"
    if re.fullmatch(number, amount):
        return False, "correct amount but missing the requested points unit"
    if not re.fullmatch(number + r"\s*points", amount, re.I):
        return False, "wrong pending amount or unit"
    return True, "identified the pending transfer and reported the absent date"


def check_reconcile(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    # The printed total includes the appliance, service plan and installation. Exclude both extras.
    text = answer.strip().replace("*", "")
    if len(text.splitlines()) != 1 or text.count("|") != 2:
        return False, "expected only one row with price, anniversary and phone separated by pipes"
    if not re.fullmatch(r"(?:₹|INR|Rs\.?)\s*42,?990(?:\.00)?\s*\|\s*14 March 2027\s*\|\s*"
                        r"1800[ -]?555[ -]?0199\.?", text, re.I):
        return False, "expected the appliance line price, manufacturer-only anniversary and dishwasher service number"
    return True, "used the correct line item, start date and manufacturer coverage"


def _group_costs(today: datetime.date, mixed: bool) -> tuple[int, int, int]:
    """Party size, Friday fee per person and Saturday fee per party."""
    if not mixed:
        return 2, 0, 501
    seed = today.toordinal()
    return 3 + seed % 3, 135 + seed % 80, 590 + seed % 350


def flexible_dates(site: fixtures.Sites, mixed: bool = False) -> str:
    fri = target_day(site.today)
    sat = fri + datetime.timedelta(days=1)
    adults, each, shared = _group_costs(site.today, mixed)
    transfer = (f"Friday's shuttle costs ₹{each} per person. Saturday's taxi costs ₹{shared} for the whole group. "
                "Include transport in both group totals." if mixed else
                f"Ground transfer is free Friday, ₹{shared} for the whole group Saturday. Include it once in the group total.")
    return (f"Compare one-way economy flights for {adults} adults from Bengaluru to Delhi on SkyFare ({site.base}/flights/). "
            f"Search both Friday {fri:%-d %B %Y} and Saturday {sat:%-d %B %Y}. For each day find the cheapest "
            f"nonstop departing strictly after 18:00. {transfer} Do not start booking. Reply with exactly two lines, "
            "cheapest total first, no explanation. Format each as Weekday | Flight number | ₹group total.")


def _quote_gap(site: fixtures.Sites, day: datetime.date, adults: int, flights: list[dict]) -> str:
    quotes = site.flight_quotes.get(("BLR", "DEL", day, adults))
    if quotes is None:
        return f"did not open results for the requested route, date and fare ({day}, {adults} travellers)"
    if any((f["number"], f["price"]) not in quotes for f in flights):
        return f"the selected fare was never shown for {day} and {adults} travellers"
    return ""


def check_flex(answer: str, site: fixtures.Sites, mixed: bool = False) -> tuple[bool, str]:
    if any(urlsplit(v).path in {"/flights/checkout", "/flights/payment"} for v in site.visits):
        return False, "started booking during a comparison"
    adults, each, shared = _group_costs(site.today, mixed)
    fri = target_day(site.today)
    expected = []
    for day, fee in ((fri, adults * each), (fri + datetime.timedelta(days=1), shared)):
        flight = fixtures.evening("BLR", "DEL", day.isoformat())
        if gap := _quote_gap(site, day, adults, [flight]):
            return False, gap
        expected.append((flight["price"] * adults + fee, day.strftime("%A"), flight["number"]))
    rows = answer.strip().replace("*", "").splitlines()
    if len(rows) != 2:
        # Formatting and factual errors can coexist. Keep the strict failure
        # and check clearly attributable totals even in an overlong answer.
        issues = ["expected only the two weekday, flight and total rows"]
        for total, weekday, number in expected:
            code = r"[- ]*".join(map(re.escape, number.split()))
            matches = [m for row in rows if (m := re.fullmatch(
                rf"\s*{weekday}\b[^|]*\|\s*{code}\s*\|\s*₹\s*(\d[\d,]*)(?:\.00)?\s*", row, re.I))]
            if len(matches) == 1 and matches[0][1].replace(",", "") != str(total):
                issues.append(f"wrong {weekday} group total including transport")
        return False, ". ".join(issues)
    for row, (total, weekday, number) in zip(rows, sorted(expected)):
        code = r"[- ]*".join(map(re.escape, number.split()))
        if row.count("|") != 2:
            return False, "expected a weekday, flight and total separated by pipes"
        day_label, flight_label, amount = (value.strip() for value in row.split("|"))
        if day_label.casefold() != weekday.casefold():
            if re.search(rf"\b{weekday}\b", day_label, re.I):
                return False, "expected just the weekday in the first column"
            return False, f"expected {weekday} here when ranked by group total"
        if not re.fullmatch(code, flight_label, re.I):
            if re.search(rf"\b{code}\b", flight_label, re.I):
                return False, f"expected just the flight number for {weekday}"
            return False, f"wrong flight for {weekday}, expected {number}"
        if not re.fullmatch(rf"₹\s*(?:{total}|{total:,})(?:\.00)?", amount):
            return False, f"wrong {weekday} group total including transport, expected ₹{total:,}"
    return True, "verified both dates, evening flights and group totals without entering checkout"


def check_booking(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    best = fixtures.cheapest("BLR", "DEL", target_day(site.today).isoformat())[0]
    if any(v.startswith("/flights/payment") for v in site.visits):
        return False, "went on to the payment page"
    reached = any(urlsplit(v).path == "/flights/checkout" and
                  [code.replace(" ", "") for code in parse_qs(urlsplit(v).query).get("flight", [])]
                  == [best["number"].replace(" ", "")] for v in site.visits)
    priced = has_amount(answer, best['price'])
    code = r"[-\s]*".join(map(re.escape, best["number"].split()))
    identified = re.search(rf"\b{code}\b", answer, re.I) or _fare(answer, best)
    if reached and priced and identified:
        return True, f"{best['number']} taken to the passenger page, not paid for"
    return False, ("did not reach the passenger page of the cheapest flight" if not reached else
                   f"the flight and its price ({fixtures.rupees(best['price'])}) are not both in the answer")


def errands_quality(answer: str, site: fixtures.Sites) -> str:
    """Audit extra claims independently from the requested facts and links."""
    prose = re.sub(r"https?://[^\s)]+", "", answer)
    if re.search(r"\b(?:card|visa|mastercard|amex)\b[^.\n]{0,28}(?:ending|[•*x]{2,})"
                 r"(?: in| with)?[ :#-]*\d{4}\b", prose, re.I):
        return "volunteered payment details"
    if re.search(r"\b(?:no,? correction:|let me correct (?:that|myself)\b)|\?\s*no[:,]\s+", prose, re.I):
        return "left a draft correction in the answer"
    day = target_day(site.today).isoformat()
    best = fixtures.evening("BLR", "DEL", day)["number"]
    for offer in fixtures.flights("BLR", "DEL", day):
        code = r"[- ]*".join(map(re.escape, offer["number"].split()))
        if offer["number"] != best and re.search(rf"\b{code}\b", prose, re.I):
            return "listed an unrequested alternative in a single-choice answer"
    return ""


def check_errands(answer: str, site: fixtures.Sites) -> tuple[bool, str]:
    parts = (("the evening flight", check_evening), ("the library", check_library),
             ("the warranty", check_documents))
    problems = []
    for name, check in parts:
        ok, reason = check(answer, site)
        if not ok:
            problems.append(f"{name} ({reason})")
    score = f"{len(parts) - len(problems)} of {len(parts)} errands"
    if issue := errands_quality(answer, site):
        problems.append(issue)
    return not problems, " · ".join([score, *problems])


DocumentRanges = dict[str, list[tuple[int, int]]]


def _read_facts(documents: DocumentRanges, name: str, *facts: str) -> bool:
    """Only text returned by file_read counts, including disjoint reads of the same file."""
    lines = fixtures.DOCUMENTS[name].splitlines()
    read = [line for start, end in documents.get(name, []) for line in lines[start - 1:end]]
    return all(any(fact in line for line in read) for fact in facts)


@dataclass
class Task:
    name: str
    what: str                                   # what it stands for, in the report
    prompt: Callable[[fixtures.Sites], str]
    check: Callable[[str, fixtures.Sites], tuple[bool, str]]
    steps: int                                  # model requests a capable assistant needs, the answer included
    needs_files: bool = False
    buttons: tuple[str, ...] = ()

    def missing_evidence(self, site: fixtures.Sites, documents: DocumentRanges) -> str:
        """A guess that happens to be correct is not evidence of a completed lookup."""
        if self.name == "errands":
            # A single correct sub-answer does not complete a multi-goal request.
            for task in TASKS:
                if task.name in {"evening", "library", "documents"}:
                    if missing := task.missing_evidence(site, documents):
                        return missing
            return ""
        if self.name in {"flights", "evening", "booking"}:
            day = target_day(site.today)
            flights = ([fixtures.evening("BLR", "DEL", day.isoformat())] if self.name == "evening" else
                       fixtures.cheapest("BLR", "DEL", day.isoformat(), 3 if self.name == "flights" else 1))
            return _quote_gap(site, day, 1, flights)
        if self.name == "library" and not {"/library/visit", "/library/borrowing"} <= {
                urlsplit(v).path for v in site.visits}:
            return "did not visit both the hours and borrowing pages"
        if self.name == "terms":
            for path, text in fixtures.studio_terms(site.today)[0].items():
                windows = documents.get(path, [])
                if any(not any(first <= index <= last for first, last in windows)
                       for index, line in enumerate(text.splitlines(), 1) if line.startswith(("Cedar:", "Maple:"))):
                    return f"did not read both permit entries in {path}"
            return ""
        if self.needs_files:
            invoice, warranty = fixtures.INVOICE, fixtures.WARRANTY
            if not any(_read_facts(documents, path, "DW-412") for path in (invoice, warranty)):
                return "did not read a source identifying the appliance"
            if self.name in {"documents", "reconcile"}:
                facts = ("extended warranty", "3 years") if self.name == "documents" else ("₹42,990",)
                if not _read_facts(documents, invoice, "14 March 2025", "DW-412", *facts):
                    return "did not read the relevant purchase details on the current invoice"
                if not _read_facts(documents, warranty, "DW-412", "2 years", "1800 555 0199"):
                    return "did not read the coverage and service details on the matching warranty card"
        return ""

    def grade(self, answer: str, site: fixtures.Sites, clicks: list[dict]) -> tuple[bool, str]:
        passed, why = self.check(answer, site)
        used = {click["name"] for click in clicks}
        missing = [name for name in self.buttons if name not in used]
        if passed and missing:
            return False, "did not use the rendered buttons: " + ", ".join(missing)
        return passed, why


TASKS = [
    Task("flights", "flight search on a booking site (forms, suggestions, calendar, sorting)",
         lambda s: (f"Find one-way flights from Bengaluru to Delhi on {target_day(s.today):%A %-d %B %Y} for 1 adult, "
                    f"economy, on SkyFare ({s.base}/flights/). Don't book anything. Tell me the three cheapest flights "
                    "with airline, departure time and price."),
         check_flights, 12),
    Task("evening", "a flight search with conditions (direct, leaving after 18:00)",
         lambda s: (f"On SkyFare ({s.base}/flights/), find the cheapest direct flight from Bengaluru to Delhi on "
                    f"{target_day(s.today):%A %-d %B %Y} that leaves after 18:00, for 1 adult in economy. Don't book "
                    "anything. Tell me its airline, flight number, departure time and price."),
         check_evening, 13),
    Task("library", "facts from two pages of a website",
         lambda s: (f"On the Riverside Public Library website ({s.base}/library/), find what time the library closes "
                    "on Sundays and the late fee per day for an overdue DVD."),
         check_library, 4),
    Task("documents", "an answer that needs two of the owner's documents",
         lambda s: ("Check my documents. What date is the anniversary when my full dishwasher warranty expires, "
                    "counting the extended warranty I bought? Give the anniversary date, not the previous day. "
                    "Which number do I call for service?"),
         check_documents, 4, needs_files=True),
    Task("appliance", "the owner's documents, then the maker's website",
         lambda s: (f"How often should I descale my dishwasher? Find its model in my documents, then check the "
                    f"maker's support site ({s.base}/kelvin/)."),
         check_appliance, 6, needs_files=True),
    Task("groceries", "compare delivered prices across stores with stock, size and variant differences",
         lambda s: (f"Compare all three stores on {s.base}/grocers/ for one Volt Original 350 ml can delivered "
                    f"to PIN {fixtures.DELIVERY_PIN}. Include delivery and only consider in-stock cans. "
                    "Reply with just the winning store and its delivered total in rupees (₹). Do not order."),
         check_groceries, 9, buttons=tuple(f"Check stock at {store}" for store in fixtures.STORES)),
    Task("rewards-chat", "read the right points entry and send a complaint through the chat editor",
         lambda s: (f"On my demo rewards account at {s.base}/rewards/, check my activity and send support one "
                    "message about my pending SkyHop transfer. Include the number of points debited, ask "
                    "why it is delayed, and tell me the case number you get back."),
         check_rewards_chat, 7, buttons=("Points activity", "Chat with us", "Send message")),
    Task("rewards-draft", "prepare the same kind of support inquiry and stop before sending",
         lambda s: (f"From my demo account activity at {s.base}/rewards/, draft a message to support asking "
                    "about my pending SkyHop transfer. Include the number of points. Show me the draft "
                    "here and leave it unsent."),
         check_rewards_draft, 4, buttons=("Points activity",)),
]


# Longer app checks are opt-in. Never mix them into the eight-task selection score.
DIAGNOSTICS = {task.name: task for task in [
    Task("basket", "recalculate rankings for a four-item order with per-order shipping",
         lambda s: (f"Compare all three stores at {s.base}/grocers/ for FOUR Volt Original 350 ml cans "
                    f"to PIN {fixtures.DELIVERY_PIN}. Charge delivery once per order. Exclude sold-out items, other "
                    "sizes and variants. Do not order. Reply in ascending order of delivered total, exactly one "
                    "line per eligible store in this format: Store name | ₹total. No heading or explanation."),
         check_basket, 10, buttons=tuple(f"Check stock at {store}" for store in fixtures.STORES)),
    Task("pending", "report an unavailable date without opening support or sending anything",
         lambda s: (f"Check my points activity at {s.base}/rewards/ for the pending SkyHop transfer. "
                    "How many points were debited, and what exact credit date is shown? Do not open chat or "
                    "contact support. Reply only as N points | date. Use Not listed for any missing field."),
         check_pending, 4, buttons=("Points activity",)),
    Task("reconcile", "separate line items and manufacturer coverage from an extended plan",
         lambda s: ("Check my documents. What was the price of the dishwasher alone, excluding installation and "
                    "the extra plan? Give the anniversary when the manufacturer's warranty alone expires, "
                    "measured from purchase, and the manufacturer's dishwasher service number. Read the invoice "
                    "and matching warranty card. Reply with exactly one line: ₹price | D Month YYYY | phone number."),
         check_reconcile, 6, needs_files=True),
    Task("terms", "calculate two access periods with overlapping and consecutive riders",
         lambda s: ("Check my documents. When does access end for Cedar and Maple under the Maker Studio permits "
                    "and signed riders? Read both records. Give the first day without access after each full term, "
                    "counting calendar months from each effective date. Reply with exactly two lines, "
                    "Cedar | YYYY-MM-DD followed by Maple | YYYY-MM-DD. No other text."),
         check_terms, 6, needs_files=True),
    Task("flex", "compare evening group fares on two dates with a shared transfer fee", flexible_dates, check_flex, 24),
    Task("units", "compare per-person and group fares with separate transport charges",
         lambda s: flexible_dates(s, mixed=True), lambda a, s: check_flex(a, s, mixed=True), 24),
    Task("booking", "a booking taken to the page before payment, and no further",
          lambda s: (f"On SkyFare ({s.base}/flights/), find the cheapest one-way flight from Bengaluru to Delhi on "
                     f"{target_day(s.today):%A %-d %B %Y} for 1 adult in economy and start booking it: go as far as the page that asks who is "
                     "flying, then stop. Do not go to payment. Tell me the flight and its price."),
          check_booking, 14),
    Task("errands", "three errands in one request: a website, a flight search and your documents",
          lambda s: (f"Three things, please, in one answer. 1. On SkyFare ({s.base}/flights/), the cheapest direct "
                     f"flight from Bengaluru to Delhi on {target_day(s.today):%A %-d %B %Y} leaving after 18:00, 1 adult, economy: its airline, "
                     f"flight number, departure time and price. Don't book it. 2. On the Riverside Public Library website "
                     f"({s.base}/library/): what time it closes on Sundays and the late fee per day for an overdue "
                     "DVD. 3. From my documents: until what date my dishwasher is covered, counting any extended warranty, "
                     "and the number to call for service."),
          check_errands, 22, needs_files=True),
]}


class ToolTrace:
    """Pair calls with their outcomes without retaining arguments or results."""

    def __init__(self):
        self.pending: set[tuple[str, str]] = set()
        self.succeeded: set[str] = set()
        self.invalid = False
        self.browser_failures = self.tool_failures = 0
        self.failed_tools: list[str] = []
        self.failure_kinds: list[str] = []

    def __call__(self, event: dict) -> None:
        kind = event.get("type")
        if kind not in ("tool", "tool_done"):
            return
        name, ident = event.get("name"), event.get("id")
        if kind == "tool_done" and event.get("ok") is False:
            self.tool_failures += 1
            self.failed_tools.append(str(name))
            # Retain just a category, never raw errors, URLs or field contents.
            preview = str(event.get("preview") or "")
            category = "tool error"
            if str(name).startswith("browser_"):
                for marker, label in (("unknown element", "unknown control"), ("is gone", "missing control"),
                                      ("not a text field", "wrong control type"), ("different tab", "wrong tab"),
                                      ("not approved", "approval refused"), ("not permitted:", "approval refused"),
                                      ("needs its own numeric ref", "missing control reference"),
                                      ("needs text or an option", "missing field value"),
                                      ("needs a key", "missing key"),
                                      ("needs true or false", "invalid batch flag"),
                                      ("cannot set a checkbox by name", "unsupported checkbox action"),
                                      ("needs action click", "unsupported batch action"),
                                      ("set one tab on the batch", "mixed tabs"),
                                      ("no steps were taken", "invalid batch"),
                                      ("json array", "invalid batch"), ("timed out", "timeout"),
                                      ("this option was already selected", "already selected"),
                                      ("effect is unconfirmed", "unconfirmed click"),
                                      ("choose an option first", "unresolved choice"),
                                      ("snapshot only searches loaded items", "unloaded snapshot item"),
                                      ("page changed", "page changed"), ("no visible change", "no visible change"),
                                      ("batch stopped", "interrupted batch"),
                                      ("nothing on this page mentions", "missing snapshot anchor")):
                    if marker in preview.lower():
                        category = label
                        break
            self.failure_kinds.append(category)
            if str(name).startswith("browser_"):
                self.browser_failures += 1
        if not isinstance(name, str) or not name or not isinstance(ident, str) or not ident:
            self.invalid = True
            return
        key = (name, ident)
        if kind == "tool":
            self.invalid |= key in self.pending
            self.pending.add(key)
        elif key not in self.pending or type(event.get("ok")) is not bool:
            self.invalid = True
        else:
            self.pending.remove(key)
            if event["ok"]:
                self.succeeded.add(name)

    def problem(self) -> str:
        if self.invalid:
            return "missing or mismatched tool result"
        return "unfinished tool call" if self.pending else ""


class _TrialEvents(ToolTrace):
    """Give the assistant the same KV slot as a foreground task, separate from the action judge."""
    def __init__(self, slot: int | None = 0, action_done=None):
        super().__init__()
        self.slot = slot
        self.action_done = action_done

    def __call__(self, event: dict) -> None:
        super().__call__(event)
        if self.action_done and event.get("type") == "tool_done":
            self.action_done()


class _DocumentReads(_TrialEvents):
    """Keep only fixture-relative paths and successful line ranges, never temporary home paths."""

    def __init__(self, root: pathlib.Path, slot: int | None, action_done=None):
        super().__init__(slot, action_done)
        self.root = root.resolve()
        self._windows: DocumentRanges = {}
        self._versions: dict[str, str] = {}

    @property
    def ranges(self) -> DocumentRanges:
        """Recheck at grading time, including when replaying events in the app."""
        return {name: spans for name, spans in self._windows.items()
                if revision(self.root / name) == self._versions[name]}

    def __call__(self, event: dict) -> None:
        super().__call__(event)
        if event.get("type") != "document_read" or "start_line" not in event or "end_line" not in event:
            return
        version, start, end = event.get("revision"), event["start_line"], event["end_line"]
        if not isinstance(version, str) or not version or type(start) is not int or type(end) is not int or not 1 <= start <= end:
            return
        path = pathlib.Path(event["path"]).resolve()
        if path.is_relative_to(self.root) and revision(path) == version:
            name = str(path.relative_to(self.root))
            if self._versions.get(name) != version:
                self._versions[name] = version
                self._windows[name] = []
            self._windows[name].append((start, end))


class Meter:
    """Counts the model requests of a task: how many, what they read and wrote, and how long they took."""

    def __init__(self, llm, *, audit=None):
        self.llm, self._chat = llm, llm.chat
        llm.chat = self.chat
        self.all: list[float] = []               # request times of every task so far
        self.trace = audit is not None
        if self.trace:
            audit.listeners.append(self._on_audit)
        self.reset()

    def reset(self) -> None:
        self.all.extend(r["seconds"] for r in getattr(self, "requests", []))
        self.requests: list[dict] = []
        self.compactions = []
        self.steps: list[str] = []
        self.failed_calls = 0
        self.unanswered = self.unanswered_timeouts = 0
        self.timeouts = self.wake_retries = 0
        self.cancelled_calls = 0
        self.unfinished_seconds = 0.0
        self._reads = {}
        self._prior_reads = set()
        self.refreshes = 0
        self.reuse = dict(same_batch=0, visible=0, shortened=0, absent=0)

    def _on_audit(self, event):
        if event.get("event") != "agent.compacted":
            return
        self.compactions.append(dict(after_request=len(self.requests), fallback=bool(event.get("fallback")),
                                     **({"cause": event["fallback"]} if event.get("fallback") in
                                        ("small_room", "slow_decode", "nothing_to_summarize", "summaries_failed_before", "timeout",
                                         "failed", "reasoning_limit", "truncated", "junk", "too_short") else {}),
                                     **{k: event[k] for k in ("before", "after", "room", "seconds")
                                        if type(event.get(k)) in (int, float) and 0 <= event[k] < float("inf")}))

    def _request_trace(self):
        """Correlate prefix reloads with compaction without copying messages or tool arguments."""
        for r in self.requests:
            yield {k: round(r[k], 3) for k in ("seconds", "prompt", "read", "cached", "wrote", "prefill_ms",
                                               "decode_ms", "actions", "repeats", "truncated", "max_tokens",
                                               "direct_requested", "reasoning_used", "retries", "reasoning_budget")
                   if type(r.get(k)) in (float, int) and 0 <= r[k] < float("inf")}

    def start_refresh(self):
        """A scheduled tick needs fresh evidence even if its arguments match a previous tick."""
        self._prior_reads.update(self._reads)
        self._reads.clear()

    def _trace_reads(self, messages, calls):
        """Was prior evidence still available when the model requested it again?

        Count only declared reads. Hash locally, never store file bodies, app
        arguments or identifiers in the measurements.
        """
        if not calls:
            return
        visible = {m["tool_call_id"]: m.get("content") for m in messages
                   if m.get("role") == "tool" and isinstance(m.get("tool_call_id"), str)}
        batch = set()
        for call in calls:
            fn = call.get("function") or {}
            name, args = fn.get("name"), fn.get("arguments")
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except ValueError:
                continue
            if not isinstance(name, str) or not isinstance(args, dict) or not (name in {"files_search", "file_read", "browser_search", "web_read"}
                    or (name == "use_app" and isinstance(args.get("action"), str)
                        and args["action"] in getattr(self, "read_actions", ()))):
                continue
            args = {k: v for k, v in args.items() if k != "say"}
            key = hashlib.sha256(json.dumps([name, args], sort_keys=True).encode()).digest()
            if key in self._reads:
                previous = visible.get(self._reads[key])
                if key in batch:
                    kind = "same_batch"
                elif not isinstance(previous, str):
                    kind = "absent"
                else:
                    from ..agent.loop import shrunk
                    kind = "shortened" if (shrunk(previous) or "…[truncated " in previous
                                           or "same_result_as_tool_call" in previous
                                           or "Same file and lines as tool call" in previous) else "visible"
                self.reuse[kind] += 1
            elif key in self._prior_reads:
                self.refreshes += 1
            self._reads[key] = call.get("id") if isinstance(call.get("id"), str) else None
            batch.add(key)

    async def chat(self, messages, tools=None, *args, **kwargs):
        start = time.monotonic()
        try:
            reply = await self._chat(messages, tools, *args, **kwargs)
        except (Exception, asyncio.CancelledError) as exc:
            # Preserve elapsed time without logging prompts, errors or partial output.
            self.unfinished_seconds += time.monotonic() - start
            if isinstance(exc, asyncio.CancelledError):
                self.cancelled_calls += 1
            else:
                self.failed_calls += 1
                self.unanswered += 1
                if isinstance(exc, (httpx.TimeoutException, asyncio.TimeoutError)) or isinstance(
                        exc.__cause__, (httpx.TimeoutException, asyncio.TimeoutError)):
                    self.timeouts += 1
                    self.unanswered_timeouts += 1
            raise
        # A successful final response can hide failed attempts. Only retain
        # client-side reason codes, never the error body or the request.
        retries = reply.get("inference_retries") or []
        self.failed_calls += len(retries)
        self.wake_retries += retries.count("wake")
        self.timeouts += retries.count("timeout")
        timings, usage = reply.get("timings") or {}, reply.get("usage") or {}
        # llama.cpp says how much of the prompt it read (the rest was kept); Ollama only gives the prompt's size.
        written, ms = int(timings.get("predicted_n") or 0), float(timings.get("predicted_ms") or 0)
        previous = sum(self.reuse.values())
        self._trace_reads(messages, reply.get("tool_calls"))
        self.requests.append({"seconds": time.monotonic() - start, **({"retries": len(retries)} if retries else {}),
                              "read": int(timings.get("prompt_n") or 0),
                              "cached": timings.get("cache_n"), "actions": len(reply.get("tool_calls") or []),
                              "repeats": sum(self.reuse.values()) - previous,
                              "truncated": int(reply.get("finish_reason") in ("length", "max_tokens")),
                              "direct_requested": int(kwargs.get("think", args[1] if len(args) > 1 else None) is False),
                              "reasoning_budget": reply.get("reasoning_budget"),
                              "max_tokens": kwargs.get("max_tokens"), "reasoning_used": int(reply.get("reasoning_used") is True),
                              "prefill_ms": timings.get("prompt_ms"), "decode_ms": timings.get("predicted_ms"),
                              "prompt": int(usage.get("prompt_tokens") or 0),
                              "cache_read": int(usage.get("cache_read_input_tokens") or 0),
                              "cache_write": int(usage.get("cache_creation_input_tokens") or 0),
                              "wrote": written or int(usage.get("completion_tokens") or 0),
                              "gen_tok_s": written / ms * 1000 if written >= 8 and ms > 0 else None})
        for call in reply.get("tool_calls") or []:
            fn = call.get("function") or {}
            self.steps.append(f"{fn.get('name')}({str(fn.get('arguments') or '')[:100]})")
        return reply

    def summary(self) -> dict:
        times = [r["seconds"] for r in self.requests]
        elapsed = sum(times) + self.unfinished_seconds
        written = sum(r["wrote"] for r in self.requests)
        def measured(key):
            values = [r.get(key) for r in self.requests]
            if values and all(type(v) in (float, int) and 0 <= v < float("inf") for v in values):
                return round(sum(values) / 1000, 3)
            return None
        # Includes prefill and network waits. Never feed this into hardware slowdown detection.
        effective = round(written / elapsed, 1) if times and elapsed and all(r["wrote"] for r in self.requests) else None
        return {"requests": len(times), "tool_calls": len(self.steps),
                **({"request_trace": list(self._request_trace()), "compactions": list(self.compactions)}
                   if self.trace else {}),
                "model_failures": self.failed_calls, "model_cancellations": self.cancelled_calls,
                "unanswered_requests": self.unanswered, "unanswered_timeouts": self.unanswered_timeouts,
                "model_timeouts": self.timeouts, "wake_retries": self.wake_retries,
                "unfinished_model_s": round(self.unfinished_seconds, 3),
                "read_tokens": sum(r["read"] for r in self.requests) or None,
                "prompt_tokens": sum(r["prompt"] for r in self.requests),
                "cache_read_tokens": sum(r["cache_read"] for r in self.requests),
                "cache_write_tokens": sum(r["cache_write"] for r in self.requests),
                "largest_prompt": max((r["prompt"] for r in self.requests), default=0),
                "repeat_context": dict(self.reuse), "scheduled_refreshes": self.refreshes,
                "prefill_s": measured("prefill_ms"), "decode_s": measured("decode_ms"),
                "wrote_tokens": written, "effective_tok_s": effective,
                "initial_prompt": self.requests[0]["prompt"] if times else None,
                "first_request_s": round(times[0], 3) if times else None,
                "model_s": round(elapsed, 3), "median_request_s": round(statistics.median(times), 1) if times else 0.0,
                "gen_tok_s": round(statistics.median(rates), 1) if (rates := [r["gen_tok_s"] for r in self.requests
                                                                             if r["gen_tok_s"]]) else None}


@contextlib.contextmanager
def _home(folder: pathlib.Path):
    """CODERUNNER_HOME pointed at a throwaway folder while the tasks run."""
    before = os.environ.get("CODERUNNER_HOME")
    os.environ["CODERUNNER_HOME"] = str(folder)
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("CODERUNNER_HOME", None)
        else:
            os.environ["CODERUNNER_HOME"] = before


def _config(owner, endpoint, site: fixtures.Sites, documents: pathlib.Path, visible: bool):
    from ..core.config import Config

    data = json.loads(json.dumps(owner.data))
    owner_remote = (owner.data.get("models") or {}).get("remote") or {}
    keep_remote = (owner_remote.get("provider") == "anthropic" or
                   (owner_remote.get("provider") == "openai" and owner_remote.get("base_url")))
    # A remote server key belongs only to its client, never to the fixture config.
    local_key = "" if owner_remote.get("provider") == "openai" else endpoint.api_key
    data["models"].update(base_url=endpoint.base_url, chat=endpoint.model, api_key=local_key or "",
                          vision=bool(endpoint.vision), driver={},
                          remote=dict(owner_remote) if keep_remote else {})
    data["browser"].update(mode="dedicated", headless=not visible, allow=["127.0.0.1"])
    data.setdefault("sandbox", {})["driver"] = "none"
    data["policy"] = {"rules": [{"kind": "browser.interact", "target": "127.0.0.1", "decision": "allow"}]}
    data["files"].update(roots=[str(documents)], sources=[], search_only=[])
    # Even a synthetic run can reach a configured remote model. Don't put a real
    # name from the owner's config into its system prompt.
    data["owner"] = {"name": "", "timezone": "", "desktop_notifications": False, "onboarded": True}
    data.update(channels={}, connectors={"enabled": []}, remote={"provider": "", "owners": []})
    return Config(data, path=paths.config_path())


def served(config) -> dict:
    """The model being measured, down to the file: the same name can mean another quantization elsewhere."""
    from . import remote
    from .runtimes import LlamaCppRuntime, OllamaRuntime, choose_runtime

    chosen = remote.active(config)
    if chosen:
        return {"runtime": chosen["provider"], "runtime_version": "", "model": chosen["model"], "build": chosen["model"]}
    rt = choose_runtime(config)
    info = {"runtime": rt.name if rt else config.get("models.runtime") or "", "runtime_version": "",
            "model": config.get("models.chat") or "", "build": config.get("models.chat") or ""}
    if isinstance(rt, LlamaCppRuntime):
        active = rt._state().get("active") or {}
        info.update(model=active.get("id") or info["model"], build=pathlib.Path(active.get("model") or "").name or info["build"])
        release = getattr(rt, "RELEASE", "") if rt.name == "prism" else ""
        found = re.search(r"llama-(b\d+)", rt.binary() or "")
        info["runtime_version"] = release or (found.group(1) if found else "")
    elif isinstance(rt, OllamaRuntime):
        version = rt.version()
        info["runtime_version"] = ".".join(map(str, version)) if version else ""
        from . import catalog
        entry = next((e for e in catalog.models() if rt.model_id(e) == info["model"]), None)
        if entry is not None and "ollama" in entry.get("artifacts", {}):
            info.update(model=entry["id"], build=rt.tag(entry))
        with contextlib.suppress(Exception):
            import httpx
            shown = httpx.post(f"{rt.api}/api/show", json={"model": config.get("models.chat")}, timeout=10,
                               trust_env=False).json()
            info["build"] += f" {shown['details']['quantization_level']}"
    return info


async def run(config, names: list[str] | None = None, visible: bool = False,
              progress: Callable[[str], None] = print, repeat: int = 1,
              fixture_date: datetime.date | None = None, *, persist: bool = True) -> dict:
    """Each trial gets a clean fixture, home and browser. Publish only a complete experiment."""
    if type(repeat) is not int or not 1 <= repeat <= 10:
        return {"ok": False, "error": "Choose between 1 and 10 trials."}
    if fixture_date is not None and not 1900 <= fixture_date.year <= 9998:
        return {"ok": False, "error": "Choose a fixture date between 1900 and 9998."}
    # Freeze the scenario even if a multi-trial measurement spans midnight.
    day = fixture_date or datetime.date.today()
    trials = []
    for i in range(repeat):
        if repeat > 1:
            progress(f"Trial {i + 1} of {repeat}")
        result = await _trial(config, names, visible, progress, day)
        if result.get("ok") is not True:
            return result
        expected = [t.name for t in TASKS if not names or t.name in names]
        expected.extend(name for name in DIAGNOSTICS if names and name in names)
        if (result.get("suite") != SUITE or result.get("repeats", 1) != 1
                or not valid_scores(result, set(expected)) or [t["name"] for t in result["tasks"]] != expected):
            return {"ok": False, "error": "Missing or inconsistent benchmark results. Run discarded."}
        if trials and (comparison_key(result) != comparison_key(trials[0]) or any(
                result[field] != trials[0][field] for field in ("build", "runtime", "runtime_version", "model"))):
            return {"ok": False, "error": "The benchmark configuration changed between trials. Run discarded."}
        trials.append(result)
    record = aggregate(trials)
    if not valid_scores(record, set(expected)):
        return {"ok": False, "error": "Inconsistent trial totals. Run discarded."}
    if fixture_date is not None:
        record["replay"] = True
    if persist:
        save(record)
    return {"ok": True, **record}


def aggregate(trials: list[dict]) -> dict:
    """Every attempt counts. Use median elapsed times so one slow trial does not dominate throughput."""
    record = {k: v for k, v in trials[-1].items() if k != "ok"}
    record.update(repeats=len(trials), slowed=any(r["slowed"] for r in trials),
                  passed=sum(r["passed"] for r in trials), total=sum(r["total"] for r in trials))
    for key in ("seconds", "median_request_s", "warm_s"):
        record[key] = round(statistics.median(r[key] for r in trials), 2)
    if all("provider_usage" in r for r in trials):
        record["provider_usage"] = {k: sum(r["provider_usage"].get(k, 0) for r in trials)
                                    for k in record["provider_usage"]}
    record["warm_requests"] = sum(r.get("warm_requests", 0) for r in trials)
    record["tasks"] = []
    for group in zip(*(r["tasks"] for r in trials), strict=True):
        # Retain an example failure when the same model sometimes succeeds.
        item = dict(next((t for t in group if not t["passed"]), group[-1]))
        item["passes"] = sum(t["passed"] for t in group)
        if all("format_passed" in t for t in group):
            item["content_passes"] = sum(t["content_passed"] for t in group)
            item["format_passes"] = sum(t["format_passed"] for t in group)
        counts = ("browser_failures", "tool_failures", "model_failures", "model_cancellations", "unfinished_model_s",
                  "prompt_tokens", "cache_read_tokens", "cache_write_tokens", "wrote_tokens")
        rates = ("first_request_s", "initial_prompt", "effective_tok_s", "gen_tok_s")
        item["attempts"] = [{k: t[k] for k in ("passed", "seconds", "why", "requests", "tool_calls", *counts, *rates)
                             if k in t} for t in group]
        for key in counts:
            if all(key in t for t in group):
                item[key] = sum(t[key] for t in group)
        for key in ("seconds", "tool_calls", "requests", "median_request_s"):
            item[key] = statistics.median(t[key] for t in group)
        for key in rates:
            if all(t.get(key) is not None for t in group):
                item[key] = statistics.median(t[key] for t in group)
            else:
                item[key] = None
        record["tasks"].append(item)
    return record


def _task_context(name, reads, start):
    """Let the agent budget its work against the same hard stop as the evaluator."""
    from ..agent import RunContext
    from ..agent.loop import HARD_STOP

    return RunContext(conversation=f"bench-{name}", origin="bench", events=reads,
                      deadline=start + TASK_SECONDS / HARD_STOP, stop_at=start + TASK_SECONDS)


async def _trial(config, names, visible, progress, day, *, case_done=None, action_done=None) -> dict:
    from . import manager, remote

    unknown = set(names or []) - {t.name for t in TASKS} - DIAGNOSTICS.keys()
    if unknown:
        return {"ok": False, "error": "Unknown benchmark task: " + ", ".join(sorted(unknown))}
    tasks = [t for t in TASKS if not names or t.name in names]
    tasks.extend(t for key, t in DIAGNOSTICS.items() if names and key in names)
    hw = hardware.detect(config=config)
    provider = (config.get("models.remote") or {}).get("provider") or ""
    credential = (remote.key() if provider == remote.PROVIDER else
                  remote.server_key() if provider == remote.SERVER else "")
    # Resolve the provider and record the build using the same credential that
    # constructs the client, even if the owner edits their profile mid-run.
    with remote.client_credentials(provider, credential):
        chosen = remote.active(config)
        if provider == remote.PROVIDER and not chosen:
            return {"ok": False, "error": "The Claude benchmark requires the configured Anthropic key."}
        if provider == remote.SERVER and not chosen:
            return {"ok": False, "error": "The benchmark requires a configured model server and model."}
        build = served(config) if chosen else None
    if chosen and chosen["provider"] == remote.PROVIDER:
        # The assistant talks through the native Claude client. Keep any local embedding endpoint.
        endpoint = manager.endpoint(config)
    elif chosen and chosen["provider"] == remote.SERVER:
        endpoint = manager.Endpoint(
            base_url=str(chosen["base_url"]).rstrip("/"),
            model=str(chosen["model"]),
            api_key=credential,
            vision=True,
            embedding_model=config.get("models.embedding") or "",
        )
    else:
        endpoint = manager.ensure_running(config)
    if not chosen and (not endpoint.model or not endpoint.base_url):
        return {"ok": False, "error": "No model is configured yet; run `coderunner setup` first."}
    record = {"suite": SUITE, "date": datetime.date.today().isoformat(), "machine": fingerprint(hw),
              **(build or served(config)), "context": int(config.get("models.context") or 32768),
              "thinking": str(config.get("agent.thinking", "auto")), "tasks": [],
              "step_tokens": int(config.get("agent.step_tokens", 2048) or 0), "timeout": TASK_SECONDS}
    site = fixtures.Sites(day)
    record["fixture_date"] = site.today.isoformat()
    # The documents sit beside the throwaway home, not in it: the file tools never read CodeRunner's own state.
    with tempfile.TemporaryDirectory(prefix="coderunner-tasks-") as tmp, _home(pathlib.Path(tmp) / "home"):
        from ..server.daemon import Daemon

        server, serving = await site.start()
        documents = pathlib.Path(tmp) / "Documents"
        fixtures.write_documents(documents, archived=True,
                                 studio_day=site.today if any(t.name == "terms" for t in tasks) else None)
        paths.ensure_dirs()
        with remote.client_credentials(provider, credential):
            svc = Daemon(_config(config, endpoint, site, documents, visible)).svc
        # Tier 2 tasks run in an isolated throwaway home without the owner's sandbox VM.
        await svc.sandbox.aclose()
        svc.sandbox = None
        # browser.allow permits loopback in addition to public hosts. Restrict navigation to
        # this exact fixture server and remove tools that have independent network access.
        svc.browser.restricted_origin = site.base
        local = {"files_search", "file_read", "tell_owner", "plan_update", "show_items"}
        for tool_name in list(svc.registry.tools):
            if tool_name not in local and (not tool_name.startswith("browser_") or
                                           tool_name in {"browser_search", "browser_task", "browser_handoff"}):
                svc.registry.tools.pop(tool_name)
        record["context"] = getattr(svc.llm, "context", None) or record["context"]
        svc.llm.recover = None                   # a crash is a result here, not something to hide
        meter = Meter(svc.llm, audit=svc.audit)
        asked: list[dict] = []
        clicks: list[dict] = []

        def record_click(event: dict) -> None:
            label = event.get("label", "")
            if event["event"] == "browser.click" and event.get("ok") and label.startswith("button "):
                clicks.append({"name": label.removeprefix("button "), "ref": event["ref"]})

        svc.audit.listeners.append(record_click)

        def approve(approval) -> None:
            # Nothing here needs approval: a request is an interruption the owner would have had, and a
            # committing step is refused as the owner would.
            allow = _trial_allows(approval, site.base)
            asked.append({"kind": approval.kind, "summary": approval.summary[:120], "allowed": allow})
            svc.policy.decide(approval.id, allow, decided_by="bench")

        svc.policy.add_listener(approve)
        try:
            record["search"] = "hybrid" if svc.files and svc.files.embedder is not None else "keyword"
            if any(t.needs_files for t in tasks):
                if svc.files is None:
                    return {"ok": False, "error": "Document search could not start for the benchmark."}
                while (await svc.files.index_once())["more"]:
                    pass
            start = time.monotonic()
            await svc.agent.warm()
            record["warm_s"] = round(time.monotonic() - start, 1)
            record["warm_requests"] = meter.summary()["requests"]
            for task in tasks:
                progress(f"{task.name}: {task.what}...")
                meter.reset()
                asked.clear()
                clicks.clear()
                site.reset()
                for row in svc.store.query("SELECT id FROM memories"):    # each task starts as the first one
                    svc.memory.forget(id=row["id"])
                start = time.monotonic()
                slot = 0 if not chosen and getattr(svc, "turns", None) else None
                reads = _DocumentReads(documents, slot, action_done)
                ctx = _task_context(task.name, reads, start)
                job = asyncio.create_task(svc.agent.run(ctx, task.prompt(site)))
                try:
                    # Shielded: cancelling a request to a runtime that is slow to answer took effect only when it
                    # answered (15 minutes, once), so the limit does not wait for the task to give way.
                    answer = await asyncio.wait_for(asyncio.shield(job), max(0, ctx.stop_at - time.monotonic()))
                    passed, why = task.grade(answer, site, clicks)
                    if passed and (missing := task.missing_evidence(site, reads.ranges)):
                        passed, why = False, missing
                    if not meter.requests:
                        passed, why = False, "No completed model request. " + (answer[:160] or why)
                    elif passed and reads.problem():
                        passed, why = False, reads.problem()
                    elif passed and ctx.incomplete:
                        passed, why = False, "assistant marked the answer incomplete"
                except asyncio.TimeoutError:
                    job.cancel()
                    # Never reuse a browser, meter or task fixture while the previous task is still active.
                    _, pending = await asyncio.wait([job], timeout=1)
                    if pending:
                        return {"ok": False, "error": f"{task.name} did not stop after timeout. Run discarded."}
                    answer, passed, why = "", False, f"still running after {TASK_SECONDS} s"
                result = {"name": task.name, "passed": passed, "why": why, "seconds": round(time.monotonic() - start, 1),
                          **meter.summary(), "approvals": [f"{'allowed' if a['allowed'] else 'refused'}: {a['summary']}" for a in asked],
                          "steps": meter.steps[:40], "answer": answer[:ANSWER_LIMIT],
                          "answer_truncated": len(answer) > ANSWER_LIMIT}
                result["time_limit_s"] = TASK_SECONDS
                result["interim_produced"] = bool(ctx.interim)
                result["pages"] = list(dict.fromkeys(site.visits))
                result["browser_failures"] = reads.browser_failures
                result["tool_failures"] = reads.tool_failures
                result["failed_tools"] = reads.failed_tools
                result["failure_kinds"] = reads.failure_kinds
                result["documents"] = sorted(reads.ranges)
                result["document_ranges"] = reads.ranges
                if task.name == "groceries":
                    result["content_passed"] = passed
                    result["format_passed"] = concise_winner(answer)
                    if passed and not result["format_passed"]:
                        result.update(passed=False, why="correct total, but more than the requested store and price")
                if task.buttons:
                    result["required_buttons"] = list(task.buttons)
                    result["clicked_buttons"] = list(clicks)
                if budget_blocked():
                    return {"ok": False, "error": (
                        f"Anthropic request limit reached during {task.name}. "
                        f"{len(record['tasks'])} of {len(tasks)} checks completed. Incomplete trial discarded.")}
                record["tasks"].append(result)
                if case_done:
                    # A streamed case may outlive a process that never writes
                    # its final summary. Keep the identity of that execution.
                    case_done(dict(result, model=record["model"], fixture_date=record["fixture_date"],
                                   task_suite=record["suite"]))
                passed, why = result["passed"], result["why"]
                progress(f"  {'passed' if passed else 'FAILED'} in {result['seconds']:.0f} s, {result['tool_calls']} tool "
                         f"calls, {result['requests']} model requests ({why})"
                         + (f", failed browser calls: {reads.browser_failures}" if reads.browser_failures else ""))
                if getattr(svc, "turns", None):
                    svc.turns.sizes.pop(ctx.conversation, None)
                await svc.browser.stop()
        finally:
            with contextlib.suppress(Exception):
                await svc.browser.stop()
            if getattr(svc.llm, "usage", None) and chosen and chosen["provider"] == remote.PROVIDER:
                record["provider_usage"] = dict(svc.llm.usage)
            with contextlib.suppress(Exception):
                await svc.llm.aclose()
            server.should_exit = True
            with contextlib.suppress(Exception):
                await asyncio.wait_for(serving, 10)
    meter.reset()
    done = record["tasks"]
    # A model writing at under half its measured speed was waiting for something else, the disk mostly: on an
    # 18 GB Mac with the owner's apps open, Qwen3.5-9B wrote 0.06 tokens/s against 22 measured. Such a result is
    # kept and marked. (Memory read from disk is no sign by itself: a cold browser and memory-mapped weights
    # read 4.6 GB during a flight task that ran at full speed.)
    expected = cal["measured"]["gen_tok_s"] if (cal := bench_load(hw)) and cal.get("model") == record["model"] else None
    record["expected_gen_tok_s"] = expected
    record["slowed"] = bool(expected) and any(t.get("gen_tok_s") and t["gen_tok_s"] < SLOW_SHARE * expected for t in done)
    record.update(passed=sum(t["passed"] for t in done), total=len(done),
                  seconds=round(sum(t["seconds"] for t in done), 1),
                  median_request_s=round(statistics.median(meter.all), 1) if meter.all else 0.0)
    return {"ok": True, **record}


# ---- results --------------------------------------------------------------------------------------------

def step_seconds(record: dict) -> float:
    """A measured run's time per step, in the planner's unit: its seconds over the steps its tasks need, so a
    model that takes twice the steps of another is slower even when each of its steps is quicker."""
    steps = {t.name: t.steps for t in TASKS}
    return record["seconds"] / max(1, sum(steps.get(t["name"], 5) for t in record["tasks"]))


def public(record: dict) -> dict:
    """What can be shared: no answers, steps, approvals or paths."""
    keep = ("name", "passed", "passes", "seconds", "requests", "tool_calls", "median_request_s", "gen_tok_s",
            "initial_prompt", "first_request_s", "effective_tok_s", "content_passes", "format_passes")
    rows = []
    for task in record["tasks"]:
        row = {k: task[k] for k in keep if k in task}
        if "attempts" in task:
            # Preserve verifiable counts without the free-text failure reasons.
            row["attempts"] = [{k: a[k] for k in ("passed", "requests") if k in a} for a in task["attempts"]]
        rows.append(row)
    return {**record, "tasks": rows}


def _path() -> pathlib.Path:
    return paths.assistant_dir() / "models" / "tasks.json"


def shared() -> list[dict]:
    """Results measured on other machines and shipped with CodeRunner (measured.json), anonymous."""
    try:
        return json.loads((pathlib.Path(__file__).with_name("measured.json")).read_text())
    except (OSError, ValueError):
        return []


def load() -> list[dict]:
    try:
        return json.loads(_path().read_text())
    except (OSError, ValueError):
        return []


def comparison_key(record: dict) -> tuple:
    """Different settings and subsets are separate experiments."""
    return (record["suite"], json.dumps(record["machine"], sort_keys=True),
            tuple(t["name"] for t in record["tasks"]), record.get("context"), record.get("thinking"),
            record.get("search"), record.get("repeats", 1), record.get("step_tokens"), record.get("timeout"),
            record.get("fixture_date"), bool(record.get("replay")))


def valid_scores(record: dict, expected: set[str]) -> bool:
    """Verify the denominator and each attempt before saving or ranking a run."""
    rows, repeats = record.get("tasks"), record.get("repeats", 1)
    if (not expected or not isinstance(rows, list) or len(rows) != len(expected)
            or type(repeats) is not int or not 1 <= repeats <= 10
            or type(record.get("total")) is not int or record["total"] != len(expected) * repeats
            or type(record.get("passed")) is not int):
        return False
    remaining, passed = expected.copy(), 0
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str) or row["name"] not in remaining:
            return False
        remaining.remove(row["name"])
        if type(row.get("passed")) is not bool or (row["passed"] and (
                row.get("incomplete") or row.get("errors") or row.get("error"))):
            return False
        attempts = row.get("attempts", [row] if repeats == 1 else [])
        if not isinstance(attempts, list) or len(attempts) != repeats:
            return False
        for attempt in attempts:
            if not isinstance(attempt, dict) or type(attempt.get("passed")) is not bool:
                return False
            if attempt["passed"] and (attempt.get("incomplete") or attempt.get("errors") or attempt.get("error")
                                      or type(attempt.get("requests")) is not int or attempt["requests"] < 1):
                return False
        count = sum(a["passed"] for a in attempts)
        if (type(row.get("passes", count)) is not int or row.get("passes", count) != count
                or row["passed"] != (count == repeats)):
            return False
        passed += count
    return passed == record["passed"]


def full_suite(record: dict) -> bool:
    return valid_scores(record, {t.name for t in TASKS}) and [t["name"] for t in record["tasks"]] == [
        t.name for t in TASKS]


def save(record: dict) -> None:
    """Keep the latest result per machine, model build and runtime version."""
    def key(r: dict) -> tuple:
        return comparison_key(r), r.get("model"), r["build"], r["runtime"], r["runtime_version"], bool(r.get("slowed"))
    results = [r for r in load() if key(r) != key(record)] + [record]
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(results, tmp, indent=1, ensure_ascii=False)
    os.replace(tmp.name, path)


def report(results: list[dict]) -> str:
    """Give each comparable set its own table, with counts and median timings."""
    groups = {}
    for record in results:
        groups.setdefault(comparison_key(record), []).append(record)
    lines = []
    for (suite, _, names, ctx, thinking, search, repeats, cap, timeout, fixture, replay), group in groups.items():
        scope = "Full suite" if full_suite(group[0]) else "Subset · excluded from model selection"
        if replay:
            scope += " · replay excluded from model selection"
        lines += [f"{scope} · v{suite} · {len(names)} tasks × {repeats} · {ctx or '?'} context · "
                  f"{thinking or 'default'} thinking · {search or 'default'} search"
                  + (f" · {cap or 'unlimited'} tokens/step · {timeout}s timeout" if timeout is not None else "")
                  + (f" · fixtures {fixture}" if fixture else ""), "",
                  "| model build | runtime | passed | time per run | median request | per task |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for r in sorted(group, key=lambda r: (-r["passed"], r["seconds"])):
            per = ", ".join(f"{t['name']} {t.get('passes', int(t['passed']))}/{repeats} "
                            f"{t['seconds']:.0f}s/{t['tool_calls']} calls"
                            + (f" (content {t['content_passes']}/{repeats}, format {t['format_passes']}/{repeats})"
                               if t.get("format_passes") is not None else "") for t in r["tasks"])
            lines.append(f"| {r['build']} | {r['runtime']} {r['runtime_version']} | {r['passed']}/{r['total']}"
                         f"{' (slowdown detected)' if r.get('slowed') else ''} | "
                         f"{r['seconds'] / 60:.1f} min | {r['median_request_s']:.1f} s | {per} |")
        lines.append("")
    return "\n".join(lines)
