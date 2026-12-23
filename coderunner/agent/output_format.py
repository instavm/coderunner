"""Presentation constraints from the user's request, independent of the model and task."""
from __future__ import annotations

import calendar
import re
from typing import NamedTuple

from . import verify

# Only carry a layout when explicitly requested. Never infer one from a previous answer or a tool result.
_SAME = re.compile(r"\b(?:same|previous|original) (?:reply |answer |output )?(?:format|layout|columns)\b", re.I)
_CONFLICT = re.compile(r"\b(?:header|heading|explain|explanation|reasoning|sources?|citations?|cite|links?|urls?|"
                       r"markdown table|show (?:the |your )?(?:work|calculation))\b", re.I)
_VALUE = re.compile(
    r"\b(?:report|give|tell|return|reply|respond|send|output|show)(?: me)?(?: with)? (?:just|only) "
    r"(?!(?:when|if|once|while|after|before|unless|until|as soon as|on change)\b)(?:(?:the|its) )?"
    r"(?:[\w-]+ ){0,4}(?:value|code|identifier|number|id|price|rate|amount|total|time|date|status)\b"
    r"(?=\s*(?:[.!?,]|$|for\b|of\b|from\b|in\b|on\b))", re.I)
_SCOPE = re.compile(r"\b(?:create|set up|schedule|set) (?:a |an |the )?(?:recurring |daily |weekday |weekly )?"
                    r"(?:routine|watch|reminder|alert|schedule)\b", re.I)
_FIELD_LIST = re.compile(
    r"\b(?:(?:return|give|show|respond|reply|answer|output)(?: me)?(?: with)? (?:only|just)|"
    r"just (?:give|return|reply|output|show)(?: me)?|format (?:each )?as:?)\s+"
    r"(?:(?:the [^|.\n]{1,56} )?as |in (?:the |this )?format:? )?"
    r"([\w :/%$£€₹-]+(?:\|[\w :/%$£€₹-]+)+)", re.I)


def _conflict(text: str) -> bool:
    # "No header or explanation" reinforces the contract, unlike an explicit request for either.
    text = re.sub(r"\b(?:no|without) (?:an? )?(?:header|heading|explanation)(?: (?:or|and) (?:an? )?(?:header|heading|explanation))?\b",
                  "", text, flags=re.I)
    return bool(_CONFLICT.search(text))


def scalar(text: str) -> bool:
    return bool("|" not in text and _VALUE.search(text) and not _conflict(text))


def _value_list(text: str) -> bool:
    """A delimiter between results does not prescribe a fixed number of fields."""
    return (text.count("|") == 1 and verify.strict_rows(text) and not _conflict(text)
            and bool(re.search(r"\b(?:separated|delimited|joined) (?:by|with) ['`\"]?\|", text, re.I)))


def fields(text: str) -> tuple[str, ...]:
    if not verify.strict_rows(text) or _conflict(text) or _value_list(text):
        return ()
    match = re.search(r"\b(?:(?:this |the )?format|in (?:this|the following) order|exactly (?:one|1) (?:line|row)):\s*"
                      r"([\w :/%$£€₹-]+(?:\|[\w :/%$£€₹-]+)+)", text, re.I) or _FIELD_LIST.search(text)
    if not match or match[1].count("|") != text.count("|"):
        return ()
    labels = tuple(label.strip() for label in match[1].split("|"))
    if not all(0 < len(label) <= 56 for label in labels) or len(labels) > 12:
        return ()
    return labels


_ENDING = re.compile(r"\b(?:end|finish|close) (?:the (?:report|reply|answer) )?with\b", re.I)


def ending_requested(text: str) -> bool:
    return bool(_ENDING.search(text) and not re.search(r"\b(?:don't|do not|never) (?:end|finish|close)\b", text, re.I))


def place_ending(request: str, answer: str) -> str:
    """Keep a clearly labelled closing line after references. Never discard a line or infer a winner."""
    if not ending_requested(request) or "```" in answer or "~~~" in answer:
        return answer
    closing = _ENDING.split(request, maxsplit=1)[-1].split(".")[0].casefold()
    lines = answer.splitlines()
    matches = []
    for i, line in enumerate(lines):
        label = re.match(r"^([\w -]{3,40}):\s+\S", _plain(line))
        if label and re.search(r"\b" + re.escape(label[1].casefold()) + r"\b", closing):
            matches.append(i)
    if len(matches) != 1:
        return answer
    idx = matches[0]
    # Separate an explicit final selection from the preceding explanation.
    # Keep the reasoning, do not pick between names mentioned in it, and
    # never move a later correction or reduce a conditional choice.
    if (idx == len(lines) - 1 and re.search(r"\bname\b", closing)
            and not _uncertain(lines[idx]) and not re.search(r"\b(?:if|unless|either|tie|or|instead|avoid|"
                                                              r"actually|correction)\b", lines[idx], re.I)):
        split = re.fullmatch(r"([\w -]{3,40}):\s+(.+[.!?])\s+([\w ’'-]{1,55}) is (?:the|my) \1[.!]?",
                             lines[idx], re.I)
        if split:
            label, reason, name = split.groups()
            if (name == name.strip() and len(name.split()) <= 6
                    and re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", reason, re.I)
                    and not re.search(r"\b(?:not|no|neither|never|both|and|none)\b", name, re.I)):
                return "\n".join([*lines[:idx], reason, "", f"{label}: {name}"])
    tail = lines[idx+1:]
    # Only move an intact citation footer. An earlier warning remains in place. A later
    # qualification or correction must not become detached from the claim it qualifies.
    if _uncertain(lines[idx]) or not any(x.strip() for x in tail):
        return answer
    for line in tail:
        if not line.strip():
            continue
        footer = re.fullmatch(r"(?:sources?|references?|citations?|links?):\s+(.+)", _plain(line), re.I)
        rest = re.sub(r"\[[^\]\n]+\]\(https?://[^\s)]+\)|https?://\S+", "", footer[1]) if footer else _plain(line)
        # Preserve an explicit acknowledgement of a prohibited action along with the citations.
        action = re.fullmatch(r"I (?:did not|didn.t) ([a-z]+)(?: anything| it)?", rest.strip(" \t.,;·"), re.I)
        if action and re.search(r"\b(?:don.t|do not|never) " + re.escape(action[1]) + r"\b", request, re.I):
            continue
        # A standalone statement of inaction can follow the citations in
        # either voice. Keep the entire statement, never move a qualification.
        if re.fullmatch(r"Nothing (?:was|has been) (?:sent|submitted|purchased|bought|ordered|posted|paid|"
                        r"booked|reserved|saved|changed|deleted|uploaded|published)", rest.strip(" \t.,;·"), re.I):
            continue
        if not footer or rest.strip(" \t.,;·"):
            return answer
    return "\n".join(lines[:idx] + [x for x in tail if x.strip()]).rstrip() + "\n\n" + lines[idx]


def requested(text: str, history: list[dict]) -> str:
    if _conflict(text) or _SCOPE.search(text):
        return ""
    if "|" not in text and _SAME.search(text):
        for item in reversed(history):
            if item.get("role") != "user":
                continue
            prior = item.get("content")
            if not isinstance(prior, str) or _conflict(prior) or _SCOPE.search(prior):
                break
            if fields(prior) or scalar(prior) or _value_list(prior):
                return prior
            if not _SAME.search(prior):
                break
    return text if fields(text) or scalar(text) or _value_list(text) else ""


def guidance(contract: str, request: str = "") -> str:
    """Static instructions only. User-controlled strings never enter a system message."""
    if not contract:
        if ending_requested(request):
            return ("\nFinal answer format follows the user’s requested ending. Put references and any necessary "
                    "notes before it. Finish with the requested value on a separate line. Put comparisons and reasons above it.")
        return ""
    labels = fields(contract)
    shape = (f"Output each result as {len(labels)} values separated by | in the requested order. "
             "Copy names and identifiers exactly from sources. Never append field labels. No header, table or extra columns."
             if labels else "Return just the requested value with its unit once. No label, sentence, comparison with past runs or Markdown.")
    if _value_list(contract):
        shape = "Return only the requested list separated by | or the specified alternative when its condition holds."
    if labels:
        shape += " Retain the requested units with their values. Replace every date or time placeholder, including single letters, with the actual numbers and names."
    if re.search(r"\b(?:earliest|latest|highest|lowest|cheapest|largest|smallest|fastest|shortest)\b", contract, re.I):
        shape += " Check candidates in order, including boundary cases. Verify none better satisfy every constraint."
    return ("\nFinal answer format takes precedence over general style and automatic citations. "
            + shape + " Do all checks silently. Omit introductions, calculations, alternatives and explanations. "
            "If evidence is missing or inconsistent, state the limitation instead of guessing.")


def scheduled_prompt(request: str, prompt: str, on_change: bool) -> str:
    # Keep the owner's single-value preference when a model paraphrases the recurring task.
    if on_change and scalar(request) and not scalar(prompt) and "|" not in prompt:
        return prompt.rstrip() + "\nReport only the requested value."
    return prompt


def current_history(history: list[dict], request: str) -> list[dict]:
    """A single-value watch compares in the scheduler. Old observations are not fresh evidence."""
    kept = []
    skip_reply = False
    for item in history:
        if item.get("role") == "user":
            skip_reply = item.get("content") == request
            if skip_reply:
                continue
        elif skip_reply and item.get("role") == "assistant":
            skip_reply = False
            continue
        kept.append(item)
    return kept


def _plain(text: str) -> str:
    return re.sub(r"\*\*|`", "", text).strip()


def _uncertain(text: str) -> bool:
    return bool(verify.evidence_qualifiers(text) or re.search(
        r"\b(?:warning|caution|estimated?|roughly|provisional|possibly|assum\w+|unless|except if|"
        r"contradict\w*|conflict\w*|unclear|uncertain|unexpected|incorrect|wrong|mismatch|inconsistent|"
        r"missing|error|failed|cannot|could not|unable|unable to|couldn.t|didn.t verify|not verified|"
        r"might|may be|unconfirmed|invalid|refused|denied|outdated|stale|insufficient|unavailable)\b", text, re.I))


# Normalize only amounts whose currency is unambiguous in the source. A bare dollar sign
# may mean more than one currency. Do not equate it with USD on a page also showing CAD, etc.
_AMOUNT = re.compile(r"(?<![\w.,+−-])(USD|US\$|\$|EUR|€|GBP|£|INR|₹|JPY)\s*(\d+(?:\.\d{1,2})?)(?!\w|[.,-]\d)", re.I)


def _amount(match: re.Match) -> str:
    unit = match[1].upper()
    unit = {"US$": "USD", "€": "EUR", "£": "GBP", "₹": "INR"}.get(unit, unit)
    value = match[2].removesuffix(".00")
    return f"{unit} {value}" if unit != "$" else f"${value}"


_CURRENCY_SYMBOLS = {"$": "USD", "US$": "USD", "€": "EUR", "£": "GBP", "₹": "INR"}


def _currency_order(statement: str) -> str:
    """Fold matching currency markers into a leading code. Never convert amounts.

    The caller still checks the currency and exact value against fresh evidence.
    A dollar sign alone is ambiguous and needs the regular source check.
    """
    marker = r"(?:USD|US\$|\$|EUR|€|GBP|£|INR|₹|JPY)"
    price = re.match(
        rf"(?P<before>{marker})?\s*(?P<symbol>[$€£₹])?\s*(?P<number>\d+(?:\.\d{{1,2}})?)"
        rf"(?![.,]\d)(?:\s*(?:\((?P<paren>{marker})\)|(?P<after>{marker})(?!\w)))?(?=\s|$)",
        statement, re.I)
    if not price:
        return statement
    parts = [price[k].upper() for k in ("before", "symbol", "paren", "after") if price[k]]
    if not parts or parts == ["$"] or len(parts) != len(set(parts)):
        return statement
    codes = {_CURRENCY_SYMBOLS.get(part, part) for part in parts}
    if len(codes) != 1 or ("$" in parts and "USD" not in parts):
        return statement
    return f"{codes.pop()} {price['number']}" + statement[price.end():]


# These markers can contradict an inferred unit even when we do not
# support canonicalizing that currency. Do not infer an exchange rate.
_CURRENCY_CODE = r"(?:USD|EUR|GBP|INR|JPY|CAD|AUD|NZD|HKD|SGD|MXN|CHF|CNY|BRL|ZAR|SEK|NOK|DKK)"


def _price_evidence(text: str):
    """Exclude explicit former values, negations and range endpoints from single-price evidence."""
    for match in _AMOUNT.finditer(text):
        before = text[max(0, match.start() - 56):match.start()]
        after = text[match.end():match.end() + 48]
        if re.search(r"(?:\b(?:was|not|never|formerly|instead of|rather than|"
                     r"(?:old|former|prior|previous|original)(?: (?:price|rate|cost|amount))?(?: was)?)"
                     r"\s*:?|\d\s*(?:to|[-–—]))\s*$", before, re.I):
            continue
        if re.match(r"\s*(?:%|(?:[-–—]|to\b)\s*(?:[A-Z]{3}\s*|[$£€₹])?\d|"
                    r"(?:is |was )?(?:wrong|incorrect|not correct)\b)", after, re.I):
            continue
        yield match


def _other_currency(text: str, number: str, unit: str) -> bool:
    """Check both orders (CAD 8 and 8 CAD) before restoring a missing unit."""
    amount = re.escape(number.removesuffix(".00"))
    if "." not in amount:
        amount += r"(?:\.00)?"
    number_pattern = r"(?<![\w.,+−-])" + amount + r"(?!\w|[.,]\d)"
    other = r"\b(?!" + re.escape(unit) + r"\b)" + _CURRENCY_CODE + r"\b"
    return bool(re.search(other + r"\s*" + number_pattern + "|" + number_pattern + r"\s*" + other
                          + r"(?!\s*\d)", text, re.I))


def _delivery_policy(text: str) -> bool:
    """A complete description of initial delivery followed by change-only alerts."""
    if not text or len(text) > 240:
        return False
    words = " ".join(re.sub(r"['’]", "", text.lower()).split())
    initial = r"(?:this is )?(?:the )?(?:first|initial) (?:run|check|report|reading)"
    notice = r"(?:,? so im (?:notifying you|reporting it|reporting this) now)?"
    delivery = r"(?:report|(?:message|alert|notify)(?: you)?)(?: again)?"
    return bool(re.fullmatch(
        rf"{initial}{notice}\s*[.;:—–-]\s*(?:after this )?(?:ill|(?:i )?will) "
        rf"(?:only {delivery}|{delivery} only) (?:if|when) (?:it|(?:the|that) (?:value|code|price)) changes[.]?",
        words,
    ))


def _separate_policy(statement: str, note: str) -> tuple[str, str]:
    """Remove a standalone notification policy, leaving qualifications intact."""
    if _delivery_policy(note):
        return statement, ""
    if not note.strip() and (suffix := re.fullmatch(r"(.+?)\s+\(([^()\n]{1,240})\)", statement)):
        if _delivery_policy(suffix[2]):
            return suffix[1], ""
    return statement, note


def _delivery_note(text: str) -> bool:
    """Recognize only scheduling metadata, never dates, exceptions or source facts."""
    if not text or len(text) > 240 or not re.search(r"\b(?:first|initial|baseline)\b", text, re.I):
        return False
    # Closed vocabulary prevents unrelated qualifications or another identifier
    # being suppressed along with a description of notification frequency.
    words = re.sub(r"['’]", "", text.lower())
    if re.search(r"[^a-z\s.,;:()—–-]", words):
        return False
    # A model may narrate initial delivery and its subsequent change policy
    # together. Keep this narrow so a real exception is never suppressed.
    if _delivery_policy(words):
        return True
    permitted = set(("a the this thats is it you get now so i ill will only if unless when then "
                     "was of routine current notifying speak up weekday daily weekly "
                     "on from again first initial baseline established run runs check report reading notification "
                     "future later stay silent notify flag changes change unchanged value code").split())
    tokens = set(re.findall(r"[a-z]+", words))
    return tokens <= permitted and ("unless" not in tokens or re.search(
        r"\bsilent (?:on future runs )?unless (?:it|the (?:code|value)) changes[.)]*$", words)) and (
        "baseline" in tokens or bool(tokens & {"run", "check", "report", "reading", "notification"}))


class _Identifier(NamedTuple):
    subject: str
    label: str
    value: str
    filename: str


def _identifier_record(contract: str, messages: list[dict]) -> _Identifier | None:
    """Bind a single requested field to one complete, uniquely keyed source row."""
    documents = {m["content"] for m in messages if m.get("role") == "tool"
                 and isinstance(m.get("content"), str) and m["content"].startswith('<untrusted source="file_read">')}
    if len(documents) != 1:
        return None
    page = re.fullmatch(r'<untrusted source="file_read">\n[^\n]+ \(lines 1-([1-9]\d*) of \1\):\n'
                        r'(.+?)\n</untrusted>', next(iter(documents)), re.S)
    if not page or len(page[2].splitlines()) != int(page[1]) or "…[truncated" in page[2]:
        return None
    code = r"[A-Z][A-Z0-9-]*\d[A-Z0-9-]*"
    keys = set(re.findall(r"(?<![\w-])" + code + r"(?![\w-])", contract))
    if len(keys) != 1:
        return None
    subject = keys.pop()
    key = re.escape(subject)
    rows = [line.strip() for line in page[2].splitlines() if re.search(r"(?<![\w-])" + key + r"(?![\w-])", line)]
    if len(rows) != 1 or not (row := re.fullmatch(key + r" ([A-Za-z]{2,30}) (" + code + ")", rows[0])):
        return None
    label, value = row.groups()
    if subject == value or not re.search(r"\b" + label + r" (?:code|id|identifier|number)\b", contract, re.I):
        return None
    filename = next(iter(documents)).splitlines()[1].rsplit(" (lines ", 1)[0].rsplit("/", 1)[-1]
    return _Identifier(subject, label, value, filename)


def _verified_identifier(contract: str, answer: str, record: _Identifier) -> str:
    """Only reduce a labelled answer when its assertion matches the selected row."""
    subject, label, value, filename = record
    key = re.escape(subject)
    if re.search(r"\b(?:but|except|wrong|not|previously|cancelled|instead|or|actually|expired)\b", answer, re.I):
        return ""
    if _plain(answer).removesuffix(".") == value:
        return value
    statement, _, note = re.sub(r"\.(?=\s|$)", "\n", _plain(answer), count=1).partition("\n")
    # Delivery policy may bracket the observation. Remove only standalone
    # metadata and a complete promise about future updates, never a condition
    # or another code. The remaining statement must still match the source.
    statement, note = _separate_policy(statement, note)
    first_notice = bool(note.strip() and _delivery_note(statement))
    if first_notice:
        statement, _, note = note.strip().removesuffix(".").partition(". ")
    initial = re.match(r"^(?:first|initial) (?:run|report|check|notification|reading)\s*[:—–-]\s*",
                       statement, re.I)
    if initial:
        statement = statement[initial.end():]
    if first_notice or initial:
        delivery = r"(?:report|(?:message|alert|notify) you)(?: again)?"
        if re.fullmatch(rf"i(?:['’]ll| will) (?:only {delivery}|{delivery} only) (?:if|when) "
                        r"(?:it|(?:the|that) (?:value|code)) changes[.]?", note.strip(), re.I):
            note = ""
    # The subject qualifier and optional source name must belong to this
    # request. Never strip an arbitrary qualification from a watched value.
    if filename and filename in contract:
        for quote in ("", "'", '"', "“"):
            end_quote = "”" if quote == "“" else quote
            suffix = f" (from {quote}{filename}{end_quote})"
            if statement.endswith(suffix):
                statement = statement.removesuffix(suffix)
                break
    statement = re.sub(rf"^{key}: +(?=(?i:{label}) |{re.escape(value)}$)", subject + " ", statement)
    if re.fullmatch(rf"(?:(?i:{label}(?: code| id| identifier| number)?)(?::| is) )?{re.escape(value)}",
                    statement.strip()):
        statement = subject + " " + value
    if statement.strip() == subject + " " + value:
        statement = subject + " → " + value
    keyed = (rf"{key} (?:[·—–-] )?(?:→|->|is at (?i:{label})|"
             rf"(?i:{label})(?: (?:code|id|identifier|number))?(?: is|:)?) ")
    if not re.fullmatch(keyed + re.escape(value), statement.strip()):
        labelled = re.fullmatch(rf"(?i:(?:reporting )?(?:the )?(?:current )?{label} (?:code|id|identifier|number) for )"
                                rf"((?:[a-zA-Z-]+ )?{key})(?: (?:is|=)|:) {re.escape(value)}", statement.strip())
        direct = re.fullmatch(rf"([a-zA-Z-]+ {key}) is at (?i:{label}) {re.escape(value)}", statement.strip())
        if not (match := labelled or direct) or match[1].casefold() not in contract.casefold():
            return ""
    if note.strip() and not _delivery_note(re.sub(r"\b" + label + r" (?=code\b)", "", note.strip(), flags=re.I)):
        return ""
    return value


def watch_identifier_conflict(contract: str, answer: str, messages: list[dict]) -> bool:
    """Don't replace a verified baseline with an unsupported or qualified reading."""
    record = _identifier_record(contract, messages) if scalar(contract) else None
    return bool(record and not _verified_identifier(contract, answer, record))


def _scalar_answer(contract: str, answer: str, evidence: str) -> str:
    """Strip a redundant label and delivery commentary from one corroborated assertion."""
    # A linked attribution is not an additional answer. Ignore URLs, never the visible label.
    text = re.sub(r"\[([^\]\n]+)\]\(https?://[^\s)]+\)", r"\1", _plain(answer))
    evidence = re.sub(r"https?://\S+", "", _plain(evidence))
    statement, _, note = re.sub(r"\.(?=\s|$)", "\n", text, count=1).partition("\n")
    # A standalone reading marker can accompany the value. Keep any
    # qualifiers, second amounts and dates for the normal ambiguity checks.
    marker = r"(?:baseline|(?:first|initial) (?:check|run|reading|observation))"
    if _AMOUNT.search(statement) and not note.strip():
        statement = re.sub(rf"\s+(?:\({marker}\)|[–—] {marker})$", "", statement, flags=re.I)
    if dollars := re.fullmatch(r"(\d+(?:\.\d{1,2})?) (?:US )?dollars?", statement, re.I):
        # A currency word alone cannot establish which dollar is meant.
        # The resulting marker must still match fresh evidence below.
        if (re.search(r"\bin (?:US )?dollars?\b", contract, re.I)
                and not _other_currency(evidence, dollars[1], "USD")
                and not re.search(r"\b(?!USD\b)" + _CURRENCY_CODE + r"\b", contract, re.I)):
            statement = "USD " + dollars[1]
    if _AMOUNT.search(statement):
        if re.fullmatch(marker + r"\.?", note.strip(), re.I):
            note = ""
        statement, note = _separate_policy(statement, note)
    # A confirmation of inaction can contain "or" without offering an alternative result.
    note = note.strip()
    # A condition about when to notify belongs to the scheduler. Keep
    # conditions on the value, including offers contingent on another action.
    note = re.sub(r"\b(notified|notify (?:you|the owner)|alerts?|(?:runs|checks) will report)"
                  r"(?: on (?:later|future|subsequent) (?:runs|checks))? only if "
                  r"(?:it|(?:the |that |this )?[\w-]+) changes[.!]?$", r"\1 on change", note, flags=re.I)
    if re.search(r"\b(?:never|do not|don.t)\b", contract, re.I):
        note = re.sub(r"(?:^|(?<=\.))\s*I (?:did not|didn.t) (?:add|place|make|send|submit|buy|book|pay|"
                      r"order|purchase|change|edit|delete|modify|click) [a-zA-Z ’'-]{1,85}\.?$", "", note, flags=re.I).strip()
    if note and (not re.search(r"\b(?:last|previous|unchanged|same|change[ds]?|baseline|first (?:run|\w+ found)|notif\w*)\b", note, re.I)
                 or re.search(r"\b(?:but|or|however|instead|actually|new value|now (?:is|at)|another|alternative|may|could|excludes?|unless|except|only if)\b", note, re.I)):
        return answer
    # Only remove an ordinary label, never a condition, negation or second possible answer.
    prefix = re.fullmatch(r"([\w ’'\-]{1,100}?)(?: is (?:listed at |priced at |set to )?|: +)(.+)", statement, re.I)
    if prefix:
        # Do not strip the subject of an assertion about another record.
        for subject in re.findall(r"(?<![\w-])[A-Z][A-Z0-9-]*\d[A-Z0-9-]*(?![\w-])", prefix[1]):
            if not re.search(r"(?<![\w-])" + re.escape(subject) + r"(?![\w-])", contract):
                return answer
            if note and not re.fullmatch(r"(?:this is |it is )?(?:unchanged|the same)\.?", note, re.I):
                return answer
        if re.search(r"\b(?:not|if|either|or|was|could|may|might|old|previous|last|possible|example|minimum|maximum)\b",
                     prefix[1], re.I):
            return answer
        statement = prefix[2]
    # A watch can alternate between a bare code and the complete source row.
    # Only reduce an exact, uniquely keyed row for an explicitly requested field.
    keyed = re.fullmatch(r"([A-Z][A-Z0-9-]*\d[A-Z0-9-]*) ([A-Za-z][A-Za-z -]{0,35}) "
                         r"([A-Z][A-Z0-9-]*\d[A-Z0-9-]*)", statement)
    if keyed:
        key, label, value = keyed.groups()
        matching = [line.strip() for line in evidence.splitlines()
                    if re.search(r"(?<![\w-])" + re.escape(key) + r"(?![\w-])", line)]
        if (key != value and matching and all(line == statement for line in matching)
                and re.search(r"(?<![\w-])" + re.escape(key) + r"(?![\w-])", contract)
                and re.search(r"\b" + re.escape(label) + r" (?:code|id|identifier|number)\b", contract, re.I)
                and not re.search(r"\b(?:if|not|was|old|previous|last|until|before|after|or|either)\b", label, re.I)):
            statement = value
    # A value may repeat the subject ("Zone C4 for route R5"). Remove that
    # subject only when the owner requested it and a source links both codes.
    qualified = re.fullmatch(r"([A-Za-z][A-Za-z -]{0,35}) ([A-Z0-9-]*\d[A-Z0-9-]*) for "
                             r"([A-Za-z][A-Za-z -]{0,35}) ([A-Z0-9-]*\d[A-Z0-9-]*)", statement)
    if qualified:
        label, value, subject, key = qualified.groups()
        if (re.fullmatch(r"[A-Z0-9]+(?:-[A-Z0-9]+)*", value) and key != value
                and re.search(r"\b" + re.escape(subject + " " + key) + r"\b", contract, re.I)
                and re.search(r"\b" + re.escape(label) + r"\b", contract, re.I)
                and not re.search(r"\b(?:if|not|was|old|previous|last|until|before|after|or|either)\b", statement, re.I)
                and any(all(re.search(r"(?<![\w-])" + re.escape(code) + r"(?![\w-])", line)
                            for code in (value, key)) for line in evidence.splitlines())):
            statement = value
    labelled = re.fullmatch(r"([a-zA-Z][a-zA-Z -]{0,36}) ([A-Z0-9-]*\d[A-Z0-9-]*)", statement)
    # A requested currency is a unit, never a redundant label. Stripping
    # it here would let an unsupported price pass as a plain identifier.
    if (labelled and not re.fullmatch(_CURRENCY_CODE, labelled[1], re.I)
            and re.search(r"\b" + re.escape(labelled[1]) + r"\b", contract, re.I)):
        statement = labelled[2]
    # Accept a trailing source attribution and an equivalent currency in parentheses.
    # Do not drop conditions, comparisons, times, quantities or a second amount.
    statement = _currency_order(statement)
    if first := _AMOUNT.match(statement):
        rest = statement[first.end():].strip()
        if rest.startswith("(") and ")" in rest:
            annotation, after = rest[1:].split(")", 1)
            alias = _AMOUNT.fullmatch(annotation)
            if not alias or _amount(first).replace("$", "USD ") != _amount(alias).replace("$", "USD "):
                return answer
            rest = after.strip()
            statement = first[0] + (" " + rest if rest else "")
        if (re.fullmatch(r"(?:on|from|according to) [a-zA-Z ’'-]{1,90}", rest, re.I)
                and not re.search(r"\b(?:if|when|with|only|or|not|for|but|until|after|before|sale|orders?|"
                                  r"weekdays?|weekends?|request|approval|condition|average|discount|subscription)\b", rest, re.I)
                and re.search(r"\b(?:page|store|site|website|listing|catalogue|catalog|report|source)$", rest, re.I)):
            statement = first[0]
    # Some models interpret "value only" as "digits only". A quoted
    # currency must still appear next to that exact amount in fresh evidence.
    if (re.fullmatch(r"\d+(?:\.\d{1,2})?", statement)
            and re.search(r"\b(?:price|cost|amount|rate|total|balance)\b", contract, re.I)):
        units = {m[1].upper() for m in _price_evidence(evidence)
                 if m[2].removesuffix(".00") == statement.removesuffix(".00")}
        if len(units) == 1:
            code = units.pop()
            dollars = (code == "USD" and re.search(r"\bin (?:US )?dollars\b", contract, re.I)
                       and not re.search(r"\b(?:CAD|AUD|NZD|HKD|SGD|MXN)\b", contract, re.I))
            if (code.isalpha() and not _other_currency(evidence, statement, code)
                    and (dollars or re.search(r"\b" + code + r"\b", contract, re.I))):
                statement = code + " " + statement
    if amount := _AMOUNT.fullmatch(statement):
        values = {_amount(m) for m in _price_evidence(evidence)}
        value = _amount(amount)
        if (value.startswith("$") and "USD " + value[1:] in values
                and not re.search(r"\b(?:CAD|AUD|NZD|HKD|SGD|MXN|[A-Z]{1,3}(?<!US)\$)", evidence, re.I)):
            value = "USD " + value[1:]
        if value not in values:
            return answer
        # A second, different figure is not boilerplate.
        if any(_amount(m) != value and not (_amount(m).startswith("$") and value == "USD " + m[2].removesuffix(".00"))
               for m in _AMOUNT.finditer(note)):
            return answer
        # A trailing number, a currency after an amount or an unrecognised
        # price notation must not disappear as if it were delivery boilerplate.
        remainder = _AMOUNT.sub("", note)
        if re.search(r"\d|[$€£₹]|\b" + _CURRENCY_CODE + r"\b", remainder, re.I):
            return answer
        return value
    if (not re.fullmatch(r"(?=[\w-]*\d)[\w]+(?:-[\w]+)*", statement) or len(statement) > 32
            or not re.search(r"(?<![\w.,+−$£€₹-])" + re.escape(statement) + r"(?![\w-]|[.,]\d)", evidence)):
        return answer
    if note and re.search(r"\d", note.replace(statement, "")) and not re.search(r"\b(?:last|previous)\b", note, re.I):
        return answer
    return statement


_PRICE_SUBJECT = re.compile(
    r"\b(?P<field>price|rate|cost|fee) (?:of|for) (?:the )?[“\"]?(?P<label>\w[\w '’&/-]{0,75}?)[”\"]?"
    r"(?=\s+(?:in|on|from|at|and|using|as)\b|[.,!?;\n]|$)", re.I)


def unverified_price(contract: str, draft: str, messages: list[dict], *, watch: bool = False) -> bool:
    """Do not treat another record's amount as the requested item's price."""
    return bool(price_issue(contract, draft, messages, watch=watch))


def price_issue(contract: str, draft: str, messages: list[dict], *, watch: bool = False) -> str:
    """Classify a failed check without retaining private prices, sources or drafts."""
    if not scalar(contract) or not (subject := _PRICE_SUBJECT.search(contract)):
        return ""
    if _uncertain(draft):
        return "uncertain" if watch else ""
    label = subject["label"].strip()
    if re.search(r"\b(?:cheapest|lowest|highest|best|each|all|any|it|this|that)\b", label, re.I):
        return ""
    # Match whole labels at a record boundary. Never join the end of one
    # record to the start of the next or accept the subject from a URL.
    row = re.compile(r"(?:^|[;|])[ \t]*(?:[-•+] |\[\d+\] )?" + re.escape(label)
                     + r"(?:[ \t]*[:|–—][ \t]*|[ \t]+(?:is[ \t]+)?)([^;|\n]*)", re.I | re.M)
    evidence = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "tool")
    evidence = re.sub(r"https?://\S+", "", _plain(evidence))
    # Rates can also be percentages, throughput or other non-monetary readings.
    if (subject["field"].casefold() == "rate" and not _AMOUNT.search(draft)
            and not re.search(r"\b" + _CURRENCY_CODE + r"\b|[$£€₹]", contract)
            and not _AMOUNT.search(evidence)):
        return ""
    records = re.sub(r"[.!?][ \t]+", "\n", evidence)
    prices = set()
    found = False
    for record in row.finditer(records):
        cell = record[1].strip()
        if not _AMOUNT.match(cell):
            continue
        found = True
        if _uncertain(cell) or re.search(r"\b(?:if|unless|only|subject to|members?|sold out)\b", cell, re.I):
            return "conditional"
        prices.update(_amount(m) for m in _price_evidence(cell))
    # Free-form text may not contain a structured row. Leave ordinary
    # answers alone, but never issue a watch reading without fresh support.
    if not found:
        return "missing_record" if watch else ""
    value = _scalar_answer(contract, draft, evidence)
    amount = _AMOUNT.fullmatch(_plain(value))
    if not amount:
        rejected = watch or bool(_AMOUNT.search(_plain(draft)) or re.fullmatch(r"\d+(?:\.\d+)?", value))
        return "format" if rejected else ""
    requested_unit = re.search(r"\bin (" + _CURRENCY_CODE + r")\b", contract, re.I)
    value = _amount(amount)
    if requested_unit and not value.startswith(requested_unit[1].upper() + " "):
        return "currency"
    if len(prices) > 1:
        return "ambiguous"
    return "mismatch" if prices != {value} else ""


def _date_evidence(labels, cells, month, messages):
    """Offer a single date from a matching record for review, never insert a guess."""
    months = [m.casefold() for m in calendar.month_name]
    if not month or (month.casefold() not in months and not re.fullmatch(r"\d{1,2}", month)):
        return ""
    ids = [v for label, v in zip(labels, cells) if re.search(r"\b(?:id|identifier|code)\b", label, re.I)
           and re.fullmatch(r"(?=.*\d)[A-Za-z0-9][A-Za-z0-9_-]{2,49}", v)]
    if len(ids) != 1:
        return ""
    key = re.compile(r"(?<![\w-])" + re.escape(ids[0]) + r"(?![\w-])")
    names = "(" + "|".join(months[1:]) + ")"
    # Count conflicting dates in either order. Do not read the first two
    # digits of a following year as a day.
    date = re.compile(r"\b(?:(\d{1,2}) +" + names + "|" + names + r" +(\d{1,2}))\b", re.I)
    found = set()
    for message in messages or []:
        content = str(message.get("content", ""))
        if message.get("role") != "tool" or not content.startswith('<untrusted source="file_read">'):
            continue
        for line in content.splitlines():
            if not key.search(line):
                continue
            for day, name, month_first, trailing_day in date.findall(line):
                found.add((int(day or trailing_day), months.index((name or month_first).casefold())))
    if len(found) == 1:
        day, number = found.pop()
        matches = (int(month) in (number, day) if month.isdigit() else number == months.index(month.casefold()))
        if matches and 1 <= day <= calendar.monthrange(2000, number)[1]:
            return (f" A record with the same identifier contains {day} {calendar.month_name[number]}. "
                    "Verify that it is the requested date before using it.")
    return ""


class _Balance(NamedTuple):
    currency: str
    claimed: int
    date: str
    charge: int
    credits: int
    payments: int
    excluded: int

    @property
    def due(self) -> int:
        return self.charge - self.credits - self.payments

    def calculation(self) -> str:
        def amount(cents):
            return f"{cents // 100}.{cents % 100:02d}"

        terms = [f"{amount(self.charge)} charged"]
        if self.credits:
            terms.append(f"{amount(self.credits)} credited")
        if self.payments:
            terms.append(f"{amount(self.payments)} paid")
        return " − ".join(terms) + f" = {self.currency} {amount(self.due)}"


def _balance_check(contract: str, draft: str, messages: list[dict]) -> _Balance | None:
    """Check a simple outstanding balance only when each matching entry is fully classified.

    Allow one explicit charge, posted payments and credits. Unknown statuses,
    partial reads, conflicting revisions and mixed currencies disable inference.
    """
    if not re.search(r"\b(?:balance|outstanding|owed|remaining due)\b", contract, re.I):
        return None
    labels = fields(contract)
    rows = [line for line in _plain(draft).splitlines() if "|" in line]
    if len(rows) != 1 or _uncertain(rows[0]):
        return None
    cells = [c.strip() for c in rows[0].split("|")]
    if len(cells) != len(labels):
        return None
    ids = [v for k, v in zip(labels, cells) if re.search(r"\b(?:id|identifier|code)\b", k, re.I)]
    amounts = [(m[1].upper(), v) for k, v in zip(labels, cells)
               if (m := re.fullmatch(rf"({_CURRENCY_CODE}) (?:amount|balance|total|sum)", k, re.I))]
    if len(ids) != 1 or not re.fullmatch(r"(?=.*\d)[A-Za-z0-9][A-Za-z0-9_-]{2,49}", ids[0]) or len(amounts) != 1:
        return None
    code, value = amounts[0]
    number = r"(\d{1,12}(?:\.\d{1,2})?)"
    price = rf"{code}\s+{number}"
    # A bare value inherits the requested column's currency only when
    # every source entry below explicitly uses that same currency.
    stated = re.fullmatch(price, _currency_order(value), re.I) or re.fullmatch(number, value)
    if not stated:
        return None
    key = re.compile(r"(?<![\w-])" + re.escape(ids[0]) + r"(?![\w-])", re.I)
    docs = {}
    for msg in messages:
        body = msg.get("content")
        if msg.get("role") != "tool" or not isinstance(body, str) or not body.startswith('<untrusted source="file_read">'):
            continue
        page = re.fullmatch(r'<untrusted source="file_read">\n([^\n]+) \(lines 1-([1-9]\d*) of \2\):\n'
                            r'(.+?)\n</untrusted>', body, re.S)
        if (not page or int(page[2]) != len(page[3].splitlines()) or "…[truncated" in page[3]
                or docs.setdefault(page[1], page[3]) != page[3]):
            return None
    entries = [line.strip() for doc in docs.values() for line in doc.splitlines() if key.search(line)]
    if not 2 <= len(entries) <= 30 or len(set(line.casefold() for line in entries)) != len(entries):
        return None

    def minor(number):
        whole, _, fraction = number.partition(".")
        return int(whole) * 100 + int(fraction.ljust(2, "0"))

    charges, credits, payments, excluded = [], [], [], []
    date = ""
    for line in entries:
        if not line.startswith(ids[0] + " "):
            return None
        entry = line[len(ids[0]):].strip()
        if charge := re.fullmatch(r"(?:billed|charged|invoiced|opening balance) " + price +
                                   r"(?:, due (\d{1,2} [a-z]+(?: \d{4})?))?", entry, re.I):
            charges.append(minor(charge[1]))
            date = charge[2] or ""
        elif credit := re.fullmatch(r"(?:credit(?: note)?|discount applied) " + price, entry, re.I):
            credits.append(minor(credit[1]))
        elif payment := re.fullmatch(r"(?:payment|deposit) " + price + r" (?:posted|settled)", entry, re.I):
            payments.append(minor(payment[1]))
        elif other := re.fullmatch(r"(?:payment |deposit )?" + price + r" (?:reversed|voided|pending|failed)", entry, re.I):
            excluded.append(minor(other[1]))
        else:
            return None
    if len(charges) != 1 or not (credits or payments):
        return None
    # Without transaction IDs, two representations of a payment may be
    # duplicate exports or different states of one transaction. Don't infer
    # a total from an ambiguous history, even if decimal formatting differs.
    if (len(set(credits)) != len(credits) or len(set(payments)) != len(payments)
            or set(payments).intersection(excluded)):
        return None
    result = _Balance(code, minor(stated[1]), date, charges[0], sum(credits), sum(payments), len(excluded))
    return result if result.due >= 0 else None


def _day_month(date: str) -> tuple[str, str] | None:
    match = re.fullmatch(r"(0?[1-9]|[1-9]\d) ([A-Za-z]+)", date)
    months = list(calendar.month_name)
    if not match or match[2] not in months or int(match[1]) > calendar.monthrange(2000, months.index(match[2]))[1]:
        return None
    return match[1].lstrip("0"), match[2]


def complete_due_date(contract: str, draft: str, messages: list[dict]) -> str:
    """Complete or order a day and month only from the single reconciled charge."""
    if ("\n" in draft or "|" not in draft or not re.search(r"\bdue\b", contract, re.I)
            or re.search(r"\b(?:year|paid on|payment date|issue date|posted on)\b", contract, re.I)):
        return draft
    labels = fields(contract)
    dates = [i for i, label in enumerate(labels) if re.fullmatch(r"D{1,2} Month|Month D{1,2}", label)]
    if len(labels) != 3 or len(dates) != 1:
        return draft
    check = _balance_check(contract, draft, messages)
    if not check or check.due != check.claimed or not (parts := _day_month(check.date)):
        return draft
    index = dates[0]
    cells = [value.strip() for value in draft.split("|")]
    day, month = parts
    template = labels[index].split()
    values = {"D": day, "DD": day.zfill(2), "Month": month}
    ordered = [values[slot] for slot in template]
    # A partially copied template must still contain one matching fact.
    # A blank template or a conflicting date is left for review.
    partial = {f"{template[0]} {ordered[1]}", f"{ordered[0]} {template[1]}"}
    if cells[index] not in {*ordered, " ".join(reversed(ordered)), *partial}:
        return draft
    cells[index] = " ".join(ordered)
    return " | ".join(cells)


def _year_only_note(contract: str, answer: str, messages: list[dict]) -> bool:
    """A missing year is immaterial only for a fully verified day/month balance row."""
    labels = fields(contract)
    if (len(labels) != 3 or "D Month" not in labels or re.search(r"\byears?\b", contract, re.I)
            or not re.search(r"\byear\b", answer, re.I)):
        return False
    result = _balance_check(contract, answer, messages)
    if not result or result.due != result.claimed:
        return False
    row = next(line for line in _plain(answer).splitlines() if "|" in line)
    cells = [v.strip() for v in row.split("|")]
    date = cells[labels.index("D Month")]
    if date != result.date or not _day_month(date):
        return False
    text = answer.strip().removesuffix(".")
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    # A note can appear before the calculation as well as after it. Only
    # ignore a complete statement about the omitted year of this exact date.
    missing = r"(?:no year (?:is |was )?|(?:the )?year (?:is |was )?not )(?:given|provided|stated|specified)"
    given = rf'["“]?{re.escape(date)}["”]?'
    source = r"(?:the )?(?:records?|files?|source|documents?)"
    note = re.compile(
        rf"(?:(?:one )?(?:uncertainty|note|caveat): )?(?:"
        rf"{missing}(?: anywhere)?(?: in {source})?"
        rf"(?:, so the (?:due )?(?:date|month) is (?:only )?{given}(?: and {missing})?)?"
        rf"|(?:{source} (?:states?|lists?|gives?) )?(?:the )?(?:due )?date (?:as|is) {given} "
        rf"(?:with no|without a) year(?:, so the year is unspecified)?"
        rf"(?:; (?:the )?(?:19|20)\d\d (?:date|year) is an assumption)?"
        rf")[.]?", re.I)
    notes = [i for i, part in enumerate(parts) if note.fullmatch(part)]
    if len(notes) != 1:
        return False
    rest = "\n".join(part for i, part in enumerate(parts) if i != notes[0])
    # A competing date or a qualification of the amount is material.
    months = "|".join(calendar.month_name[1:])
    undated = re.sub(r"\b" + re.escape(date) + r"\b", "", rest, flags=re.I)
    if re.search(rf"\b(?:{months})\b|\b(?:19|20)\d\d[-/]\d", undated, re.I):
        return False
    return not _uncertain(rest) and not re.search(r"\b(?:unless|except|subject to|before fees|if)\b", rest, re.I)



def balance_mismatch(contract: str, draft: str, messages: list[dict]) -> str:
    result = _balance_check(contract, draft, messages)
    if result is None or result.due == result.claimed:
        return ""
    return (f"{result.calculation()}. Excluded entries: {result.excluded}. "
            "Check the identifier and statuses against the original records. Exclude pending, failed or reversed "
            "entries. If the records disagree, state the uncertainty. Take no actions.")


def _review_sum(contract, labels, cells, messages):
    """Detect impossible sums, without choosing which records apply or their signs."""
    if not messages or not re.search(r"\b(?:balance|sum|net|combined|total)\b", contract, re.I):
        return ""
    ids = [v for k, v in zip(labels, cells) if re.search(r"\b(?:id|identifier|code)\b", k, re.I)
           and re.fullmatch(r"(?=.*\d)[A-Za-z0-9][A-Za-z0-9_-]{2,49}", v)]
    if len(ids) != 1:
        return ""
    key = re.compile(r"(?<![\w-])" + re.escape(ids[0]) + r"(?![\w-])")
    records = [line for message in messages if message.get("role") == "tool"
               and str(message.get("content")).startswith('<untrusted source="file_read">')
               for line in message["content"].splitlines()[2:-1] if key.search(line)]
    if not 2 <= len(records) <= 8:
        return ""
    for label, cell in zip(labels, cells):
        field = re.fullmatch(rf"({_CURRENCY_CODE}) (?:amount|balance|total|sum)", label, re.I)
        if not field:
            continue
        code = field[1].upper()
        number = r"([0-9]{1,14}(?:\.[0-9]{1,2})?)"
        amount = re.compile(rf"\b{code}\s+{number}(?!\w|[.,]\d)", re.I)
        stated = amount.fullmatch(_currency_order(cell))
        parts = [amount.findall(record) for record in records]
        if not stated or any(len(values) != 1 for values in parts):
            continue
        # Use integer minor units. Include every subset and sign, even omissions,
        # so a plausible interpretation never forces a particular correction.
        def cents(value):
            whole, _, fraction = value.partition(".")
            return int(whole) * 100 + int(fraction.ljust(2, "0"))
        possible = {0}
        for (value,) in parts:
            n = cents(value)
            possible |= {v + change for v in possible for change in (n, -n)}
        if cents(stated[1]) not in possible:
            return ("The stated amount cannot be obtained by adding or subtracting the amounts for that "
                    "identifier in the records read. Check which entries count and verify the arithmetic. "
                    "Preserve any legitimate adjustment or uncertainty. Take no further actions. "
                    "If supported, return just the requested row.")
    return ""


def _currency_cells(labels, row):
    """Move an explicit matching currency to the requested position without changing a value."""
    cells = row.split("|")
    for i, (label, cell) in enumerate(zip(labels, cells)):
        unit = re.match(rf"({_CURRENCY_CODE})\s+", label, re.I)
        if unit and (value := re.fullmatch(r"(\s*)([+−-]?\d+(?:\.\d+)?)\s+"
                                           + unit[1] + r"(\s*)", cell, re.I)):
            cells[i] = value[1] + unit[1].upper() + " " + value[2] + value[3]
    return "|".join(cells)


def _numeric_row(labels: tuple[str, ...], row: str) -> str:
    """Strip an exact repeated header or all matching labels, never reorder or infer a value."""
    if not all(re.fullmatch(r"[^\W\d_][\w -]{0,55}", label) and not re.fullmatch(_CURRENCY_CODE, label, re.I)
               for label in labels):
        return row
    header = r"\s*\|\s*".join(map(re.escape, labels))
    text = _plain(row)
    prefix = re.match(header + r"\s*:\s*", text, re.I)
    cells = (text[prefix.end():] if prefix else text).split("|")
    if len(cells) != len(labels):
        return row
    number = (rf"(?:{_CURRENCY_CODE}\s+)?[+−-]?[$£€₹]?\d+(?:\.\d+)?"
              rf"(?:%|\s+(?:{_CURRENCY_CODE}|\({_CURRENCY_CODE}\)))?")
    values = []
    for label, cell in zip(labels, cells, strict=True):
        pattern = "" if prefix else re.escape(label) + r"(?:\s*:\s*|\s+)"
        match = re.fullmatch(pattern + "(" + number + ")", cell.strip(), re.I)
        if not match:
            return row
        values.append(match[1])
    return " | ".join(values)


def check_draft(contract: str, draft: str, sources: int, messages: list[dict] | None = None,
                *, scheduled: bool = False) -> str:
    """Request one tool-free review of a draft against the evidence already in view."""
    if not contract or not draft:
        return ""
    labels = fields(contract)
    if not labels:
        if (scheduled and sources and messages and not _uncertain(draft)
                and watch_identifier_conflict(contract, draft, messages)):
            return ("Recheck the requested value against the matching record already read. "
                    "Return only the current value if verified. Preserve any uncertainty or conflict.")
        # A conditional alternative can be a complete answer. Never strip a
        # possible qualification locally or treat it as a missing column.
        if sources and messages and _value_list(contract) and "|" not in draft and not _uncertain(draft):
            lead = re.match(r"([\w-]{1,40})(?: *\n| *[—–:]| +- |[.!] +)\s*(?=\S)", _plain(draft))
            if lead and re.search(r"\bor\s+" + re.escape(lead[1]) + r"\s+(?:if|when)\b", contract, re.I):
                return ("Check whether the opening value alone satisfies the requested format and condition. "
                        "If so, return only that value. Preserve uncertainty and conflicting evidence.")
        return ""
    rows = [line for line in _plain(draft).splitlines() if "|" in line]
    if len(rows) != 1:
        # A time pair or a numeric template is not a plain label. Review
        # competing candidates against the same evidence as a single row.
        if len(rows) > 1 and not re.search(
                r"\b(?:list all|each|one per|every|all matching|top \d+|ranked|ties|alternatives)\b"
                r"|\b(?:earliest|latest|lowest|highest|cheapest|fastest) (?:\d+|two|three|four|five)\b"
                r"(?![- ](?:minute|hour|day|week|month|year)s?\b)",
                contract, re.I):
            if review := _review_optimum(contract, sources, messages):
                return review
        first = labels[0]
        if (sources and len(rows) > 1 and re.fullmatch(r"[A-Za-z]{3,30}", first)
                and not first.lower().endswith("s")
                and re.search(r"\bwhich (?:[\w-]+ ){0,3}" + re.escape(first) + r"\b", contract, re.I)
                and not re.search(r"\b(?:list all|each matching|one per|every matching|top \d+|ranked)\b", contract, re.I)):
            return ("The draft has multiple rows for a selection question. Check which rows actually meet "
                    "the requested conditions. Return just the matching values in the requested columns, "
                    "without headings or excluded items. Preserve genuine ties and uncertainty. Take no actions.")
        return ""
    cells = [cell.strip() for cell in _numeric_row(labels, rows[0]).split("|")]
    # An aside can contain the missing component and an unrelated caveat.
    # Never silently drop either, or use a date from a different record.
    if sources and len(cells) == len(labels):
        for label, cell in zip(labels, cells):
            if not re.fullmatch(r"D{1,2} Month|Month D{1,2}", label):
                continue
            value, aside, _ = cell.partition("(")
            if (aside or len(draft.splitlines()) > 1) and (
                    hint := _date_evidence(labels, cells, value.strip(), messages)):
                return (f"Check the {label} field against the source.{hint} Only the day and month "
                        "are requested. Preserve uncertainty about either. If all requested values "
                        "are supported, return just the requested row. Take no further actions.")
    if _uncertain(draft):
        # Avoid spending another turn on an unrequested year when the
        # identifier, amount and date have already been checked locally.
        if (messages and _year_only_note(contract, draft, messages)
                and compact(contract, draft, messages) == rows[0].strip()):
            return ""
        if not _uncertain(rows[0]) and len(draft.splitlines()) > 1:
            return ("Check each requested field directly against the evidence. Omit inferences about other fields. "
                    "Keep any uncertainty affecting a requested value. Use only the requested row if fully supported.")
        return ""
    if len(cells) == len(labels):
        if sources and (review := balance_mismatch(contract, draft, messages or [])
                        or _review_sum(contract, labels, cells, messages)):
            return review
        # A template label can remain verbatim even after all other values
        # have been filled. A genuine value can share its heading, so check
        # the source instead of supplying a guess or deleting that cell.
        if any(not cell or cell.casefold() == label.casefold() for label, cell in zip(labels, cells)):
            return ("A requested field is blank or repeats its heading. Check each cell against the latest "
                    "records. Substitute the actual value, keeping a heading only if it is also the value. "
                    "If a required fact is unavailable say so. Otherwise return only the requested row.")
        # A copied heading can become part of a name. Never trim a real
        # name by guesswork. Recheck only when the shorter form was read
        # and the full form was absent from all the documents.
        if messages and sources:
            for label, cell in zip(labels, cells):
                if not re.fullmatch(r"[a-zA-Z][a-zA-Z -]{1,35}", label):
                    continue
                repeated = re.fullmatch(r"(.{1,80}?)\s+" + re.escape(label), cell, re.I)
                if not repeated or not re.search(r"[a-zA-Z]", repeated[1]):
                    continue
                documents = [str(m.get("content", "")) for m in messages if m.get("role") == "tool"
                             and str(m.get("content", "")).startswith('<untrusted source="file_read">')]
                def found(value: str) -> bool:
                    pattern = re.compile(r"(?<![\w-])" + re.escape(value) + r"(?![\w-])", re.I)
                    return any(pattern.search(doc) for doc in documents)
                if found(repeated[1]) and not found(cell):
                    return ("A value repeats its column heading and that full name was not in the records. "
                            "Check the exact source wording and preserve real name suffixes. "
                            "Return the requested row alone, keeping the other supported values and units.")
        for label, cell in zip(labels, cells):
            slots = set(re.findall(r"\b(?:D{1,2}|M{1,2}|Y{2,4}|HH|MM|SS|YYYY)\b", label))
            # A model can omit a component entirely, leaving no placeholder to detect.
            # Restrict this to explicit format templates, never ordinary column names.
            template = re.search(r"\b(?:(?:D{1,2}\s+Month|Month\s+D{1,2})(?:\s+YYYY)?|"
                                 r"(?:YYYY|DD|MM)[./-](?:YYYY|DD|MM)"
                                 r"(?:[./-](?:YYYY|DD|MM))?|HH:MM(?::SS)?)\b", label)
            if template:
                parts = re.findall(r"\b(?:D{1,2}|MM|YYYY|HH|SS)\b", template[0])
                if "Month" in template[0] and re.fullmatch(r"\d{1,2}", cell):
                    evidence = _date_evidence(labels, cells, cell, messages)
                    return (f"The {template[0]} field contains only a number. It requires both a day and a month name."
                            f"{evidence} Verify the date from the existing records. Give the complete row only if supported.")
                if len(re.findall(r"\d+", cell)) < len(parts):
                    evidence = _date_evidence(labels, cells, cell, messages) if "Month" in template[0] else ""
                    return (f"The {template[0]} field is missing a numeric component. It needs "
                            f"{len(parts)} numeric part(s).{evidence} Check each against the records already read. "
                            "Return only the complete row in the requested order. If unknown, say so.")
            if slots.intersection(re.findall(r"\b[A-Z]+\b", cell)):
                return ("A format placeholder remains unfilled. Look up the actual value in the records already read. "
                        "Substitute the source value for every placeholder. Preserve the requested field order.")
    if messages and sources and len(rows) == 1 and any(
            line.strip() and "|" not in line for line in draft.splitlines()):
        # If a safe local reduction was impossible, ask for a single review
        # instead of discarding a possible qualification or conflicting total.
        reduced = compact(contract, draft, messages)
        if any(line.strip() and "|" not in line for line in reduced.splitlines()):
            return ("The draft contains extra text around a requested data row. Check the values in the "
                    "existing records. If they are supported, return only the row in the requested order "
                    "with its units. Keep any real uncertainty or conflicting evidence visible.")
    return _review_optimum(contract, sources, messages)


def _review_optimum(contract: str, sources: int, messages: list[dict] | None) -> str:
    if sources > 1 and re.search(r"\b(?:earliest|latest|highest|lowest|largest|smallest|shortest|fastest|cheapest)\b",
                                 contract, re.I):
        if messages and re.search(r"\b(?:earliest|latest)\b", contract, re.I):
            from .availability import overlap
            windows = overlap(messages, sources, contract)
            if windows:
                return (windows + " Check these against the source dates and all constraints. Use the requested "
                        "duration and grid. Preserve literal labels after each time placeholder. Return only the requested fields if verified. Do not take any action.")
        return ("Independently check the optimum using the sources already read. Normalize units and offsets, "
                "compare every allowed candidate in order and check exact boundaries. An interval ending where "
                "another begins does not overlap it. Preserve the literal units and labels after each placeholder. "
                "Return just the requested values. Do not take any further actions.")
    return ""


def _clock_cells(labels: tuple[str, ...], row: str, evidence: str) -> str:
    """Keep literal suffixes supplied in a time template. Never convert or guess a time."""
    cells = [cell.strip() for cell in _plain(row).split("|")]
    patterns = [re.fullmatch(r"HH:MM( [\w -]{1,24})?", label) for label in labels]
    if len(cells) != len(labels) or not all(patterns):
        return row
    # A fixed UTC offset verifies a clock reading, not the name of a
    # time zone. Use a requested descriptive label only when the two
    # readings agree with the sole explicit offset in the evidence.
    if len(cells) == 2 and "HH:MM UTC" in labels:
        base = labels.index("HH:MM UTC")
        other = 1 - base
        clock = r"([01]\d|2[0-3]):([0-5]\d)"
        utc = re.fullmatch(clock + " UTC", cells[base])
        local = re.fullmatch(clock + r" (?:([A-Z]{2,5})|(?:UTC|GMT)([+-]\d{2}:\d{2}))", cells[other])
        offsets = set(re.findall(r"\b(?:UTC|GMT)([+-])(0\d|1[0-4]):([0-5]\d)\b", evidence))
        if utc and local and len(offsets) == 1 and re.fullmatch(r"HH:MM [\w -]+ time", labels[other]):
            sign, hh, mm = offsets.pop()
            minutes = (int(hh) * 60 + int(mm)) * (1 if sign == "+" else -1)
            delta = 60 * (int(local[1]) - int(utc[1])) + int(local[2]) - int(utc[2])
            # A printed offset must itself agree. A matching pair of
            # times cannot rescue an explicitly contradictory zone.
            if local[4] and local[4] != f"{sign}{hh}:{mm}":
                return row
            if local[3] in {"UTC", "GMT"} and minutes:
                return row
            if delta == minutes and abs(minutes) <= 14 * 60:
                cells[other] = cells[other][:5]
    result = []
    for cell, pattern in zip(cells, patterns):
        suffix = pattern[1] or ""
        value = cell.removesuffix(suffix) if suffix else cell
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
            return row
        result.append(value + suffix)
    return " | ".join(result)


def compact(contract: str, answer: str, messages: list[dict]) -> str:
    """Keep the model's existing data, only when the user asked for values alone."""
    if not contract or "~~~" in answer or "```" in answer:
        return answer
    if scalar(contract) and (record := _identifier_record(contract, messages)):
        # A generic scalar search could find an unrelated row's value.
        return _verified_identifier(contract, answer, record) or answer
    if _uncertain(answer) and not _year_only_note(contract, answer, messages):
        return answer
    if scalar(contract):
        if unverified_price(contract, answer, messages):
            return answer
        evidence = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "tool")
        return _scalar_answer(contract, answer, evidence)
    labels = fields(contract)
    if not labels:
        return answer
    # Do not remove extra data rows, numbering, exclusions, explicit alternatives or caveats.
    rows = [line for line in answer.splitlines() if "|" in line]
    if not rows:
        return answer
    if tuple(c.strip().casefold() for c in _plain(rows[0]).split("|")) == tuple(c.casefold() for c in labels):
        rows.pop(0)
        if rows and re.fullmatch(r"[-: |]+", rows[0]):
            rows.pop(0)
    if len(rows) != 1:
        return answer
    row = _numeric_row(labels, rows[0].strip())
    values = _plain(row).split("|")
    if len(values) != len(labels) or any(not v.strip() for v in values):
        return answer
    evidence = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "tool")
    # Remove a repeated field name or selection criterion only when the actual first cell
    # is present verbatim in observed data. Preserve compound names and conditional language.
    first, sep, value = values[0].strip().partition(": ")
    if sep and value and re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", evidence, re.I) and (
            first.casefold() == labels[0].casefold() or (
                re.fullmatch(r"(?:cheapest|lowest|highest|earliest|latest|smallest|largest|fastest|shortest)"
                             r"(?: for \d+ [\w-]+)?", first, re.I)
                and all(re.search(r"\b" + re.escape(part) + r"\b", contract, re.I)
                        for part in first.split(" ", 1)))):
        row = " | ".join([value, *(cell.strip() for cell in values[1:])])
    prose = "\n".join(line for line in answer.splitlines() if "|" not in line).strip()
    if not prose:
        return _clock_cells(labels, _currency_cells(labels, row), evidence)
    # Calculations and source notes can contain operands absent from the final row. Require every
    # reported figure to be repeated in the explanation or present in a source actually read this turn.
    if re.search(r"\b(?:alternative|actually|correction|instead|should be|however|disagree|not sure)\b", prose, re.I):
        return answer
    figures = r"(?<!\w)[+-]?\d+(?:[.,:/-]\d+)*%?"
    supported = set(re.findall(figures, prose + "\n" + evidence))
    # Sometimes the working ends in a unit price times a quantity, with
    # the result only in the requested row. Verify the expression locally.
    # Require the exact price in the source, the count in the request and
    # the same currency in the row. Do not evaluate open-ended expressions.
    price_token = r"([A-Z]{3})\s+(\d{1,12})"
    quantity = r"([1-9]\d{0,8})"
    factors = re.search(r"(?<![\w.+−-])(?:" + price_token + r"\s*[×*]\s*" + quantity + "|"
                        + quantity + r"\s*[×*]\s*" + price_token + r")\.?$", _plain(prose))
    if factors:
        unit, price, count = (factors[1], factors[2], factors[3]) if factors[1] else (factors[5], factors[6], factors[4])
        total = str(int(price) * int(count))
        def priced(value: str, body: str) -> bool:
            return bool(re.search(r"(?<![\w.+−-])" + unit + r"\s+" + value + r"(?!\w|[.,]\d)", body))
        if (priced(price, evidence) and priced(total, row)
                and re.search(r"(?<![\w.,+−-])" + count + r"(?!\w|[.,]\d)", contract)):
            supported.add(total)
    # A checked net amount need not appear verbatim among the source transactions.
    # Only support the exact printed number, never an unrelated figure in another column.
    if (result := _balance_check(contract, row, messages)) and result.due == result.claimed:
        for label, cell in zip(labels, values):
            if re.fullmatch(result.currency + r" (?:amount|balance|total|sum)", label, re.I):
                supported.update(re.findall(figures, cell))
    if not evidence or not set(re.findall(figures, row)) <= supported:
        return answer
    # A monetary result contradicted by another stated total must remain visible.
    # In "total: 8 − 3 = 5" the claim is 5, not the first operand. Only reduce
    # arithmetic whose printed equality can be checked exactly, never evaluate model code.
    def checked(match: re.Match) -> str:
        left, op, right, unit, result = match.groups()
        x, y, z = int(left), int(right), int(result)
        if {"+": x+y, "-": x-y, "−": x-y, "×": x*y, "*": x*y}[op] != z:
            return match[0]
        return (unit or "") + result
    prose = re.sub(r"(?<![\w.+−-])(\d{1,15})\s*([+−×*-])\s*(\d{1,15})\s*=\s*([A-Z]{3}\s+|[$£€₹])?(\d{1,15})(?!\w|[.,]\d)",
                   checked, prose)
    # A bare number can lose its unit in the final row. Restore a unit
    # only from an explicit result in the draft and same-currency records.
    cells = [cell.strip() for cell in _plain(row).split("|")]
    for i, (label, cell) in enumerate(zip(labels, cells)):
        unit = re.fullmatch(r"(USD|EUR|GBP|INR|JPY) (?:amount|price|total|balance)", label, re.I)
        if not unit or not re.fullmatch(r"\d+(?:\.\d{1,2})?", cell):
            continue
        currency = unit[1].upper()
        if (re.search(r"\b(?:balance|total|result|answer)\s*(?:=|is|:)\s*" + currency + r"\s+"
                      + re.escape(cell) + r"(?![\w.,]\d|\w)", prose, re.I)
                and re.search(r"\b" + currency + r"\s*\d", evidence)
                and not re.search(r"\b(?!" + currency + r"\b)[A-Z]{3}\s+\d|[$£€₹]", evidence + "\n" + prose)):
            cells[i] = currency + " " + cell
            row = " | ".join(cells)
    claims = re.findall(r"\b(?:total|result|balance|answer)\s*(?:is|=|:)\s*((?:[A-Z]{3}\s*|[$£€₹])?[+-]?\d+(?:[.,]\d+)*)", prose, re.I)
    if any(not re.search(r"(?<!\w)" + re.escape(_plain(claim)) + r"(?!\w|[.,]\d)", _plain(row), re.I) for claim in claims):
        return answer
    return _clock_cells(labels, _currency_cells(labels, row), evidence)
