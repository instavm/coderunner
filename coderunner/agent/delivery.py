"""Check named deliverables in the same local output folder the app exposes."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..files.attached import IncompleteOutput, output_revision as _stamp

# Only explicit destinations. A path in an example, input file or external
# location is not a request to create a local file.
_NAME = r"[\w][\w.()-]{0,110}\.[A-Za-z][A-Za-z0-9]{0,9}"
# Spaces belong to a file name only inside a matching pair of quotes.
_SPACED = r"[\w][\w.() -]{0,110}\.[A-Za-z][A-Za-z0-9]{0,9}"
_OUTPUT = r"(?:(?-i:/app/uploads/outputs/))?"
_DESTINATION = rf"""(?:{_OUTPUT}{_NAME}|"{_OUTPUT}{_SPACED}"|'{_OUTPUT}{_SPACED}'|“{_OUTPUT}{_SPACED}”|\x60{_OUTPUT}{_SPACED}\x60)"""
# Scope modifiers to common output properties. Never consume an arbitrary
# preposition or path as a description of the file to create.
_PROPERTY = (r"(?:searchable|editable|compressed|smaller|larger|rotated|resized|optimized|"
             r"sanitized|redacted|signed|protected|encrypted|flattened|printable|converted|"
             r"round-trip|[a-z0-9]+-page|single|combined|merged|clean|new|separate|final|lossless|unencrypted)")
_TARGET = re.compile(
    rf"""\b(?:save|export|write|render|output|create|produce|as|into|to)\s+
    (?:(?:an?\s+)?(?:{_PROPERTY}\s+){{1,3}}(?:document\s+|file\s+)?)?
    ({_DESTINATION})(?=[\s,;!?]|\.(?:\s|$)|$)""",
    re.I | re.X,
)
_CREATE = re.compile(
    r"^(?:please\s+)?(?:convert|compress|merge|resize|crop|rotate|trim|extract|split|"
    r"combine|protect|unlock|redact|annotate|watermark|flatten|render|reorder|fill|"
    r"transform|export|save|write|create|produce|output|generate|join|edit|add|remove|turn|ocr)\b",
    re.I,
)
_SKIP = re.compile(
    r"\b(?:example|instead of|do not|don['’]t|never|without (?:a |any )?(?:sav\w+|writ\w+|creat\w+|"
    r"export\w*|output\w*|generat\w+|permission|approval)|explain|instructions?|script|"
    r"sample code|send|publish|upload|email|delete|rename|move|in place)\b|://|\x60\x60\x60",
    re.I,
)
WRITERS = {"run_python", "run_shell", "write_file", "edit_file"}
_DENIED = re.compile(r"denied|not approve|not allowed|permission required", re.I)
FILE_WORK = WRITERS | {"file_read", "file_view", "files_copy", "check_file"}


# A separate instruction to leave source material untouched does not
# cancel an explicit export. Keep the original instruction in the conversation.
_PRESERVE = re.compile(
    r"(?<=[.!;])\s+(?:do not|don['’]t)\s+(?:(?:delete|move|rename|modify|change|edit)"
    r"(?:,\s*|\s+(?:or|and)\s+))*(?:delete|move|rename|modify|change|edit)\s+"
    r"(?:(?:the|any|my)\s+)?(?:(?:source|original|input)\s+)?(?:files|originals|inputs)(?=[.!](?:\s|$)|\s*$)", re.I,
)


def destinations(text: str) -> tuple[str, ...]:
    text = _PRESERVE.sub("", text)
    if _SKIP.search(text):
        return ()
    # A named file to create can precede its source. A bare "to X from Y"
    # may instead describe modifying an existing input, so require "file".
    named = re.match(
        rf"^(?:please\s+)?(?:make|create|generate|produce)\s+(?:[\w-]+\s+){{0,5}}file\s+"
        rf"({_NAME})\s+from\s+({_NAME})(?=[\s,;!]|\.(?:\s|$)|$)", text.strip(), re.I)
    if (named and named[1].casefold() != named[2].casefold()
            and not _TARGET.search(text.strip()[named.end():])
            and not re.search(r"\b(?:if|unless|only when)\b|\?", text, re.I)):
        return (named[1],)
    # "As" at the end of a transformation names its result. Require a
    # separate file as the source and never infer a destination from a
    # question, a conditional or a request to look at an existing file.
    rendered = re.match(
        rf"^(?:please\s+)?(?:make|put|place|compose|assemble|draw|format|reformat|process|"
        rf"transform|apply|overlay|burn|align|straighten|enhance|adjust|rebuild|recreate)\s+"
        rf"[^!?\n]{{0,500}}?\b({_NAME})\b[^!?\n]{{0,500}}?\bas\s+({_NAME})(?=\.(?:\s|$)|$)",
        text.strip(), re.I)
    if (rendered and rendered[1].casefold() != rendered[2].casefold()
            and not re.search(r"\b(?:if|unless|whether|only when)\b|[?\"“”]", text, re.I)
            and not _TARGET.search(text.strip()[rendered.end():])):
        return (rendered[2],)
    if not _CREATE.match(text.strip()):
        # A standalone export instruction is unambiguous even when the
        # transformation itself uses an unfamiliar verb. Never infer a
        # destination from quoted examples, questions or conditional text.
        save = re.search(r"(?:\.\s+|;\s*|\n\s*|\band\s+)(?:please\s+)?(?:save|write|export)\s+", text, re.I)
        if (not save or re.search(r"\b(?:if|unless|whether|how|would|could|might|says?|said)\b|[?\"“”`]",
                                  text[:save.start()], re.I)):
            return ()
        text = re.sub(r"^(?:[.;]|and\b)\s*", "", text[save.start():].strip(), flags=re.I)
    # A second explicit export clause may introduce a separate deliverable.
    clauses = re.split(r"(?:,\s*|\s+)(?:and\s+)?then\s+(?=(?:write|export|save|create)\s)", text, flags=re.I)
    if 1 < len(clauses) <= 8:
        return tuple(dict.fromkeys(name for part in clauses for name in destinations(part)))
    # A conversion may specify a representation before naming its new container.
    conversion = re.match(rf"^(?:please\s+)?(?:convert|turn)\s+({_NAME})\s+(?:into|to)\s+"
                          rf"(?:[\w-]+\s+){{1,8}}in\s+({_NAME})(?=[\s,;!?]|\.(?:\s|$)|$)", text.strip(), re.I)
    if conversion and conversion[1] != conversion[2] and not _TARGET.search(text[conversion.end():]):
        return (conversion[2],)
    # Editing or adding to a named source is not an instruction to replace
    # it. Require an explicit save clause before checking the output.
    if re.match(r"^(?:please\s+)?(?:edit|add|remove)\b", text.strip(), re.I):
        save = re.search(r"\b(?:save|export|write|output)\b", text, re.I)
        if not save:
            return ()
        text = text[save.start():]
    # A conversion can mention multiple *input* names after "to" or
    # "into". Prefer the final destination and require an unambiguous name.
    found = list(_TARGET.finditer(text))
    if not found:
        return ()
    last = found[-1]
    if re.match(
        r"\s+(?:to|as|into|from|using|with the contents of)\s+",
        text[last.end() :],
        re.I,
    ):
        return ()
    names = [last[1]]
    rest = text[last.end() :]
    while match := re.match(
        rf"^\s*(?:,\s*(?:and\s+)?|and\s+)({_DESTINATION})(?=[\s,;!?]|\.(?:\s|$)|$)", rest, re.I
    ):
        names.append(match[1])
        rest = rest[match.end() :]
    return tuple(dict.fromkeys(name.strip("\x60'\"“”").removeprefix("/app/uploads/outputs/") for name in names))


@dataclass
class Delivery:
    before: dict
    checked: bool = False
    acknowledged: bool = False
    reviews: int = 0
    last_review: int = -1
    attempts: set[int] = field(default_factory=set)
    reported: dict[str, str] = field(default_factory=dict)
    prior_work: bool = False

    def observe(self, key: tuple[str, str]):
        """Only a different local action can reopen a missing-file review."""
        if self.before and key[0] in FILE_WORK:
            # Keep no script text or output contents in the recovery state.
            self.attempts.add(hash(key))

    @classmethod
    def start(cls, request, tools):
        names = destinations(request) if WRITERS.intersection(tools) else ()
        return cls({name: _stamp(name) for name in names})

    def checkpoint(self):
        """Only a complete file can be confused with an earlier successful export."""
        return {
            "before": {name: list(old) if isinstance(old, tuple) else None for name, old in self.before.items()},
            "reviews": self.reviews,
            "worked": self.prior_work or bool(self.attempts),
        }

    @classmethod
    def resume(cls, request, saved):
        # Reading today's file as the baseline would reject a write that
        # completed just before the restart. Older journals have no baseline.
        if not saved or not saved.get("before"):
            return cls({})
        before = saved["before"]
        names = destinations(request)
        if set(before) != set(names):
            return cls({})
        # Never ask for a replay on the strength of a restart. A new local
        # action can reopen a review within the original budget.
        return cls({name: tuple(old) if old is not None else None for name, old in before.items()},
                   reviews=saved["reviews"], last_review=0, prior_work=saved["worked"])

    def _pending(self):
        missing, problems = [], {}
        for name, old in self.before.items():
            current = _stamp(name)
            if current is None or current == old:
                missing.append(name)
            elif isinstance(current, IncompleteOutput):
                missing.append(name)
                problems[name] = current.problem
        return missing, problems

    def missing(self):
        return self._pending()[0]

    def failure_message(self):
        """Recheck before reporting a result, even after an earlier successful write."""
        missing, problems = self._pending()
        if not missing:
            return ""
        if len(missing) == 1 and problems:
            name = missing[0]
            if problems[name] == "empty file":
                return f"I found {name} in Outputs, but the file is empty."
            if problems[name].startswith("unexpected "):
                return f"I found {name} in Outputs, but its contents don’t match the file type in its name."
            return f"I found {name} in Outputs, but I couldn’t verify its format. The file may be incomplete."
        return "I couldn’t verify a new copy of " + ", ".join(missing) + " in Outputs."

    @staticmethod
    def _repair(problems):
        details = ", ".join(f"{name} ({reason})" for name, reason in list(problems.items())[:5])
        return ("\nWorkspace check: " + details + ". Inspect the saved file and its format. "
                "Repair only unfinished outputs and reopen them to verify. Do not repeat external actions.")

    def progress(self, name, *, error=None):
        """Tell the model once when it can verify the result instead of creating it again."""
        if not self.before or name not in WRITERS:
            return ""
        if error is not None and _DENIED.search(error):
            return ""
        missing, problems = self._pending()
        # An inspection can consume the initial reminder before a broken
        # export appears. Report each distinct problem once while it persists.
        changed = {key: reason for key, reason in problems.items() if self.reported.get(key) != reason}
        self.reported = problems
        if changed:
            self.checked = True
            self.acknowledged = False
            return self._repair(changed)
        # A failed writer can leave a partial file behind. Surface that
        # problem immediately, but never count the error as a successful write.
        if error is not None or self.acknowledged:
            return ""
        if not missing:
            # A new file is evidence of a write, not of correct contents.
            self.acknowledged = True
            return ("\nOutput detected: " + ", ".join(list(self.before)[:5])
                    + ". If not already checked, verify the saved contents against the request "
                    "with a read-only check. Do not repeat a successful write.")
        if self.checked or self.reviews or name not in {"run_python", "run_shell"}:
            return ""
        self.checked = True
        return ("\nWorkspace check: no new complete output verified yet for "
                + ", ".join(missing[:5])
                + ". Use what you learned to create and reopen the missing files. "
                "If blocked, report the specific problem. Do not repeat external actions.")

    def needs_check(self, answer, used):
        if not self.before:
            return False
        if FILE_WORK.intersection(used) or self.prior_work:
            return True
        # A lookup or plan can precede a false completion claim. A follow-up
        # offer after a claimed delivery must not hide the missing file.
        waiting = re.compile(
            r"\b(?:please|need|not|cannot|unable|couldn['’]t|can['’]t|denied|permission|approval|"
            r"no (?:matching |shared )?(?:files?|results?|matches)|missing input)\b",
            re.I,
        )
        statement = answer
        if "?" in answer:
            # Ignore the question itself, including words like "saved" in
            # "Which saved file should I use?".
            parts = re.split(r"(?<=[.!])\s+", answer.partition("?")[0])
            statement = " ".join(parts[:-1])
        claimed = re.compile(
            r"\b(?:done|saved|created|written|exported|generated|completed|attached|is ready|are ready)\b",
            re.I,
        )
        if any(claimed.search(part) and not waiting.search(part) for part in re.split(r"(?<=[.!])\s+", statement)):
            return True
        # Finding the source is progress, but never evidence of an export.
        # Searches alone do not earn further retries.
        return bool("files_search" in used or self.reviews) and "?" not in answer and not waiting.search(answer)

    def review(self, answer, used, messages):
        if (not self.needs_check(answer, used)
                or self.reviews >= 3 or self.last_review == len(self.attempts)):
            return ""
        if re.search(
            r"\b(?:cannot|can['’]t|unable|denied|didn['’]t|couldn['’]t|failed|not allowed)\b",
            answer,
            re.I,
        ):
            return ""
        if any(
            m.get("role") == "tool"
            and _DENIED.search(str(m.get("content", "")))
            for m in messages
        ):
            return ""
        missing, problems = self._pending()
        if not missing:
            return ""
        self.reviews += 1
        self.last_review = len(self.attempts)
        if problems and len(problems) == len(missing):
            return self._repair(problems).strip()
        return (
            "A new, complete file could not be verified in /app/uploads/outputs for "
            + ", ".join(missing)
            + ". Finish only the missing local file work. Reopen the result and check its contents. Do not repeat external actions "
            "or bypass denied access. If blocked, explain what remains."
        )
