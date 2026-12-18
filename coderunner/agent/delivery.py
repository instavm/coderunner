"""Check named deliverables in the same local output folder the app exposes."""

from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass

from ..files import attached

# Only explicit destinations. A path in an example, input file or external
# location is not a request to create a local file.
_NAME = r"[\w][\w.()-]{0,110}\.[A-Za-z][A-Za-z0-9]{0,9}"
# Scope modifiers to common output properties. Never consume an arbitrary
# preposition or path as a description of the file to create.
_PROPERTY = (r"(?:searchable|editable|compressed|smaller|larger|rotated|resized|optimized|"
             r"sanitized|redacted|signed|protected|encrypted|flattened|printable|converted|"
             r"round-trip|[a-z0-9]+-page|single|combined|merged|clean|new|separate|final|lossless|unencrypted)")
_TARGET = re.compile(
    rf"""\b(?:save|export|write|render|output|create|produce|as|into|to)\s+
    (?:(?:an?\s+)?(?:{_PROPERTY}\s+){{1,3}}(?:document\s+|file\s+)?)?
    (?:[\x60'"])?(?:/app/uploads/outputs/)?({_NAME})(?=[\s,;!?\x60'"]|\.(?:\s|$)|$)""",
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


def destinations(text: str) -> tuple[str, ...]:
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
        rf"^\s*(?:,\s*(?:and\s+)?|and\s+)({_NAME})(?=[\s,;!?]|\.(?:\s|$)|$)", rest, re.I
    ):
        names.append(match[1])
        rest = rest[match.end() :]
    return tuple(dict.fromkeys(names))


def _pdf_envelope(stream, size):
    """Reject obvious non-PDFs and interrupted writes without parsing untrusted documents on the host."""
    if not re.search(rb"%PDF-\d\.\d\b", stream.read(1024)):
        return False
    stream.seek(max(0, size - 4096))
    trailer = re.search(rb"startxref\s+(\d{1,19})\s+%%EOF[\x00\s]*\Z", stream.read(4096))
    if not trailer or not 0 < (offset := int(trailer[1])) < size:
        return False
    stream.seek(offset)
    # A traditional cross-reference table or an indirect cross-reference stream.
    return bool(re.match(rb"\s*(?:xref\b|\d+\s+\d+\s+obj\b)", stream.read(80)))


def _stamp(name: str):
    try:
        path = attached.output_path(name)
        if path is None:
            return None
        stream = attached._open_output(name)
        if stream is None:
            return None
        with stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or not info.st_size:
                return None
            if path.suffix.lower() == ".pdf" and not _pdf_envelope(stream, info.st_size):
                return None
            return info.st_ino, info.st_mtime_ns, info.st_size
    except (OSError, RuntimeError):
        pass
    return None


@dataclass
class Delivery:
    before: dict
    reviewed: bool = False
    executions: int = 0

    @classmethod
    def start(cls, request, tools):
        names = destinations(request) if WRITERS.intersection(tools) else ()
        return cls({name: _stamp(name) for name in names})

    def missing(self):
        return [
            name
            for name, old in self.before.items()
            if not (current := _stamp(name)) or old == current
        ]

    def progress(self, name, remaining=None):
        """Leave room to produce the file after discovery, before a final-answer retry."""
        if not self.before or name not in {"run_python", "run_shell"} or self.reviewed:
            return ""
        self.executions += 1
        if remaining == 0 or (self.executions != 2 and remaining != 1) or not (missing := self.missing()):
            return ""
        if remaining == 1:
            return ("\nWorkspace check: last execution available. Still missing: " + ", ".join(missing[:5])
                    + ". Create and verify the file in the same execution if possible. "
                    "Do not repeat external actions.")
        return ("\nWorkspace check: no new complete output verified yet for "
                + ", ".join(missing[:5])
                + ". Use what you learned to create and reopen the missing files. "
                "If blocked, report the specific problem. Do not repeat external actions.")

    def review(self, answer, used, messages):
        if self.reviewed or not self.before or not WRITERS.intersection(used):
            return ""
        if re.search(
            r"\b(?:cannot|can['’]t|unable|denied|didn['’]t|couldn['’]t|failed|not allowed)\b",
            answer,
            re.I,
        ):
            return ""
        if any(
            m.get("role") == "tool"
            and re.search(
                r"denied|not approve|not allowed|permission required",
                str(m.get("content", "")),
                re.I,
            )
            for m in messages
        ):
            return ""
        missing = self.missing()
        if not missing:
            return ""
        self.reviewed = True
        return (
            "A new, complete file could not be verified in /app/uploads/outputs for "
            + ", ".join(missing)
            + ". Finish only the missing local file work. Reopen the result and check its contents. Do not repeat external actions "
            "or bypass denied access. If blocked, explain what remains."
        )
