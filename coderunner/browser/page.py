"""A page as compact text for a model: the accessibility tree rendered with numbered elements, and the
changes between two renderings."""

from __future__ import annotations

import base64
import contextlib
import difflib
import json
import re
import urllib.parse
from typing import Any

INTERACTIVE = frozenset({
    "link", "button", "textbox", "searchbox", "combobox", "checkbox", "radio", "menuitem",
    "menuitemcheckbox", "menuitemradio", "tab", "option", "switch", "slider", "spinbutton", "listbox",
})
# A browser's own date and time fields, by their accessibility roles, and the role each is shown with. Left out,
# only their parts were numbered (day, month and year boxes), which take no typed text.
PICKERS = {"Date": "date", "DateTime": "datetime", "InputTime": "time"}
INLINE = frozenset({"strong", "emphasis", "mark", "subscript", "superscript", "time", "code", "abbr",
                    "insertion", "deletion"})
CHECKABLE = frozenset({"checkbox", "radio", "switch", "menuitemcheckbox", "menuitemradio"})
IMAGES = frozenset({"image", "img"})     # their alternative text is read like text (an airline's logo)
# Containers whose name can be content: booking.com puts a flight's price in a region's name, with no text
# inside. The name is read like text, and text inside that only repeats it is skipped.
NAMED = frozenset({"region", "group", "article", "figure", "status", "alert", "note", "cell", "gridcell",
                   "listitem", "term", "definition", "math", "timer", "log"})
# Page text returned at once; the rest is a call away (more=true, start=<text>, browser_find). On a local
# planner every 1,000 tokens of page text cost about 2 s a step to read: 12,000 characters were 6 s.
PAGE_CHARS = 7000
SHOWN_REMOVED = 5           # removed lines listed per change; more are counted
CHANGES_SHARE = 0.7         # changes longer than this share of the page are sent as the whole page
SMALL_PAGE = 1500           # below this size a page's changes are always sent as changes
LINK_CHARS = 60             # link addresses are cut to this
RESULT_LINK_CHARS = 120     # a search result's address, taken out of the engine's redirect (link_target)
FOOTERS = frozenset({"contentinfo"})     # a page's footer: shown as one line unless the whole page is asked for
# Landmarks whose lines render_ax records (marks): the main content, and menus that a long page shows as one line.
REGIONS = frozenset({"main", "navigation"})
MENU_KEPT = 400             # a menu shorter than this is shown as it is
HEAD_SHARE = 0.25           # of a long page's text, at most this share goes to what comes before its main content
NEAR_CHARS = 1500           # at most, for the lines around the element last used when they fall past the cut
LATER_CONTROLS = 400        # characters of controls (not links) past the cut, named after it
MORE = ("browser_snapshot more=true reads on, start=<text> reads from a later line, browser_find searches the whole "
        "page, browser_list reads a list of results one line per item; scrolling does not change this text")
DRAWN_TEXT = 300            # a pointer-cursor box with more text than this is a region, not a control
DRAWN_NAME = 100            # a drawn control's name, taken from its text, is cut to this
ELEMENT = re.compile(r'^\[(\d+)\] (\w+)(?: ("(?:[^"\\]|\\.)*"))?')
# A data table's row is one line, its cells in order between CELL_GAP, the header row the same way: read one cell
# per line, a row of three figures under three column names far above it gave the figures with nothing saying
# which column each was in (a model took the third column's figure for the first's). Chrome tells data tables
# from layout ones: only a data table's rows have the role "row" (a layout table's are "LayoutTableRow").
CELLS = frozenset({"cell", "gridcell", "columnheader", "rowheader"})
CELL_GAP = " | "
EMPTY_CELL = "–"            # an empty cell keeps its place, so the cells after it stay under their column names
NOT_IN_ROW = INTERACTIVE | {"heading", "row", "table", "grid", "treegrid"}   # a row holding these keeps its lines


def ax_value(field: Any) -> Any:
    return field.get("value") if isinstance(field, dict) else None


def squash(text: str) -> str:
    return " ".join(text.split())


def cut(text: str, limit: int, changes: bool = False) -> str:
    if len(text) <= limit:
        return text
    if changes:
        return text[:limit] + f"\n… [{len(text) - limit} more characters of changes; browser_snapshot reads the page]"
    return text[:limit] + f"\n… [{len(text) - limit} more characters: {MORE}]"


def _element_name(line: str) -> str:
    match = ELEMENT.match(line)
    if not match or not match.group(3):
        return ""
    try:
        return str(json.loads(match.group(3)))
    except ValueError:
        return ""


def _menu_line(lines: list[str], name: str) -> str:
    """A long menu as one line: how many links it holds and the first few, so the model knows what is there."""
    names = [n for n in (_element_name(line) for line in lines) if n]
    first = ", ".join(n[:30] for n in names[:3]) + (", …" if len(names) > 3 else "")
    label = f" {json.dumps(name[:40], ensure_ascii=False)}" if name else ""
    return (f"[menu{label} with {sum(bool(ELEMENT.match(line)) for line in lines)} links and buttons"
            + (f" ({first})" if first else "") + "; browser_find searches it]")


def fit(lines: list[str], limit: int, marks: dict | None = None, near: int | None = None) -> tuple[str, int]:
    """A page's lines in at most about `limit` characters, the most useful first: long menus as one line each, a
    short share for what comes before the main content, then the main content, and the lines around line `near`
    (the element last used) when they would fall past the cut. Returns the text and the index of the line after
    the last one shown in order, where reading on (more=true) starts.

    Nothing is renumbered or forgotten: an element left out keeps its number, browser_find finds it, and the
    controls (not links) past the cut are named after it."""
    text = "\n".join(lines)
    if len(text) <= limit:
        return text, len(lines)
    marks = marks or {}
    menus: dict[int, tuple[int, str]] = {}
    for start, end, name in marks.get("navigation", []):
        size = sum(len(line) + 1 for line in lines[start:end])
        if size > MENU_KEPT and not (near is not None and start <= near < end) and \
                end > menus.get(start, (start, ""))[0]:
            menus[start] = (end, name)
    # Entries: (first line, line after it, text): a line of the page, or a menu shown as one line.
    entries: list[tuple[int, int, str]] = []
    longest = max(limit // 3, 200)          # a paragraph longer than this is cut, so it cannot take all the room
    i = 0
    while i < len(lines):
        if i in menus:
            end, name = menus[i]
            entries.append((i, end, _menu_line(lines[i:end], name)))
            i = end
        else:
            line = lines[i]
            if len(line) > longest:
                line = line[:longest] + " … [line cut; browser_find reads it whole]"
            entries.append((i, i + 1, line))
            i += 1
    sizes = [len(entry[2]) + 1 for entry in entries]
    if sum(sizes) <= limit:
        return "\n".join(entry[2] for entry in entries), len(lines)
    chosen: set[int] = set()

    def take(first: int, stop: int, room: float) -> tuple[int, int]:
        used, at = 0, first
        while at < stop and used + sizes[at] <= room:
            chosen.add(at)
            used += sizes[at]
            at += 1
        return at, used

    def position(line: int | None) -> int | None:
        if line is None:
            return None
        return next((k for k, entry in enumerate(entries) if entry[0] <= line < entry[1]), None)

    mains = sorted(marks.get("main", []), key=lambda m: m[0] - m[1])      # the largest first
    main = position(mains[0][0]) if mains and mains[0][1] - mains[0][0] > 0 else None
    focus = position(near)
    used = 0
    if main:
        _, used = take(0, main, limit * HEAD_SHARE)
    reserve = min(NEAR_CHARS, limit // 4) if focus is not None else 0
    end, more = take(main or 0, len(entries), limit - used - reserve)
    used += more
    if focus is not None and focus not in chosen:
        take(max(end, focus - 3), len(entries), limit - used)
    elif reserve:
        end, more = take(end, len(entries), limit - used)
        used += more
    out: list[str] = []
    previous = -1
    for k in sorted(chosen):
        if k != previous + 1:
            out.append(f"… [{entries[k][0] - entries[previous + 1][0]} lines left out]")
        out.append(entries[k][2])
        previous = k
    after = [entry for k, entry in enumerate(entries) if k > previous]
    if after:
        rest = sum(len(entry[2]) + 1 for entry in after)
        elements = sum(bool(ELEMENT.match(line)) for line in lines[after[0][0]:])
        out.append(f"… [{rest} more characters" + (f" with {elements} element{'s' * (elements != 1)}" if elements else "")
                   + f": {MORE}]")
        controls, size = [], 0
        for line in lines[after[0][0]:]:
            match = ELEMENT.match(line)
            if match and match.group(2) != "link":
                item = line.split(" -> ")[0][:100]
                if size + len(item) > LATER_CONTROLS:
                    break
                controls.append(item)
                size += len(item) + 2
        if controls:
            out.append("Controls further down: " + "; ".join(controls))
    return "\n".join(out), entries[end - 1][1] if end else 0


def _web_address(text: str) -> bool:
    """A whole http(s) address: a host with a dot in it (a redirect cut short decodes to "https://ta")."""
    if not text or len(text) > 2048 or any(c.isspace() or ord(c) < 32 or c in '<>"' for c in text):
        return False
    try:
        parts = urllib.parse.urlsplit(text)
        parts.port                                      # noqa: B018 - a port that is not a number raises
    except ValueError:
        return False
    host = parts.hostname or ""
    return parts.scheme in ("http", "https") and ("." in host.strip(".") or ":" in host)


def _engine(host: str, name: str) -> bool:
    """A search engine's own host: bing.com and its subdomains, google.com or google.co.in, ..."""
    if name == "google":
        return re.fullmatch(r"(?:[\w-]+\.)*google\.(?:com?\.)?[a-z]{2,3}", host) is not None
    return host == f"{name}.com" or host.endswith(f".{name}.com")


def link_target(url: str) -> str:
    """Where a link leads: the address inside a search engine's redirect (Bing /ck/a?…&u=a1<URL-safe base64>,
    DuckDuckGo /l/?uddg=<address>, Google /url?q=<address>), else the link itself. Shown the redirect cut short,
    a planner made up the result addresses it wanted to read: 18 of 35 web_read addresses failed in one bench, 9
    of them 404s. Only a value that is a whole http(s) address is taken; anything else leaves the link as it is."""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return url
    host, path = (parts.hostname or "").lower(), parts.path
    query = urllib.parse.parse_qs(parts.query, keep_blank_values=True)
    found = ""
    if _engine(host, "bing") and path == "/ck/a":
        value = (query.get("u") or [""])[0]
        if value.startswith("a1") and re.fullmatch(r"[A-Za-z0-9_-]+", value[2:]):
            with contextlib.suppress(ValueError, UnicodeDecodeError):
                found = base64.urlsafe_b64decode(value[2:] + "=" * (-len(value[2:]) % 4)).decode("utf-8")
    elif _engine(host, "duckduckgo") and path in ("/l", "/l/"):
        found = (query.get("uddg") or [""])[0]
    elif _engine(host, "google") and path == "/url":
        found = (query.get("q") or query.get("url") or [""])[0]
    return found if _web_address(found) else url


def cut_address(url: str, limit: int) -> str:
    """An address in at most about `limit` characters. Tracking parameters fill most long links and the path says
    where a link goes, so the parameters go first ("?…"); a path longer than the limit is cut."""
    if len(url) <= limit:
        return url
    path = url.split("?", 1)[0]
    return path + "?…" if "?" in url and len(path) < limit else url[:limit - 1] + "…"


def short_url(url: str, page_url: str, link_chars: int = LINK_CHARS) -> str:
    """A link's address as shown: where it leads (link_target), on the same site as the page its path. A search
    result's address keeps its whole path up to RESULT_LINK_CHARS, so the model can open it again; other links
    are cut to the calling browser’s link budget."""
    target_url = link_target(url)
    limit = RESULT_LINK_CHARS if target_url != url else link_chars
    url = target_url
    target, page = urllib.parse.urlsplit(url), urllib.parse.urlsplit(page_url)
    if target.scheme in ("http", "https") and (target.scheme, target.netloc) == (page.scheme, page.netloc):
        url = urllib.parse.urlunsplit(("", "", target.path or "/", target.query, target.fragment))
    return cut_address(url, limit)


def _element_line(ref: int, role: str, name: str, node: dict, props: dict, page_url: str, secret: bool,
                  link_chars: int) -> str:
    line = f"[{ref}] {role}"
    if name:
        line += " " + json.dumps(name[:200], ensure_ascii=False)
    value = ax_value(node.get("value"))
    if secret:
        line += " (password field: the owner fills it in, use handoff)"
    elif value not in (None, "") and str(value) != name:
        line += " value=" + json.dumps(str(value)[:200], ensure_ascii=False)
    checked = props.get("checked")
    if role in CHECKABLE and checked is not None:
        line += {"true": " checked", "mixed": " mixed"}.get(str(checked).lower(), " unchecked")
    if role in ("radio", "menuitemradio") and str(checked).lower() == "true":
        line += " (current choice)"
    if props.get("expanded") is not None:
        line += " expanded" if props["expanded"] in (True, "true") else " collapsed"
    if props.get("pressed") is not None:
        line += {"true": " pressed", "mixed": " mixed"}.get(str(props["pressed"]).lower(), " unpressed")
    for flag in ("selected", "disabled"):
        if props.get(flag) in (True, "true"):
            line += f" {flag}"
    if role == "link" and props.get("url"):
        line += " -> " + short_url(str(props["url"]), page_url, link_chars)
    return line


def _subtree_text(by_id: dict, root: str, limit: int) -> str:
    """The words inside an element as read out: its text and its pictures' alternative text, up to `limit`."""
    words: list[str] = []
    size, stack = 0, list(reversed(by_id[root].get("childIds") or []))
    while stack and size <= limit:
        node = by_id.get(stack.pop())
        if node is None:
            continue
        role = str(ax_value(node.get("role")) or "")
        if role == "StaticText" or role in IMAGES:
            text = squash(str(ax_value(node.get("name")) or ""))
            if text:
                words.append(text)
                size += len(text) + 1
            if role == "StaticText":
                continue
        stack.extend(reversed(node.get("childIds") or []))
    return " ".join(words)


def _row_cells(by_id: dict, row: str, clickable: frozenset | set) -> list[str] | None:
    """The text of a table row's cells in order, or None when the row is not plain text (it holds a link, a
    button, a heading, a box the page draws as a control, a grid cell that is itself the control, or a table of
    its own: those keep their own lines and numbers) or has fewer than two cells."""
    cells: list[str] = []
    stack = list(reversed(by_id[row].get("childIds") or []))
    while stack:
        node = by_id.get(stack.pop())
        if node is None:
            continue
        role = str(ax_value(node.get("role")) or "")
        if role in CELLS:
            if role == "gridcell" and _picked_cell(by_id, node):
                return None                 # a calendar's days are controls: each keeps its line and number
            words, inside = [], list(reversed(node.get("childIds") or []))
            while inside:
                part = by_id.get(inside.pop())
                if part is None:
                    continue
                kind = str(ax_value(part.get("role")) or "")
                props = {p.get("name"): ax_value(p.get("value")) for p in part.get("properties", [])}
                if (kind in NOT_IN_ROW and not part.get("ignored")) or part.get("backendDOMNodeId") in clickable \
                        or props.get("editable") in ("richtext", "plaintext"):
                    return None
                if (kind == "StaticText" or kind in IMAGES) and not part.get("ignored"):
                    text = squash(str(ax_value(part.get("name")) or ""))
                    if text:
                        words.append(text)
                    if kind == "StaticText":
                        continue
                inside.extend(reversed(part.get("childIds") or []))
            text = " ".join(words) or squash(str(ax_value(node.get("name")) or ""))
            cells.append(text or EMPTY_CELL)
        elif role in NOT_IN_ROW or role == "StaticText":
            return None                     # text or controls outside the cells: not a plain row
        else:
            stack.extend(reversed(node.get("childIds") or []))
    if len(cells) < 2 or all(cell == EMPTY_CELL for cell in cells):
        return None
    return cells


def _drawn_control(by_id: dict, node: dict, props: dict, clickable: frozenset | set) -> str | None:
    """The role of a control the page draws without saying what it is, which the model could not act on: a box
    typed into that is not a form field (a chat's message box, contenteditable), or a box the page makes
    clickable with its own script and shows with a pointer (a support page's "Chat with us"). None for anything else.
    A clickable box holding links or buttons of its own is a card, whose controls are numbered instead."""
    if node.get("ignored"):
        return None
    if props.get("editable") in ("richtext", "plaintext") and props.get("focusable") in (True, "true"):
        return "textbox"
    if node.get("backendDOMNodeId") in clickable and not _count_controls(by_id, node["nodeId"]):
        return "button"
    return None


def render_ax(nodes: list[dict], page_url: str = "", secret: frozenset | set = frozenset(),
              numbers: dict | None = None, whole: bool = False, marks: dict | None = None,
              clickable: frozenset | set = frozenset(), link_chars: int = LINK_CHARS) -> tuple[str, dict]:
    """Compact text for an Accessibility.getFullAXTree result.

    Headings become "# name", interactive elements "[N] role "name" ...", images
    their alternative text, and other text is joined per block. Text equal to
    the line just above it (a label under its control, a paragraph shown twice)
    is dropped; repeated text elsewhere is kept, since in lists of results each
    entry's "Direct" or "2h 55m" belongs to it. Returns (text, refs) where refs
    maps N to the element's backendDOMNodeId, role and name.

    numbers ({"next": N, "ids": {backendDOMNodeId: N}}) keeps an element's
    number across renderings of the same document, so a model can act on a
    number it saw earlier and changes between renderings stay small.

    The footer (dozens of links on most sites) is one line unless whole is set.

    marks, when given, is filled with the lines of the main content and of menus: {"main": [(first line, line
    after it, name)], "navigation": [...]}, which fit() uses to put the main content first.

    clickable holds the backendDOMNodeIds of boxes the page shows with a pointer cursor (the outermost of each):
    those without controls of their own are numbered as buttons, named by their text. Boxes typed into that are
    not form fields (contenteditable) are numbered as textboxes.
    """
    numbers = numbers if numbers is not None else {"next": 1, "ids": {}}
    by_id = {node["nodeId"]: node for node in nodes}
    roots = [node["nodeId"] for node in nodes if node.get("parentId") not in by_id]
    lines: list[str] = []
    refs: dict[int, dict] = {}
    last = [""]                     # the text of the line above: an element's name or a text block
    last_row = [False]              # whether that line is a table row: two equal rows are two rows (two charges)
    parts: list[str] = []
    owner: list[Any] = [None]

    def number(backend: int, role: str, name: str) -> int:
        ref = numbers["ids"].get(backend)
        if ref is None or ref in refs:
            ref = numbers["ids"][backend] = numbers["next"]
            numbers["next"] += 1
        refs[ref] = {"backend": backend, "role": role, "name": name, "password": backend in secret}
        return ref

    def emit(line: str, text: str, row: bool = False) -> None:
        lines.append(line)
        last[0] = text
        last_row[0] = row

    def flush() -> None:
        text = squash("".join(parts))
        parts.clear()
        owner[0] = None
        if text and text != last[0]:
            emit(text, text)

    # Iterative depth-first walk: (node id, text block owner, name that already covers the text).
    stack: list[tuple[str, Any, str]] = [(root, None, "") for root in reversed(roots)]
    while stack:
        node_id, block, covered = stack.pop()
        if node_id is None:                 # the end of a landmark (see REGIONS): block is (role, first line, name)
            flush()
            if marks is not None:
                marks.setdefault(block[0], []).append((block[1], len(lines), block[2]))
            continue
        node = by_id.get(node_id)
        if node is None:
            continue
        children = node.get("childIds") or []
        role = str(ax_value(node.get("role")) or "")
        raw_name = str(ax_value(node.get("name")) or "")
        name = squash(raw_name)

        def descend(new_block: Any, new_covered: str) -> None:
            stack.extend((child, new_block, new_covered) for child in reversed(children))

        if node.get("ignored"):
            descend(block, covered)
        elif role in FOOTERS and not whole:
            flush()
            emit(f"[footer with {_count_controls(by_id, node_id)} links and buttons; browser_find searches it]", "")
        elif role == "StaticText" or (role in IMAGES and name):
            if name and not (covered and name in covered):
                if block != owner[0]:
                    flush()
                    owner[0] = block
                parts.append(raw_name if role == "StaticText" else f" {raw_name} ")
        elif role == "LineBreak":
            flush()
        elif role == "InlineTextBox":
            continue
        elif role == "heading":
            flush()
            props = {p.get("name"): ax_value(p.get("value")) for p in node.get("properties", [])}
            if name:
                try:
                    level = min(max(int(props.get("level") or 1), 1), 6)
                except (TypeError, ValueError):
                    level = 1
                emit("#" * level + " " + name, name)
            descend(node_id, name)
        elif (role in INTERACTIVE or role in PICKERS) and node.get("backendDOMNodeId"):
            flush()
            props = {p.get("name"): ax_value(p.get("value")) for p in node.get("properties", [])}
            role = PICKERS.get(role, role)
            ref = number(node["backendDOMNodeId"], role, name)
            # Keep focus evidence local to the broker. Moving focus alone must
            # not make a fresh snapshot look like new page content.
            if (role in {"textbox", "searchbox", "combobox"} and node["backendDOMNodeId"] not in secret
                    and props.get("editable") in ("plaintext", "richtext")
                    and not props.get("disabled") and not props.get("readonly")):
                refs[ref]["text_focus"] = props.get("focused") is True
            for key in ("checked", "expanded", "selected", "pressed"):
                if props.get(key) in (True, False, "true", "false"):
                    refs[ref][key] = props[key] in (True, "true")
            if role == "link" and props.get("url"):
                refs[ref]["url"] = str(props["url"])
            line = _element_line(ref, role, name, node, props, page_url,
                                 node["backendDOMNodeId"] in secret, link_chars)
            # Chromium exposes native selects and editable autocomplete fields
            # as comboboxes. Only the former own a native MenuListPopup.
            if role == "combobox" and any(ax_value(by_id.get(child, {}).get("role")) == "MenuListPopup"
                                           for child in node.get("childIds", [])):
                line += " (select only to change, never click)"
            emit(line, name)
            if role not in ("textbox", "searchbox", *PICKERS.values()) and not props.get("editable"):
                descend(node_id, name)      # the value is already shown; skip editor internals
        elif node.get("backendDOMNodeId") and role not in ("StaticText", "InlineTextBox", "RootWebArea") and \
                (drawn := _drawn_control(by_id, node, {p.get("name"): ax_value(p.get("value"))
                                                       for p in node.get("properties", [])}, clickable)) and \
                (len(text := name or _subtree_text(by_id, node_id, DRAWN_TEXT)) <= DRAWN_TEXT or drawn == "textbox"):
            flush()
            text = text[:DRAWN_NAME]
            ref = number(node["backendDOMNodeId"], drawn, text)
            refs[ref]["drawn"] = True
            emit(_element_line(ref, drawn, text, node, {}, page_url, False, link_chars), text)   # its text is its name
        elif role == "gridcell" and node.get("backendDOMNodeId") and _picked_cell(by_id, node) and \
                (text := name or _subtree_text(by_id, node_id, DRAWN_TEXT)):
            flush()
            props = {p.get("name"): ax_value(p.get("value")) for p in node.get("properties", [])}
            text = text[:DRAWN_NAME * 2]
            ref = number(node["backendDOMNodeId"], role, text)
            emit(_element_line(ref, role, text, node, props, page_url, False, link_chars), text)
            descend(node_id, text)
        elif role == "row" and (cells := _row_cells(by_id, node_id, clickable)) is not None:
            flush()
            line = CELL_GAP.join(cells)
            if line != last[0] or last_row[0]:
                emit(line, line, row=True)
        elif role in INLINE:
            descend(block, covered)
        elif role in REGIONS:
            flush()
            stack.append((None, (role, len(lines), name), ""))     # popped after everything inside
            descend(node_id, covered)
        elif role in NAMED and name and not (covered and name in covered):
            if owner[0] is not None:
                flush()
            owner[0] = node_id
            parts.append(f" {raw_name} ")
            descend(node_id, name)
        else:
            descend(node_id, covered)
    flush()
    return "\n".join(lines), refs


def _picked_cell(by_id: dict, node: dict) -> bool:
    """A grid cell that is itself the control: focusable, with no link or button inside to number instead. A
    travel site's calendar days are buttons given the grid cell role ("Choose Friday, January 15"); read as text
    with no number, the model guessed numbers for them (2 of 20 unknown-number failures in a day's runs)."""
    if node.get("ignored"):
        return False
    focusable = any(p.get("name") == "focusable" and ax_value(p.get("value")) in (True, "true")
                    for p in node.get("properties", []))
    return focusable and not _count_controls(by_id, node["nodeId"])


def _count_controls(by_id: dict, root: str) -> int:
    count, stack = 0, [root]
    while stack:
        node = by_id.get(stack.pop())
        if node is None:
            continue
        count += str(ax_value(node.get("role")) or "") in INTERACTIVE and not node.get("ignored")
        stack.extend(node.get("childIds") or [])
    return count


def page_changes(before: list[str], after: list[str]) -> str | None:
    """What changed between two renderings of a page: added lines (+), removed lines (-) and the line above
    each change for orientation. None when the changes are not much shorter than the page itself."""
    matcher = difflib.SequenceMatcher(None, before, after, autojunk=False)
    out: list[str] = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            continue
        if j1 > 0:
            out.append("  " + after[j1 - 1])
        removed = before[i1:i2]
        out += ["- " + line for line in removed[:SHOWN_REMOVED]]
        if len(removed) > SHOWN_REMOVED:
            out.append(f"- … {len(removed) - SHOWN_REMOVED} more lines")
        out += ["+ " + line for line in after[j1:j2]]
    changes, page = "\n".join(out), "\n".join(after)
    return None if len(page) > SMALL_PAGE and len(changes) > CHANGES_SHARE * len(page) else changes


def continuation(page: str) -> tuple[str, int] | None:
    """Return one unambiguous expansion control without repeating page text."""
    controls = re.findall(r'^\[(\d{1,8})\] (?:link|button) "(?:show|load|view) ([1-9]\d{0,5}) more [\w-]+"(?: -> .*)?$',
                          page, re.I | re.M)
    if len(controls) == 1:
        ref, remaining = controls[0]
        return ref, int(remaining)
    return None
