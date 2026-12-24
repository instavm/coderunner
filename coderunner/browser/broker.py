"""Guarded control of the user's local browser.

The broker drives a Chromium-family browser on the host, with a dedicated
profile and (normally) a visible window the owner can watch and take over.
The model gets a small action API (open, read, click, type, ...) and never
raw CDP, script evaluation, cookies or storage. Every action passes Policy:

  browser.navigate   opening a URL or going back
  browser.read       snapshot, screenshot, tab list, scrolling
  browser.interact   clicks, typing and key presses
  browser.sensitive  the same when the step commits something: the decision
                     model (or the assistant model) judges each click (but a
                     plain link to another page, see links.py), typed
                     entry and Enter in its page context; payment fields, web
                     chat clients and labels too long to show are always
                     sensitive (one-time approval only)
  browser.password   typing into password / one-time-code fields (denied by
                     default: the owner does that through handoff)

Navigations inside attached tabs (links, redirects, form posts) are checked
too: document requests to localhost or private networks fail unless the host
is in browser.allow, so a page cannot steer the browser into the owner's LAN.
Page content is untrusted and returned as data only.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import contextlib
import datetime
import hashlib
import ipaddress
import json
import re
import socket
import subprocess
import time
import urllib.parse
from typing import Any, Awaitable, Callable

from ..safety import decision
from ..core import paths
from ..safety.policy import Action, Decision, _matches, current_run
from . import identity as browser_identity
from . import launcher as default_launcher
from .cdp import CDPError, CDPPipe
from .errors import HEADLESS_HANDOFF, BrowserError
from .links import plain_link
from .page import INTERACTIVE, LINK_CHARS, PAGE_CHARS, PICKERS, ax_value, continuation, cut, fit, page_changes, render_ax, short_url, squash
from .scripts import (ANCESTORS_JS, CONTAINS_JS, DATE_FIELD_JS, DESCRIBE_JS, FIELD_FOCUSED_JS, FIELD_NOW_JS,
                      FIELD_TEXT_JS, FOCUSED_JS, INSERTION_JS,
                      LIST_JS, OPTIONS_JS, SCROLL_JS, SELECT_ALL_JS, SELECT_OPTION_JS, SELECTION_KEPT_JS,
                      SETTLE_JS, SLIDER_JS)
from .urls import is_local_ip, local_problem, page_host, parse_url, same_site
from .walls import WALL_JS, classify



NAV_TIMEOUT = 20.0
MAX_TABS = 3                # tabs of the assistant's own kept open, including forms and pending reads (three
                            # shopping pages already filled the sandbox's 2 GB)
TABS_AFTER_TASK = 1         # and what a finished task leaves open: the page it ended on
# Two tasks at once each keep their own tabs (see _scope). Where both work on the same site, a step of one
# waits this long after a step of the other: a person with two windows does not click in both at once, and a
# site is not sent two tasks' requests on top of each other.
SAME_SITE_GAP = 2.0
# Reading a page, opening one, looking: done again from the start costs nothing, so a browser that had to be
# brought back is not the model's or the owner's business. A click or typed text is not repeated behind
# anyone's back: the model is told the page was reopened and looks again.
REPEATABLE = {"open", "navigate", "snapshot", "tabs", "items", "find", "screenshot", "back", "scroll"}
ATTACH_TIMEOUT = 8.0        # a tab that does not answer in this long is not coming


def plainly(exc: Exception) -> str:
    """A browser fault in the owner's terms: what happened on the page, never how the browser is driven."""
    text = str(exc)
    if "timed out" in text:
        return "The page did not respond in time."
    if "crashed" in text or "closed" in text or "not running" in text or "Target closed" in text:
        return "The page stopped responding and was closed. Open it again."
    return "The browser could not do that on this page."
NAV_START_WINDOW = 0.5      # how long a click or key press gets to start a navigation
# A hand-off (a sign-in, a CAPTCHA, a code): the page is looked at again every HANDOFF_RECHECK seconds (its
# address and whether a password box or a CAPTCHA is still there; no model), and the step counts as done when it
# shows so. After HANDOFF_WAIT the thread says what the task waits for and what it has so far, and it waits on
# up to HANDOFF_MOST in all before carrying on without the step. It used to give up silently at ten minutes.
HANDOFF_WAIT = 600
# The sandbox's own services on its loopback (its API, code kernels, Playwright, screen), never opened as a page.
SANDBOX_PORTS = {8222, 8888, 3000, 5900}
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
HANDOFF_RECHECK = 20.0
HANDOFF_MOST = 1800
LOOKS_DONE = "The page changed; it looks done."
STILL_WAITING = "I'm still waiting for you on the computer: {reason}"
# The owner's turn on the screen ("Take control" in the app). Until they hand it back, a task's browser step
# waits: it used to go on clicking under their hands. Then the step reads the page as they left it instead of
# acting on element numbers read before they changed it.
PAUSED = "Paused while you have control"
HANDED_BACK = ("The owner had control of the browser and handed it back. Your step was not taken. This is the page "
               "as they left it: carry on from here, and do not redo what they did.")
HANDED_BACK_READ = ("The owner had control of the browser and handed it back. This is the page as they left it: "
                    "carry on from here, and do not redo what they did.")
# The owner taking the screen while a step was already under way (its check, an approval, suggestions loading):
# the step stops where it is and goes back to the task, rather than waiting and then clicking what it had planned
# on a page they may have changed.
OWNER_TOOK = ("The owner took control of the browser while this step was under way, and it was not taken. Your "
              "next browser step waits until they hand it back, then gets the page as they left it.")
OWNER_TOOK_PICK = ("The text was typed, but the owner took control of the browser before a suggestion was picked, "
                   "and none was. Your next browser step waits until they hand it back, then gets the page as they "
                   "left it.")
OWNER_TURN_MOST = 1800      # a turn nobody hands back (the app was closed) lapses after this long
PAUSE_TICK = 15.0           # a wait for the owner moves the task's time limit on as it goes, not only at its end
NOT_PAUSED = frozenset({"start", "handoff"})        # a hand-off is the owner's turn already
LOOKS = frozenset({"snapshot", "screenshot", "find", "items", "tabs"})   # only read: done as asked after a turn
SPAWN_WINDOW = 10.0         # popups opened by an action follow its navigation rules for this long
RETIRED_KEPT = 2000         # element numbers a page no longer has, remembered per tab (see _rebound)


def same_page(url: str) -> str:
    """A page's address without its fragment: where a retired element number may still be meant."""
    return str(url or "").split("#", 1)[0]


def _not_counted(ctx, since: float) -> float:
    """Time since `since` went on waiting for the owner, so the task's time limit moves on by it
    (RunContext.pause). Returns now, to count from next."""
    now = time.monotonic()
    pause = getattr(ctx, "pause", None)
    if callable(pause):
        pause(now - since)
    return now

# Web chat clients: anything typed or clicked there could message people or answer
# an approval request on a paired channel, so every interaction is sensitive.
MESSAGING_HOSTS = ("web.telegram.org", "*.web.telegram.org", "web.whatsapp.com", "messages.google.com",
                   "signal.org", "*.signal.org", "discord.com", "*.discord.com", "discordapp.com",
                   "*.discordapp.com", "slack.com", "*.slack.com")
FIND_SCAN_CHARS = 400_000   # browser_find reads the whole page, not just the first snapshot screenful
LIST_ITEMS = 40             # items of a page's main list given at once
LIST_ITEM_CHARS = 300       # of each item's text
FIND_LIMIT = 40             # matching lines returned
FIND_AFTER = 8              # lines shown after each of the first matches: a result card's price, rating
FIND_DETAILED = 5           # and room follow its name (booking.com: 4-8 lines below)
CLICK_ATTEMPTS = 3          # clicks nobody approved are re-checked when the page moves under them
CLICK_SETTLE = 0.4          # seconds to let overlays and hover effects settle before re-checking
# Where in an element a click by number goes, as fractions of its visible box: the middle, then nearer the edges.
CLICK_POINTS = ((0.5, 0.5), (0.5, 0.2), (0.5, 0.8), (0.2, 0.5), (0.8, 0.5), (0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8))
SECRET_AUTOCOMPLETE = frozenset({"current-password", "new-password", "one-time-code"})
FRAME_TAGS = frozenset({"iframe", "frame", "object", "embed"})
KEYS = {  # name -> (windows virtual key code, text)
    "Enter": (13, "\r"), "Tab": (9, ""), "Escape": (27, ""), "ArrowDown": (40, ""), "ArrowUp": (38, ""),
    "ArrowLeft": (37, ""), "ArrowRight": (39, ""), "Home": (36, ""), "End": (35, ""), "Backspace": (8, ""),
    "Delete": (46, ""), "PageDown": (34, ""), "PageUp": (33, ""), "Space": (32, " "),
}
ACTIVATING_KEYS = frozenset({"Enter", "Space"})   # press the focused control, or submit its form
CHOOSING_KEYS = frozenset({"ArrowDown", "ArrowUp", "Home", "End", "PageDown", "PageUp"})   # in a focused dropdown
MODIFIERS = {"Alt": 1, "Control": 2, "Meta": 4, "Shift": 8}
# Key combinations a model may press: editing and focus keys, as named editing commands, which is how Chrome on
# macOS takes them from outside (Playwright sends them so too). Copy, cut and paste would reach the owner's
# clipboard, and the browser's own shortcuts (tabs, windows, address bar) are not the page's: neither is here.
CHORDS = {
    ("Control", "a"): "selectAll", ("Meta", "a"): "selectAll", ("Control", "z"): "undo", ("Meta", "z"): "undo",
    ("Control", "Shift", "z"): "redo", ("Meta", "Shift", "z"): "redo",
    ("Alt", "Backspace"): "deleteWordBackward", ("Control", "Backspace"): "deleteWordBackward",
    ("Alt", "Delete"): "deleteWordForward", ("Control", "Delete"): "deleteWordForward",
    ("Backspace", "Meta"): "deleteToBeginningOfLine",
    ("ArrowLeft", "Shift"): "moveLeftAndModifySelection", ("ArrowRight", "Shift"): "moveRightAndModifySelection",
    ("ArrowUp", "Shift"): "moveUpAndModifySelection", ("ArrowDown", "Shift"): "moveDownAndModifySelection",
    ("Home", "Shift"): "moveToBeginningOfLineAndModifySelection",
    ("End", "Shift"): "moveToEndOfLineAndModifySelection", ("Shift", "Tab"): "",
}
SLIDER_PRESSES = 200        # arrow keys at most to move a slider drawn by the page's script
KEYSTROKE_CHARS = 100       # typed key by key up to this length, as a person (and Playwright) does; longer is inserted
# Before reading the page after an action, it is read as soon as it is ready (_ready): its document loaded, its
# text no longer changing for SETTLE_QUIET, and the page's own requests that could bring text (scripts, XHR and
# fetch of its own frame to its own site, and a new document for it) that were open then ended, again for as long
# as such requests keep bringing text. Frames in the page and other sites' requests are mostly advertising and
# measurement, which kept a news page waiting to the limit. Until the text first changes after an action it waits
# at most SETTLE_START (typed text often brings suggestions about a second later). The limits in all are the fixed
# waits these signals replaced (seconds).
# Do not stack a full idle wait on an already confirmed effect. These are
# windows for changes to *start*. Requests and ongoing updates still settle.
# An ordinary click has already waited NAV_START_WINDOW for a navigation.
SETTLE_START = {"type": 1.5, "field": 0.25, "field-auto": 0.6, "scroll": 0.25, "click": 0.1}
SETTLE_START_DEFAULT = 0.6
SETTLE_QUIET = 0.3
SETTLE_MOST = 3.0
SETTLE_MOST_LOAD = 8.0      # after a navigation: results pages (flights, shops) fill in for several seconds
# A navigation is done once the document is parsed (DOMContentLoaded); its load event (every picture) is waited
# for within SETTLE_MOST_LOAD, where it used to have NAV_TIMEOUT before the settling began.
PARSED = frozenset({"DOMContentLoaded", "load"})
TEXT_REQUESTS = frozenset({"Document", "Script", "XHR", "Fetch"})   # pictures, fonts and styles bring no text
TEXT_SAME = 8               # characters of text that may come or go (a clock, a counter) on a page that is still
LONG_REQUEST = 3.0          # a request open longer than this (a long poll, a hung beacon) is not waited for
STREAMING = 1.0             # nor one whose answer began this long ago and is still coming (a stream)
NO_CHANGE = "No visible change on the page."
SUGGESTION_WAIT = 1.5       # seconds more for suggestions that are fetched as you type
BLANK_WAIT = 10.0           # a page with no text yet (a bot check, a script-drawn app) gets this long to show some
WALL_WAIT = 8.0             # a bot wall (walls.py) gets this long to let the browser through by itself
WALL_RECHECK = 1.0
DENIED_PERMISSIONS = ("geolocation", "notifications", "camera", "microphone", "midi", "clipboard-read",
                      "display-capture", "idle-detection", "window-management", "local-fonts",
                      "local-network-access", "payment-handler", "nfc")
PASSWORD_HINT = ("This is a password or one-time-code field. The owner types those, never the assistant: "
                 "call handoff(reason) so they can finish it in the CodeRunner browser window.")

# The one picture an item is shown with: inside its link, or in the nearest box around it that holds few pictures
# (a box with many is the whole list).
PICTURE_JS = """function() {
  const big = (im) => { const r = im.getBoundingClientRect(); return r.width >= 60 && r.height >= 60; };
  for (let n = this, up = 0; n && up < 6; n = n.parentElement, up++) {
    const found = [...n.querySelectorAll('img')].filter(big);
    if (found.length > 3) return null;
    if (found.length) {
      found[0].scrollIntoView({block: 'center', inline: 'nearest'});
      const r = found[0].getBoundingClientRect();
      return {x: r.x + scrollX, y: r.y + scrollY, width: r.width, height: r.height};
    }
  }
  return null;
}"""
# The link on the page that leads to an address: the same path, or a path holding the address's last part (a
# product's id, which a results page follows with its own tracking).
LINK_TO_JS = """function(url) {
  let want; try { want = new URL(url); } catch (e) { return null; }
  const last = want.pathname.split('/').filter(Boolean).pop() || '';
  const leads = (a) => { let u; try { u = new URL(a.href); } catch (e) { return false; }
    return u.host.replace(/^www\\./, '') === want.host.replace(/^www\\./, '') &&
      (u.pathname === want.pathname || (last.length >= 6 && u.pathname.includes(last))); };
  const links = [...document.querySelectorAll('a[href]')].filter(leads);
  return links.find((a) => a.querySelector('img')) || links[0] || null;
}"""
CAPTCHA_HINT = ("This field is for a CAPTCHA. Proving there is a person is the owner's step, never the "
                "assistant's: fill in the rest of the form, then call handoff(reason) so they can type it in the "
                "CodeRunner browser window, and carry on when they are done.")
CAPTCHA_FIELD = re.compile(r"captcha|recaptcha|security[ _-]?code[ _-]?image|verification[ _-]?code", re.I)
# Whether the owner's step is still on the page: a password or one-time-code box, or a CAPTCHA, in view. Cheap
# enough to ask every few seconds while a hand-off waits (no page text, no model). reCAPTCHA's corner badge is on
# every page of some sites and is not a step.
CHALLENGE_JS = """(() => {
  const shown = (n) => { const r = n.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const found = document.querySelectorAll('input[type=password], input[autocomplete~="one-time-code"], ' +
    'iframe[src*="captcha" i], iframe[src*="challenges.cloudflare.com"], iframe[title*="captcha" i], ' +
    '[id*="captcha" i], [name*="captcha" i], [class*="captcha" i]');
  return [...found].some((n) => shown(n) && !n.closest('.grecaptcha-badge'));
})()"""


# Elements the accessibility tree numbers by themselves, or that stand for the page: never counted as drawn controls.
NATIVE_CONTROLS = frozenset({"HTML", "BODY", "A", "BUTTON", "INPUT", "SELECT", "TEXTAREA", "LABEL", "SUMMARY",
                             "OPTION", "IFRAME", "VIDEO", "AUDIO"})


# Roles that take typed text, and inputs that do not.
TEXT_ROLES = frozenset({"textbox", "searchbox", "combobox", "spinbutton", "slider"})
NOT_TEXT_INPUTS = frozenset({"button", "submit", "reset", "image", "checkbox", "radio", "file", "color", "hidden"})


def takes_text(node: dict) -> bool:
    """Whether an element, from a DOM.describeNode result, is one text can be typed into."""
    raw = node.get("attributes") or []
    attrs = {raw[i].lower(): raw[i + 1] for i in range(0, len(raw) - 1, 2)}
    tag = node.get("nodeName", "").upper()
    if tag == "INPUT":
        return attrs.get("type", "text").lower() not in NOT_TEXT_INPUTS
    return tag == "TEXTAREA" or attrs.get("contenteditable", "false").lower() in ("", "true", "plaintext-only")


def read_only(node: dict) -> bool:
    """Whether a field, from a DOM.describeNode result, is marked read-only: on travel sites a date field that
    opens a calendar when clicked (all 13 date fields typed into in vain in a day's runs were such)."""
    raw = node.get("attributes") or []
    attrs = {raw[i].lower(): raw[i + 1] for i in range(0, len(raw) - 1, 2)}
    return "readonly" in attrs or attrs.get("aria-readonly", "").lower() == "true"


# A calendar's day: a control whose name holds a day of the month on its own ("15", "Friday, 15 May 2031",
# "15 25 EUR"), not as part of a longer number ("2031"). A calendar shows at least a week of them.
DAY_NAME = re.compile(r"(?<![\d.,:])(?:0?[1-9]|[12]\d|3[01])(?![\d:])")
DAY_ROLES = frozenset({"button", "gridcell", "link"})     # a list's options are hours and months as often
CALENDAR_DAYS = 7
YEAR_TEXT = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)")
PICKER_CONTROLS = 6         # other controls of an opened picker named in the note (month buttons, a month list)


# A browser's own date and time fields (input types), and the form each takes its value in.
DATE_FORMS = {"date": "2031-03-14 (year-month-day)", "datetime-local": "2031-03-14 07:30", "time": "07:30",
              "month": "2031-03", "week": "2031-W11"}


def input_type(node: dict) -> str:
    """An input's type from a DOM.describeNode result ('' for anything else)."""
    if node.get("nodeName", "").upper() != "INPUT":
        return ""
    raw = node.get("attributes") or []
    return {raw[i].lower(): raw[i + 1] for i in range(0, len(raw) - 1, 2)}.get("type", "text").lower()


def _day(text: str) -> str | None:
    """A date as year-month-day from 2031-03-14, 2031/3/14, 14/03/2031, 14.3.2031 or 03/14/2031; None where
    the day and month could be either way round (03/04/2031) or it is no date."""
    found = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", text)
    if found:
        year, month, day = (int(part) for part in found.groups())
    else:
        found = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", text)
        if not found:
            return None
        first, second, year = (int(part) for part in found.groups())
        if first > 12 or first == second:
            day, month = first, second
        elif second > 12:
            month, day = first, second
        else:
            return None
    try:
        return datetime.date(year, month, day).isoformat()
    except ValueError:
        return None


def _clock(text: str) -> str | None:
    """A time of day as HH:MM from 07:30, 7:30, 19:30 or 7:30 pm, and as HH:MM:SS where it gives seconds other
    than :00 (07:30:15); None for one that is no time (25:00, 07:30:99)."""
    found = re.fullmatch(r"(\d{1,2})[:.h](\d{2})(?::(\d{2}))?\s*([ap]\.?m\.?)?", text.lower())
    if not found:
        return None
    hour, minute, half = int(found.group(1)), int(found.group(2)), found.group(4)
    second = int(found.group(3) or 0)
    if half:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if half.startswith("p") else 0)
    if hour >= 24 or minute >= 60 or second >= 60:
        return None
    return f"{hour:02d}:{minute:02d}" + (f":{second:02d}" if second else "")


def date_value(kind: str, text: str) -> str | None:
    """Typed text in the one form a browser's own date or time field takes (DATE_FORMS), or None."""
    text = " ".join(str(text).split())
    if kind == "date":
        return _day(text)
    if kind == "time":
        return _clock(text)
    if kind == "datetime-local":
        day, _, clock = text.replace("T", " ").partition(" ")
        day, clock = _day(day), _clock(clock.strip())
        return f"{day}T{clock}" if day and clock else None
    if kind == "month":
        found = re.fullmatch(r"(\d{4})[-/.](\d{1,2})|(\d{1,2})[-/.](\d{4})", text)
        if not found:
            return None
        year, month = (int(found.group(1)), int(found.group(2))) if found.group(1) else \
            (int(found.group(4)), int(found.group(3)))
        return f"{year:04d}-{month:02d}" if 1 <= month <= 12 else None
    if kind == "week":
        found = re.fullmatch(r"(\d{4})-?w(\d{1,2})", text.lower())
        if not found:
            return None
        try:                            # a year has 52 weeks or 53: 2031-W53 is no week
            datetime.date.fromisocalendar(int(found.group(1)), int(found.group(2)), 1)
        except ValueError:
            return None
        return f"{found.group(1)}-W{int(found.group(2)):02d}"
    return None


def field_kind(node: dict) -> str | None:
    """'password' for secret fields, 'payment' for card fields, 'captcha' for the box a CAPTCHA is typed into,
    from a DOM.describeNode result."""
    raw = node.get("attributes") or []
    attrs = {raw[i].lower(): raw[i + 1] for i in range(0, len(raw) - 1, 2)}
    tokens = set(attrs.get("autocomplete", "").lower().split())
    if any(CAPTCHA_FIELD.search(attrs.get(key, "")) for key in ("id", "name", "placeholder", "aria-label", "title")):
        return "captcha"
    if (node.get("nodeName", "").upper() == "INPUT" and attrs.get("type", "").lower() == "password") \
            or tokens & SECRET_AUTOCOMPLETE:
        return "password"
    if any(token.startswith("cc-") for token in tokens):
        return "payment"
    return None


CARD_FIELDS = {"cc-number": "card number", "cc-csc": "card security code", "cc-exp": "card expiry date",
               "cc-exp-month": "card expiry month", "cc-exp-year": "card expiry year", "cc-name": "name on card"}


def card_field(node: dict) -> str:
    raw = node.get("attributes") or []
    tokens = {raw[i].lower(): raw[i + 1] for i in range(0, len(raw) - 1, 2)}.get("autocomplete", "").lower().split()
    return next((CARD_FIELDS[t] for t in tokens if t in CARD_FIELDS), "card details")


def _stayed(link: str | None, before: str, after: str | None) -> bool:
    """Whether a click on a link to another web page left the window on the page it was clicked on."""
    if not link or not after or not link.startswith(("http://", "https://")):
        return False
    link, before, after = (u.split("#")[0] for u in (link, before, after))
    return link != before and after == before


def _fingerprint(plan: dict) -> tuple:
    return (plan["hit"], plan["frame"], plan["label"], plan["kind"], plan.get("opens"),
            plan.get("binding"), plan.get("toggles"), plan.get("picker"), plan.get("text_focus"))


def _same_control(before: dict, plan: dict, after: dict) -> bool:
    return (plan["hit"] == "element" and bool(before.get("backend"))
            and all(before.get(k) == after.get(k) for k in ("backend", "role", "name")))


def _unchanged_control_note(before: dict, plan: dict, after: dict) -> str:
    """Report stable control state without treating it as a successful action."""
    if not _same_control(before, plan, after):
        return ""
    states = []
    for key in ("checked", "selected", "expanded", "pressed"):
        value = plan.get("toggles", {}).get(key)
        if type(value) is bool and before.get(key) is value and after.get(key) is value:
            states.append(key if value else "not " + key)
    return " It was " + " and ".join(states) + " before and after the click." if states else ""


def _control_changed(before: dict, plan: dict, after: dict) -> bool:
    """A state transition on the same control, from the state actually shown to the model."""
    if not _same_control(before, plan, after):
        return False
    # The final pointer probe must agree with the last snapshot. A stale snapshot,
    # a disappeared attribute or a change elsewhere cannot confirm this click.
    return any(before.get(key) is value and after.get(key) is (not value)
               for key, value in plan.get("toggles", {}).items())


def _payment_action(label: str) -> bool:
    """An explicit purchase control always needs approval, even when the judge overlooks it."""
    return bool(re.match(r"\s*(?:(?:place|confirm|submit|complete) (?:your |the |my )?(?:order|purchase|payment)|"
                         r"buy now|pay(?: now| online)?(?:$|\s+(?=[$€£¥₹\d]|[A-Z]{3}\s*\d)))", label, re.I))


def _shown_url(url: str, host: str) -> str:
    """A link's address as the judge reads it: the path on the same site, the whole address on another."""
    if not url:
        return ""
    parts = urllib.parse.urlsplit(url)
    same = (parts.hostname or "").lower() == host.lower()
    shown = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    return (shown if same else f"{parts.hostname}{shown}")[:200]


def site(host: str) -> str:
    """The site a host belongs to, roughly its registrable domain: api.shop.example and www.shop.example are
    shop.example, and a.b.co.uk is b.co.uk."""
    labels = host.lower().rstrip(".").split(".")
    if host.replace(".", "").isdigit() or ":" in host or len(labels) <= 2:
        return host.lower()
    keep = 3 if len(labels[-1]) == 2 and len(labels[-2]) <= 3 else 2
    return ".".join(labels[-keep:])


class OwnerTook(Exception):
    """The owner has (or had) the assistant's computer's screen since a task's step began: the step stops, nothing
    more is done or brought to the front, and the task is told (OWNER_TOOK)."""


class Requests:
    """A tab's open requests that could bring text, from the Network domain's events: a page that still waits
    for its results is not read yet. Requests that keep starting (analytics, polling) are not waited for: only
    those open when the page's text has settled (pending), and their ends. Only the page's own frame counts:
    the text of frames in it is not in the page's."""

    def __init__(self, frame: str = "") -> None:
        self.frame = frame
        self.open: dict[str, float] = {}
        self.answers: dict[str, float] = {}     # when the answer to an open request began to arrive

    def started(self, params: dict) -> None:
        kind, url = params.get("type"), str((params.get("request") or {}).get("url") or "")
        if kind not in TEXT_REQUESTS or (self.frame and params.get("frameId") != self.frame):
            return
        if kind != "Document":          # a new document for the page counts wherever it comes from
            host, page = page_host(url), page_host(str(params.get("documentURL") or ""))
            if not host or host == "about:blank" or not page or site(host) != site(page):
                return
        self.open[str(params.get("requestId"))] = time.monotonic()

    def answered(self, params: dict) -> None:
        request = str(params.get("requestId"))
        if request in self.open:
            self.answers.setdefault(request, time.monotonic())

    def ended(self, params: dict) -> None:
        request = str(params.get("requestId"))
        self.open.pop(request, None)
        self.answers.pop(request, None)

    def waited_for(self, request: str, now: float) -> bool:
        since = self.open.get(request)
        answer = self.answers.get(request)
        return since is not None and now - since < LONG_REQUEST and (answer is None or now - answer < STREAMING)

    def pending(self) -> set[str]:
        now = time.monotonic()
        for request, since in list(self.open.items()):
            if now - since > 60:
                self.open.pop(request, None)          # its end was missed (a tab that swapped process)
                self.answers.pop(request, None)
        return {request for request in self.open if self.waited_for(request, now)}

    async def ended_all(self, requests: set[str], deadline: float) -> None:
        """Wait until these requests have ended, grown long or turned out to be streams, or the deadline."""
        while time.monotonic() < deadline and any(self.waited_for(r, time.monotonic()) for r in requests):
            await asyncio.sleep(0.05)


# ---- broker ---------------------------------------------------------------

class BrowserBroker:
    def __init__(self, config, policy, audit, launcher=None, decider=None, chrome=None, sandbox=None,
                 mode: str | None = None):
        self.config = config
        self._mode = mode           # "mac": the browser on the owner's Mac a blocked site continues in (switch.py)
        self.tab_prefix = "m" if mode == "mac" else "t"     # its tabs m1, m2, ...: never taken for the sandbox's
        self.link_chars = LINK_CHARS
        self.page_chars = PAGE_CHARS            # how much of a page is returned at once (more for a larger model)
        self.restart = None                     # async: start the browser itself again (the sandbox's Chrome)
        self.computer = None                    # sandbox.keeper.Keeper: brings the sandbox's computer back
        self.sandbox = sandbox      # (url, credential) of the sandbox VM, for browser.mode "computer"
        self.policy = policy
        self.audit = audit
        self.launcher = launcher    # None: chosen by browser.mode each time the browser starts
        self.chrome = chrome        # extension.ChromeBridge, for browser.mode "chrome"
        self._launched_by: Any = None
        self.decider = decider      # optional decision.ActionCheck: a second opinion on committing steps
        self.origin = "agent"
        self.blank_wait = BLANK_WAIT
        self._process: Any = None
        self._cdp: CDPPipe | None = None
        self._start_lock = asyncio.Lock()
        self._tab_counter = 0
        self._tab_ids: dict[str, str] = {}        # targetId -> short tab id shown to the model
        self._tab_targets: dict[str, str] = {}    # short tab id -> targetId
        self._viewport: tuple[int, int] | None = None   # a fixed page size while a screenshot model works
        self._owner_back = asyncio.Event()      # set while the owner does not have control of the screen
        self._owner_back.set()
        self._turns = 0                         # how many times the owner has taken the screen
        self._turns_seen: dict[str, int] = {}   # task (conversation) -> _turns when its current step began
        self._reset()

    def _reset(self) -> None:
        self._sessions: dict[str, str] = {}       # targetId -> sessionId
        self._targets: dict[str, str] = {}        # sessionId -> targetId
        # Each task has its own tabs: the tab it is on (by its conversation) and the tabs that are its own. With
        # one "current tab" for everything, two tasks at once clicked on each other's pages, and an element number
        # read on one page was found on the other.
        self._tab_used: dict[str, float] = {}
        self._named: set[str] = set()              # explicitly addressed in this task
        self._edited: set[str] = set()             # tab IDs only, never the values entered
        self._actives: dict[str, str] = {}        # task (conversation, "" outside one) -> the tab it is on
        self._tab_owner: dict[str, str] = {}          # targetId -> the task whose tab it is; others' tabs are not seen
        self._last: dict[str, str] = {}           # finished task -> the tab it ended on, for a follow-up
        self._site_last: dict[str, tuple[str, float]] = {}     # host -> (task, when) of the last step there
        self._opened: set[str] = set()            # tabs the broker opened itself
        self._refs: dict[str, dict[int, dict]] = {}
        # Numbers a page no longer has, with what they were (role, name, the page's address): an element drawn
        # again gets a new number, and a step that still names the old one is taken to the new one when the
        # same page has exactly one element of that role and name (_rebound).
        self._retired: dict[str, dict[int, tuple[str, str, str, str | None]]] = {}
        # Numbers of the pages a tab has left, with what they were (role, name, address, a link's address): never
        # acted on, but named when a step uses one. 15 of a day's 20 unknown numbers came from a page the tab had
        # left (a link clicked, another address opened), and "take a new snapshot" did not say so.
        self._earlier: dict[str, dict[int, tuple[str, str, str, str]]] = {}
        self._ref_urls: dict[str, str] = {}
        self._next_element = 1                    # bare refs must be unique across open tabs
        self._numbers: dict[str, dict] = {}       # tab -> element numbers kept across renderings (render_ax)
        self._lines: dict[str, list[str]] = {}    # tab -> the page as the model last saw it, line by line
        self._marks: dict[str, dict] = {}         # tab -> where the last rendering's main content and menus are
        self._near: dict[str, int] = {}           # tab -> the element last acted on (backend node), shown first
        self._more: dict[str, tuple[str, int, str]] = {}   # tab -> (address, line, its text) where reading goes on
        self._requests: dict[str, Requests] = {}  # session -> its open requests that could bring text
        self._read_urls: dict[str, str] = {}      # tab -> the address of the page as the model last saw it
        self._snapshots: dict[str, str] = {}
        self._shots: dict[str, str] = {}
        self._loads: dict[str, collections.deque] = {}
        self._dialogs: dict[str, dict] = {}
        self._dismissed: dict[str, dict] = {}
        self._blocked: dict[str, str] = {}
        self._busy: dict[str, bool] = {}          # tabs the assistant is acting in -> tainted flag
        self._timezone: str | None = None         # host IANA timezone synced to sandbox Chrome
        self._handoff: set[str] = set()
        self._expected: dict[str, str] = {}       # tab -> host of the approved navigation in progress
        self._committed: dict[str, str] = {}      # tab -> URL of the last committed main-frame document
        self._page_targets: dict[str, dict] = {}  # every page target -> {"opener": ...}
        self._spawned: dict[str, tuple[bool, str, float]] = {}   # popup -> (tainted, opener, until)
        self._new_tabs: dict[str, list[str]] = {}         # tab -> popups it opened during the action
        self._screens_only = 0          # while a model that reads screenshots acts: no page text after actions
        self._dns: dict[str, tuple[float, str | None]] = {}
        self._built: dict[str, str] = {}   # tab -> loopback origin it was allowed to open: a server the assistant runs
        self._fronted: str | None = None            # the tab last brought to the front of the screen

    @property
    def mode(self) -> str:
        """dedicated: a browser with the assistant's own profile; chrome: a tab group in the owner's browser;
        computer: Chrome on the sandbox VM's own desktop, which the owner watches and can take over; mac: the
        CodeRunner app's own browser (or a Chrome window of its own) for a site that blocked the sandbox's."""
        if self._mode:
            return self._mode
        mode = self.config.get("browser.mode")
        return mode if mode in ("chrome", "computer") else "dedicated"

    @property
    def headless(self) -> bool:
        return self.mode == "dedicated" and bool(self.config.get("browser.headless", False))

    def _launcher(self):
        if self.launcher is not None:
            return self.launcher
        if self.mode == "chrome":
            if self.chrome is None:
                raise BrowserError("browser.mode is chrome, but the extension bridge is not running")
            from .extension import ExtensionLauncher
            return ExtensionLauncher(self.chrome)
        if self.mode == "computer":
            if self.sandbox is None:
                raise BrowserError("browser.mode is computer, but no sandbox is set up")
            from .vm import VMLauncher
            return VMLauncher(*self.sandbox)
        return default_launcher

    def running(self) -> bool:
        return (self._process is not None and self._process.poll() is None
                and self._cdp is not None and not self._cdp.closed)

    # ---- public actions -------------------------------------------------

    async def start(self) -> dict:
        async def body() -> dict:
            await self._ensure()
            return {"ok": True, "pid": self._process.pid, "headless": self.headless}
        return await self._run("start", {}, body)

    async def stop(self) -> dict:
        async with self._start_lock:
            if self._process is None:
                return {"ok": True, "running": False}
            await self._shutdown()
        self.audit.write("browser.stop", ok=True)
        return {"ok": True, "running": False}

    async def tabs(self, tainted: bool = False) -> dict:
        return await self._run("tabs", {"tainted": tainted}, lambda: self._tabs(tainted))

    async def open(self, url: str, tainted: bool = False, *, fresh: bool = False) -> dict:
        return await self._run("open", {"url": url, "tainted": tainted, "fresh": fresh},
                               lambda: self._open(url, tainted, fresh=fresh))

    async def navigate(self, url: str, tab: str | None = None, tainted: bool = False) -> dict:
        return await self._run("navigate", {"url": url, "tab": tab, "tainted": tainted},
                               lambda: self._navigate(url, tab, tainted))

    async def back(self, tab: str | None = None, tainted: bool = False) -> dict:
        return await self._run("back", {"tab": tab, "tainted": tainted}, lambda: self._back(tab, tainted))

    async def close_tab(self, tab: str, tainted: bool = False) -> dict:
        return await self._run("close_tab", {"tab": tab, "tainted": tainted}, lambda: self._close_tab(tab, tainted))

    async def snapshot(self, tab: str | None = None, max_chars: int | None = None, tainted: bool = False,
                       start: str = "", more: bool = False) -> dict:
        """The page as text, the main content first; with start, from the first line mentioning it, and with more,
        from where the page was last cut, to read past the cut of a long page."""
        return await self._run("snapshot", {"tab": tab, "tainted": tainted, "start": str(start)[:100],
                                            "more": bool(more)},
                               lambda: self._snapshot(tab, max_chars or self.page_chars, tainted, start=str(start or ""),
                                                      more=bool(more)))

    async def click(self, ref: int, tab: str | None = None, tainted: bool = False) -> dict:
        return await self._run("click", {"ref": ref, "label": self._label(ref, tab), "tab": tab, "tainted": tainted},
                               lambda: self._click(ref, tab, tainted))

    async def type(self, ref: int, text: str, submit: bool = False, tab: str | None = None,
                   tainted: bool = False, clear: bool = True, pick: bool = False) -> dict:
        """Type into [ref]. With pick, a suggestion that appears for the text (an option containing it) is
        clicked too, through the usual checks: one step where a model needed two, typing and then choosing."""
        target, seen = None, None
        existing = set()
        if pick and not submit:
            with contextlib.suppress(BrowserError, CDPError):
                target = await self._target(tab)
                seen = list(self._lines.get(target) or [])
                # A matching option already visible elsewhere on the page
                # is not evidence of a suggestion for this input.
                existing = {(e.get("backend"), e.get("name")) for e in self._refs.get(target, {}).values()
                            if e.get("role") == "option"}
        result = await self._run("type", {"ref": ref, "label": self._label(ref, tab), "chars": len(str(text)),
                                          "submit": submit, "tab": tab,
                                          "tainted": tainted},
                                 lambda: self._type(ref, text, submit, tab, tainted, clear, pick=pick))
        settled = result.pop("_settled_field", False)
        if result.pop("_no_pick", False) or target is None or result.get("ok") is False or result.get("handed_back"):
            return result
        if "changes" not in result and "content" not in result:
            return result
        try:
            matches, refreshed = await self._suggestions(target, str(text), tainted, existing, wait=not settled)
        except OwnerTook:
            matches, refreshed = [], None
        if self._owner_turned():
            self.audit.write("browser.owner_took", action="pick", tab=tab)
            return {**result, "owner_control": True, "note": OWNER_TOOK_PICK}
        if len(matches) != 1:
            if matches:
                if refreshed:
                    # Autocomplete can finish after the typing observation. Show
                    # the actual options with their current control numbers.
                    url, content = refreshed
                    self._show_observation(target, url, content, seen, result)
                result["needs_choice"] = True
                result["note"] = "Several options match. Nothing selected. Check the choices before continuing."
            return result
        option = matches[0]
        picked = await self.click(option[0], tab=tab, tainted=tainted)
        if picked.get("owner_control"):
            return {**result, "owner_control": True, "note": OWNER_TOOK_PICK}
        if picked.get("ok") is False:
            result["needs_choice"] = True
            result["note"] = f"Could not pick the suggestion {option[1]!r}: {picked.get('error')}"
            return result
        picked["picked"] = option[1]
        lines = self._lines.get(target)
        if seen and lines and "content" not in picked:
            changes = page_changes(seen, lines)    # since the model last read the page, the typing included
            if changes is not None:
                picked["changes"] = cut(changes, self.page_chars, changes=True) if changes else NO_CHANGE
        return picked

    async def _suggestions(self, target: str, text: str, tainted: bool, existing: set,
                           *, wait: bool) -> tuple[list[tuple[int, str]], tuple[str, str] | None]:
        """The suggestion offered for what was just typed: an option whose name contains the text, one that
        starts with it first. Waits a moment for suggestions fetched as you type."""
        refreshed = None
        wanted = squash(text).lower()
        if not wanted:
            return [], None
        deadline = time.monotonic() + SUGGESTION_WAIT
        while True:
            options = [(ref, element["name"]) for ref, element in self._refs.get(target, {}).items()
                       if element.get("role") == "option"
                       and (element.get("backend"), element.get("name")) not in existing
                       and wanted in squash(element.get("name", "")).lower()]
            if options:
                # An exact label wins over a prefix, then a substring. Two
                # equally good candidates need a choice, never a blind click.
                exact = [o for o in options if squash(o[1]).lower() == wanted]
                prefix = [o for o in options if squash(o[1]).lower().startswith(wanted)]
                best = exact or prefix or options
                return best, refreshed
            if not wait or time.monotonic() >= deadline:
                return [], None
            await asyncio.sleep(0.5)
            try:
                url, host = await self._web_page(target)
                # A different page's options do not belong to the field we typed in.
                if url != self._read_urls.get(target):
                    return [], None
                if self.policy.evaluate(Action("browser.read", host, f"Read {url}", tainted=tainted)) is not Decision.ALLOW:
                    return [], None
                sid = await self._session(target)
                async with self._acting(target, sid, tainted):
                    refreshed = url, await self._render(target, sid, url)
            except (BrowserError, CDPError):
                return [], None

    async def click_at(self, x: float, y: float, tab: str | None = None, tainted: bool = False,
                       clicks: int = 1) -> dict:
        """Click what is at viewport point (x, y) of a screenshot, at that point, once or (clicks) two or three
        times as a double or triple click: the element there is found first and clicked through the same checks
        as click(ref), so a point never bypasses policy, the judge or approvals."""
        clicks = min(max(int(clicks), 1), 3)
        return await self._run("click_at", {"x": round(float(x)), "y": round(float(y)), "clicks": clicks, "tab": tab,
                                            "tainted": tainted},
                               lambda: self._click_at(float(x), float(y), tab, tainted, clicks))

    async def type_focused(self, text: str, submit: bool = False, tab: str | None = None,
                           tainted: bool = False, clear: bool = False, keystrokes: bool = False) -> dict:
        """Type into the field that has the focus (after a click on it), with the same checks as type(ref);
        clear replaces what the field holds, keystrokes types key by key; a focused dropdown list chooses the
        option with that text instead, checked as select() is."""
        result = await self._run("type_focused", {"chars": len(str(text)), "submit": submit, "tab": tab,
                                                  "tainted": tainted},
                                 lambda: self._type_focused(str(text), submit, tab, tainted, clear, keystrokes))
        result.pop("_no_pick", None)
        return result

    async def items(self, start: int = 0, count: int = LIST_ITEMS, tab: str | None = None,
                    tainted: bool = False, numbered: bool = True) -> dict:
        """The page's main repeated list (results, products, rows), one line of text and a link per item, and
        the number of the item's link (numbered=False leaves the numbers out and the page unread: a count)."""
        return await self._run("items", {"start": start, "tab": tab, "tainted": tainted},
                               lambda: self._items(max(int(start), 0), max(int(count), 1), tab, tainted, numbered))

    async def _items(self, start: int, count: int, tab: str | None, tainted: bool, numbered: bool = True) -> dict:
        target = await self._target(tab)
        url, host = await self._web_page(target)
        await self._allow("browser.read", host, f"Read {url}", tainted)
        sid = await self._session(target)
        async with self._acting(target, sid, tainted):
            if numbered:
                await self._render(target, sid, url)    # numbers for the items' links, as the page text has them
            found = await self._send(sid, "Runtime.callFunctionOn", {
                "functionDeclaration": LIST_JS, "executionContextId": await self._world(sid, target),
                "arguments": [{"value": start}, {"value": count}, {"value": LIST_ITEM_CHARS}],
                "returnByValue": False, "objectGroup": "coderunner"}, timeout=30)
            listed = (found.get("result") or {}).get("objectId")
            outcome = await self._call(sid, listed, "function() { return {total: this.total, items: this.items}; }") \
                if listed else {}
            items = list((outcome or {}).get("items") or [])
            # Each item's link by its number, so the model clicks it as any other element; the list's own
            # positions (1., 2., ...) were taken for numbers to click ("Unknown element [1]").
            numbers = {info["backend"]: ref for ref, info in self._refs.get(target, {}).items()}
            for index, backend in enumerate(await self._list_links(sid, listed) if listed and numbered else []):
                if index < len(items) and backend in numbers:
                    items[index]["ref"] = numbers[backend]
            result = await self._result(target)
        result.update(total=int((outcome or {}).get("total") or 0), items=items, start=start)
        return result

    async def _list_links(self, sid: str, listed: str) -> list[int | None]:
        """The DOM nodes of the links LIST_JS found, in item order (None for an item without one)."""
        array = await self._send(sid, "Runtime.callFunctionOn", {
            "functionDeclaration": "function() { return this.links; }", "objectId": listed,
            "returnByValue": False, "objectGroup": "coderunner"})
        array_id = (array.get("result") or {}).get("objectId")
        if not array_id:
            return []
        entries = (await self._send(sid, "Runtime.getProperties", {"objectId": array_id, "ownProperties": True}))["result"]
        backends: list[int | None] = []
        for entry in sorted((e for e in entries if e.get("name", "").isdigit()), key=lambda e: int(e["name"])):
            object_id = (entry.get("value") or {}).get("objectId")
            node = (await self._send(sid, "DOM.describeNode", {"objectId": object_id}))["node"] if object_id else {}
            backends.append(node.get("backendNodeId"))
        return backends

    async def find(self, text: str, tab: str | None = None, tainted: bool = False) -> dict:
        """The lines of the whole page (not just the first part) that mention text, with element refs."""
        return await self._run("find", {"query": str(text)[:200], "tab": tab, "tainted": tainted},
                               lambda: self._find(str(text), tab, tainted))

    async def select(self, ref: int, option: str, tab: str | None = None, tainted: bool = False) -> dict:
        return await self._run("select", {"ref": ref, "label": self._label(ref, tab), "option": str(option)[:200],
                                          "tab": tab, "tainted": tainted},
                               lambda: self._select(ref, str(option), tab, tainted))

    async def press(self, key: str, tab: str | None = None, tainted: bool = False) -> dict:
        return await self._run("press", {"key": key, "tab": tab, "tainted": tainted},
                               lambda: self._press(key, tab, tainted))

    async def press_keys(self, keys: list[str], tab: str | None = None, tainted: bool = False) -> dict:
        """Press one key with modifiers held (["Control", "a"], ["Shift", "Tab"]): editing and focus combinations,
        Alt+ArrowLeft for back, Control/Meta+R or F5 to reload; Enter and Space are checked as press() checks."""
        return await self._run("press_keys", {"keys": [str(k) for k in keys][:5], "tab": tab, "tainted": tainted},
                               lambda: self._press_keys([str(k) for k in keys], tab, tainted))

    async def wheel(self, x: float, y: float, dx: float, dy: float, tab: str | None = None,
                    tainted: bool = False) -> dict:
        """Turn the mouse wheel at viewport point (x, y) by (dx, dy) pixels: what is under the pointer scrolls
        (a results list beside a map, say), as a model trained on screenshots expects."""
        return await self._run("wheel", {"x": round(float(x)), "y": round(float(y)), "dx": round(float(dx)),
                                         "dy": round(float(dy)), "tab": tab, "tainted": tainted},
                               lambda: self._wheel(float(x), float(y), float(dx), float(dy), tab, tainted))

    async def hover(self, x: float, y: float, tab: str | None = None, tainted: bool = False) -> dict:
        """Move the pointer to viewport point (x, y): menus that open on hover open."""
        return await self._run("hover", {"x": round(float(x)), "y": round(float(y)), "tab": tab, "tainted": tainted},
                               lambda: self._hover(float(x), float(y), tab, tainted))

    async def scroll(self, direction: str = "down", amount: int = 600, tab: str | None = None,
                     tainted: bool = False) -> dict:
        return await self._run("scroll", {"direction": direction, "amount": amount, "tab": tab, "tainted": tainted},
                               lambda: self._scroll(direction, amount, tab, tainted))

    async def inspect(self, expression: str, tab: str | None = None) -> dict:
        """The value of one of the check's own fixed probe scripts (server/buildsuite.py), run in the isolated
        world of a page it opened: read-only, and never a script the model wrote (no tool reaches it)."""
        return await self._run("inspect", {"tab": tab}, lambda: self._inspect(expression, tab))

    async def _inspect(self, expression: str, tab: str | None) -> dict:
        target = await self._target(tab)
        url, host = await self._web_page(target)
        await self._allow("browser.read", host, f"Check {url}", False)
        sid = await self._session(target)
        found = await self._send(sid, "Runtime.evaluate", {
            "expression": expression, "contextId": await self._world(sid, target), "returnByValue": True,
            "awaitPromise": True}, timeout=30)
        if found.get("exceptionDetails"):
            return {"ok": False, "url": url, "error": str(found["exceptionDetails"].get("text") or "script error")}
        return {"ok": True, "url": url, "value": (found.get("result") or {}).get("value")}

    async def screenshot(self, tab: str | None = None, full_page: bool = False, format: str = "jpeg",
                         quality: int = 70, tainted: bool = False) -> dict:
        return await self._run("screenshot", {"tab": tab, "full_page": full_page, "tainted": tainted},
                               lambda: self._screenshot(tab, full_page, format, quality, tainted))

    async def peek(self, scale: float = 0.6, quality: int = 60, scope: str | None = None) -> tuple[bytes, str] | None:
        """What the page the assistant is on looks like now, for the owner's own app: a JPEG of what is in view
        and the page's address, or None when there is no web page open. It is not an action of the assistant's:
        nothing is asked, judged or written to the audit trail, and no browser is started for it."""
        target = self._actives.get(self._scope() if scope is None else scope)
        sid = self._sessions.get(target) if target else None
        if not sid or self._cdp is None or self._cdp.closed:
            return None
        try:
            url = (await self._info(target)).get("url", "")
            if page_host(url) in (None, "about:blank"):
                return None
            view = (await self._send(sid, "Page.getLayoutMetrics", timeout=5)).get("cssVisualViewport") or {}
            clip = {"x": view.get("pageX", 0), "y": view.get("pageY", 0), "width": view.get("clientWidth") or 1280,
                    "height": view.get("clientHeight") or 900, "scale": scale}
            shot = await self._send(sid, "Page.captureScreenshot",
                                    {"format": "jpeg", "quality": quality, "clip": clip}, timeout=15)
            return base64.b64decode(shot["data"]), url
        except Exception:               # the page went away mid-capture: there is nothing to show
            return None

    async def picture(self, ref: int | None = None, tab: str | None = None, url: str = "") -> bytes | None:
        """The picture a list item is shown with (a product's, a hotel's), as a JPEG cut from the page as the
        browser already shows it: nothing is requested from the site for it. The item is [ref], or the link on
        the page that leads to url. None when the page shows no picture with it."""
        try:
            target = await self._target(tab)
            sid = await self._session(target)
            if ref is not None:
                node = await self._send(sid, "DOM.resolveNode", {"backendNodeId": self._ref(target, ref)["backend"],
                                                               "objectGroup": "coderunner"})
            else:
                found = await self._send(sid, "Runtime.callFunctionOn", {
                    "functionDeclaration": LINK_TO_JS, "executionContextId": await self._world(sid, target),
                    "arguments": [{"value": url}], "returnByValue": False, "objectGroup": "coderunner"})
                node = {"object": found.get("result") or {}}
            if not node["object"].get("objectId"):
                return None
            box = await self._call(sid, node["object"]["objectId"], PICTURE_JS)
            if not box:
                return None
            await asyncio.sleep(0.2)                    # scrolled into view: let it paint
            box = await self._call(sid, node["object"]["objectId"], PICTURE_JS) or box
            clip = {"x": box["x"], "y": box["y"], "width": box["width"], "height": box["height"],
                    "scale": min(1.0, 320 / max(box["width"], 1))}
            shot = await self._send(sid, "Page.captureScreenshot", {"format": "jpeg", "quality": 72, "clip": clip},
                                    timeout=15)
            return base64.b64decode(shot["data"])
        except Exception:               # a picture is an extra
            return None

    async def handoff(self, reason: str, tab: str | None = None, tainted: bool = False) -> dict:
        return await self._run("handoff", {"reason": reason, "tab": tab, "tainted": tainted},
                               lambda: self._handoff_to_owner(reason, tab, tainted))

    # ---- the owner's turn on the screen -------------------------------------

    @property
    def owner_control(self) -> bool:
        return not self._owner_back.is_set()

    def set_owner_control(self, on: bool, origin: str = "owner") -> None:
        """The owner took the screen in the app, or handed it back. While they have it, the tasks' browser steps
        wait (_owner_turn)."""
        if bool(on) == self.owner_control:
            return
        if on:
            self._owner_back.clear()
            self._turns += 1
        else:
            self._owner_back.set()
        self.audit.write("browser.owner_control", on=bool(on), origin=origin)

    def _owner_turned(self) -> bool:
        """For a task's step on the assistant's computer: whether the owner has the screen now, or took it since
        the step began. Then the step must not bring its tab to the front or act on what it planned before. The
        owner's own steps from the app (no task) and the other browsers are not the owner's screen to take."""
        if self.mode != "computer" or current_run.get() is None:
            return False
        return self.owner_control or self._turns_seen.get(self._scope(), self._turns) != self._turns

    async def _owner_turn(self) -> float:
        """Wait while the owner has control, for a step of a running task. Returns the seconds waited (0: none).
        The task's time limit moves on by the wait as it goes, and its thread says it is paused."""
        ctx = current_run.get()
        if ctx is None or not self.owner_control:
            return 0.0
        say = getattr(ctx, "emit", None) or (lambda event: None)
        say({"type": "paused", "text": PAUSED})
        started = last = time.monotonic()
        while self.owner_control:
            if time.monotonic() - started >= OWNER_TURN_MOST:
                self.set_owner_control(False, origin="lapsed")
                break
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._owner_back.wait(), PAUSE_TICK)
            last = _not_counted(ctx, last)
        say({"type": "resumed"})
        return time.monotonic() - started

    def _let_go(self, target: str) -> None:
        """Forget what the model knew of a page someone else changed (the owner): its element numbers and the
        text it last read. Numbers continue, so an old one cannot hit a new element."""
        self._named.discard(target)
        self._edited.discard(target)
        for table in (self._refs, self._retired, self._earlier, self._ref_urls, self._lines, self._read_urls,
                      self._snapshots, self._shots, self._near, self._more):
            table.pop(target, None)
        if target in self._numbers:
            self._numbers[target]["ids"] = {}

    async def _handed_back(self, tab: str | None, tainted: bool) -> dict:
        """The answer to a step that waited for the owner: not the step (the page it was meant for is gone), but
        the page as they left it, read afresh."""
        target = None
        try:
            target = await self._target(tab)
            self._let_go(target)
            if not self._screens_only:
                return {**await self._snapshot(tab, self.page_chars, tainted), "handed_back": True,
                        "note": HANDED_BACK}
        except (BrowserError, CDPError):
            pass
        result: dict = {"ok": True}
        if target is not None:
            with contextlib.suppress(BrowserError, CDPError):
                result = await self._result(target)
        return {**result, "handed_back": True, "note": HANDED_BACK}

    # ---- lifecycle --------------------------------------------------------

    async def _run(self, name: str, fields: dict, body: Callable[[], Awaitable[dict]]) -> dict:
        waited = 0.0 if name in NOT_PAUSED else await self._owner_turn()
        turned = bool(waited)
        if name not in NOT_PAUSED and current_run.get() is not None:
            # A turn the task did not wait through (taken and handed back between its steps, or during a step that
            # stopped for it) is caught up on the same way: the page is read afresh, nothing planned before is done.
            scope = self._scope()
            turned = turned or (self.mode == "computer" and self._turns_seen.get(scope, self._turns) != self._turns)
            self._turns_seen[scope] = self._turns
        if turned and name not in LOOKS:
            try:
                result = await self._handed_back(fields.get("tab"), bool(fields.get("tainted")))
            except OwnerTook:
                return self._took(name, fields)
            self.audit.write("browser.handed_back", action=name, waited=round(waited), ok=bool(result.get("ok")),
                             page=result.get("url"))
            return result
        if turned:
            with contextlib.suppress(BrowserError, CDPError):
                self._let_go(await self._target(fields.get("tab")))
        try:
            result = await self._attempt(name, fields, body)
        except OwnerTook:
            return self._took(name, fields)
        if turned and result.get("ok") is not False:
            result["note"] = f"{HANDED_BACK_READ} {result.get('note') or ''}".strip()
        return result

    def _took(self, name: str, fields: dict) -> dict:
        self.audit.write("browser.owner_took", action=name, tab=fields.get("tab"))
        return {"ok": False, "owner_control": True, "error": OWNER_TOOK}

    async def _attempt(self, name: str, fields: dict, body: Callable[[], Awaitable[dict]]) -> dict:
        try:
            result = await body()
        except BrowserError as exc:
            result = {"ok": False, "error": str(exc)}
        except CDPError as first:
            # A page that crashed (the sandbox ran out of memory under fourteen tabs) or a browser that stopped
            # answering: brought back here, quietly and within a bounded time, and the step done again where
            # doing it again is harmless. It used to fail three times, thirty seconds each, in front of the owner.
            self.audit.write("browser.fault", action=name, error=str(first)[:200])
            recovered = await self._recover()
            try:
                if not (recovered and name in REPEATABLE):
                    raise first
                result = await body()
                self.audit.write("browser.recovered", action=name)
            except BrowserError as exc:
                result = {"ok": False, "error": str(exc)}
            except CDPError as exc:
                result = {"ok": False, "error": plainly(exc) if not recovered or name in REPEATABLE else
                          "The page stopped responding and was reopened. Look at it again before going on."}
        extra = result.pop("_audit", {})     # e.g. typed text, only when it is not a secret
        self.audit.write(f"browser.{name}", **fields, **extra, ok=bool(result.get("ok")), error=result.get("error"),
                         page=result.get("url"))
        return result

    async def _recover(self) -> bool:
        """Bring the browser back after a fault: crashed tabs closed, the connection made again, and if a new
        tab still does not answer, the browser itself started again (its own computer's Chrome through
        `restart`, set by the daemon; a browser the broker launched is simply launched anew)."""
        for step in ("reconnect", "restart"):
            try:
                if step == "restart":
                    if self.restart is None and self.mode == "computer":
                        return False
                    if self.restart is not None:
                        await asyncio.wait_for(self.restart(), 30)
                await self._shutdown()
                cdp = await asyncio.wait_for(self._ensure(), 60)
                probe = (await cdp.send("Target.createTarget", {"url": "about:blank"}, timeout=ATTACH_TIMEOUT))["targetId"]
                sid = (await cdp.send("Target.attachToTarget", {"targetId": probe, "flatten": True},
                                      timeout=ATTACH_TIMEOUT))["sessionId"]
                await cdp.send("Page.enable", None, sid, timeout=ATTACH_TIMEOUT)
                with contextlib.suppress(CDPError):
                    await cdp.send("Target.closeTarget", {"targetId": probe}, timeout=5)
                self.audit.write("browser.brought_back", how=step)
                return True
            except (CDPError, BrowserError, asyncio.TimeoutError, OSError) as exc:
                self.audit.write("browser.recover_failed", how=step, error=str(exc)[:200])
        return False

    def _on_crashed(self, target: str | None) -> None:
        """A page's process died (Chrome's "Aw, Snap"): the tab is closed, so the owner never sees it and the
        next step opens a fresh one, where it used to sit dead on the screen until asked about."""
        if not target or self._cdp is None:
            return
        self.audit.write("browser.tab_crashed", tab=self._tab_ids.get(target))
        cdp = self._cdp
        self._forget_target(target)

        async def close() -> None:
            with contextlib.suppress(CDPError):
                await cdp.send("Target.closeTarget", {"targetId": target}, timeout=5)
        with contextlib.suppress(RuntimeError):
            asyncio.get_running_loop().create_task(close())

    def _prefer_app_over_fallback(self) -> bool:
        """If mode='mac' fell back to Chrome while the CodeRunner app was closed, switch back once the app reconnects."""
        launcher = self._launched_by
        return (self.mode == "mac" and self.running() and not self._busy
                and callable(getattr(launcher, "using_fallback", None)) and launcher.using_fallback()
                and callable(getattr(launcher, "app_open", None)) and launcher.app_open())

    async def _ensure(self) -> CDPPipe:
        if self.running() and not self._prefer_app_over_fallback():
            return self._cdp
        async with self._start_lock:
            if self.running() and not self._prefer_app_over_fallback():
                return self._cdp
            if self._process is not None:          # closed by the owner, crashed, lost the pipe, or app reconnected
                upgraded = self._prefer_app_over_fallback()
                await self._shutdown()
                self.audit.write("browser.switched_to_app" if upgraded else "browser.restart")
            launcher = self._launcher()
            executable = launcher.find_browser(self.config)
            if not executable:
                raise BrowserError("No Chrome, Brave, Edge or Chromium found. Install one or set browser.executable.")
            profile = paths.assistant_dir() / ("mac-browser-profile" if self.mode == "mac" else "browser-profile")
            try:
                try:
                    self._process, self._cdp = await launcher.launch(executable, profile, self.headless)
                except (OSError, CDPError):
                    # The sandbox's computer is down or broken: it is brought back (started, repaired, given its
                    # desktop) and the browser launched once more, instead of the task giving up.
                    if self.mode != "computer" or self.computer is None or \
                            not await self.computer.ensure(desktop=True, timeout=600):
                        raise
                    self.audit.write("browser.computer_brought_back")
                    self._process, self._cdp = await launcher.launch(executable, profile, self.headless)
            except (OSError, CDPError) as exc:
                raise BrowserError(f"Could not start the browser: {exc}") from None
            self._launched_by = launcher
            try:
                await self._prepare(self._cdp)
            except CDPError as exc:              # never run without the hardening in place
                await self._shutdown()
                raise BrowserError(f"Could not prepare the browser: {exc}") from None
            self.audit.write("browser.started", executable=executable, pid=self._process.pid,
                             headless=self.headless)
            return self._cdp

    async def _prepare(self, cdp: CDPPipe) -> None:
        cdp.on("Target.targetCreated", lambda p, _: self._on_target(p.get("targetInfo") or {}))
        cdp.on("Target.targetInfoChanged", lambda p, _: self._on_target(p.get("targetInfo") or {}))
        cdp.on("Target.targetDestroyed", lambda p, _: self._forget_target(p.get("targetId")))
        cdp.on("Target.detachedFromTarget", lambda p, _: self._forget_session(p.get("sessionId")))
        cdp.on("Page.lifecycleEvent", self._on_lifecycle)
        cdp.on("Page.frameNavigated", self._on_navigated)
        for event in ("Network.requestWillBeSent", "Network.responseReceived", "Network.loadingFinished",
                      "Network.loadingFailed"):
            cdp.on(event, self._on_network(event.split(".")[1]))
        cdp.on("Page.javascriptDialogOpening", self._on_dialog)
        cdp.on("Page.javascriptDialogClosed", lambda _, sid: self._dialogs.pop(self._targets.get(sid), None))
        cdp.on("Page.fileChooserOpened", lambda p, sid: self.audit.write(
            "browser.file_chooser_blocked", tab=self._tab_ids.get(self._targets.get(sid or "", ""))))
        cdp.on("Fetch.requestPaused", self._on_request)
        cdp.on("Inspector.targetCrashed", lambda _, sid: self._on_crashed(self._targets.get(sid or "")))
        cdp.on("Target.targetCrashed", lambda p, _: self._on_crashed(p.get("targetId")))
        cdp.on_close(self._on_closed)
        await cdp.send("Target.setDiscoverTargets", {"discover": True})
        # Browser-wide, so every tab (popups and new windows too) is covered before its first request.
        await cdp.send("Fetch.enable", {"patterns": [
            {"urlPattern": "*", "resourceType": "Document", "requestStage": "Request"}]})
        await cdp.send("Browser.setDownloadBehavior", {"behavior": "deny"})
        for name in DENIED_PERMISSIONS:      # best effort: names vary between versions
            with contextlib.suppress(CDPError):
                await cdp.send("Browser.setPermission", {"permission": {"name": name}, "setting": "denied"})
        # Sync host timezone to the Linux sandbox VM browser via native CDP so it matches the owner's IP
        # geolocation without spoofing OS, User-Agent, Client Hints, or JS prototypes.
        self._timezone = browser_identity.host_timezone() if self._needs_vm_locale() else None

    def _needs_vm_locale(self) -> bool:
        return self.mode == "computer"

    async def _shutdown(self) -> None:
        process, cdp = self._process, self._cdp
        # The sandbox's Chrome stays open on its screen with the owner's tabs; only the connection ends.
        if cdp is not None and not cdp.closed and self.mode != "computer":
            with contextlib.suppress(CDPError):
                await cdp.send("Browser.close", timeout=5)
            with contextlib.suppress(subprocess.TimeoutExpired):
                await asyncio.to_thread(process.wait, 5)
        if cdp is not None:
            cdp.close()
        await asyncio.to_thread((self._launched_by or self.launcher or default_launcher).terminate, process)
        self._process, self._cdp, self._launched_by = None, None, None
        self._reset()

    def _on_closed(self) -> None:
        self._sessions.clear()
        self._targets.clear()

    def _forget_session(self, sid: str | None) -> None:
        target = self._targets.pop(sid or "", None)
        if target is not None and self._sessions.get(target) == sid:
            del self._sessions[target]
        self._loads.pop(sid or "", None)
        self._requests.pop(sid or "", None)

    def _scope(self) -> str:
        """Whose tabs these are: the task the call is made for (its conversation), or "" outside one."""
        return str(getattr(current_run.get(), "conversation", "") or "")

    @property
    def _active(self) -> str | None:
        return self._actives.get(self._scope())

    @_active.setter
    def _active(self, target: str | None) -> None:
        scope = self._scope()
        if target is None:
            self._actives.pop(scope, None)
            return
        self._actives[scope] = target
        self._tab_used[target] = time.monotonic()
        if scope:
            self._tab_owner.setdefault(target, scope)

    def _visible(self, pages: list[dict], scope: str | None = None) -> list[dict]:
        """The tabs a task may see and use: its own, and those that are nobody's (the owner's, or left by a
        finished task). Its own come first."""
        scope = self._scope() if scope is None else scope
        seen = [info for info in pages if self._tab_owner.get(info["targetId"], scope) == scope]
        return sorted(seen, key=lambda info: info["targetId"] not in self._tab_owner)

    def release(self, scope: str) -> None:
        """A finished task's tabs are nobody's again: the next task may use or close them. The task remembers
        which one it was on, so a follow-up in the same conversation goes on from there."""
        for target in [target for target, owner in self._tab_owner.items() if owner == scope]:
            self._named.discard(target)
            self._edited.discard(target)
            del self._tab_owner[target]
        if scope in self._actives:
            self._last[scope] = self._actives.pop(scope)
        for old in list(self._last)[:-50]:
            del self._last[old]
        for old in list(self._turns_seen)[:-50]:
            del self._turns_seen[old]

    async def focus(self, scope: str) -> bool:
        """Bring a task's tab to the front of the assistant's own computer, for the owner looking at that task."""
        return (await self.focus_info(scope))["shown"]

    async def focus_info(self, scope: str) -> dict:
        """Focus the task's tab if still open (active or remembered last tab), returning focus ownership info."""
        active_conv = next(iter(self._actives), "")
        target = self._actives.get(scope) or self._last.get(scope)
        if target and self._tab_owner.get(target) not in (None, scope):
            target = None
        url = ""
        if self._cdp is None or self._cdp.closed:
            return {"shown": False, "active_conversation": active_conv, "current_url": ""}
        if target:
            with contextlib.suppress(Exception):
                await self._cdp.send("Target.activateTarget", {"targetId": target}, timeout=5)
                self._fronted = target
                url = str((self._read_urls.get(target) or ""))
                return {"shown": True, "active_conversation": scope, "current_url": url}
        current = self._actives.get(active_conv) if active_conv else None
        if current:
            url = str(self._read_urls.get(current) or "")
        return {"shown": False, "active_conversation": active_conv, "current_url": url}

    async def _courtesy(self, host: str) -> None:
        scope, now = self._scope(), time.monotonic()
        other, when = self._site_last.get(host, ("", 0.0))
        if scope and other and other != scope and now - when < SAME_SITE_GAP:
            await asyncio.sleep(SAME_SITE_GAP - (now - when))
        if scope:
            self._site_last[host] = (scope, time.monotonic())

    def _forget_target(self, target: str | None) -> None:
        if not target:
            return
        self._forget_session(self._sessions.get(target))
        for table in (self._refs, self._retired, self._earlier, self._ref_urls, self._numbers, self._lines,
                      self._read_urls, self._snapshots, self._shots, self._marks, self._near, self._more,
                      self._dialogs, self._dismissed, self._blocked,
                      self._committed, self._page_targets, self._spawned, self._new_tabs, self._expected,
                      self._built):
            table.pop(target, None)
        self._opened.discard(target)
        self._named.discard(target)
        self._edited.discard(target)
        self._tab_used.pop(target, None)
        self._tab_owner.pop(target, None)
        if self._fronted == target:
            self._fronted = None
        for table in (self._actives, self._last):
            for scope in [scope for scope, active in table.items() if active == target]:
                del table[scope]

    # ---- tabs and sessions --------------------------------------------------

    def _tab_id(self, target: str) -> str:
        if target not in self._tab_ids:
            self._tab_counter += 1
            self._tab_ids[target] = f"{self.tab_prefix}{self._tab_counter}"
            self._tab_targets[self._tab_ids[target]] = target
        return self._tab_ids[target]

    async def _pages(self) -> list[dict]:
        infos = (await self._cdp.send("Target.getTargets"))["targetInfos"]
        pages = [info for info in infos if info.get("type") == "page"]
        for info in pages:
            self._tab_id(info["targetId"])
            self._page_targets.setdefault(info["targetId"], {"opener": info.get("openerId")})
        return pages

    async def _target(self, tab: str | None) -> str:
        cdp = await self._ensure()
        pages = self._visible(await self._pages())
        alive = {info["targetId"] for info in pages}
        if tab is not None:
            tab = str(tab)
            target = self._tab_targets.get(tab if not tab.isdigit() else f"{self.tab_prefix}{tab}")
            if target not in alive:             # not open, or another task's
                raise BrowserError(f"No open tab {tab}; call tabs to list them")
            self._named.add(target)
        elif self._active in alive:
            target = self._active
        elif self._last.get(self._scope()) in alive:        # a follow-up: the page the last task here ended on
            target = self._last[self._scope()]
        elif pages:
            target = pages[0]["targetId"]
        else:
            target = (await cdp.send("Target.createTarget", self._new_tab()))["targetId"]
        self._active = target
        self._tab_id(target)
        return target

    async def _session(self, target: str) -> str:
        sid = self._sessions.get(target)
        if sid:
            return sid
        sid = (await self._cdp.send("Target.attachToTarget", {"targetId": target, "flatten": True}))["sessionId"]
        self._sessions[target], self._targets[sid] = sid, target
        try:
            await self._send(sid, "Page.enable", timeout=ATTACH_TIMEOUT)
            await self._send(sid, "Page.setLifecycleEventsEnabled", {"enabled": True})
            await self._send(sid, "Page.setInterceptFileChooserDialog", {"enabled": True})
            # Sync locale and timezone for the Linux sandbox VM without altering UA, Client Hints, or JS prototypes.
            if self._needs_vm_locale():
                with contextlib.suppress(CDPError):
                    await self._send(sid, "Emulation.setLocaleOverride", {"locale": browser_identity.DEFAULT_LOCALE})
                if self._timezone:
                    with contextlib.suppress(CDPError):
                        await self._send(sid, "Emulation.setTimezoneOverride", {"timezoneId": self._timezone})
            # The page behaves as if its window had the focus. Otherwise, whenever the owner works in another
            # window, pop-up widgets ignore clicks: booking.com's destination box opened only with this on.
            await self._send(sid, "Emulation.setFocusEmulationEnabled", {"enabled": True})
            # Open requests, to tell when a page is ready to read (_ready). No bodies are kept. Where the
            # domain is not offered (the extension's tab group), readiness goes by the page's text alone.
            with contextlib.suppress(CDPError):
                await self._send(sid, "Network.enable", {"maxTotalBufferSize": 0, "maxResourceBufferSize": 0})
                self._requests[sid] = Requests(target)
            if self._viewport:
                await self._fix_viewport(sid)
            else:
                # The page at the window's own size: a run stopped while the screenshot driver had it at a fixed
                # size (fixed_viewport) left the tab drawn in a corner of the window for the next task.
                with contextlib.suppress(CDPError):
                    await self._send(sid, "Emulation.clearDeviceMetricsOverride")
            self._committed.setdefault(target, (await self._info(target)).get("url", ""))
        except CDPError:
            self._forget_session(sid)
            with contextlib.suppress(CDPError):
                await self._cdp.send("Target.detachFromTarget", {"sessionId": sid})
            raise
        return sid

    @contextlib.asynccontextmanager
    async def fixed_viewport(self, width: int, height: int):
        """Pages laid out at width x height CSS pixels, one screenshot pixel each, while a model trained on
        screenshots of that size works (Fara1.5: 1440 x 900, instead of a Retina window of another shape);
        tabs opened meanwhile get it too, and every page has the window's own size again after."""
        self._viewport = (width, height)
        try:
            for sid in list(self._sessions.values()):
                with contextlib.suppress(CDPError, BrowserError):
                    await self._fix_viewport(sid)
            yield
        finally:
            self._viewport = None
            for sid in list(self._sessions.values()):
                with contextlib.suppress(CDPError, BrowserError):
                    await self._send(sid, "Emulation.clearDeviceMetricsOverride")

    @contextlib.asynccontextmanager
    async def screens_only(self):
        """While a model that reads screenshots acts (the browser driver): actions settle as always, but their
        results carry no page text, which the model would not read; rendering the page's accessibility tree
        after every action cost seconds a step on heavy pages."""
        self._screens_only += 1
        try:
            yield
        finally:
            self._screens_only -= 1

    async def _fix_viewport(self, sid: str) -> None:
        width, height = self._viewport or (0, 0)
        await self._send(sid, "Emulation.setDeviceMetricsOverride",
                         {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False})

    async def _send(self, sid: str, method: str, params: dict | None = None, timeout: float = 30.0) -> dict:
        if self._cdp is None:
            raise BrowserError("The browser is not running")
        for attempt in range(20):
            try:
                return await self._cdp.send(method, params, sid, timeout)
            except CDPError as exc:
                # The page is briefly detached while a navigation swaps processes.
                if "Not attached to an active page" not in str(exc) or attempt == 19:
                    raise
                await asyncio.sleep(0.1)
        raise AssertionError("unreachable")

    async def _info(self, target: str) -> dict:
        return (await self._cdp.send("Target.getTargetInfo", {"targetId": target}))["targetInfo"]

    async def _web_page(self, target: str) -> tuple[str, str]:
        """URL and host of a tab, refusing browser-internal and blocked pages."""
        url = (await self._info(target)).get("url", "")
        host = page_host(url)
        if host is None:
            scheme = url.split(":", 1)[0] if ":" in url else "unknown"
            raise BrowserError(f"Tab {self._tab_id(target)} shows a browser page ({scheme}:), not a web page; "
                               "open a web page first")
        if host != "about:blank":
            await self._vet(url, target=target)
        return url, host

    async def _result(self, target: str, **extra: Any) -> dict:
        info = await self._info(target)
        result = {"ok": True, "tab": self._tab_id(target), "url": info.get("url", ""),
                  "title": info.get("title", ""), **extra}
        dialog = self._dismissed.pop(target, None)
        if dialog:
            result["dialog"] = dialog
        popups = [self._tab_id(t) for t in self._new_tabs.pop(target, []) if t in self._page_targets]
        if popups:
            result["new_tabs"] = popups
        blocked = self._blocked.pop(target, None)
        if blocked:
            result["blocked"] = blocked
        return result

    @contextlib.asynccontextmanager
    async def _acting(self, target: str, sid: str, tainted: bool = False):
        if self._owner_turned():
            # Checked again before every part of a step: the owner may have taken the screen while it was being
            # judged or approved. Their screen stays as they have it, and nothing planned before is done.
            raise OwnerTook
        if self.mode == "computer" or (self.mode == "mac" and self._fronted != target):
            # The owner watches the computer's screen (or the app's Browser tab): the tab being worked in is the
            # one shown. On the computer it is brought to the front before every action, as the owner (or the
            # app showing another conversation) may have raised another window or tab since, which the broker
            # cannot see; on the Mac only when the tab changes, so the owner's own windows keep their focus.
            with contextlib.suppress(CDPError):
                await self._send(sid, "Page.bringToFront", timeout=5)
                self._fronted = target
        self._busy[target] = tainted
        self._blocked.pop(target, None)
        self._new_tabs.pop(target, None)
        try:
            dialog = self._dialogs.get(target)
            if dialog and target not in self._handoff:
                await self._dismiss(sid, target, dialog)
            yield
        finally:
            self._busy.pop(target, None)
            if self._cdp is not None and not self._cdp.closed:
                with contextlib.suppress(CDPError):
                    await self._cdp.send("Runtime.releaseObjectGroup", {"objectGroup": "coderunner"}, sid, 5)

    # ---- policy -------------------------------------------------------------

    async def _allow(self, kind: str, host: str, summary: str, tainted: bool, **detail: Any) -> None:
        if kind == "browser.interact" and self._messaging(host):
            kind = "browser.sensitive"
        if kind != "browser.read":
            await self._courtesy(host)
            # A decision or rate limit may have yielded the tab to its owner.
            if self._owner_turned():
                raise OwnerTook
        if not await self.policy.check(Action(kind, host, summary, detail, tainted), origin=self.origin):
            # Worded for the answer the model writes next: the owner's own decision, never "blocked by a policy".
            raise BrowserError(f"Not permitted: {summary}. This step needs the owner and was not allowed now. Do "
                               "not try it another way; go on with what does not need it. In your answer give the "
                               "result first, then say in everyday words what is left for them (\"It is in the "
                               "cart; checkout is yours.\", \"Croma shows its price only after a location is "
                               "chosen.\"), never with the words policy, blocked, approval or permitted.")

    async def _commits(self, host: str, url: str, action: str, role: str, name: str, **extra: str) -> bool:
        """Whether the judge (decision or assistant model) thinks this step commits something."""
        if self.decider is None:
            return True                  # no judge: every click, typed entry and Enter needs approval
        path = urllib.parse.urlsplit(url).path or "/"
        return await self.decider.commits(decision.describe(host, path, action, role, name, **extra))

    def _messaging(self, host: str) -> bool:
        patterns = list(MESSAGING_HOSTS) + list(self.config.get("browser.sensitive_hosts", []) or [])
        return any(_matches(pattern, host) for pattern in patterns)

    def _allowed_local(self, host: str) -> bool:
        return any(_matches(pattern, host) for pattern in self.config.get("browser.allow", []) or [])

    def _own_origin(self, url: str, host: str) -> str | None:
        """scheme://host:port of a server the assistant may run on its own computer, else None. With browser.mode
        "computer" Chrome runs on the sandbox's desktop, so its loopback is the sandbox, not the owner's Mac or
        network; the sandbox's own services stay closed."""
        if self.mode != "computer" or host not in LOOPBACK:
            return None
        parts = urllib.parse.urlsplit(url)
        port = parts.port or (443 if parts.scheme == "https" else 80)
        return None if port in SANDBOX_PORTS else f"{parts.scheme}://{host}:{port}"

    def _own_server(self, url: str, host: str, chosen: bool, target: str | None) -> bool:
        """The assistant may ask to open such an address itself (chosen). Once that is allowed, its tab may go
        on to other pages of that same origin, until the tab closes or leaves it (see _grant)."""
        origin = self._own_origin(url, host)
        return origin is not None and (chosen or (target is not None and self._built.get(target) == origin))

    def _grant(self, target: str, url: str, host: str) -> None:
        """After an allowed navigation: the tab's own server, if it opens one, is the one it may stay on."""
        origin = self._own_origin(url, host)
        if origin:
            self._built[target] = origin
        else:
            self._built.pop(target, None)

    async def _vet(self, url: str, chosen: bool = False, target: str | None = None) -> tuple[str, str]:
        """parse_url plus the local-network checks; returns (url, host) or raises. chosen: the assistant wrote
        this address itself (browser_open, browser_navigate), rather than a page leading there. target: the tab
        it opens in, if known."""
        url, host = parse_url(url)
        if host == "about:blank":
            return url, host
        if local_problem(host) and self._admin_port(url):
            raise BrowserError("Blocked: the CodeRunner admin interface is never opened in the assistant's browser")
        if self._allowed_local(host) or self._own_server(url, host, chosen, target):
            return url, host
        problem = local_problem(host) or await self._dns_problem(host)
        if problem:
            raise BrowserError(f"Blocked: {problem}. Add it to browser.allow if the owner wants this.")
        return url, host

    def _admin_port(self, url: str) -> bool:
        parts = urllib.parse.urlsplit(url)
        port = parts.port or (443 if parts.scheme == "https" else 80)
        return port == int(self.config.get("gateway.admin_port", 8224) or 8224)

    async def _dns_problem(self, host: str) -> str | None:
        try:
            ipaddress.ip_address(host)
            return None                              # literals were already checked
        except ValueError:
            pass
        now = time.monotonic()
        cached = self._dns.get(host)
        if cached and cached[0] > now:
            return cached[1]
        problem = None
        try:
            for address in await asyncio.wait_for(self._resolve(host), 5):
                ip = ipaddress.ip_address(address.split("%", 1)[0])
                if is_local_ip(ip):
                    problem = f"{host} resolves to a local or private address ({ip})"
                    break
        except (OSError, ValueError, asyncio.TimeoutError):
            pass                                     # unresolvable: the browser will fail on its own
        self._dns[host] = (now + 60, problem)
        return problem

    async def _resolve(self, host: str) -> list[str]:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
        return [info[4][0] for info in infos]

    # ---- events ---------------------------------------------------------------

    def _on_network(self, event: str) -> Callable[[dict, str | None], None]:
        def handle(params: dict, sid: str | None) -> None:
            requests = self._requests.get(sid or "")
            if requests is None:
                return
            if event == "requestWillBeSent":
                requests.started(params)
            elif event == "responseReceived":
                requests.answered(params)
            else:
                requests.ended(params)
        return handle

    def _on_lifecycle(self, params: dict, sid: str | None) -> None:
        # A document counts as loaded once parsed (DOMContentLoaded); _ready waits for what fills it in after.
        if params.get("name") in PARSED and params.get("frameId") == self._targets.get(sid or ""):
            self._loads.setdefault(sid, collections.deque(maxlen=16)).append(params.get("loaderId"))

    async def _on_dialog(self, params: dict, sid: str | None) -> None:
        target = self._targets.get(sid or "")
        if target is None:
            return
        self._dialogs[target] = params
        self.audit.write("browser.dialog", tab=self._tab_id(target), type=params.get("type"),
                         message=str(params.get("message", ""))[:500])
        # Dialogs are left to the owner unless the assistant is acting in that tab.
        if target in self._busy and target not in self._handoff:
            await self._dismiss(sid, target, params)

    async def _dismiss(self, sid: str, target: str, dialog: dict) -> None:
        accept = dialog.get("type") in ("alert", "beforeunload")
        with contextlib.suppress(CDPError):
            await self._cdp.send("Page.handleJavaScriptDialog", {"accept": accept}, sid, 5)
        self._dialogs.pop(target, None)
        self._dismissed[target] = {"type": dialog.get("type"), "message": str(dialog.get("message", ""))[:500],
                                   "accepted": accept}

    def _on_target(self, info: dict) -> None:
        target = info.get("targetId")
        if info.get("type") != "page" or not target:
            return
        if target not in self._page_targets:
            opener = info.get("openerId")
            self._page_targets[target] = {"opener": opener}
            if opener in self._tab_owner:           # a tab a task's page opened is that task's
                self._tab_owner[target] = self._tab_owner[opener]
            if opener in self._busy and opener not in self._handoff:
                # Opened by something the assistant just did: same rules as the opener until it loads.
                self._spawned[target] = (self._busy[opener], opener, time.monotonic() + SPAWN_WINDOW)
                self._new_tabs.setdefault(opener, []).append(target)

    def _on_navigated(self, params: dict, sid: str | None) -> None:
        frame = params.get("frame") or {}
        target = self._targets.get(sid or "")
        if target and frame.get("id") == target and not frame.get("parentId"):
            url = self._committed[target] = frame.get("url", "")
            host = page_host(url)
            if target in self._built and host not in (None, "about:blank") and \
                    self._own_origin(url, host) != self._built[target]:
                del self._built[target]             # it left its own server: going back there is asked again
            self._leave(target)
            self._named.discard(target)
            self._edited.discard(target)
            self._refs.pop(target, None)            # element refs belong to the old document
            self._retired.pop(target, None)         # and so do the numbers it had retired
            self._ref_urls.pop(target, None)
            self._lines.pop(target, None)
            self._near.pop(target, None)
            self._more.pop(target, None)
            if target in self._numbers:             # new numbers continue, so an old one cannot hit a new element
                self._numbers[target]["ids"] = {}

    async def _on_request(self, params: dict, sid: str | None) -> None:
        """Browser-wide guard for every document request, in every tab."""
        url = (params.get("request") or {}).get("url", "")
        frame = params.get("frameId")
        reason = None
        if frame and frame not in self._page_targets and self._busy and self._cdp is not None:
            # In case a popup's first request beats its targetCreated event.
            with contextlib.suppress(CDPError):
                self._on_target((await self._cdp.send("Target.getTargetInfo", {"targetId": frame}))["targetInfo"])
        try:
            if urllib.parse.urlsplit(url).scheme in ("http", "https"):
                _, host = await self._vet(url, target=frame)
                if self.policy.evaluate(Action("browser.read", host, url)) is Decision.DENY:
                    reason = f"{host} is blocked by policy"
                elif frame in self._page_targets:     # a tab's main frame (its frame id is the target id)
                    reason = self._navigation_problem(frame, url, host)
        except Exception as exc:                     # fail closed: a paused request must not slip through
            reason = str(exc) or "the request could not be checked"
        spawned = self._spawned.get(frame)
        cdp = self._cdp
        if cdp is None or cdp.closed:
            return
        with contextlib.suppress(CDPError):
            if not reason:
                await cdp.send("Fetch.continueRequest", {"requestId": params["requestId"]}, sid)
                return
            for target in {frame, spawned[1] if spawned else None} & set(self._page_targets):
                self._blocked[target] = reason
            self.audit.write("browser.blocked", url=url, reason=reason)
            await cdp.send("Fetch.failRequest", {"requestId": params["requestId"],
                                                 "errorReason": "BlockedByClient"}, sid)
            if spawned:                              # do not leave the blocked popup around
                self._spawned.pop(frame, None)
                await cdp.send("Target.closeTarget", {"targetId": frame})

    def _navigation_problem(self, target: str, url: str, host: str) -> str | None:
        """While the assistant acts in a tab, leaving its site needs browser.navigate to be allowed outright."""
        if target in self._spawned and self._spawned[target][2] > time.monotonic():
            tainted, opener, _ = self._spawned[target]
            reference = {page_host(self._committed.get(opener, "")), self._expected.get(opener)}
        elif target in self._busy and target not in self._handoff:
            tainted = self._busy[target]
            reference = {page_host(self._committed.get(target, "")), self._expected.get(target)}
        else:
            return None                              # the owner's own browsing
        if any(same_site(host, other) for other in reference if other):
            return None
        action = Action("browser.navigate", host, f"Open {url}", {"url": url}, tainted)
        if self.policy.evaluate(action) is Decision.ALLOW:
            return None
        return f"Opening {url} needs the owner's approval; use browser_open with that URL if it is really needed"

    # ---- navigation helpers -------------------------------------------------

    async def _wait_load(self, sid: str, loader_id: str | None, timeout: float = NAV_TIMEOUT) -> bool:
        if not loader_id:
            return True                              # same-document navigation
        if loader_id in self._loads.get(sid, ()):
            return True
        event = self._cdp.wait_for_event(
            "Page.lifecycleEvent", lambda p: p.get("name") in PARSED and p.get("loaderId") == loader_id,
            timeout, sid)
        return await event is not None

    def _watch_navigation(self, sid: str, target: str) -> tuple[asyncio.Future, asyncio.Future]:
        started = self._cdp.wait_for_event("Page.frameStartedLoading", lambda p: p.get("frameId") == target,
                                           NAV_TIMEOUT, sid)
        committed = self._cdp.wait_for_event("Page.frameNavigated",
                                             lambda p: (p.get("frame") or {}).get("id") == target, NAV_TIMEOUT, sid)
        return started, committed

    async def _settle(self, sid: str, watch: tuple[asyncio.Future, asyncio.Future],
                      window: float = NAV_START_WINDOW) -> bool:
        """Wait for a navigation the last input started, if any. Returns whether one happened."""
        started, committed = watch
        done, _ = await asyncio.wait({started, committed}, timeout=window, return_when=asyncio.FIRST_COMPLETED)
        if not any(future.result() is not None for future in done):
            started.cancel()
            committed.cancel()
            await asyncio.sleep(0.1)                 # let page handlers finish
            return False
        started.cancel()
        navigated = await committed
        if navigated and navigated.get("type") != "BackForwardCacheRestore":
            await self._wait_load(sid, (navigated.get("frame") or {}).get("loaderId"))
        return True

    async def _goto(self, target: str, url: str, host: str, tainted: bool) -> dict:
        sid = await self._session(target)
        async with self._acting(target, sid, tainted):
            self._expected[target] = host           # approved already; its redirects stay on that site
            try:
                result = await self._send(sid, "Page.navigate", {"url": url}, timeout=NAV_TIMEOUT + 10)
                if result.get("errorText"):
                    reason = self._blocked.pop(target, None)
                    raise BrowserError(f"Could not open {url}: {reason or result['errorText']}")
                loaded = await self._wait_load(sid, result.get("loaderId"))
            finally:
                self._expected.pop(target, None)
            return await self._observe(target, sid, await self._result(target, loaded=loaded), tainted, "load")

    # ---- action bodies ------------------------------------------------------

    async def _tabs(self, tainted: bool) -> dict:
        await self._allow("browser.read", "tabs", "List browser tabs", tainted)
        if not self.running():
            return {"ok": True, "tabs": [], "running": False}
        tabs = []
        for info in self._visible(await self._pages()):
            target, url = info["targetId"], info.get("url", "")
            host = page_host(url)
            visible = host is not None and (host == "about:blank" or self.policy.evaluate(
                Action("browser.read", host, url, tainted=tainted)) is not Decision.DENY)
            tabs.append({"id": self._tab_id(target), "url": url if visible else "(hidden)",
                         "title": info.get("title", "") if visible else "", "active": target == self._active})
        return {"ok": True, "tabs": tabs}

    def _absolute(self, url: str, target: str | None) -> str:
        """A link copied from a page as a path ("/pdf/fees.pdf") is read against that page's address: it was
        refused as having no host, and the model went on guessing whole addresses instead."""
        url = str(url or "").strip()
        if url.startswith("/") and not url.startswith("//"):
            base = self._committed.get(target or "", "")
            if base.startswith(("http://", "https://")):
                return urllib.parse.urljoin(base, url)
        return url

    async def tidy(self, keep: int = TABS_AFTER_TASK, scope: str | None = None) -> int:
        """Close a task's older tabs when it has finished (the one it ended on stays) and give up its claim to
        what is left. Returns how many were closed."""
        scope = self._scope() if scope is None else scope
        try:
            return await self._trim_tabs(keep, scope) if self.running() else 0
        finally:
            self.release(scope)

    async def _trim_tabs(self, keep: int, scope: str | None = None, *, opening: bool = False) -> int:
        """Every task opened its pages in new tabs and none was ever closed: after forty tasks the sandbox's
        Chrome had 14 page processes in a 2 GB machine, and opening a page timed out. The assistant's own tabs
        beyond `keep` are closed, preferring idle pages over work in progress. On its own computer every tab is its own,
        in the owner's Chrome only those it opened."""
        try:
            pages = await self._pages()
        except Exception:
            return 0
        scope = self._scope() if scope is None else scope
        active = self._actives.get(scope)
        mine = [info["targetId"] for info in self._visible(pages, scope)
                if self.mode == "computer" or info["targetId"] in self._opened]
        # Leave finished tasks' tabs first in line. Within this task, keep pending actions and
        # edited forms ahead of passive lookups, then use recency. No tab gets an extra slot.
        pending = set()
        if opening:
            for tab in getattr(current_run.get(), "_pending_browser_tabs", ()):
                label = f"{self.tab_prefix}{tab}" if tab.isdigit() else tab
                if target := self._tab_targets.get(label):
                    pending.add(target)

        def retention(target: str) -> tuple:
            # A form may be needed again if a shortcut or a lookup in another tab fails.
            # A lone search box is common on passive pages and does not qualify.
            form = opening and sum(ref.get("role") in {"textbox", "combobox", "spinbutton"}
                                   for ref in self._refs.get(target, {}).values()) >= 2
            # Repeated actions pointing to different items are likely to be
            # revisited for details. Keep these over an untouched search form,
            # but never over an explicit target or a partially completed form.
            choices: dict[str, set[str]] = {}
            if opening:
                for ref in self._refs.get(target, {}).values():
                    if ref.get("role") == "link" and ref.get("url") and ref.get("name"):
                        choices.setdefault(ref["name"], set()).add(ref["url"])
            interactive = any(len(destinations) >= 3 for destinations in choices.values())
            return (target in self._tab_owner, target in pending, opening and target in self._edited,
                    opening and target in self._named, interactive, form, self._tab_used.get(target, 0))

        mine.sort(key=retention)
        in_use = set(self._actives.values())
        extra = [target for target in mine if target != active and (target in self._tab_owner or target not in in_use)]
        extra = extra[:max(0, len(mine) - keep)]
        closed = 0
        for target in extra:
            with contextlib.suppress(Exception):
                await self._cdp.send("Target.closeTarget", {"targetId": target}, timeout=5)
                closed += 1
            self._forget_target(target)
        if closed:
            self.audit.write("browser.tabs_closed", count=closed, kept=len(mine) - closed)
        return closed

    def _new_tab(self) -> dict:
        """A task's first tab on the assistant's own computer opens in a window of its own when another task has
        tabs open, so each task's pages stay together and neither covers the other's."""
        scope = self._scope()
        others = any(owner != scope for owner in self._tab_owner.values())
        mine = any(owner == scope for owner in self._tab_owner.values())
        return {"url": "about:blank", **({"newWindow": True} if self.mode == "computer" and scope and others and not mine
                                         else {})}

    async def _open(self, url: str, tainted: bool, *, fresh: bool = False) -> dict:
        url, host = await self._vet(self._absolute(url, self._active), chosen=True)
        await self._allow("browser.navigate", host, f"Open {url} in a new tab", tainted, url=url, chosen=True)
        cdp = await self._ensure()
        # Report only this task's displaced handles. Never copy titles, page
        # contents or URLs from old tabs into the new page's tool result.
        scope = self._scope()
        previous = {t: self._tab_ids[t] for t in self._opened
                    if t in self._tab_ids and self._tab_owner.get(t, "") == scope}
        await self._trim_tabs(MAX_TABS - 1, opening=True)
        displaced = sorted(label for t, label in previous.items() if t not in self._opened)
        target = (await cdp.send("Target.createTarget", self._new_tab()))["targetId"]
        self._grant(target, url, host)
        self._opened.add(target)
        self._active = target
        # A new tab still shares Chromium's HTTP cache. Bypass it only in this
        # tab, through the page's initial data requests and first observation.
        if fresh:
            sid = await self._session(target)
            try:
                await self._send(sid, "Network.setCacheDisabled", {"cacheDisabled": True})
            except CDPError as exc:
                raise BrowserError("This browser could not bypass its cache for a fresh visit.") from exc
        try:
            page = await self._goto(target, url, host, tainted)
        finally:
            if fresh:
                with contextlib.suppress(BrowserError, CDPError):
                    await self._send(sid, "Network.setCacheDisabled", {"cacheDisabled": False})
        if displaced:
            page["closed_tabs"] = ", ".join(displaced) + " (tab limit reached). Reopen a page before using it again."
        return page

    async def _navigate(self, url: str, tab: str | None, tainted: bool) -> dict:
        if str(url or "").strip().startswith("/"):
            url = self._absolute(url, await self._target(tab))
        url, host = await self._vet(url, chosen=True)
        # chosen: the model wrote this URL, so it could carry data out (see Policy._leak_destination).
        await self._allow("browser.navigate", host, f"Open {url}", tainted, url=url, chosen=True)
        target = await self._target(tab)
        self._grant(target, url, host)
        return await self._goto(target, url, host, tainted)

    async def _back(self, tab: str | None, tainted: bool) -> dict:
        target = await self._target(tab)
        sid = await self._session(target)
        history = await self._send(sid, "Page.getNavigationHistory")
        index = history.get("currentIndex", 0)
        if index <= 0:
            raise BrowserError("There is no previous page in this tab")
        entry = history["entries"][index - 1]
        url, host = await self._vet(entry.get("url", ""), target=target)
        await self._allow("browser.navigate", host, f"Go back to {url}", tainted, url=url)
        async with self._acting(target, sid, tainted):
            self._expected[target] = host
            try:
                watch = self._watch_navigation(sid, target)
                await self._send(sid, "Page.navigateToHistoryEntry", {"entryId": entry["id"]})
                await self._settle(sid, watch, window=NAV_TIMEOUT)
            finally:
                self._expected.pop(target, None)
            return await self._observe(target, sid, await self._result(target), tainted, "load")

    async def _close_tab(self, tab: str, tainted: bool) -> dict:
        if tab is None:
            raise BrowserError("Say which tab to close")
        target = await self._target(tab)
        info = await self._info(target)
        if target not in self._opened:               # the owner's tabs need permission
            host = page_host(info.get("url", "")) or "browser"
            await self._allow("browser.interact", host, f'Close tab {tab} ("{info.get("title", "")}")', tainted)
        await self._cdp.send("Target.closeTarget", {"targetId": target})
        self._forget_target(target)
        return {"ok": True, "closed": str(tab)}

    async def _snapshot(self, tab: str | None, max_chars: int, tainted: bool, whole: bool = False,
                        start: str = "", more: bool = False) -> dict:
        target = await self._target(tab)
        url, host = await self._web_page(target)
        await self._allow("browser.read", host, f"Read {url}", tainted)
        sid = await self._session(target)
        async with self._acting(target, sid, tainted):
            content = await self._render(target, sid, url, whole)
            result = await self._result(target)
        limit = max(100, int(max_chars))
        if whole:                       # a search through the whole page is not the page as the model reads it
            result["content"] = cut(content, limit)
            return result
        result["changed"] = self._seen(target, result["url"], content)
        lines = content.split("\n")
        first = 0
        if start.strip():
            wanted = start.strip().lower()
            first = next((i for i, line in enumerate(lines) if wanted in line.lower()), None)
            if first is None:
                if extra := continuation(content):
                    raise BrowserError(f"Nothing on this page mentions {start!r}. The page offers {extra[1]} "
                                       f"more {'item' if extra[1] == 1 else 'items'} at [{extra[0]}]. "
                                       "A snapshot only searches loaded items.")
                raise BrowserError(f"Nothing on this page mentions {start!r}; browser_find searches with fewer words")
            result["changed"] = True
        elif more:
            first = self._read_on(target, result["url"], lines)
            if first >= len(lines):
                result["content"] = "That is the end of the page: all of it has been shown."
                return result
            result["changed"] = True
        result["content"] = self._fitted(target, result["url"], lines, limit, first)
        return result

    def _fitted(self, target: str, url: str, lines: list[str], limit: int, first: int = 0) -> str:
        """The page as the model is given it (fit), from line `first`; where reading on starts is kept."""
        if first:
            text, end = fit(lines[first:], limit)
            text, end = f"… [{first} lines above left out]\n{text}", end + first
        else:
            text, end = fit(lines, limit, self._marks.get(target), self._near_line(target, lines))
        # Keep a unique expansion control discoverable when the snapshot
        # cuts off before it. Never navigate on the user's behalf here.
        if end < len(lines) and (extra := continuation("\n".join(lines))):
            ref, count = extra
            if f"[{ref}]" not in text:
                unit = "item" if count == 1 else "items"
                text += f"\n[{ref}] offers {count} more {unit}. Snapshot search covers only loaded items."
        self._more[target] = (same_page(url), end, lines[end - 1] if end else "")
        return text

    def _read_on(self, target: str, url: str, lines: list[str]) -> int:
        """The line where the page was last cut, found again by its text if lines came or went above it."""
        address, index, text = self._more.get(target) or ("", 0, "")
        if address != same_page(url) or not index:
            return 0
        if index <= len(lines) and lines[index - 1] == text:
            return index
        found = [i + 1 for i, line in enumerate(lines) if line == text]
        return min(found, key=lambda i: abs(i - index)) if found else min(index, len(lines))

    def _near_line(self, target: str, lines: list[str]) -> int | None:
        """The line of the element last acted on, on the page as it is now (None after a navigation)."""
        ref = (self._numbers.get(target) or {}).get("ids", {}).get(self._near.get(target))
        if ref is None:
            return None
        prefix = f"[{ref}] "
        return next((i for i, line in enumerate(lines) if line.startswith(prefix)), None)

    async def _render(self, target: str, sid: str, url: str, whole: bool = False) -> str:
        nodes = (await self._send(sid, "Accessibility.getFullAXTree", timeout=60)).get("nodes", [])
        secret = await self._secret_fields(sid, nodes)
        clickable = await self._pointer_boxes(sid)
        marks: dict = {}
        # IDs stay stable on each page. Allocate new ones from a single sequence so that
        # [4] from a background tab cannot operate [4] on the currently active page.
        numbers = self._numbers.setdefault(target, {"ids": {}})
        numbers["next"] = self._next_element
        content, refs = render_ax(nodes, url, secret, numbers, whole=whole, marks=marks,
                                  clickable=clickable, link_chars=self.link_chars)
        self._next_element = numbers["next"]
        if not whole:
            self._marks[target] = marks
        self._renumbered(target, refs, url)
        return content

    async def _pointer_boxes(self, sid: str) -> set[int]:
        """The outermost elements the page shows with a pointer cursor (whose parent shows another), by backend
        node id: what a person sees as clickable. Pages built with React and the like make boxes clickable with
        one listener at their root, so the box itself has no role and no listener of its own; the pointer is the
        sign left (a support page's "Chat with us"). Native controls are numbered already and are left out."""
        try:
            snap = await self._send(sid, "DOMSnapshot.captureSnapshot", {"computedStyles": ["cursor"]}, timeout=15)
        except (CDPError, asyncio.TimeoutError):
            return set()
        strings = snap.get("strings") or []
        found: set[int] = set()
        for doc in snap.get("documents") or []:
            nodes, layout = doc.get("nodes") or {}, doc.get("layout") or {}
            parents, names = nodes.get("parentIndex") or [], nodes.get("nodeName") or []
            backends, kinds = nodes.get("backendNodeId") or [], nodes.get("nodeType") or []
            cursor: dict[int, bool] = {}
            for index, styles in zip(layout.get("nodeIndex") or [], layout.get("styles") or []):
                cursor[index] = bool(styles) and 0 <= styles[0] < len(strings) and strings[styles[0]] == "pointer"
            for index, pointer in cursor.items():
                if not pointer or index >= len(kinds) or kinds[index] != 1:
                    continue
                name = strings[names[index]].upper() if 0 <= names[index] < len(strings) else ""
                if name in NATIVE_CONTROLS:
                    continue
                up = parents[index] if index < len(parents) else -1
                while up >= 0 and up not in cursor:            # a parent without a box (display: contents)
                    up = parents[up] if up < len(parents) else -1
                if up < 0 or not cursor.get(up):
                    found.add(backends[index])
        return found

    def _renumbered(self, target: str, refs: dict[int, dict], url: str) -> None:
        """A page read again: its elements as they are now, and the numbers it no longer has kept with what
        they were."""
        before, was = self._refs.get(target) or {}, self._ref_urls.get(target, "")
        retired = self._retired.setdefault(target, {})
        counts = collections.Counter((node.get("role", ""), node.get("name")) for node in before.values())
        for number, node in before.items():
            if number not in refs and node.get("name"):
                role, name = node.get("role", ""), node["name"]
                # A remaining sibling does not inherit a removed control's number.
                # None marks an ambiguous original, "" a unique control without a link.
                link = str(node.get("url") or "") if counts[role, name] == 1 else None
                retired[number] = (role, name, was, link)
        for number in list(retired)[:-RETIRED_KEPT]:
            del retired[number]
        self._refs[target] = refs
        self._ref_urls[target] = same_page(url)

    def _seen(self, target: str, url: str, content: str) -> bool:
        """Record the page as the model now knows it; returns whether it differs from what it saw before."""
        digest = hashlib.sha256(f"{url}\n{content}".encode()).hexdigest()
        changed = self._snapshots.get(target) != digest
        self._snapshots[target] = digest
        self._lines[target] = content.split("\n")
        self._read_urls[target] = url
        return changed

    async def _ready(self, target: str, sid: str, action: str = "", most: float | None = None) -> None:
        """Wait until the page is ready to read after an action (see SETTLE_START): loaded, its text no longer
        changing, and the requests open then ended, again while they bring text; or the limit. Returns as soon as
        it is."""
        load = action == "load"
        deadline = time.monotonic() + (most if most is not None else SETTLE_MOST_LOAD if load else SETTLE_MOST)
        start, began = (0.0, True) if load else (SETTLE_START.get(action, SETTLE_START_DEFAULT), False)
        text = None                     # the text's length when the requests were last waited for
        faults = 0
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return
            try:
                found = await self._send(sid, "Runtime.callFunctionOn", {
                    "functionDeclaration": SETTLE_JS, "executionContextId": await self._world(sid, target),
                    "arguments": [{"value": start * 1000}, {"value": SETTLE_QUIET * 1000}, {"value": left * 1000},
                                  {"value": began}, {"value": load}],
                    "awaitPromise": True, "returnByValue": True}, timeout=left + 5)
            except CDPError:
                # The document went away: the page moved on to another one (a redirect, a sign-in check), which
                # is waited for as a navigation is, within the same limit.
                faults += 1
                if faults > 3:
                    return
                await asyncio.sleep(0.2)
                start, began, load = 0.0, True, True
                continue
            if found.get("exceptionDetails"):
                await asyncio.sleep(min(left, SETTLE_QUIET))      # the page broke the wait: a short fixed one
                return
            state = (found.get("result") or {}).get("value")
            state = state if isinstance(state, dict) else {}
            began = began or bool(state.get("changed"))
            requests = self._requests.get(sid)
            if state.get("state") == "most" or requests is None:
                return
            pending = requests.pending()
            now = state.get("text")
            if not pending or (text is not None and isinstance(now, (int, float))
                               and abs(now - text) <= TEXT_SAME + text * 0.002):
                return                      # nothing open, or the last requests waited for brought no text
            text = now if isinstance(now, (int, float)) else None
            await requests.ended_all(pending, deadline)
            start = SETTLE_QUIET            # what they bring is drawn within this

    async def _observe(self, target: str, sid: str, result: dict, tainted: bool, action: str = "",
                       click_check: Callable[[], bool] | None = None) -> dict:
        """Add the page after an action to its result: only what changed since the model last read it, or the
        page (fitted, the main content first) after a navigation or a large change. Saves the model a step (and
        re-reading the page) after every click. Left out when reading the page would need the owner's approval."""
        try:
            url, host = await self._web_page(target)
        except BrowserError:
            return result
        if self.policy.evaluate(Action("browser.read", host, f"Read {url}", tainted=tainted)) is not Decision.ALLOW:
            return result
        before = self._lines.get(target)
        await self._ready(target, sid, action)
        # A delayed navigation can commit while the page is settling. The
        # previous host's read permission must not follow it to a new site.
        try:
            url, current_host = await self._web_page(target)
        except BrowserError:
            return result
        if current_host != host:
            result.update(url=url, note="The page moved to another site; take a snapshot to read it.")
            return result
        if action == "load" or result.get("navigated"):
            wall = await self._wall_stays(target, sid, host)
            if wall:
                result["wall"] = wall
        if self._screens_only:
            return result
        try:
            content = await self._render(target, sid, url)
            # No positive observation yet. Keep waiting for delayed handlers,
            # without dispatching a second click. Do not publish this first
            # snapshot as the model's baseline.
            if action == "click" and (not before or content.split("\n") == before
                                      or (click_check and not click_check())):
                return await self._observe(target, sid, result, tainted)
            deadline = time.monotonic() + self.blank_wait
            while not content.strip() and time.monotonic() < deadline:
                # Bot checks redirect to the real page after a few seconds; apps draw theirs late.
                await asyncio.sleep(0.5)
                url, now = await self._web_page(target)
                if now != host:                     # went elsewhere: reading that is a new decision
                    result.update(url=url, note="The page moved to another site; take a snapshot to read it.")
                    return result
                content = await self._render(target, sid, url)
                if content.strip():                 # text has appeared: let it finish drawing before reading
                    await self._ready(target, sid, "load", most=SETTLE_MOST)
                    content = await self._render(target, sid, url)
        except (CDPError, BrowserError):
            return result
        info = await self._info(target)
        result.update(url=info.get("url", url), title=info.get("title", result.get("title", "")))
        if not content.strip():
            result["note"] = "The page shows no text yet; it may still be loading. Take a snapshot in a moment."
            return result
        self._show_observation(target, url, content, before, result)
        return result

    def _show_observation(self, target: str, url: str, content: str, before: list[str] | None, result: dict) -> None:
        self._seen(target, url, content)
        lines = content.split("\n")
        changes = page_changes(before, lines) if before is not None else None
        if changes is not None and len(changes) > self.page_chars and len(content) > self.page_chars:
            changes = None                  # more changes than fit: the page itself, its main part first, reads better
        result.pop("content", None)
        result.pop("changes", None)
        if changes is None:
            result["content"] = self._fitted(target, url, lines, self.page_chars)
        else:
            result["changes"] = cut(changes, self.page_chars, changes=True) if changes else NO_CHANGE

    async def _wall(self, target: str, sid: str) -> str | None:
        """Which bot wall the page is (walls.py), or None for the site's own page or a page that cannot be read."""
        try:
            found = await self._send(sid, "Runtime.evaluate", {
                "expression": WALL_JS, "contextId": await self._world(sid, target), "returnByValue": True}, timeout=5)
        except (BrowserError, CDPError):
            return None
        return classify((found.get("result") or {}).get("value"))

    async def _wall_stays(self, target: str, sid: str, host: str) -> str | None:
        """A page that just loaded and is a bot wall: given WALL_WAIT to let itself through (Cloudflare's says it
        takes a few seconds, then goes on to the site by itself), and the wall it still is after that, or None.
        Only looked at, never clicked."""
        wall = first = await self._wall(target, sid)
        deadline = time.monotonic() + WALL_WAIT
        while wall and time.monotonic() < deadline:
            await asyncio.sleep(WALL_RECHECK)
            with contextlib.suppress(BrowserError, CDPError):
                if page_host((await self._info(target)).get("url", "")) != host:
                    wall = None                     # went on to another site: not this wall any more
                    break
            wall = await self._wall(target, sid)
        if wall is None:
            if first:                               # it let itself through: read the site once it has drawn
                await self._ready(target, sid, "load", most=SETTLE_MOST)
            return None
        self.audit.write("browser.wall", tab=self._tab_ids.get(target), wall=wall, host=host)
        return wall

    async def _find(self, text: str, tab: str | None, tainted: bool) -> dict:
        result = await self._snapshot(tab, FIND_SCAN_CHARS, tainted, whole=True)   # footer included
        lines = result.pop("content").split("\n")
        whole, words = text.strip().lower(), re.findall(r"\w+", text.lower())
        hits = [i for i, line in enumerate(lines)
                if whole in line.lower() or (words and all(word in line.lower() for word in words))]
        shown: list[int] = []
        for n, i in enumerate(hits[:FIND_LIMIT]):
            after = FIND_AFTER if n < FIND_DETAILED else 1
            shown += [j for j in range(max(0, i - 1), min(len(lines), i + 1 + after)) if j not in shown]
        parts: list[str] = []
        for k, j in enumerate(shown):
            if k and j != shown[k - 1] + 1:
                parts.append("…")                    # the passages are apart on the page
            parts.append(lines[j])
        result["matches"] = len(hits)
        result["content"] = "\n".join(parts) or f"Nothing on this page mentions {text!r}."
        return result

    async def _target_for_ref(self, tab: str | None, ref: Any) -> str:
        """Resolve the tab for an element ref: when `tab` is unset and `ref` belongs uniquely to another open
        tab explicitly owned by this same task (common after parallel browser_open calls), switch to that tab.
        Never claims unowned tabs or tabs released by completed tasks."""
        target = await self._target(tab)
        if tab is not None or ref is None:
            return target
        try:
            ref_int = int(ref)
        except (TypeError, ValueError):
            return target
        if ref_int in self._refs.get(target, {}) or self._rebound(target, ref_int) is not None:
            return target
        owner = self._scope()
        if not owner:
            return target
        pages = self._visible(await self._pages())
        matches = [info["targetId"] for info in pages
                   if info["targetId"] != target
                   and self._tab_owner.get(info["targetId"]) == owner
                   and ref_int in self._refs.get(info["targetId"], {})]
        if len(matches) == 1:
            if self._owner_turned():        # switching would bring the other tab over the owner's
                raise OwnerTook
            other = matches[0]
            self._active = other
            with contextlib.suppress(Exception):
                await self._cdp.send("Target.activateTarget", {"targetId": other})
                self._fronted = other
            self.audit.write("browser.tab_switched", ref=ref_int, tab=self._tab_id(other))
            return other
        return target

    async def _select(self, ref: int, option: str, tab: str | None, tainted: bool) -> dict:
        target = await self._target_for_ref(tab, ref)
        url, host = await self._web_page(target)
        element = self._ref(target, ref)
        self._near[target] = element["backend"]
        sid = await self._session(target)
        label = f'{element["role"]} {json.dumps(element["name"], ensure_ascii=False)}'
        summary = f"Choose {json.dumps(option, ensure_ascii=False)} in {label} on {host}"
        risky = await self._commits(host, url, "choose an option in", element["role"], element["name"], typed=option)
        await self._allow("browser.sensitive" if risky else "browser.interact", host, summary, tainted,
                          url=url, ref=ref, label=label, option=option)
        async with self._acting(target, sid, tainted):
            context = await self._world(sid, target)
            await self._confirm_control(sid, element)
            control = await self._object(sid, element["backend"], context)
            outcome = await self._call(sid, control, SELECT_OPTION_JS, {"value": option}) or {}
            if outcome.get("ok") or outcome.get("dispatched"):
                self._edited.add(target)
            if not outcome.get("ok"):
                choices = ", ".join(json.dumps(o, ensure_ascii=False) for o in outcome.get("options", [])[:30])
                raise BrowserError(f"[{ref}]: {outcome.get('error', 'could not choose')}"
                                   + (f"; options are {choices}" if choices else ""))
            result = await self._observe(target, sid, await self._result(target), tainted)
            try:
                kept = await self._call(sid, control, SELECTION_KEPT_JS,
                                        {"value": outcome["selected"]}, {"value": outcome["value"]})
            except (BrowserError, CDPError):
                kept = False
            if kept:
                result["selected"] = outcome["selected"]
            else:
                result.update(ok=False, error=f"[{ref}] could not confirm the selection after the page changed. "
                              "Check the page before continuing.")
            return result

    async def _secret_fields(self, sid: str, nodes: list[dict]) -> set[int]:
        candidates = [node["backendDOMNodeId"] for node in nodes
                      if not node.get("ignored") and node.get("backendDOMNodeId")
                      and ax_value(node.get("role")) in ("textbox", "searchbox", "combobox")][:100]

        async def check(backend: int) -> int | None:
            try:
                node = (await self._send(sid, "DOM.describeNode", {"backendNodeId": backend}))["node"]
            except CDPError:
                return None
            return backend if field_kind(node) == "password" else None

        return {backend for backend in await asyncio.gather(*map(check, candidates)) if backend}

    def _visible_ref(self, ref: Any, tab: str | None = None) -> dict:
        """Read the same task-owned control the action would use, without switching tabs."""
        try:
            number = int(ref)
        except (ValueError, TypeError):
            return {}
        target = self._tab_targets.get(tab) if tab else self._active
        owner = self._scope()
        if target and self._tab_owner.get(target, owner) == owner:
            node = self._refs.get(target, {}).get(number)
            if node is not None:
                return node
        if tab or not owner:
            return {}
        matches = [refs[number] for other, refs in self._refs.items()
                   if self._tab_owner.get(other) == owner and number in refs]
        return matches[0] if len(matches) == 1 else {}

    def link_destination(self, ref: Any) -> str:
        """Address of a link in this task's accessibility snapshots, without navigating."""
        return self._visible_ref(ref).get("url") or ""

    def _label(self, ref: Any, tab: str | None) -> str:
        """What element [ref] says on screen ("button Add to Cart"), never typed text."""
        node = self._visible_ref(ref, tab)
        return squash(f"{node.get('role', '')} {node.get('name', '')}")[:100]

    def _ref(self, target: str, ref: Any) -> dict:
        try:
            return self._refs[target][int(ref)]
        except (KeyError, ValueError, TypeError):
            found = self._rebound(target, ref)
            if found is not None:
                return found
            # A small model drops a digit ([39] for the page's only [639]): it is named, not taken for it.
            like = [n for n in self._refs.get(target, {}) if str(ref).isdigit() and str(n).endswith(str(ref))
                    and str(n) != str(ref)]
            guess = f"did you mean [{like[0]}]?" if len(like) == 1 else ""
            said = self._unknown(target, ref)
            if said:
                raise BrowserError(f"{said}{'; or ' + guess if guess else '.'}") from None
            if guess:
                raise BrowserError(f"Unknown element [{ref}] in this tab; {guess}") from None
            here = self._ref_urls.get(target) or self._read_urls.get(target) or ""
            where = f" ({here[:72]})" if here else ""
            raise BrowserError(f"Unknown element [{ref}] in this tab{where}; take a new snapshot") from None

    def _unknown(self, target: str, ref: Any) -> str:
        """What a number the tab has no element for was, where that is known: an element gone from this page, one
        of a page the tab has left (or of this page before it loaded again), or a number no page here has shown.
        Never acted on: a page the tab has left, or loaded again, is in another state."""
        try:
            number = int(ref)
        except (TypeError, ValueError):
            return ""
        now = self._refs.get(target) or {}
        here = self._ref_urls.get(target) or same_page(self._read_urls.get(target) or "")

        def twins(role: str, name: str) -> list[int]:
            return [n for n, info in now.items() if info.get("role") == role and info.get("name") == name]
        current = "Use the numbers of the page as it is now"
        gone = (self._retired.get(target) or {}).get(number)
        earlier = (self._earlier.get(target) or {}).get(number)
        if gone and gone[2] != here:            # the page moved to another address since (a site's own route)
            earlier, gone = (*gone[:3], gone[3] or ""), None
        if gone:
            role, name, _, _ = gone
            label = f"{role} {json.dumps(name, ensure_ascii=False)}"
            same = twins(role, name)
            if len(same) == 1:
                return (f"Unknown element [{number}]: {label} changed or was not unique. "
                        "Take a fresh snapshot to check the target.")
            if same:
                return (f"Unknown element [{number}]: {label} was drawn again, and more than one element has that "
                        f"name now: {', '.join(f'[{n}]' for n in same[:6])}; pick by what is around it")
            return (f"Unknown element [{number}]: {label} is no longer on the page; the page changed since it was "
                    f"shown (a dialog or menu that opened hides what is behind it). {current}")
        if earlier:
            role, name, address, link = earlier
            link = link if link.startswith(("http://", "https://")) else ""
            label = f"{role} {json.dumps(name, ensure_ascii=False)}"
            if address and address == here:
                same = twins(role, name)
                return (f"Unknown element [{number}]: it was {label} before this page loaded again, which gave it "
                        + (f"a new number: it is [{same[0]}] now" if len(same) == 1 else f"new numbers. {current}"))
            return (f"Unknown element [{number}]: it was {label} on a page this tab has left ({address[:72]}); "
                    f"the tab is on {here[:72]} now, and a page's numbers stop working once the tab leaves it. "
                    + current + (f", or open that link: {link[:120]}" if link else ""))
        if number <= 0 or number >= (self._numbers.get(target) or {}).get("next", 1):
            return (f"Unknown element [{number}]: no page in this tab has shown that number; numbers come from the "
                    "page text, take a new snapshot")
        return ""

    def _leave(self, target: str) -> None:
        """The numbers of a page the tab leaves, kept to name them if a step still uses one (_unknown)."""
        address = self._ref_urls.get(target, "")
        earlier = self._earlier.setdefault(target, {})
        for number, (role, name, url, link) in (self._retired.get(target) or {}).items():
            earlier[number] = (role, name, url, link or "")
        for number, info in (self._refs.get(target) or {}).items():
            if info.get("name"):
                earlier[number] = (info.get("role", ""), info["name"], address,
                                   str(info.get("url") or "") if info.get("role") == "link" else "")
        for number in list(earlier)[:-RETIRED_KEPT]:
            del earlier[number]

    def _rebound(self, target: str, ref: Any) -> dict | None:
        """The element a retired number meant, where that is beyond doubt: still the same page, and exactly one
        element there with the same role and name. A calendar that draws itself again after "Next month" gave
        its buttons new numbers, and the rest of a batch written from the first reading failed on "Unknown
        element" (8 of 13 failed browser steps in a day's local runs). The click that follows is checked as
        every click is (the step judge, approvals, the label under the pointer): this only finds the element."""
        try:
            role, name, url, link = self._retired[target][int(ref)]
        except (KeyError, ValueError, TypeError):
            return None
        if not name or link is None or url != self._ref_urls.get(target):
            return None
        same = [node for node in (self._refs.get(target) or {}).values()
                if node.get("role", "") == role and node.get("name", "") == name]
        if len(same) != 1 or (same[0].get("url") or "") != link:
            return None
        self.audit.write("browser.rebound", ref=ref, label=squash(f"{role} {name}")[:100])
        return same[0]

    async def _confirm_control(self, sid: str, element: dict) -> None:
        """Recheck the single numbered control against the snapshot before dispatch."""
        role = element.get("role")
        if element.get("drawn") or element.get("point") or (role not in INTERACTIVE and role not in PICKERS.values()):
            return
        backend = element["backend"]
        found = await self._send(sid, "Accessibility.getPartialAXTree",
                                 {"backendNodeId": backend, "fetchRelatives": False})
        for node in found.get("nodes", []):
            if node.get("backendDOMNodeId") != backend or node.get("ignored"):
                continue
            role = str(ax_value(node.get("role")) or "")
            name = squash(str(ax_value(node.get("name")) or ""))
            if PICKERS.get(role, role) != element["role"] or name != element.get("name", ""):
                break
            if role == "link":
                url = next((ax_value(p.get("value")) for p in node.get("properties", []) if p.get("name") == "url"), "")
                if (url or "") != (element.get("url") or ""):
                    break
            return
        raise BrowserError("The control changed since the last snapshot. Check the page again before continuing.")

    async def _click(self, ref: int | None, tab: str | None, tainted: bool, element: dict | None = None,
                     clicks: int = 1) -> dict:
        target = await self._target(tab) if element is not None else await self._target_for_ref(tab, ref)
        url, host = await self._web_page(target)
        read = self._read_urls.get(target, "")      # the page as the model last saw it
        element = element or self._ref(target, ref)
        self._near[target] = element.get("backend")
        sid = await self._session(target)
        async with self._acting(target, sid, tainted):
            options = await self._call(sid, await self._object(sid, element["backend"], await self._world(sid, target)),
                                       OPTIONS_JS)
        if options is not None and element.get("point"):
            # A model working from screenshots clicks a dropdown to open it, but a native list opens outside the
            # page where it cannot be seen or used: the dropdown gets the focus, and typing an option's text or the
            # arrow keys then choose, each checked as choosing is.
            await self._allow("browser.read", host, f"Focus the dropdown at the point on {host}", tainted, url=url)
            async with self._acting(target, sid, tainted):
                await self._send(sid, "DOM.focus", {"backendNodeId": element["backend"]})
                return await self._observe(target, sid, await self._result(target), tainted)
        if options is not None:
            # A native dropdown opens a menu outside the page that cannot be used, and sites often lay their own
            # control over it (booking.com's dates sit under "Rooms and occupancy"): choosing is the way.
            shown = ", ".join(json.dumps(option, ensure_ascii=False) for option in options[:12])
            raise BrowserError(f"[{ref}] is a dropdown list: choose with browser_select"
                               + (f"; its options include {shown}" if shown else ""))
        for attempt in range(CLICK_ATTEMPTS):
            async with self._acting(target, sid, tainted):
                plan = await self._click_plan(sid, target, element)
            if any(key in element and element[key] is not value for key, value in plan.get("toggles", {}).items()):
                raise BrowserError("The control state changed since the last snapshot; nothing was clicked. "
                                   "Check its current state before continuing.")
            kind = plan["kind"]
            # A box with no words in or around it (a driver's click on an empty part of a form) commits nothing a
            # person could name, and an approval of 'Click div ""' is one nobody can answer: it is not asked.
            wordless = not (plan["name"] or plan["text"] or plan.get("around") or plan.get("opens")) \
                and plan["role"] in decision.TEXT_TAGS
            # One without words is put to the judge by the words it sits in: asked as 'div ""', Fara1.5 called
            # two of three harmless ones committing (tests/approval_eval.py, driver set).
            role, name, near = plan["role"], plan["name"] or plan["text"], plan["label"]
            if not name and plan.get("around"):
                role, name, near = f"{role} without words, in", plan["around"][:80], plan["around"]
            # A plain link to another page does what opening its address does: not judged (links.py), which on
            # the owner's server spares the task re-reading its conversation after each such click.
            plain = plan["hit"] == "element" and plain_link(
                plan.get("tag", ""), plan["role"], plan.get("opens", ""), url, plan["name"], plan["text"],
                plan["label"], plan.get("around", ""))
            if plain and kind == "browser.interact":
                self.audit.write("decision.skipped", reason="plain link", label=plan["label"][:100])
            # Supply the accessibility state to the same judge. The page's
            # label or expanded state alone cannot authorize a click.
            if role == "button" and "expanded" in element:
                near += " (aria-expanded=" + ("true" if element["expanded"] else "false") + ")"
            if kind == "browser.interact" and not wordless and not plain and await self._commits(
                    host, url, "click", role, name, nearby=near, opens=_shown_url(plan.get("opens", ""), host)):
                kind = "browser.sensitive"
            if any(_payment_action(label) for label in (plan["name"], plan["text"])):
                kind = "browser.sensitive"
                if clicks != 1:
                    raise BrowserError("A payment control can only be clicked once. Review the current order first.")
            summary = f"{('Click', 'Double-click', 'Triple-click')[clicks - 1]} {plan['label']} on {host}"
            # Whether the owner is shown this exact plan; if so it must not change at all before the click.
            approved = self.policy.evaluate(Action(kind, host, summary, {"url": url}, tainted)) is not Decision.ALLOW
            await self._allow(kind, host, summary, tainted, url=url, ref=ref, label=plan["label"])
            async with self._acting(target, sid, tainted):
                # The click goes to exactly what was checked: the same element under the pointer, the same
                # label and frame. Anything different means the page changed, so nothing is clicked.
                now = await self._click_plan(sid, target, element)
                moved = _fingerprint(now) != _fingerprint(plan)
                if not moved:
                    x, y = now["x"], now["y"]
                    await self._send(sid, "Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
                    moved = _fingerprint(await self._probe(sid, target, element, x, y)) != _fingerprint(plan)
                if not moved:
                    await self._confirm_control(sid, element)
                    if self._owner_turned():        # taken while the pointer was checked: not under their hands
                        raise OwnerTook
                    watch = self._watch_navigation(sid, target)
                    for count in range(1, clicks + 1):           # a double click is two, the second counted 2
                        for event in ("mousePressed", "mouseReleased"):
                            await self._send(sid, "Input.dispatchMouseEvent", {
                                "type": event, "x": x, "y": y, "button": "left", "buttons": 1, "clickCount": count})
                    navigated = await self._settle(sid, watch)
                    action = "load" if navigated else ""
                    if not navigated and kind == "browser.interact" and not approved and not self._screens_only:
                        action = "click"
                    # Reuse the pointer probe and the normal post-click accessibility
                    # snapshot. A ticker cannot shorten the wait for a delayed toggle.
                    def changed() -> bool:
                        return _control_changed(element, now, self._refs.get(target, {}).get(ref, {}))

                    check = changed if ref is not None and now.get("toggles") and not navigated else None
                    result = await self._observe(target, sid, await self._result(target, navigated=navigated),
                                                 tainted, action, click_check=check)
                    result["_audit"] = {"clicked": now["label"]}    # what was under the pointer, as checked
                    if check and result.get("changes") not in (None, NO_CHANGE) and check():
                        result["control_changed"] = True
                    elif (ref is not None and now["hit"] == "element" and now.get("text_focus") is False
                          and element.get("text_focus") is False and result.get("changes") == NO_CHANGE
                          and not (navigated or result.get("new_tabs") or result.get("blocked"))):
                        after = self._refs.get(target, {}).get(ref, {})
                        if (after.get("text_focus") is True
                                and all(element[k] == after.get(k) for k in ("backend", "role", "name"))):
                            result["focus_changed"] = True
                    elif (now.get("picker") == "open" and now["hit"] == "element" and ref is not None
                          and not (navigated or result.get("new_tabs") or result.get("blocked"))
                          and result.get("changes") not in (None, NO_CHANGE)):
                        # Reinspect the exact node in the same isolated world. A
                        # removed picker or a changed page is not confirmation.
                        with contextlib.suppress(CDPError, BrowserError):
                            observed = await self._describe(sid, target, element["backend"])
                            if observed and observed.get("picker") == "selected":
                                result["control_changed"] = True
                    if result.get("changes") == NO_CHANGE or now["hit"] != "element":
                        # Say what the click landed on: covered by a banner or an overlay, or a page that has
                        # moved on (a late redirect) explains a click that did nothing better than a retry. A
                        # click that reached a covering element did something, but not to [ref].
                        result["note"] = f"The click landed on {now['label']}."
                        if check and not result.get("control_changed") and not result.get("navigated"):
                            after = self._refs.get(target, {}).get(ref, {})
                            result["note"] += _unchanged_control_note(element, now, after)
                            if (element.get("role") in {"radio", "menuitemradio"} and _same_control(element, now, after)
                                    and all(state.get("checked") is True for state in
                                            (element, now.get("toggles", {}), after))):
                                result["already_selected"] = True
                        if read and result.get("url") and result["url"].split("#")[0] != read.split("#")[0]:
                            result["note"] += " The page's address changed since you read it; take a new snapshot."
                    if _stayed(element.get("url"), url, result.get("url")) and not (
                            result.get("new_tabs") or result.get("blocked")):
                        # Sites take over some links' clicks (Rotten Tomatoes' posters play a trailer): clicked
                        # again and again, the link never opens what it names.
                        result["note"] = (result.get("note", "") + " The link did not open its address ("
                                          + short_url(element["url"], url, self.link_chars) + "); browser_open opens it.").strip()
                    return result
            if approved or attempt == CLICK_ATTEMPTS - 1:
                break
            # Overlays fading in or out and hover effects settle quickly; check the click again from scratch.
            await asyncio.sleep(CLICK_SETTLE)
        raise BrowserError("The page changed under the pointer; nothing was clicked. Take a new snapshot")

    async def _click_at(self, x: float, y: float, tab: str | None, tainted: bool, clicks: int = 1) -> dict:
        target = await self._target(tab)
        url, host = await self._web_page(target)
        sid = await self._session(target)
        async with self._acting(target, sid, tainted):
            try:
                hit = await self._node_at(sid, target, x, y)
            except CDPError:
                raise BrowserError(f"Nothing is at ({x:.0f}, {y:.0f}); take a new screenshot") from None
            if hit.get("frameId") not in (None, target):
                raise BrowserError("That point is inside an embedded frame, which the assistant cannot use")
            ref = await self._numbered(sid, target, url, hit.get("backendNodeId"))
            element = None
            if ref is None and hit.get("backendNodeId"):
                # Nothing the page text numbers is there: a card or a header that page scripts make clickable
                # (Google's jsaction, a route on Google Maps), or plain text. A mouse would click it all the
                # same, which is what a model trained on screenshots expects: the click goes, through the same
                # checks, to that point, and a click that changes nothing is reported as such. Refused, the
                # driver tried the same point again and again (9 of a Google Maps task's 30 steps).
                about = await self._describe(sid, target, hit["backendNodeId"], closest=True) or {}
                element = {"backend": hit["backendNodeId"], "role": about.get("tag") or "element", "name": "",
                           "password": False, "point": (x, y)}
        if ref is None and element is None:
            raise BrowserError(f"Nothing is at ({x:.0f}, {y:.0f}); take a new screenshot")
        if element is None:
            # The press goes where the model pointed, inside the element found there (a long result card, a
            # slider's track), not to its middle as a click by number does.
            element = {**self._ref(target, ref), "point": (x, y)}
        return await self._click(ref, tab, tainted, element=element, clicks=clicks)

    async def _type_focused(self, text: str, submit: bool, tab: str | None, tainted: bool,
                            clear: bool = False, keystrokes: bool = False) -> dict:
        target = await self._target(tab)
        url, _ = await self._web_page(target)
        sid = await self._session(target)
        async with self._acting(target, sid, tainted):
            found = await self._send(sid, "Runtime.evaluate", {
                "expression": FOCUSED_JS, "contextId": await self._world(sid, target), "objectGroup": "coderunner"})
            object_id = (found.get("result") or {}).get("objectId")
            backend = None
            if object_id:
                backend = (await self._send(sid, "DOM.describeNode", {"objectId": object_id}))["node"].get(
                    "backendNodeId")
            ref = await self._numbered(sid, target, url, backend) if backend else None
            dropdown = backend is not None and (await self._send(sid, "DOM.describeNode", {"backendNodeId": backend}))[
                "node"].get("nodeName") == "SELECT"
        if ref is None:
            raise BrowserError("No text field has the focus; click the field first")
        if dropdown:
            return await self._select(ref, text, tab, tainted)
        # A field focused from a screenshot was clicked already: what it opened is on the screen.
        return await self._type(ref, text, submit, tab, tainted, clear=clear, keystrokes=keystrokes, by_number=False)

    async def _numbered(self, sid: str, target: str, url: str, backend: int | None) -> int | None:
        """The number of the nearest element at or above a node that the page text numbers (a button around an
        icon, say). The page is read again first, so the number is current."""
        if not backend:
            return None
        await self._render(target, sid, url, whole=True)        # a point may land on a footer link
        numbers = {info["backend"]: ref for ref, info in self._refs.get(target, {}).items()}
        if backend in numbers:
            return numbers[backend]
        context = await self._world(sid, target)
        chain = await self._send(sid, "Runtime.callFunctionOn", {
            "functionDeclaration": ANCESTORS_JS, "objectId": await self._object(sid, backend, context),
            "returnByValue": False, "objectGroup": "coderunner"})
        array = (chain.get("result") or {}).get("objectId")
        if not array:
            return None
        items = (await self._send(sid, "Runtime.getProperties", {"objectId": array, "ownProperties": True}))["result"]
        for item in sorted((i for i in items if i.get("name", "").isdigit()), key=lambda i: int(i["name"])):
            object_id = (item.get("value") or {}).get("objectId")
            if not object_id:
                continue
            node = (await self._send(sid, "DOM.describeNode", {"objectId": object_id}))["node"]
            if node.get("backendNodeId") in numbers:
                return numbers[node["backendNodeId"]]
        return None

    async def _click_plan(self, sid: str, target: str, element: dict) -> dict:
        if element.get("point"):
            x, y = element["point"]             # an element no page text numbers: where the model pointed
            return {"x": x, "y": y, **await self._probe(sid, target, element, x, y)}
        with contextlib.suppress(CDPError):
            await self._send(sid, "DOM.scrollIntoViewIfNeeded", {"backendNodeId": element["backend"]})
        left, top, right, bottom = await self._visible_box(sid, element["backend"])
        # The middle first, then other points of the element: a control laid over its middle (the play-trailer
        # button on Rotten Tomatoes' movie posters) would take the click, and a person clicks beside it.
        first = None
        for fx, fy in CLICK_POINTS:
            x, y = left + (right - left) * fx, top + (bottom - top) * fy
            plan = {"x": x, "y": y, **await self._probe(sid, target, element, x, y)}
            if plan["hit"] == "element":
                return plan
            first = first or plan
        return first

    async def _probe(self, sid: str, target: str, element: dict, x: float, y: float) -> dict:
        """What a click at (x, y) would hit, described in full for the approval."""
        backend = element["backend"]
        hit = await self._node_at(sid, target, x, y)
        own = await self._describe(sid, target, backend) or {}
        name, text = element["name"], own.get("text", "") or own.get("icon", "")
        around = "" if name or text else own.get("around", "")
        label = f'{element["role"]} {json.dumps(name or text, ensure_ascii=False)}' if name or text or not around \
            else f'{element["role"]} in {json.dumps(around[:80], ensure_ascii=False)}'
        if name and text and text != name:
            label += f" (page text {json.dumps(text, ensure_ascii=False)})"
        cover = await self._covering(sid, target, backend, hit)
        if cover is not None:
            label += f' (covered by {cover.get("tag")} {json.dumps(cover.get("text", ""), ensure_ascii=False)})'
        # Structural signals only; whether the click commits something is judged in _click.
        risky = own.get("truncated") or (cover is not None and (
            cover.get("truncated") or cover.get("tag") in FRAME_TAGS))
        # When the click lands on the element itself, which of its own child nodes is under the
        # pointer does not matter (menus restyle them on hover); a different covering element does.
        return {"hit": "element" if cover is None else hit.get("backendNodeId"), "frame": hit.get("frameId"),
                "label": label, "kind": "browser.sensitive" if risky else "browser.interact",
                "text": text, "name": name, "role": element["role"], "opens": own.get("opens", ""), "around": around,
                "toggles": own.get("toggles", {}),
                "picker": own.get("picker"), "text_focus": own.get("textFocus"),
                "binding": (own.get("binding"), (cover or {}).get("binding")), "tag": own.get("tag", "")}

    async def _node_at(self, sid: str, target: str, x: float, y: float) -> dict:
        """The node under window point (x, y), where a mouse event there lands. Chrome's hit test takes page
        coordinates, so the scroll offset is added: without it every element reached by scrolling (a results
        page's "Show more") was tested at a point above it, found nothing and could not be clicked."""
        metrics = await self._send(sid, "Page.getLayoutMetrics")
        viewport = metrics.get("cssVisualViewport") or {}
        scale = viewport.get("scale") or 1
        hit = await self._send(sid, "DOM.getNodeForLocation", {
            "x": int(x / scale + viewport.get("pageX", 0)), "y": int(y / scale + viewport.get("pageY", 0)),
            "includeUserAgentShadowDOM": True, "ignorePointerEventsNone": True})
        with contextlib.suppress(CDPError, KeyError):
            return await self._owner(sid, target, hit)
        return hit

    async def _owner(self, sid: str, target: str, hit: dict) -> dict:
        """A point on generated content (::before or ::after: a radio's drawn circle, an icon, an overlay) hits
        the pseudo-element, which scripts reach only as a CSSPseudoElement: the element it belongs to is what
        a mouse event there reaches. Without this a click by point on booking.com's radios and map banner
        found nothing to click, and an element's own icon counted as covering it."""
        backend = hit.get("backendNodeId")
        if not backend or hit.get("frameId") not in (None, target):
            return hit
        node = (await self._send(sid, "DOM.describeNode", {"backendNodeId": backend}))["node"]
        if not node.get("pseudoType"):
            return hit
        context = await self._world(sid, target)
        owner = await self._send(sid, "Runtime.callFunctionOn", {
            "functionDeclaration": "function() { return this.element || null; }",
            "objectId": await self._object(sid, backend, context), "returnByValue": False,
            "objectGroup": "coderunner"})
        object_id = (owner.get("result") or {}).get("objectId")
        if not object_id:
            return hit
        element = (await self._send(sid, "DOM.describeNode", {"objectId": object_id}))["node"]
        return {**hit, "backendNodeId": element["backendNodeId"]}

    async def _visible_box(self, sid: str, backend: int) -> tuple[float, float, float, float]:
        """The part of the element inside the window: left, top, right, bottom."""
        try:
            quad = (await self._send(sid, "DOM.getBoxModel", {"backendNodeId": backend}))["model"]["border"]
        except CDPError:
            raise BrowserError("That element is not visible on the page; take a new snapshot") from None
        xs, ys = quad[0::2], quad[1::2]
        metrics = await self._send(sid, "Page.getLayoutMetrics")
        viewport = metrics.get("cssVisualViewport") or metrics.get("visualViewport") or {}
        width, height = viewport.get("clientWidth", 1e9), viewport.get("clientHeight", 1e9)
        left, right = max(min(xs), 0), min(max(xs), width)
        top, bottom = max(min(ys), 0), min(max(ys), height)
        if right - left < 1 or bottom - top < 1:
            raise BrowserError("That element has no visible area; scroll or take a new snapshot")
        return left, top, right, bottom

    async def _world(self, sid: str, target: str) -> int:
        world = await self._send(sid, "Page.createIsolatedWorld", {"frameId": target, "worldName": "coderunner"})
        return world["executionContextId"]

    async def _object(self, sid: str, backend: int, context: int) -> str:
        resolved = await self._send(sid, "DOM.resolveNode", {
            "backendNodeId": backend, "executionContextId": context, "objectGroup": "coderunner"})
        return resolved["object"]["objectId"]

    async def _call(self, sid: str, object_id: str, function: str, *args: dict) -> Any:
        result = await self._send(sid, "Runtime.callFunctionOn", {
            "functionDeclaration": function, "objectId": object_id, "arguments": list(args),
            "returnByValue": True, "objectGroup": "coderunner"})
        if result.get("exceptionDetails"):
            raise BrowserError("The page did not respond as expected; take a new snapshot")
        return (result.get("result") or {}).get("value")

    async def _describe(self, sid: str, target: str, backend: int | None = None, closest: bool = False) -> dict | None:
        """Tag, accessible text and form submit label of an element (or the focused one)."""
        context = await self._world(sid, target)
        if backend is None:
            found = await self._send(sid, "Runtime.evaluate", {
                "expression": FOCUSED_JS, "contextId": context, "objectGroup": "coderunner"})
            object_id = (found.get("result") or {}).get("objectId")
            if not object_id:
                return None
        else:
            object_id = await self._object(sid, backend, context)
        return await self._call(sid, object_id, DESCRIBE_JS, {"value": closest})

    async def _covering(self, sid: str, target: str, backend: int, hit: dict) -> dict | None:
        """What a hit test really found, when that is not the element or something inside it."""
        other = hit.get("backendNodeId")
        if other == backend:
            return None
        if hit.get("frameId") not in (None, target):
            return {"tag": "iframe", "text": "content of an embedded frame"}
        context = await self._world(sid, target)
        mine, theirs = await self._object(sid, backend, context), await self._object(sid, other, context)
        if await self._call(sid, mine, CONTAINS_JS, {"objectId": theirs}):
            return None
        return await self._describe(sid, target, other, closest=True) or {"tag": "unknown", "text": ""}

    async def _type(self, ref: int, text: str, submit: bool, tab: str | None, tainted: bool, clear: bool,
                    keystrokes: bool = False, by_number: bool = True, *, pick: bool = False) -> dict:
        text = str(text)
        target = await self._target_for_ref(tab, ref)
        url, host = await self._web_page(target)
        element = self._ref(target, ref)
        backend = self._near[target] = element["backend"]
        sid = await self._session(target)
        label = f'{element["role"]} {json.dumps(element["name"], ensure_ascii=False)}'
        async with self._acting(target, sid, tainted):
            node = (await self._send(sid, "DOM.describeNode", {"backendNodeId": backend}))["node"]
            field = "password" if element.get("password") else field_kind(node)
            own = {} if field == "password" else await self._describe(sid, target, backend) or {}
        if field == "captcha" or CAPTCHA_FIELD.search(element.get("name") or ""):
            self.audit.write("browser.captcha_left", page=url)
            raise BrowserError(CAPTCHA_HINT)
        if node.get("nodeName", "").upper() == "SELECT" and text:
            # A dropdown list takes a typed option as a person's keys choose one (a day list given "15"). Enter on
            # one opens its list rather than sending the form, so submit is refused before anything is chosen.
            if submit:
                raise BrowserError(f"[{ref}] {label} is a dropdown list: choose {json.dumps(text, ensure_ascii=False)} "
                                   "without submit, then click the form's button")
            return {**await self._select(ref, text, tab, tainted), "_no_pick": True}
        if by_number and read_only(node) and text and field != "password" and element["role"] != "slider" and \
                (element["role"] in TEXT_ROLES or takes_text(node)):
            return await self._click_for_typing(target, ref, label, node, tab, tainted)
        kind = input_type(node)
        if kind in DATE_FORMS and text and date_value(kind, text) is None:
            # Refused before the owner is asked and before the field changes: what it holds is kept.
            raise BrowserError(f"[{ref}] is a {kind.replace('-local', '')} field: type it as {DATE_FORMS[kind]}")
        if element["role"] not in TEXT_ROLES and not takes_text(node):
            # A chat's send button beside its message box took the text in a run, and nothing went anywhere.
            raise BrowserError(self._not_a_field(target, ref, label))
        if field == "password":
            if not await self.policy.check(Action("browser.password", host, f"Type into {label} on {host}",
                                                  {"url": url, "ref": ref}, tainted), origin=self.origin):
                raise BrowserError(PASSWORD_HINT)
        else:
            # The owner approves exactly what will be typed; card values are never shown or logged.
            shown = f"[{card_field(node)}]" if field == "payment" else json.dumps(text, ensure_ascii=False)
            summary = f"Type {shown} into {label} on {host}"
            if submit:
                summary += " and press Enter" + (
                    f" (submits {json.dumps(own['submit'], ensure_ascii=False)})" if own.get("submit") else "")
            detail = {"url": url, "ref": ref, "label": label, "submit": submit}
            if field == "payment":
                detail["field"] = card_field(node)
            else:
                detail["text"] = text
            risky = field == "payment" or own.get("truncated") or (submit and _payment_action(own.get("submit", ""))) or await self._commits(
                host, url, "type and press Enter" if submit else "type", element["role"], element["name"],
                typed=text, nearby=f"field text: {own.get('text', '')}; submit button: {own.get('submit', '')}")
            await self._allow("browser.sensitive" if risky else "browser.interact", host, summary, tainted, **detail)
        async with self._acting(target, sid, tainted):
            await self._confirm_control(sid, element)
            # Neither is followed by a suggestion picked for the text (type): an option that only holds the date
            # or the number (a premium fare on that day) is another choice. A field focused from a screenshot
            # (by_number False) gets no Enter in either: the visual drivers ask for Enter by default (Fara's
            # press_enter) or with a line's end, and a date set there is not a form to send.
            kept = None
            if element["role"] == "slider":
                kept, entered = await self._slide(target, sid, backend, text, tainted), "a slider"
            elif input_type(node) in DATE_FORMS and text:
                kept = await self._set_date(target, sid, element, ref, input_type(node), text, submit and by_number,
                                            tainted)
                entered = f"a {input_type(node).replace('-local', '')} field"
            if kept is not None:
                if submit and not by_number:
                    kept["note"] = " ".join(filter(None, [kept.get("note"), f"Enter was not pressed in {entered}."]))
                return {**kept, "_no_pick": True}
            try:
                await self._send(sid, "DOM.focus", {"backendNodeId": backend})
            except CDPError:
                raise BrowserError(f"[{ref}] cannot take text input; click it first or pick another element") from None
            focused = await self._describe(sid, target) or {}
            if focused.get("tag") in FRAME_TAGS:
                raise BrowserError("Focus moved into an embedded frame; the assistant cannot type there")
            tokens = set(focused.get("autocomplete", "").split())
            if field != "password" and (focused.get("type") == "password" or tokens & SECRET_AUTOCOMPLETE):
                raise BrowserError(PASSWORD_HINT)
            if field is None and any(token.startswith("cc-") for token in tokens):
                raise BrowserError("Focus moved to a payment card field; take a new snapshot")
            field_obj = await self._object(sid, backend, await self._world(sid, target))

            # Native text areas normalize line endings. For a partial edit
            # keep the expected result in the same short-lived object group
            # as the field, so its original contents never leave the page.
            expected = None
            if field is None and own.get("tag") in {"input", "textarea"}:
                inserted = text.replace("\r\n", "\n").replace("\r", "\n")
                if clear:
                    expected = {"value": {"text": inserted}}
                elif text:
                    edit = await self._send(sid, "Runtime.callFunctionOn", {
                        "objectId": field_obj, "functionDeclaration": INSERTION_JS,
                        "arguments": [{"value": inserted}], "returnByValue": False, "objectGroup": "coderunner"})
                    if edit.get("exceptionDetails"):
                        raise BrowserError("Could not check the field selection. Check the page before typing.")
                    planned = (edit.get("result") or {}).get("objectId")
                    if planned:
                        expected = {"objectId": planned}

            async def confirm_focus(*, check_value=False):
                # Focus and input handlers can reuse the same DOM node for
                # a different field without ever moving keyboard focus.
                await self._confirm_control(sid, element)
                args = (expected,) if check_value and expected is not None else ()
                state = await self._call(sid, field_obj, FIELD_FOCUSED_JS, *args)
                if state == "changed":
                    note = " Enter was not pressed." if submit else ""
                    raise BrowserError(f"The text did not go into the field as requested.{note} "
                                       "Check the field before retrying.")
                if state is not True:
                    raise BrowserError("Focus moved to another field. Check the page before continuing.")
                if self._owner_turned():
                    raise OwnerTook

            if clear:
                await confirm_focus()
                await self._call(sid, field_obj, SELECT_ALL_JS)
                if not text:
                    await confirm_focus()
                    await self._key(sid, "Backspace")
            # Fall back to a change check for editors without a native selection.
            before = await self._call(sid, field_obj, FIELD_TEXT_JS) if text and expected is None else None
            if text and keystrokes and len(text) <= KEYSTROKE_CHARS and text.isascii():
                for char in text:               # a key handler can move focus to another control
                    await confirm_focus()
                    await self._char(sid, char)
            elif text:
                await confirm_focus()
                await self._send(sid, "Input.insertText", {"text": text})
            self._edited.add(target)
            verified = False
            if expected is not None and not submit:
                await confirm_focus(check_value=True)
                verified = True
            elif field_obj and isinstance(before, str):
                after = await self._call(sid, field_obj, FIELD_TEXT_JS)
                verified = clear and after == text + "\0"
                if after == before and not (clear and before.split("\0")[0] == text):   # retyped as it was
                    # Reported as typed, the model sent the same text again and again (a chat's box).
                    raise BrowserError(f"The text did not go into [{ref}] {label}; nothing on the page changed. "
                                       + self._not_a_field(target, ref, label, lead=False))
            navigated = False
            if submit:
                current = await self._describe(sid, target) or {}
                if any(current.get(k) != own.get(k) for k in ("binding", "submit")):
                    raise BrowserError("The form changed after typing. Enter was not pressed. Check the page again.")
                await confirm_focus(check_value=True)
                watch = self._watch_navigation(sid, target)
                await self._key(sid, "Enter")
                navigated = await self._settle(sid, watch)
            plain = (verified and not submit and not keystrokes and field is None
                     and not risky and element["role"] == "textbox" and own.get("tag") in {"input", "textarea"}
                     and own.get("suggests") is False and tokens <= {"off"})
            # On an ordinary input, typing is already verified above. When
            # auto-pick is on, allow a debounce cycle for dynamic forms. A
            # declared autocomplete still gets the full suggestion timeout.
            action = "load" if navigated else "type"
            if plain:
                action = "field-auto" if pick else "field"
            result = await self._observe(target, sid, await self._result(target, navigated=navigated), tainted, action)
            if plain and pick:
                result["_settled_field"] = True
            if field is None:
                result["_audit"] = {"text": text}
            return result

    def _not_a_field(self, target: str, ref: int, label: str, lead: bool = True) -> str:
        """Why [ref] cannot be typed into, and the text fields of the page nearest it, to type into instead."""
        fields = sorted((abs(number - ref), number, info) for number, info in (self._refs.get(target) or {}).items()
                        if info.get("role") in ("textbox", "searchbox", "combobox") and number != ref)
        named = "; ".join(f'[{number}] {info["role"]} {json.dumps(info.get("name") or "", ensure_ascii=False)}'
                          for _, number, info in fields[:3])
        head = f"[{ref}] {label} is not a text field. " if lead else ""
        if named:
            return head + f"Type into a text field instead: {named}."
        return head + "If clicking it opens a field, click it first and then type into the field the page shows."

    async def _click_for_typing(self, target: str, ref: int, label: str, node: dict, tab: str | None,
                                tainted: bool) -> dict:
        """A read-only field is used by clicking it, which opens its picker (a calendar): it is clicked, checked as
        any click is, and the note names what opened. Typed into, such fields failed 13 times in a day's runs,
        and the note then pointed at other text fields."""
        raw = node.get("attributes") or []
        attrs = {raw[i].lower(): raw[i + 1] for i in range(0, len(raw) - 1, 2)}
        head = f"[{ref}] {label} takes no typing (it is read-only)"
        if attrs.get("aria-expanded", "").lower() == "true":
            raise BrowserError(f"{head}, and what it opens is open: choose there (a calendar's day, say) by number")
        before = dict(self._refs.get(target) or {})
        result = await self._click(ref, tab, tainted)
        new = self._new_refs(target, before)
        if not new and self._days(before) and not self._days(self._refs.get(target) or {}):
            # The click closed a calendar that was already open (the model had clicked the field before typing).
            before = dict(self._refs.get(target) or {})
            result = await self._click(ref, tab, tainted)
            new = self._new_refs(target, before)
        result["note"] = " ".join(filter(None, [self._picker_note(target, head, new), result.get("note")]))
        result["_no_pick"] = True
        result["untyped"] = True        # the text is not in the field: a batch's later steps wait (agent.tools)
        return result

    def _new_refs(self, target: str, before: dict[int, dict]) -> dict[int, dict]:
        return {number: info for number, info in (self._refs.get(target) or {}).items() if number not in before}

    @staticmethod
    def _days(refs: dict[int, dict]) -> list[int]:
        days = [number for number, info in refs.items()
                if info.get("role") in DAY_ROLES and DAY_NAME.search(info.get("name") or "")]
        return days if len(days) >= CALENDAR_DAYS else []

    def _picker_note(self, target: str, head: str, new: dict[int, dict]) -> str:
        """What clicking a read-only field opened, by number: a calendar's month, its days and its other controls."""
        if not new:
            return (f"{head}, so it was clicked, and nothing new appeared. A button beside it may open its "
                    "calendar.")
        days = self._days(new)
        others = [number for number, info in new.items() if number not in days and info.get("role") != "option"]
        if days:        # those nearest the days: a calendar's month buttons sit next to them, a close button apart
            others = sorted(sorted(others, key=lambda number: abs(number - days[0]))[:PICKER_CONTROLS])
        controls = "; ".join(f'[{number}] {new[number].get("role", "")} '
                             f'{json.dumps(new[number].get("name") or "", ensure_ascii=False)}'
                             for number in others[:PICKER_CONTROLS])
        if not days:
            return f"{head}, so it was clicked; it opened what is shown below{': ' + controls if controls else ''}."
        lines = self._lines.get(target) or []
        at = [i for i, line in enumerate(lines) if any(line.startswith(f"[{number}] ") for number in new)]
        month = next((line for line in (lines[max(0, at[0] - 3):at[-1] + 1] if at else [])
                      if not line.startswith("[") and YEAR_TEXT.search(line)), "")
        lists = [number for number, info in new.items() if info.get("role") in ("combobox", "listbox")]
        return (f"{head}, so it was clicked: it opened a calendar" + (f" showing {month[:40]}" if month else "")
                + f". Click the day you want: days are [{days[0]}] to [{days[-1]}], each named by its day"
                + (f"; its other controls (another month's button among them): {controls}" if controls else "")
                + (f" (a month list is set with browser_select [{lists[0]}])" if lists else "") + ".")

    async def _set_date(self, target: str, sid: str, element: dict, ref: int, kind: str, text: str, submit: bool,
                        tainted: bool) -> dict:
        """A browser's own date or time field is set, not typed into: typed text did not reach its day, month and
        year parts, and nothing changed. The typed date is put in the field's one form first. Once the page has
        settled the field is read again in the same document: a reactive form that reset it (at once or a moment
        later) is reported, and the date is not set again. With submit, Enter goes to that field once it is
        confirmed, never to whatever else has the focus."""
        value = date_value(kind, text)
        if value is None:
            raise BrowserError(f"[{ref}] is a {kind.replace('-local', '')} field: type it as {DATE_FORMS[kind]}")
        obj = await self._object(sid, element["backend"], await self._world(sid, target))
        watch = self._watch_navigation(sid, target)
        state = await self._call(sid, obj, DATE_FIELD_JS, {"value": value}) or {}
        if not state.get("ok"):
            for future in watch:
                future.cancel()
            if state.get("taken"):          # its own change handler put another value in at once
                raise BrowserError(self._date_reset(ref, value, state.get("value")))
            raise BrowserError(f"[{ref}] did not take {value}"
                               + (f" (it takes {state.get('min') or 'any'} to {state.get('max') or 'any'})"
                                  if state.get("min") or state.get("max") else ""))
        navigated = await self._settle(sid, watch)
        result = await self._observe(target, sid, await self._result(target, navigated=navigated), tainted,
                                     "load" if navigated else "type")
        allowed = "" if state.get("valid", True) else (
            f" The page counts it as not allowed (from {state.get('min') or 'any'} to {state.get('max') or 'any'}).")
        if navigated:                       # the page went on from the field (its own change handler): no reset
            result["note"] = f"The field was set to {value}, and the page moved on." + (
                " Enter was not pressed: the page had moved on already." if submit else "")
            return result
        live = await self._field_now(sid, target, element, obj)
        if live is None:
            if submit:
                raise BrowserError(f"[{ref}] was set to {value}, but the page drew the field again and it could not be "
                                   "read back, so Enter was not pressed; take a new snapshot")
            result["note"] = (f"The field was set to {value}, but the page drew it again; take a snapshot to see "
                              "whether it still holds it.")
            return result
        backend, live_obj, now = live
        if now.get("value") != value:
            raise BrowserError(self._date_reset(ref, value, now.get("value")))
        result["note"] = f"The field now holds {value}." + allowed
        if not submit:
            return result
        with contextlib.suppress(CDPError):
            await self._send(sid, "DOM.focus", {"backendNodeId": backend})
        now = await self._call(sid, live_obj, FIELD_NOW_JS) or {}
        if not (now.get("focused") and now.get("value") == value):
            raise BrowserError(f"[{ref}] holds {value}, but Enter was not pressed: the field did not keep the focus. "
                               "Click the form's own button to send it.")
        watch = self._watch_navigation(sid, target)
        await self._key(sid, "Enter")
        navigated = await self._settle(sid, watch)
        pressed = await self._observe(target, sid, await self._result(target, navigated=navigated), tainted,
                                      "load" if navigated else "type")
        if "changes" in pressed and result.get("changes") not in (None, NO_CHANGE):
            pressed["changes"] = result["changes"] + ("" if pressed["changes"] == NO_CHANGE
                                                      else "\n" + pressed["changes"])
        pressed["note"] = f"The field was set to {value}, and Enter was pressed in it." + allowed
        return pressed

    @staticmethod
    def _date_reset(ref: int, value: str, now: Any) -> str:
        held = f"changed it to {now}" if now else "emptied it"
        return (f"[{ref}] took {value}, but the page {held} again; it was not set again. A form can need another "
                "field first (the other date of a pair) or a day chosen in its own calendar: look at the page "
                "before going on.")

    async def _field_now(self, sid: str, target: str, element: dict, obj: str) -> tuple[int, str, dict] | None:
        """The field as it is now: its node, object and FIELD_NOW_JS state, from the element itself or from the
        one the page drew in its place (exactly one of the same role and name, read as the page text numbers it
        now), or None where that cannot be told."""
        try:
            now = await self._call(sid, obj, FIELD_NOW_JS) or {}
        except (BrowserError, CDPError):
            return None
        if now.get("connected"):
            return element["backend"], obj, now
        same = [info["backend"] for info in (self._refs.get(target) or {}).values()
                if info.get("role") == element.get("role") and info.get("name") == element.get("name")
                and info.get("backend") != element["backend"]]
        if len(same) != 1:
            return None
        try:
            other = await self._object(sid, same[0], await self._world(sid, target))
            now = await self._call(sid, other, FIELD_NOW_JS) or {}
        except (BrowserError, CDPError):
            return None
        return (same[0], other, now) if now.get("connected") else None

    async def _slide(self, target: str, sid: str, backend: int, text: str, tainted: bool) -> dict:
        """Typing a number into a slider sets it (a price filter's "Max."): typed text, clicks and arrow keys
        on the slider's cover did nothing, and a hotel search spent five minutes on one in a run."""
        try:
            wanted = float(re.sub(r"[^\d.\-]", "", text))
        except ValueError:
            raise BrowserError("A slider is set by typing the number it should move to") from None
        obj = await self._object(sid, backend, await self._world(sid, target))
        watch = self._watch_navigation(sid, target)
        state = await self._call(sid, obj, SLIDER_JS, {"value": wanted}) or {}
        if not state.get("range") and state.get("now") is not None:
            await self._send(sid, "DOM.focus", {"backendNodeId": backend})
            for _ in range(SLIDER_PRESSES):         # drawn by the page's script: moved a key at a time
                now = state["now"]
                if now == wanted:
                    break
                await self._key(sid, "ArrowRight" if now < wanted else "ArrowLeft")
                after = await self._call(sid, obj, SLIDER_JS, {"value": None}) or {}
                if after.get("now") in (None, now):
                    break                           # it does not move with keys
                state = after
                if (now - wanted) * (after["now"] - wanted) <= 0:
                    break                           # reached, or a step past it
        navigated = await self._settle(sid, watch)
        result = await self._observe(target, sid, await self._result(target, navigated=navigated), tainted,
                                     "load" if navigated else "type")
        stands = state.get("text") or state.get("now")
        result["note"] = (f"The slider now stands at {stands} (from {state.get('min')} to {state.get('max')})."
                          if stands is not None else "This slider does not say where it stands; check the page.")
        return result

    async def _char(self, sid: str, char: str) -> None:
        code = ord(char.upper()) if char.isalnum() else 32 if char == " " else 0
        await self._send(sid, "Input.dispatchKeyEvent", {"type": "keyDown", "key": char, "text": char,
                                                         "unmodifiedText": char, "windowsVirtualKeyCode": code})
        await self._send(sid, "Input.dispatchKeyEvent", {"type": "keyUp", "key": char, "windowsVirtualKeyCode": code})

    async def _key(self, sid: str, key: str) -> None:
        code, text = KEYS[key]
        down = {"type": "keyDown" if text else "rawKeyDown", "key": key, "code": key,
                "windowsVirtualKeyCode": code, "nativeVirtualKeyCode": code}
        if text:
            down.update(text=text, unmodifiedText=text)
        await self._send(sid, "Input.dispatchKeyEvent", down)
        await self._send(sid, "Input.dispatchKeyEvent", {"type": "keyUp", "key": key, "code": key,
                                                         "windowsVirtualKeyCode": code, "nativeVirtualKeyCode": code})

    async def _press(self, key: str, tab: str | None, tainted: bool) -> dict:
        if key not in KEYS:
            raise BrowserError(f"Unsupported key {key!r}; use one of {', '.join(KEYS)}")
        target = await self._target(tab)
        url, host = await self._web_page(target)
        sid = await self._session(target)
        async with self._acting(target, sid, tainted):
            focused = await self._describe(sid, target)
        summary = f"Press {key} on {host}"
        risky = False
        if focused:
            summary += f' (focus: {focused.get("tag")} {json.dumps(focused.get("text", ""), ensure_ascii=False)})'
            if key in ACTIVATING_KEYS or (key in CHOOSING_KEYS and focused.get("tag") == "select"):
                # Enter and Space activate the focused control; Enter also submits its form. In a dropdown list
                # the arrow keys choose an option, which a page may act on at once.
                risky = (focused.get("tag") in FRAME_TAGS or focused.get("truncated")
                         or _payment_action(focused.get("text", "")) or _payment_action(focused.get("submit", ""))) or await self._commits(
                    host, url, f"press {key} in", focused.get("tag", ""), focused.get("text", ""),
                    nearby=f"submit button: {focused['submit']}" if focused.get("submit") else "")
                if focused.get("submit"):
                    summary += f" which may submit {json.dumps(focused['submit'], ensure_ascii=False)}"
        await self._allow("browser.sensitive" if risky else "browser.interact", host, summary, tainted,
                          url=url, key=key)
        async with self._acting(target, sid, tainted):
            if await self._describe(sid, target) != focused:
                raise BrowserError("Focus changed while waiting for approval; no key was pressed")
            watch = self._watch_navigation(sid, target)
            await self._key(sid, key)
            navigated = await self._settle(sid, watch)
            return await self._observe(target, sid, await self._result(target, navigated=navigated), tainted,
                                              "load" if navigated else "")

    async def _press_keys(self, keys: list[str], tab: str | None, tainted: bool) -> dict:
        held = sorted({k for k in keys if k in MODIFIERS})
        rest = [k for k in keys if k not in MODIFIERS]
        if len(rest) != 1:
            raise BrowserError("Press one key, with Shift, Control, Alt or Meta held if needed")
        key = rest[0].lower() if len(rest[0]) == 1 else rest[0]
        if not held and key in KEYS:
            return await self._press(key, tab, tainted)
        if (held in (["Control"], ["Meta"]) and key == "r") or (not held and key == "F5"):
            return await self._reload(tab, tainted)
        if held == ["Alt"] and key == "ArrowLeft":
            return await self._back(tab, tainted)
        if key in ("Enter", "Space") and held:
            return await self._press(key, tab, tainted)            # checked as Enter or Space alone
        combo = tuple(sorted(held + [key]))
        if combo not in CHORDS and not (not held and len(key) == 1 and key.isprintable()):
            allowed = ", ".join("+".join(c) for c in CHORDS)
            raise BrowserError(f"{'+'.join(held + [key])} is not available here; single keys, {allowed}, "
                               "Alt+ArrowLeft (back) and Control+R (reload) are")
        target = await self._target(tab)
        url, host = await self._web_page(target)
        sid = await self._session(target)
        async with self._acting(target, sid, tainted):
            focused = await self._describe(sid, target)
        name = "+".join(held + [key])
        summary = f"Press {name} on {host}" + (
            f' (focus: {focused.get("tag")} {json.dumps(focused.get("text", ""), ensure_ascii=False)})' if focused else "")
        await self._allow("browser.interact", host, summary, tainted, url=url, key=name)
        async with self._acting(target, sid, tainted):
            if not held:                          # a character: typed where the focus is
                await self._char(sid, key)
            else:
                code = KEYS[key][0] if key in KEYS else ord(key.upper()) if len(key) == 1 else 0
                bits = sum(MODIFIERS[m] for m in held)
                down = {"type": "rawKeyDown", "key": key, "modifiers": bits, "windowsVirtualKeyCode": code}
                if CHORDS[combo]:
                    down["commands"] = [CHORDS[combo]]
                await self._send(sid, "Input.dispatchKeyEvent", down)
                await self._send(sid, "Input.dispatchKeyEvent", {"type": "keyUp", "key": key, "modifiers": bits,
                                                                 "windowsVirtualKeyCode": code})
            await asyncio.sleep(0.1)
            return await self._observe(target, sid, await self._result(target), tainted)

    async def _reload(self, tab: str | None, tainted: bool) -> dict:
        target = await self._target(tab)
        url, host = await self._web_page(target)
        await self._allow("browser.interact", host, f"Reload {url}", tainted, url=url)
        sid = await self._session(target)
        async with self._acting(target, sid, tainted):
            watch = self._watch_navigation(sid, target)
            await self._send(sid, "Page.reload")
            navigated = await self._settle(sid, watch)
            return await self._observe(target, sid, await self._result(target, navigated=navigated), tainted,
                                       "load" if navigated else "")

    async def _wheel(self, x: float, y: float, dx: float, dy: float, tab: str | None, tainted: bool) -> dict:
        target = await self._target(tab)
        url, host = await self._web_page(target)
        await self._allow("browser.read", host, f"Scroll on {host}", tainted)
        sid = await self._session(target)
        async with self._acting(target, sid, tainted):
            await self._send(sid, "Input.dispatchMouseEvent", {"type": "mouseWheel", "x": x, "y": y,
                                                               "deltaX": dx, "deltaY": dy})
            await asyncio.sleep(0.25)               # pages load more content as they scroll
            return await self._observe(target, sid, await self._result(target), tainted)

    async def _hover(self, x: float, y: float, tab: str | None, tainted: bool) -> dict:
        target = await self._target(tab)
        url, host = await self._web_page(target)
        await self._allow("browser.read", host, f"Point at ({x:.0f}, {y:.0f}) on {host}", tainted)
        sid = await self._session(target)
        async with self._acting(target, sid, tainted):
            await self._send(sid, "Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
            return await self._observe(target, sid, await self._result(target), tainted)

    async def _scroll(self, direction: str, amount: int, tab: str | None, tainted: bool) -> dict:
        deltas = {"down": (0, 1), "up": (0, -1), "right": (1, 0), "left": (-1, 0)}
        if direction not in deltas:
            raise BrowserError("direction must be up, down, left or right")
        amount = min(max(int(amount), 1), 10000)
        target = await self._target(tab)
        url, host = await self._web_page(target)
        await self._allow("browser.read", host, f"Scroll {direction} on {host}", tainted)
        sid = await self._session(target)
        async with self._acting(target, sid, tainted):
            dx, dy = deltas[direction]
            moved = await self._send(sid, "Runtime.callFunctionOn", {
                "functionDeclaration": SCROLL_JS, "executionContextId": await self._world(sid, target),
                "arguments": [{"value": dx * amount}, {"value": dy * amount}], "returnByValue": True})
            outcome = (moved.get("result") or {}).get("value") or {}
            result = await self._result(target, scrolled=bool(outcome.get("moved")))
            if "percent" in outcome:
                result["position"] = f"{outcome['percent']}% of the way down"
            return await self._observe(target, sid, result, tainted, "scroll" if result["scrolled"] else "")

    async def _screenshot(self, tab: str | None, full_page: bool, format: str, quality: int, tainted: bool) -> dict:
        format = {"jpg": "jpeg"}.get(str(format).lower(), str(format).lower())
        if format not in ("jpeg", "png", "webp"):
            raise BrowserError("format must be jpeg, png or webp")
        target = await self._target(tab)
        url, host = await self._web_page(target)
        await self._allow("browser.read", host, f"Screenshot {url}", tainted)
        sid = await self._session(target)
        async with self._acting(target, sid, tainted):
            params: dict[str, Any] = {"format": format}
            if format != "png":
                params["quality"] = min(max(int(quality), 1), 100)
            metrics = await self._send(sid, "Page.getLayoutMetrics")
            view = metrics.get("cssVisualViewport") or metrics.get("visualViewport") or {}
            if full_page:
                size = metrics.get("cssContentSize") or metrics.get("contentSize") or {}
                params["captureBeyondViewport"] = True
                params["clip"] = {"x": 0, "y": 0, "width": min(size.get("width", 1280), 4096),
                                  "height": min(size.get("height", 900), 16384), "scale": 1}
            data = (await self._send(sid, "Page.captureScreenshot", params, timeout=60))["data"]
            # In CSS pixels, the space click_at takes points in, whatever the screen's pixel density, and with
            # any scrollbar, as the screenshot has it: clientWidth leaves a classic scrollbar out, which put a
            # driver's clicks up to 15 px left of where it pointed at the right of the page.
            inner = await self._send(sid, "Runtime.evaluate", {
                "expression": "[innerWidth, innerHeight]", "contextId": await self._world(sid, target),
                "returnByValue": True})
            size = (inner.get("result") or {}).get("value") or [view.get("clientWidth", 0),
                                                                 view.get("clientHeight", 0)]
            result = await self._result(target)
        digest = hashlib.sha256(base64.b64decode(data)).hexdigest()
        result.update(mime=f"image/{format}", data_b64=data, changed=self._shots.get(target) != digest,
                      viewport=list(size))
        self._shots[target] = digest
        return result

    async def _handoff_to_owner(self, reason: str, tab: str | None, tainted: bool) -> dict:
        if self.headless:
            raise BrowserError(HEADLESS_HANDOFF)
        target = await self._target(tab)
        info = await self._info(target)
        url = info.get("url", "")
        host = page_host(url) or "browser"
        reason = squash(str(reason))[:300] or "please take over"
        action = Action("browser.handoff", host, f"Please finish in the CodeRunner browser: {reason}",
                        {"url": url, "tab": self._tab_id(target), **({"browser": "mac"} if self.mode == "mac" else {})},
                        tainted)
        if self.policy.evaluate(action) is Decision.DENY:
            raise BrowserError("Handing the browser to the owner is disabled by policy")
        sid = await self._session(target)
        self._handoff.add(target)
        try:
            # The owner may need to pick files while in control.
            with contextlib.suppress(CDPError):
                await self._send(sid, "Page.setInterceptFileChooserDialog", {"enabled": False})
            with contextlib.suppress(CDPError):
                await self._send(sid, "Page.bringToFront")
                self._fronted = target
            # Always a fresh request: a standing grant must not mark the hand-off as done.
            approval = await self.policy.request(action, self.origin)
            completed, note = await self._await_owner(approval.id, target, reason)
        finally:
            self._handoff.discard(target)
            if self._sessions.get(target) == sid:
                with contextlib.suppress(CDPError, BrowserError):
                    await self._send(sid, "Page.setInterceptFileChooserDialog", {"enabled": True})
        self._let_go(target)
        extra = {"note": note} if note else {}
        if target in self._sessions:
            with contextlib.suppress(CDPError):
                return await self._result(target, completed=completed, **extra)
        return {"ok": True, "completed": completed, "tab": self._tab_id(target), **extra}

    async def _await_owner(self, approval_id: str, target: str, reason: str) -> tuple[bool, str]:
        """Wait for the owner's step: their answer (I'm done, Skip), or the page showing the step done, looked at
        every HANDOFF_RECHECK seconds. Returns (completed, a note for the model). Time spent here is not the
        task's own: its time limit moves on by it."""
        ctx = current_run.get()
        first = await self._step_state(target)
        address, challenged = first if first else ("", False)
        started = last = time.monotonic()
        told = False
        while True:
            waited = time.monotonic() - started
            if waited >= HANDOFF_MOST:
                return await self.policy.wait(approval_id, 0), ""        # carried on without the step
            answer = await self.policy.wait(approval_id, min(HANDOFF_RECHECK, HANDOFF_MOST - waited), expire=False)
            last = _not_counted(ctx, last)
            if answer is not None:
                return answer, ""
            now = await self._step_state(target)
            if now and not now[1] and (challenged or (address and now[0] != address)):
                # The page moved on from the sign-in or the CAPTCHA: done, though nobody said so in the app.
                with contextlib.suppress(KeyError):
                    self.policy.decide(approval_id, True, decided_by="page")
                return True, LOOKS_DONE
            if not told and last - started >= HANDOFF_WAIT:
                told = True
                self._still_waiting(ctx, reason)

    async def _step_state(self, target: str) -> tuple[str, bool] | None:
        """(the page's address without its fragment, whether a password box or a CAPTCHA is in view), or None
        when the page cannot be looked at (closed, or still loading)."""
        try:
            url = same_page((await self._info(target)).get("url", ""))
            sid = await self._session(target)
            found = await self._send(sid, "Runtime.evaluate", {
                "expression": CHALLENGE_JS, "contextId": await self._world(sid, target), "returnByValue": True},
                timeout=5)
        except (BrowserError, CDPError):
            return None
        return url, bool((found.get("result") or {}).get("value"))

    def _still_waiting(self, ctx, reason: str) -> None:
        """A hand-off nobody has answered: the thread says what the task waits for, and what it has so far."""
        say = getattr(ctx, "emit", None)
        if say is None:
            return
        from ..agent.loop import found_so_far
        so_far = f"\n\n{ctx.interim}" if getattr(ctx, "interim", "") else found_so_far(ctx)
        say({"type": "interim", "text": STILL_WAITING.format(reason=reason) + so_far})
        self.audit.write("browser.handoff_waiting", reason=reason)
