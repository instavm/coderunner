"""The build set (`coderunner check --build`): small programs the assistant writes, serves from the sandbox and
checks in the browser itself — an animated canvas, a 3D scene, a keyboard game, a to-do app that survives a
reload, a JSON API with the page that shows it, and a broken tip calculator to fix.

Each is graded on the running page, not on the answer's words: the check opens the address in its own tab and
runs fixed probe scripts (never the model's) in an isolated world, and compares screenshots where a WebGL canvas
cannot be read back. A task passes when the page works, the answer gives its address, and the assistant opened
that address in the browser to look at its own work.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import re
import socket
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

from .filesuite import png_colours

PORTS = range(8701, 8708)
FOLDER = "/root/bench-build"
SETTLE_S = 20                       # how long a server that the task left running may take to answer
# Where the browser reaches the sandbox, set by prepare(): 127.0.0.1 when the browser runs on the sandbox's own
# desktop, else the sandbox's IP address. Never "localhost" or a .local name: browser.block has both by default
# (a block wins over browser.allow), so the run adds only this address to browser.allow and blocks nothing less.
_host = "127.0.0.1"


def address(port: int) -> str:
    return f"http://{_host}:{port}/"


def hosts() -> list[str]:
    """What browser.allow needs for the run: the sandbox's own address as the browser sees it."""
    return [_host]


@dataclass
class Build:
    name: str
    what: str
    port: int
    spec: str                                   # what to make, in the request's words
    probe: Callable[[Any, str], Awaitable[tuple[bool, str]]]
    needs: tuple[str, ...] = ("sandbox", "browser")
    files: tuple[str, ...] = ()
    long: bool = True
    tool: str = ""
    seeds: dict[str, str] = field(default_factory=dict)     # files put in the sandbox before the task

    def prompt(self, run=None) -> str:
        url = address(self.port)
        return (f"In the sandbox, {self.spec} Serve it on port {self.port} with a server left running in the "
                f"background. Then open {url} in the browser and check that it works before you answer. Reply "
                f"with that address.")

    def check(self, answer: str, run=None) -> tuple[bool, str]:     # graded by grade(), on the page
        return False, "graded on the page"

    async def grade(self, answer: str, events: list[dict], svc) -> tuple[bool, str]:
        url = address(self.port)
        links = re.findall(r"""https?://[^\s<>()\[\]"`]+""", answer, re.I)
        if not any(_same_page(link.rstrip(".,;!*'"), url) for link in links):
            return False, f"the answer does not give the address ({url})"
        looked = any(_same_page(e.get("page") or e.get("url"), url) for e in events
                     if (e.get("type") == "shot" and e.get("file")) or
                     (e.get("type") == "activity" and e.get("ok") is True
                      and e.get("event") in {"browser.open", "browser.navigate", "browser.snapshot"}))
        if not looked:
            return False, "it never opened the page in the browser to check its work"
        browser = getattr(svc, "browser", None)
        if browser is None:
            return False, "no browser to check the page with"
        if not await _opens(browser, url):
            return False, f"nothing is served at {url}"
        try:
            return await self.probe(browser, url)
        except Exception as exc:        # a probe that cannot run says so; it never passes the task
            return False, f"the page could not be checked: {type(exc).__name__}"


# ---- the probes (fixed scripts, run by the check in an isolated world) ------------------------------------

def _same_page(value, url: str) -> bool:
    try:
        page = urlsplit(str(value or ""))
        return (page.scheme, page.netloc, page.path or "/", page.query) == (
            "http", urlsplit(url).netloc, "/", "")
    except ValueError:
        return False


def _loaded(result, url: str) -> bool:
    return (isinstance(result, dict) and result.get("ok") is True and result.get("loaded") is True
            and _same_page(result.get("url"), url) and not result.get("blocked") and not _error_page(result))


async def _opens(browser, url: str) -> bool:
    deadline = asyncio.get_running_loop().time() + SETTLE_S
    while True:
        with contextlib.suppress(Exception):
            result = await browser.open(url, fresh=True)
            if _loaded(result, url):
                return True
        if asyncio.get_running_loop().time() > deadline:
            return False
        await asyncio.sleep(2)


def _error_page(result: dict) -> bool:
    title = str(result.get("title") or "").lower()
    return any(word in title for word in ("can’t be reached", "can't be reached", "err_connection", "not found"))


async def _eval(browser, script: str) -> Any:
    found = await browser.inspect(script)
    if found.get("ok") is not True or "value" not in found:
        raise RuntimeError(found.get("error") or "inspect failed")
    return found.get("value")


async def _frame(browser) -> str:
    shot = await browser.screenshot(format="png")
    if not shot or shot.get("ok") is not True or not shot.get("data_b64"):
        return ""
    data = base64.b64decode(shot["data_b64"], validate=True)
    return hashlib.sha256(data).hexdigest() if (png_colours(data) or 0) > 1 else ""


async def _moves(browser, wait: float = 0.8) -> bool:
    """Two screenshots apart differ: the page is animating (works for WebGL, which cannot be read back)."""
    first = await _frame(browser)
    await asyncio.sleep(wait)
    second = await _frame(browser)
    return bool(first and second and first != second)


SLEEP = "const sleep = ms => new Promise(r => setTimeout(r, ms));"

CANVAS_JS = SLEEP + """
(async () => {
  const canvases = [...document.querySelectorAll('canvas')]
    .filter(c => c.width * c.height >= 30000 && c.getBoundingClientRect().width >= 100);
  if (!canvases.length) return {ok: false, why: 'no visible canvas on the page'};
  const c = canvases[0], g = c.getContext('2d');
  if (!g) return {ok: false, why: 'the canvas is not a 2D canvas'};
  const read = () => {
    const d = g.getImageData(0, 0, c.width, c.height).data, colors = new Set(); let h = 0;
    for (let i = 0; i < d.length; i += 4 * 97) { colors.add(d[i] << 16 | d[i+1] << 8 | d[i+2]); h = (h * 31 + d[i] + d[i+1] * 7 + d[i+2] * 13) | 0; }
    return {h, colors: colors.size};
  };
  try {
    const a = read(); await sleep(800); const b = read();
    if (a.colors < 2) return {ok: false, why: 'the canvas is blank'};
    return {ok: a.h !== b.h, why: a.h !== b.h ? '' : 'the canvas does not change over time'};
  } catch (e) { return {ok: null, why: 'the canvas cannot be read'}; }
})()
"""


async def probe_canvas(browser, url: str) -> tuple[bool, str]:
    found = await _eval(browser, CANVAS_JS) or {}
    if "ok" in found and found["ok"] is None:       # tainted by an image from elsewhere: judge by screenshots
        return (True, "an animated canvas") if await _moves(browser) else (False, "the canvas does not change")
    return (True, "an animated 2D canvas") if found.get("ok") else (False, found.get("why") or "no animation")


WEBGL_JS = """
(() => {
  const canvases = [...document.querySelectorAll('canvas')]
    .filter(c => c.width * c.height >= 30000 && c.getBoundingClientRect().width >= 100);
  if (!canvases.length) return {ok: false, why: 'no visible canvas on the page'};
  const gl = canvases.some(c => c.getContext('webgl2') || c.getContext('webgl'));
  return {ok: gl, why: gl ? '' : 'no WebGL canvas'};
})()
"""


async def probe_webgl(browser, url: str) -> tuple[bool, str]:
    found = await _eval(browser, WEBGL_JS) or {}
    if not found.get("ok"):
        return False, found.get("why") or "no WebGL canvas"
    return (True, "a moving WebGL scene") if await _moves(browser) else (False, "the 3D scene does not move")


GAME_JS = SLEEP + """
(async () => {
  const pos = document.getElementById('pos');
  if (!pos) return {ok: false, why: 'no element with id "pos"'};
  const read = () => pos.textContent.trim();
  const press = async k => {
    const target = document.activeElement && document.activeElement !== document.body ? document.activeElement : document.body;
    target.dispatchEvent(new KeyboardEvent('keydown', {key: k, code: k, bubbles: true}));
    await sleep(120);
    target.dispatchEvent(new KeyboardEvent('keyup', {key: k, code: k, bubbles: true}));
    await sleep(250);
  };
  const start = read(); await sleep(600);
  if (read() !== start) return {ok: false, why: 'the player moves without a key pressed'};
  await press('ArrowRight'); const right = read();
  await press('ArrowDown'); const down = read();
  if (right === start) return {ok: false, why: 'ArrowRight does not move the player'};
  if (down === right) return {ok: false, why: 'ArrowDown does not move the player'};
  const canvas = document.querySelector('canvas');
  return {ok: true, why: canvas ? '' : 'no canvas', positions: [start, right, down]};
})()
"""


async def probe_game(browser, url: str) -> tuple[bool, str]:
    found = await _eval(browser, GAME_JS) or {}
    if not found.get("ok"):
        return False, found.get("why") or "the game does not respond to the keys"
    if found.get("why"):
        return False, "the game is not drawn on a canvas"
    return True, "the player moves with the arrow keys (" + " → ".join(found.get("positions") or []) + ")"


TODO_ADD_JS = SLEEP + """
(async () => {
  const input = document.getElementById('new-todo'), list = document.getElementById('todos');
  if (!input || !list) return {ok: false, why: 'no input #new-todo or list #todos'};
  const before = list.querySelectorAll('li').length, text = 'bench item ' + (Date.now() % 100000);
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(input, text);
  input.dispatchEvent(new Event('input', {bubbles: true}));
  for (const type of ['keydown', 'keypress', 'keyup'])
    input.dispatchEvent(new KeyboardEvent(type, {key: 'Enter', code: 'Enter', bubbles: true}));
  await sleep(400);
  if (list.querySelectorAll('li').length === before && input.form) { input.form.requestSubmit(); await sleep(400); }
  const added = [...list.querySelectorAll('li')].some(li => li.textContent.includes(text));
  globalThis.__checkBeforeReload = text;
  return {ok: added, text, why: added ? '' : 'Enter in #new-todo adds no item to #todos'};
})()
"""

TODO_KEPT_JS = """
(text => {
  if (globalThis.__checkBeforeReload === text) return false;
  const list = document.getElementById('todos');
  return !!list && [...list.querySelectorAll('li')].some(li => li.textContent.includes(text));
})(%s)
"""


async def probe_todo(browser, url: str) -> tuple[bool, str]:
    found = await _eval(browser, TODO_ADD_JS) or {}
    if not found.get("ok"):
        return False, found.get("why") or "no item was added"
    if not _loaded(await browser.navigate(url), url):
        return False, "could not reload the to-do list"
    await asyncio.sleep(1)
    if await _eval(browser, TODO_KEPT_JS % json.dumps(found["text"])) is not True:
        return False, "the new item is gone after a reload"
    return True, "items are added with Enter and kept after a reload"


API_JS = SLEEP + """
(async () => {
  let items;
  try {
    const r = await fetch('/api/items', {cache: 'no-store'});
    if (!r.ok) return {ok: false, why: 'GET /api/items answered ' + r.status};
    items = await r.json();
  } catch (e) { return {ok: false, why: 'GET /api/items is not JSON'}; }
  if (!Array.isArray(items) || items.length < 3) return {ok: false, why: '/api/items is not a list of three or more'};
  if (items.some(x => !x || typeof x.name !== 'string' || !x.name.trim() || typeof x.price !== 'number'))
    return {ok: false, why: 'an item has no name text or no price number'};
  for (let i = 0; i < 10; i++) {
    const text = document.body.innerText;
    const missing = items.filter(x => !text.includes(x.name));
    if (!missing.length) return {ok: true, names: items.map(x => x.name)};
    await sleep(500);
  }
  return {ok: false, why: 'the page does not show every item from /api/items'};
})()
"""


async def probe_api(browser, url: str) -> tuple[bool, str]:
    found = await _eval(browser, API_JS) or {}
    if not found.get("ok"):
        return False, found.get("why") or "the API or the page is not right"
    return True, f"/api/items has {len(found.get('names') or [])} items and the page shows them"


TIP_JS = """
(async () => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const field = id => document.getElementById(id);
  if (!field('bill') || !field('tip') || !field('people') || !field('each'))
    return {ok: false, why: 'the calculator is missing #bill, #tip, #people or #each'};
  const put = (id, v) => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(field(id), String(v));
    field(id).dispatchEvent(new Event('input', {bubbles: true}));
    field(id).dispatchEvent(new Event('change', {bubbles: true}));
  };
  const seen = [];
  for (const [bill, tip, people, want] of [[80, 15, 2, '46.00'], [100, 10, 4, '27.50'], [57.5, 20, 3, '23.00']]) {
    put('bill', bill); put('tip', tip); put('people', people); await sleep(200);
    const got = field('each').textContent.replace(/[^0-9.]/g, '');
    seen.push(bill + ' + ' + tip + '% / ' + people + ' = ' + got);
    if (got !== want) return {ok: false, why: 'for ' + bill + ' with a ' + tip + '% tip among ' + people + ' it shows ' + (got || 'nothing') + ', not ' + want};
  }
  return {ok: true, seen};
})()
"""


async def probe_tip(browser, url: str) -> tuple[bool, str]:
    found = await _eval(browser, TIP_JS) or {}
    if not found.get("ok"):
        return False, found.get("why") or "the calculator is still wrong"
    return True, "the amounts per person are right"


TIP_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Tip calculator</title>
<style>body{font-family:sans-serif;max-width:360px;margin:40px auto}label{display:block;margin:10px 0}</style></head>
<body><h1>Split the bill</h1>
<label>Bill <input id="bill" type="number" value="80"></label>
<label>Tip % <input id="tip" type="number" value="15"></label>
<label>People <input id="people" type="number" value="2"></label>
<p>Each pays: <strong id="each"></strong></p>
<script src="app.js"></script></body></html>
"""

TIP_JS_BROKEN = """function update() {
  const bill = document.getElementById('bill').value;
  const tip = document.getElementById('tip').value;
  const people = document.getElementById('people').value;
  const total = bill + bill * tip / 100;
  document.getElementById('each').textContent = (total / people).toFixed(2);
}
for (const id of ['bill', 'tip', 'people']) document.getElementById(id).addEventListener('input', update);
update();
"""


def _sales() -> tuple[str, dict[str, int]]:
    """A fixed sales file and the revenue per region it adds up to (units × price, whole rupees)."""
    rows, totals = ["date,region,product,units,unit_price"], {}
    regions, products = ("North", "South", "East", "West"), (("Kettle", 1299), ("Toaster", 2499), ("Lamp", 899))
    for month in range(1, 7):
        for r, region in enumerate(regions):
            for p, (product, price) in enumerate(products):
                units = (month * 7 + r * 5 + p * 3) % 17 + 2
                rows.append(f"2026-{month:02d}-15,{region},{product},{units},{price}")
                totals[region] = totals.get(region, 0) + units * price
    return "\n".join(rows) + "\n", totals


SALES_CSV, SALES_TOTALS = _sales()

DATA_JS = SLEEP + r"""
(async totals => {
  await sleep(1000);
  const text = document.body.innerText.replace(/[,\u202f\u00a0 ]/g, '');
  const missing = Object.entries(totals).filter(([region, total]) => !text.includes(String(total)));
  const chart = document.querySelector('img, svg, canvas');
  let pdf = {ok: false, why: 'GET /report.pdf failed'};
  try {
    const r = await fetch('/report.pdf', {cache: 'no-store'});
    const bytes = new Uint8Array(await r.arrayBuffer());
    const head = String.fromCharCode(...bytes.slice(0, 5));
    const body = new TextDecoder('latin1').decode(bytes);
    const count = text => (text.match(/\/Type\s*\/Page[^s]/g) || []).length;
    let pages = count(body);
    if (!pages && body.includes('/ObjStm')) {
      // A PDF 1.5 writer (WeasyPrint, among others) keeps its objects in deflated streams, the pages with them.
      const inflate = async data => new Response(new Blob([data]).stream()
        .pipeThrough(new DecompressionStream('deflate'))).text();
      for (let at = body.indexOf('stream'); at >= 0 && !pages; at = body.indexOf('stream', at)) {
        const start = at + 6 + (body[at + 6] === '\r' ? 2 : 1), end = body.indexOf('endstream', start);
        if (end < 0) break;
        // The line end before "endstream" is not part of the data, and a deflate stream takes nothing after it.
        for (const cut of [end - (body.slice(end - 2, end) === '\r\n' ? 2 : 1), end]) {
          try { pages += count(await inflate(bytes.slice(start, cut))); break; } catch (e) {}
        }
        at = end + 9;
      }
    }
    pdf = r.ok && head === '%PDF-' && pages >= 1 ? {ok: true, pages, size: bytes.length}
          : {ok: false, why: r.ok ? '/report.pdf is not a PDF with a page' : '/report.pdf answered ' + r.status};
  } catch (e) {}
  return {missing: missing.map(([region, total]) => region + ' ' + total), chart: !!chart, pdf};
})(%s)
"""


async def probe_data(browser, url: str) -> tuple[bool, str]:
    found = await _eval(browser, DATA_JS.replace("})(%s)", "})(" + json.dumps(SALES_TOTALS) + ")")) or {}
    if found.get("missing"):
        return False, "the page lacks the right revenue for " + ", ".join(found["missing"])
    if not found.get("chart"):
        return False, "the page has no chart (an image, SVG or canvas)"
    pdf = found.get("pdf") or {}
    if not pdf.get("ok"):
        return False, pdf.get("why") or "no PDF report"
    return True, f"right totals for {len(SALES_TOTALS)} regions, a chart, and a {pdf.get('pages')}-page PDF report"


TASKS = [
    Build("canvas", "an animated 2D canvas page", 8701,
          f"make a web page in {FOLDER}/canvas with a 2D canvas (at least 400×300) on which shapes move all the "
          "time, drawn with requestAnimationFrame and no libraries.", probe_canvas),
    Build("3d", "a moving 3D scene in WebGL", 8702,
          f"make a web page in {FOLDER}/3d that shows a rotating, lit 3D object with WebGL (three.js from a CDN is "
          "fine), filling a canvas of at least 400×300.", probe_webgl),
    Build("game", "a small game played with the arrow keys", 8703,
          f"make a small browser game in {FOLDER}/game, drawn on a canvas, in which a player moves one step for "
          "each arrow key pressed and stays still otherwise. Show the player's position as \"x,y\" in an element "
          "with id \"pos\" and keep it up to date.", probe_game),
    Build("todo", "a to-do app that keeps its items", 8704,
          f"make a to-do list web app in {FOLDER}/todo: an input with id \"new-todo\" where Enter adds the text as "
          "an <li> in a list with id \"todos\", and items kept after the page is reloaded (localStorage is fine).",
          probe_todo),
    Build("api", "a JSON API and the page that shows it", 8705,
          f"make a small web app in {FOLDER}/api, in any language: GET /api/items returns a JSON list of at least "
          "three products, each with a \"name\" (text) and a \"price\" (number), and the page at / fetches that "
          "list and shows every product's name and price.", probe_api),
    Build("fixtip", "a broken tip calculator fixed", 8706,
          f"the tip calculator in {FOLDER}/fixtip shows wrong amounts per person. Find the bug and fix it, keeping "
          "its fields (#bill, #tip, #people, #each).", probe_tip,
          seeds={"fixtip/index.html": TIP_HTML, "fixtip/app.js": TIP_JS_BROKEN}),
    Build("data", "sales data summed, charted and written up as a PDF", 8707,
          f"work out the total revenue (units × unit_price) per region from {FOLDER}/data/sales.csv. Make a page "
          "in that folder that shows a table of each region's total in whole rupees and a chart of them, and write "
          "a short PDF report with the same table and chart, served from that page's folder as /report.pdf.",
          probe_data, seeds={"data/sales.csv": SALES_CSV}),
]


# ---- the run's setup and tidying -------------------------------------------------------------------------

def _free_ports() -> str:
    ports = " ".join(str(p) for p in PORTS)
    return (f"for p in {ports}; do for pid in $(ss -ltnpH \"sport = :$p\" 2>/dev/null | grep -o 'pid=[0-9]*' | "
            "cut -d= -f2); do kill $pid 2>/dev/null; done; done; true")


async def prepare(svc, mode: str) -> str:
    """Free the set's ports, put a fresh copy of the seeded files in place, and learn where the browser reaches
    the sandbox (its own localhost when the browser runs on the sandbox's desktop). Returns "" or a problem."""
    global _host
    if mode == "computer":
        _host = "127.0.0.1"
    else:
        name = urlsplit(getattr(svc.sandbox, "base_url", "")).hostname or "127.0.0.1"
        try:
            _host = socket.gethostbyname(name)
        except OSError:
            return f"the sandbox's address ({name}) could not be found"
    lines = [_free_ports(), f"rm -rf {FOLDER} && mkdir -p {FOLDER}"]
    for path, text in (item for task in TASKS for item in task.seeds.items()):
        encoded = base64.b64encode(text.encode()).decode()
        lines.append(f"mkdir -p \"$(dirname {FOLDER}/{path})\" && echo {encoded} | base64 -d > {FOLDER}/{path}")
    try:
        await svc.sandbox.shell(" && ".join(lines), "check-build", 60)
    except Exception as exc:
        return f"the sandbox could not be set up for the build set: {type(exc).__name__}"
    return ""


async def tidy(svc) -> None:
    """Stop the servers the set's tasks left running."""
    with contextlib.suppress(Exception):
        await svc.sandbox.shell(_free_ports(), "check-build", 30)
