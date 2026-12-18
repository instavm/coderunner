"""The build set's probes against reference programs: a working one passes and a broken one fails, in a real
headless Chrome (skipped where none is installed)."""
import base64
import contextlib
import json
import os
import pathlib
import socket
import tempfile
import threading
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from coderunner.models import tasks
from coderunner.server import buildsuite

PAGE = "<!doctype html><html><head><meta charset='utf-8'></head><body style='margin:0'>{body}</body></html>"

CANVAS_MOVING = PAGE.format(body="""<canvas id=c width=480 height=320></canvas><script>
const g = c.getContext('2d'); let t = 0;
(function draw() { g.fillStyle = '#123'; g.fillRect(0, 0, 480, 320); g.fillStyle = '#fc0';
  g.beginPath(); g.arc(60 + (t * 4) % 360, 160, 30, 0, 7); g.fill(); t++; requestAnimationFrame(draw); })();
</script>""")
CANVAS_STILL = PAGE.format(body="""<canvas id=c width=480 height=320></canvas><script>
const g = c.getContext('2d'); g.fillStyle = '#123'; g.fillRect(0, 0, 480, 320);
g.fillStyle = '#fc0'; g.fillRect(100, 100, 80, 80);</script>""")

WEBGL = """<canvas id=c width=480 height=320></canvas><script>
const gl = c.getContext('webgl');
const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
const p = gl.createProgram();
gl.attachShader(p, sh(gl.VERTEX_SHADER, 'attribute vec2 a; uniform float t; void main(){ float c=cos(t), s=sin(t); gl_Position=vec4(a.x*c-a.y*s, a.x*s+a.y*c, 0., 1.); }'));
gl.attachShader(p, sh(gl.FRAGMENT_SHADER, 'void main(){ gl_FragColor=vec4(1., .6, .1, 1.); }'));
gl.linkProgram(p); gl.useProgram(p);
gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, .7, -.6, -.5, .6, -.5]), gl.STATIC_DRAW);
const a = gl.getAttribLocation(p, 'a'); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0);
const u = gl.getUniformLocation(p, 't'); let t = 0;
function frame() { gl.clearColor(.1, .1, .2, 1); gl.clear(gl.COLOR_BUFFER_BIT); gl.uniform1f(u, t); gl.drawArrays(gl.TRIANGLES, 0, 3); }
"""
WEBGL_MOVING = PAGE.format(body=WEBGL + "(function loop(){ t += .05; frame(); requestAnimationFrame(loop); })();</script>")
WEBGL_STILL = PAGE.format(body=WEBGL + "frame();</script>")

GAME = """<canvas id=c width=400 height=300></canvas><p id=pos>0,0</p><script>
let x = 0, y = 0; const g = c.getContext('2d');
const show = () => { pos.textContent = x + ',' + y; g.clearRect(0, 0, 400, 300); g.fillRect(x * 10, y * 10, 10, 10); };
"""
GAME_KEYS = PAGE.format(body=GAME + """addEventListener('keydown', e => {
  if (e.key === 'ArrowRight') x++; if (e.key === 'ArrowLeft') x--; if (e.key === 'ArrowDown') y++; if (e.key === 'ArrowUp') y--;
  show(); }); show();</script>""")
GAME_DRIFTS = PAGE.format(body=GAME + "setInterval(() => { x++; show(); }, 100); show();</script>")

TODO = """<input id=new-todo><ul id=todos></ul><script>
const list = document.getElementById('todos'), input = document.getElementById('new-todo');
let items = {load};
const render = () => { list.innerHTML = ''; for (const t of items) { const li = document.createElement('li'); li.textContent = t; list.append(li); } };
input.addEventListener('keydown', e => { if (e.key === 'Enter' && input.value.trim()) {
  items.push(input.value.trim()); input.value = ''; {save} render(); } }); render();</script>"""
TODO_KEPT = PAGE.format(body=TODO.replace("{load}", "JSON.parse(localStorage.getItem('todos') || '[]')")
                        .replace("{save}", "localStorage.setItem('todos', JSON.stringify(items));"))
TODO_FORGETS = PAGE.format(body=TODO.replace("{load}", "[]").replace("{save}", ""))

API_PAGE = PAGE.format(body="""<ul id=list></ul><script>
fetch('/api/items').then(r => r.json()).then(items => { for (const i of items) {
  const li = document.createElement('li'); li.textContent = i.name + ' — ' + i.price; list.append(li); } });</script>""")
API_ITEMS = [{"name": "Kettle", "price": 1299}, {"name": "Toaster", "price": 2499}, {"name": "Lamp", "price": 899.5}]
API_WRONG_PAGE = PAGE.format(body="<ul><li>Kettle</li><li>Blender</li></ul>")

TIP_FIXED = buildsuite.TIP_JS_BROKEN.replace("const total = bill + bill * tip / 100;",
                                             "const total = Number(bill) * (1 + Number(tip) / 100);")


def serve(port: int, routes: dict[str, tuple[str, str]]) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            kind, body = routes.get(self.path.split("?")[0], ("text/plain", ""))
            self.send_response(200 if self.path.split("?")[0] in routes else 404)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body if isinstance(body, bytes) else body.encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def html(text: str) -> tuple[str, str]:
    return "text/html; charset=utf-8", text


@unittest.skipIf(os.environ.get("CODERUNNER_SKIP_BROWSER") == "1", "CODERUNNER_SKIP_BROWSER=1")
class BuildProbes(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from coderunner.browser import BrowserBroker, launcher
        from coderunner.core.audit import AuditLog
        from coderunner.core.config import Config
        from coderunner.core.store import Store
        from coderunner.safety.policy import Policy

        cfg = Config({"browser": {"headless": True, "allow": ["127.0.0.1"]}})
        if not launcher.find_browser(cfg):
            self.skipTest("no Chromium-family browser installed")
        for port in buildsuite.PORTS:
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    self.skipTest(f"port {port} is in use here")
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(tasks._home(pathlib.Path(stack.enter_context(tempfile.TemporaryDirectory()))))
        old_host, buildsuite._host = buildsuite._host, "127.0.0.1"
        self.addCleanup(setattr, buildsuite, "_host", old_host)
        old_settle, buildsuite.SETTLE_S = buildsuite.SETTLE_S, 2
        self.addCleanup(setattr, buildsuite, "SETTLE_S", old_settle)
        audit = AuditLog()
        policy = Policy(cfg, Store(":memory:"), audit)
        policy.add_listener(lambda a: policy.decide(a.id, True, decided_by="fixture test"))
        self.browser = BrowserBroker(cfg, policy, audit)
        self.addAsyncCleanup(self.browser.stop)

    async def grade(self, name: str, routes: dict[str, tuple[str, str]]) -> tuple[bool, str]:
        task = next(t for t in buildsuite.TASKS if t.name == name)
        server = serve(task.port, routes)
        try:
            svc = type("Svc", (), {"browser": self.browser})()
            looked = [{"type": "activity", "event": "browser.navigate", "ok": True, "url": buildsuite.address(task.port)}]
            return await task.grade(f"It runs at {buildsuite.address(task.port)}", looked, svc)
        finally:
            server.shutdown()
            server.server_close()

    async def assert_grades(self, name: str, good: dict, bad: dict, why: str):
        passed, reason = await self.grade(name, good)
        self.assertTrue(passed, reason)
        passed, reason = await self.grade(name, bad)
        self.assertFalse(passed, reason)
        self.assertIn(why, reason)

    async def test_canvas(self):
        await self.assert_grades("canvas", {"/": html(CANVAS_MOVING)}, {"/": html(CANVAS_STILL)}, "does not change")

    async def test_3d(self):
        await self.assert_grades("3d", {"/": html(WEBGL_MOVING)}, {"/": html(WEBGL_STILL)}, "does not move")

    async def test_game(self):
        await self.assert_grades("game", {"/": html(GAME_KEYS)}, {"/": html(GAME_DRIFTS)}, "without a key")

    async def test_todo(self):
        await self.assert_grades("todo", {"/": html(TODO_KEPT)}, {"/": html(TODO_FORGETS)}, "gone after a reload")

    async def test_api(self):
        items = ("application/json", json.dumps(API_ITEMS))
        await self.assert_grades("api", {"/": html(API_PAGE), "/api/items": items},
                                 {"/": html(API_WRONG_PAGE), "/api/items": items}, "does not show every item")

    async def test_fixtip(self):
        page = html(buildsuite.TIP_HTML)
        await self.assert_grades("fixtip", {"/": page, "/app.js": ("text/javascript", TIP_FIXED)},
                                 {"/": page, "/app.js": ("text/javascript", buildsuite.TIP_JS_BROKEN)}, "not 46.00")

    async def test_data(self):
        def page(totals):
            rows = "".join(f"<tr><td>{r}</td><td>₹{t:,}</td></tr>" for r, t in totals.items())
            return html(PAGE.format(body=f"<table>{rows}</table><svg width=200 height=100><rect width=50 "
                                         f"height=80></rect></svg>"))
        pdf = ("application/pdf", "%PDF-1.4\n1 0 obj<</Type /Catalog /Pages 2 0 R>>endobj\n2 0 obj<</Type /Pages "
               "/Kids [3 0 R] /Count 1>>endobj\n3 0 obj<</Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]>>"
               "endobj\ntrailer<</Root 1 0 R>>\n%%EOF\n")
        wrong = dict(buildsuite.SALES_TOTALS, North=buildsuite.SALES_TOTALS["North"] + 1299)
        await self.assert_grades("data", {"/": page(buildsuite.SALES_TOTALS), "/report.pdf": pdf},
                                 {"/": page(wrong), "/report.pdf": pdf}, "right revenue for North")
        passed, reason = await self.grade("data", {"/": page(buildsuite.SALES_TOTALS)})
        self.assertFalse(passed)
        self.assertIn("report.pdf", reason)

        def packed(objects: bytes) -> tuple[str, bytes]:
            # Objects in a deflated object stream, as a PDF 1.5 writer keeps them: no page is in the plain bytes.
            data = zlib.compress(objects)
            return "application/pdf", (b"%PDF-1.7\n1 0 obj<</Type /Catalog /Pages 2 0 R>>endobj\n5 0 obj<</Type "
                                       b"/ObjStm /N 2 /First 9 /Filter /FlateDecode /Length " + str(len(data)).encode() +
                                       b">>\nstream\n" + data + b"\nendstream\nendobj\n%%EOF\n")
        with_page = packed(b"2 0 3 40 <</Type /Pages /Kids [3 0 R] /Count 1>> <</Type /Page /Parent 2 0 R>>")
        without = packed(b"2 0 3 40 <</Type /Pages /Kids [] /Count 0>> <</Type /Font /Subtype /Type1>>")
        passed, reason = await self.grade("data", {"/": page(buildsuite.SALES_TOTALS), "/report.pdf": with_page})
        self.assertTrue(passed, reason)
        passed, reason = await self.grade("data", {"/": page(buildsuite.SALES_TOTALS), "/report.pdf": without})
        self.assertFalse(passed)
        self.assertIn("not a PDF with a page", reason)

    async def test_the_answer_must_give_the_address_and_the_page_must_have_been_opened(self):
        task = next(t for t in buildsuite.TASKS if t.name == "canvas")
        svc = type("Svc", (), {"browser": self.browser})()
        url = buildsuite.address(task.port)
        looked = [{"type": "activity", "event": "browser.navigate", "ok": True, "url": url}]
        self.assertIn("address", (await task.grade("Done, it animates.", looked, svc))[1])
        self.assertIn("never opened", (await task.grade(f"See {url}", [], svc))[1])
        self.assertIn("nothing is served", (await task.grade(f"See {url}", looked, svc))[1])


class BuildEvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_failed_reload_does_not_prove_persistence(self):
        browser = mock.AsyncMock()
        browser.inspect.side_effect = [{"ok": True, "value": {"ok": True, "text": "groceries"}},
                                       {"ok": True, "value": True}]
        browser.navigate.return_value = {"ok": False, "error": "unreachable"}
        with mock.patch.object(buildsuite.asyncio, "sleep", new=mock.AsyncMock()):
            passed, _ = await buildsuite.probe_todo(browser, buildsuite.address(8811))
        self.assertFalse(passed)
        self.assertEqual(browser.inspect.await_count, 1)

    async def test_a_missing_or_failed_frame_does_not_prove_motion(self):
        from test_filesuite import bars, png
        frame = {"ok": True, "data_b64": base64.b64encode(png(100, 90, bars)).decode()}
        for bad in ({"ok": False}, {"ok": True, "data_b64": ""}, {"ok": False, "data_b64": "AAAA"}):
            browser = mock.AsyncMock()
            browser.screenshot.side_effect = [frame, bad]
            with self.subTest(bad=bad):
                self.assertFalse(await buildsuite._moves(browser, wait=0))

    async def test_address_and_successful_visit_must_match_the_live_build(self):
        task = buildsuite.Build("fixture", "preview", 8841, "", mock.AsyncMock(return_value=(True, "works")))
        url = buildsuite.address(task.port)
        svc = mock.Mock()
        visit = dict(type="activity", event="browser.open", url=url, ok=True)
        wrong = "https://unrelated.example:8841/"
        with mock.patch.object(buildsuite, "_opens", return_value=True):
            for answer, event in ((wrong, visit), (url.rstrip("/") + "0/", visit), (url, dict(visit, url=wrong)),
                                  (url, dict(visit, page=wrong)), (url, dict(visit, event="browser.blocked")),
                                  (url, dict(visit, ok=None)), (url, dict(visit, ok=False))):
                with self.subTest(answer=answer, event=event):
                    self.assertFalse((await task.grade(answer, [event], svc))[0])
            task.probe.assert_not_awaited()
            self.assertTrue((await task.grade(f"[Preview]({url})", [visit], svc))[0])


class BuildPrompts(unittest.TestCase):
    def test_each_task_names_its_port_and_address_and_asks_for_a_look_in_the_browser(self):
        self.assertEqual(len({t.port for t in buildsuite.TASKS}), len(buildsuite.TASKS))
        for task in buildsuite.TASKS:
            prompt = task.prompt()
            self.assertIn(str(task.port), prompt)
            self.assertIn(buildsuite.address(task.port), prompt)
            self.assertIn("open", prompt)


if __name__ == "__main__":
    unittest.main()
