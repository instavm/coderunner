// The card that asks for a protected file's password, seen in the real app (app/main.js) without ever showing a
// window: CODERUNNER_APP_HIDDEN=1, a temporary CODERUNNER_HOME, and a small stand-in for the daemon that serves the
// app's page and canned answers (no daemon, model or sandbox is touched). It types a password and presses Enter,
// checks what was sent and what the page kept, has the card asked again after a wrong one, then ended. Saves a
// picture of the card as asked (password-card.png) and after a wrong password (password-card-wrong.png).
// Usage: Electron tests/js/run_hidden.js tests/js/password_ui_check.js OUT_DIR
"use strict";
const fs = require("fs");
const http = require("http");
const os = require("os");
const path = require("path");

const ROOT = path.resolve(__dirname, "..", "..");
const WEB = path.join(ROOT, "coderunner", "server", "web", "app");
const OUT = path.resolve(process.argv[process.argv.length - 1]);
const HOME = fs.mkdtempSync(path.join(os.tmpdir(), "cr-ui-"));
fs.mkdirSync(OUT, {recursive: true});

const now = () => Date.now() / 1000;
const TYPED = "made-up-pw-4821";
// A string as a JavaScript literal that is safe inside code run in the page.
const UNSAFE = {"<": "\\u003C", ">": "\\u003E", "/": "\\u002F", "\u2028": "\\u2028", "\u2029": "\\u2029"};
const literal = (text) => JSON.stringify(text).replace(/[<>/\u2028\u2029]/g, (char) => UNSAFE[char]);
const ASK = {id: "p1", kind: "files.password", target: "/Users/owner/Documents/Card statements/Lanternfish-statement-2026-01.pdf",
             risk: "medium", status: "pending", origin: "owner", summary: "Password for Lanternfish-statement-2026-01.pdf"};
const ANSWERS = {
  "/health": {status: "ok"},
  "/api/setup": {configured: true},
  "/api/status": {models: {chat: "coderunner-bonsai-2-9b"}, browser: {mode: "computer"}},
  "/api/conversations": [{conversation: "c1", title: "Spending on my card statements", status: "running", task: "t1", updated: now(), waiting: true}],
  "/api/conversations/c1": {tasks: [{id: "t1", prompt: "Add up what I spent in each category on my Lanternfish card statements.", status: "running", created: now()}],
                            events: [{task: "t1", seq: 1, conversation: "c1", type: "activity", event: "approval.requested", ts: now(), ...ASK}]},
  "/api/approvals": [ASK],
  "/api/computer": {available: false, running: false, state: "working", message: "Getting the computer ready…"},
};
const TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2", ".png": "image/png", ".svg": "image/svg+xml"};
const decided = [];             // what the page sent to POST /api/approvals/p1
const decisions = [];
const streams = [];             // the page's open /api/events, to send it the task's events

const server = http.createServer((request, response) => {
  const url = new URL(request.url, "http://x");
  if (url.pathname.startsWith("/app/")) {
    const file = path.join(WEB, url.pathname.slice(5) || "index.html");
    let body = null;
    try { if (file.startsWith(WEB)) body = fs.readFileSync(file); } catch (error) { body = null; }     // a folder, or nothing there
    if (body === null) { response.writeHead(404); return response.end(); }
    response.writeHead(200, {"Content-Type": TYPES[path.extname(file)] || "application/octet-stream"});
    return response.end(body);
  }
  if (url.pathname === "/api/events") {
    response.writeHead(200, {"Content-Type": "text/event-stream"});
    streams.push(response);
    return;
  }
  if (["/api/approvals/deny", "/api/approvals/gone"].includes(url.pathname) && request.method === "POST") {
    let body = "";
    request.on("data", chunk => { body += chunk; });
    request.on("end", () => {
      const id = url.pathname.split("/").pop();
      decisions.push({id, ...JSON.parse(body)});
      ANSWERS["/api/approvals"] = [];
      response.writeHead(id === "gone" ? 404 : 200, {"Content-Type": "application/json"});
      response.end(JSON.stringify(id === "gone" ? {error: "No pending approval gone"} : {id, status: "denied"}));
    });
    return;
  }
  if (url.pathname === "/api/approvals/p1" && request.method === "POST") {
    let body = "";
    request.on("data", (chunk) => { body += chunk; });
    request.on("end", () => {
      decided.push(JSON.parse(body || "{}"));
      response.writeHead(200, {"Content-Type": "application/json"});
      response.end(JSON.stringify(ASK));
    });
    return;
  }
  response.writeHead(200, {"Content-Type": "application/json"});
  response.end(JSON.stringify(ANSWERS[url.pathname] ?? {}));
});

let seq = 10;
function send(event) {
  const line = `data: ${JSON.stringify({task: "t1", conversation: "c1", seq: ++seq, ts: now(), ...event})}\n\n`;
  for (const stream of streams) stream.write(line);
}

const port = 20000 + (process.pid % 20000);
fs.mkdirSync(path.join(HOME, "assistant"), {recursive: true});
fs.writeFileSync(path.join(HOME, "assistant", "config.json"), JSON.stringify({gateway: {admin_port: port}}));
Object.assign(process.env, {CODERUNNER_HOME: HOME, CODERUNNER_APP_HIDDEN: "1", CODERUNNER_APP_DATA: path.join(HOME, "electron")});
const shell = require(path.join(ROOT, "app", "main.js"));
const {app, nativeTheme} = require("electron");
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const step = (text) => process.stderr.write(`step: ${text}\n`);
const finish = require("./ui_lifecycle")({home: HOME, shell, server, streams, timeout: 60000});

server.listen(port, "127.0.0.1", () => {
  // A PNG of the card alone, through the page's own protocol connection: a window never shown has no surface for
  // capturePage, while its renderer still draws.
  async function cardPicture(contents, name, selector = ".ask-password") {
    const box = JSON.parse(await contents.executeJavaScript(`(() => { const r = document.querySelector(${literal(selector)}).getBoundingClientRect();
      return JSON.stringify({x: r.x, y: r.y, width: r.width, height: r.height}); })()`));
    const pad = 16, debuggee = contents.debugger;
    debuggee.attach("1.3");
    try {
      const shot = await debuggee.sendCommand("Page.captureScreenshot", {format: "png", captureBeyondViewport: false,
        clip: {x: Math.max(0, box.x - pad), y: Math.max(0, box.y - pad), width: box.width + 2 * pad, height: box.height + 2 * pad, scale: 2}});
      fs.writeFileSync(path.join(OUT, name), Buffer.from(shot.data, "base64"));
    } finally { debuggee.detach(); }
  }

  app.whenReady().then(async () => {
    step("ready");
    const win = shell.mainWindow();
    win.setContentSize(1200, 820);
    while (!win.webContents.getURL().includes("/app/")) await wait(200);
    step("page loaded");
    nativeTheme.themeSource = "light";
    await wait(1500);
    const js = (code) => win.webContents.executeJavaScript(code);
    await js(`location.hash = "#c=c1"; true`);
    for (let i = 0; i < 40 && !(await js(`!!document.querySelector(".ask-password input[type=password]")`)); i++) await wait(250);
    await wait(600);
    const field = await js(`(() => { const f = document.querySelector(".ask-password input[type=password]");
      return {type: f.type, autocomplete: f.autocomplete, focused: document.activeElement === f,
              text: document.querySelector(".ask-password").innerText}; })()`);
    await cardPicture(win.webContents, "password-card.png");
    step("asked");
    // Typed, Remember ticked, Enter: the request carries it; the page keeps none of it.
    await js(`(() => { const f = document.querySelector(".ask-password input[type=password]"); f.focus(); f.value = ${literal(TYPED)};
      document.querySelector(".ask-password input[type=checkbox]").click(); true; })()`);
    win.webContents.sendInputEvent({type: "keyDown", keyCode: "Return"});
    win.webContents.sendInputEvent({type: "char", keyCode: "\r"});
    win.webContents.sendInputEvent({type: "keyUp", keyCode: "Return"});
    for (let i = 0; i < 20 && !decided.length; i++) await wait(150);
    const sent = await js(`(() => { const f = document.querySelector(".ask-password input[type=password]");
      return {value: f.value, disabled: f.disabled, inPage: document.documentElement.outerHTML.includes(${literal(TYPED)})}; })()`);
    // It did not open the file: the same card asks again, saying so.
    send({type: "activity", event: "approval.again", id: "p1", kind: "files.password"});
    await wait(800);
    const again = await js(`(() => { const c = document.querySelector(".ask-password"), f = c.querySelector("input[type=password]");
      return {cards: document.querySelectorAll(".ask").length, wrong: !c.querySelector(".ask-wrong").hidden, disabled: f.disabled,
              focused: document.activeElement === f, text: c.innerText}; })()`);
    await cardPicture(win.webContents, "password-card-wrong.png");
    step("asked again");
    nativeTheme.themeSource = "dark";
    await wait(900);
    await cardPicture(win.webContents, "password-card-wrong-dark.png");
    nativeTheme.themeSource = "light";
    // The next one opens it: the card ends with its field gone.
    send({type: "activity", event: "approval.decided", id: "p1", status: "approved"});
    await wait(800);
    const ended = await js(`(() => { const c = document.querySelector(".ask-password");
      return {closed: c.classList.contains("closed"), field: !!c.querySelector("input"), text: c.innerText}; })()`);
    if (field.type !== "password" || !field.focused || decided.length !== 1 ||
        !decided[0].allow || decided[0].password !== TYPED || sent.value || sent.inPage || !sent.disabled ||
        !again.wrong || again.disabled || again.cards !== 1 || !ended.closed || ended.field)
      throw new Error("Incorrect password handling, retry state or cleanup");
    // Replay the loss of a focused action while a compact window stays open.
    // Record all states before asserting so a failure can be diagnosed from the trace.
    win.setContentSize(760, 520);
    await wait(300);
    const state = () => js(`(() => {
      const card = [...document.querySelectorAll(".task .ask")].at(-1), active = document.activeElement;
      const result = card.querySelector(".row [role=status]"), more = card.querySelector(".ask-step");
      const r = (result || card).getBoundingClientRect();
      return {heading: card.querySelector(".ask-title").textContent, text: card.querySelector(".row").innerText,
        status: document.querySelector(".now-what")?.textContent, closed: card.classList.contains("closed"),
        focus: active === result ? "outcome" : active.id || active.tagName, expanded: more?.getAttribute("aria-expanded"),
        fits: r.left >= 0 && r.right <= innerWidth + 1 && r.top >= 0 && r.bottom <= innerHeight + 1,
        height: more?.clientHeight, clipped: more && more.scrollHeight > more.clientHeight + 1,
        buttons: card.querySelectorAll(".row button").length};
    })()`);
    const press = async keyCode => {
      win.webContents.sendInputEvent({type: "keyDown", keyCode});
      if (keyCode !== "Tab") win.webContents.sendInputEvent({type: "char", keyCode: keyCode === "Return" ? "\r" : " "});
      win.webContents.sendInputEvent({type: "keyUp", keyCode});
      await wait(180);
    };
    const ask = async id => {
      const item = {id, kind: "browser.interact", target: "trains.example", risk: "medium", status: "pending",
        summary: "Check the return journey?\nOutbound train at 08:40\nChange at East Junction\nReturn at 17:20\nNo ticket purchase"};
      ANSWERS["/api/approvals"] = [item];
      send({...item, type: "activity", event: "approval.requested"});
      await wait(350);
    };
    const focus = selector => js(`document.querySelector(".ask:not(.closed) " + ${literal(selector)}).focus(); true`);
    const opened = await state();
    await ask("deny");
    await focus(".ask-step");
    const preview = await state();
    await press("Space");
    const details = await state();
    await cardPicture(win.webContents, "approval-details.png", ".ask:not(.closed)");
    await press("Tab");
    await press("Tab");
    if (!await js('document.activeElement.matches(".ask:not(.closed) .danger")'))
      throw new Error("Tab did not reach Deny after the details and Allow buttons");
    await press("Return");
    await wait(350);
    const denied = await state();
    await cardPicture(win.webContents, "approval-denied.png", ".ask:not(.ask-password)");
    await ask("late");
    await focus(".danger");
    send({type: "activity", event: "approval.decided", id: "late", status: "expired"});
    await wait(350);
    const expired = await state();
    await ask("gone");
    await focus(".danger");
    await press("Return");
    await wait(400);
    const gone = await state();
    send({type: "activity", event: "approval.decided", id: "gone", status: "expired"});
    await wait(250);
    const reconciled = await state();
    await ask("parallel");
    await js('document.querySelector("#input").focus(); true');
    send({type: "activity", event: "agent.verify", reason: "Checking the timetable"});
    send({type: "activity", event: "approval.decided", id: "parallel", status: "denied"});
    await wait(350);
    const parallel = await state();
    fs.writeFileSync(path.join(OUT, "outcomes.json"), JSON.stringify({opened, preview, details, denied, expired, gone, reconciled, parallel, decisions}, null, 2));
    if (preview.expanded !== "false" || details.height <= preview.height || details.clipped ||
        details.focus !== "BUTTON" || details.expanded !== "true" || !details.fits)
      throw new Error("Keyboard could not review the full action");
    for (const [result, label] of [[opened, "Opened"], [denied, "Declined"], [expired, "Not answered in time"], [gone, "No longer pending"],
                                   [reconciled, "Not answered in time"]]) {
      if (!result.closed || result.focus !== "outcome" || !result.fits || result.buttons ||
          result.text !== label || /Waiting for you/.test(result.status) || /Needs/.test(result.heading))
        throw new Error("Stale or inaccessible outcome: " + JSON.stringify(result));
    }
    if (parallel.focus !== "input" || !parallel.status.includes("Checking the timetable") ||
        decisions.map(d => d.id).join() !== "deny,gone" || decisions.some(d => d.allow !== false))
      throw new Error("A decision stole focus, replaced newer progress or sent the wrong request");
    console.log(JSON.stringify({field, decisions: decided.length, sent, again, ended}));
    finish();
  });
});
