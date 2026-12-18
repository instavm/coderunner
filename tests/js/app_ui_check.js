// The app's Browser tab and the "continue on your Mac" question, seen in the real app (app/main.js) without ever
// showing a window: CODERUNNER_APP_HIDDEN=1, a temporary CODERUNNER_HOME, and a small stand-in for the daemon that
// serves the app's page and canned answers (no daemon, models or sandbox are touched). Saves pictures of the page
// with the browser drawn where the app draws it, in light and dark.
// Usage: Electron tests/js/app_ui_check.js OUT_DIR
// Set CODERUNNER_TEST_SANDBOX_EVENTS to a JSON file from live_sandbox_check.py for a real task replay.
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
const ASK = {id: "a1", kind: "browser.mac", target: "shop.example", risk: "medium", status: "pending", origin: "agent",
             summary: "shop.example blocks the sandbox browser. Continue in CodeRunner's built-in browser on your Mac?",
             detail: {site: "shop.example", wall: "Cloudflare", sign_in: "chrome"}};
const ANSWERS = {
  "/health": {status: "ok"},
  "/api/outputs": [{name: "report 1.csv", size: 1024, modified: now()}],
  "/api/settings": {settings: {}}, "/api/schedules": [], "/api/grants": [], "/api/memories": [],
  "/api/uploads": {name: "sample-invoice.txt", id: "abcd1234", kind: "text"},
  "/api/setup": {configured: true},
  "/api/status": {models: {chat: "coderunner-bonsai-2-9b"}, browser: {mode: "computer"}},
  "/api/conversations": [{conversation: "c1", title: "Price of the Aeropress", status: "running", task: "t1", updated: now()},
                         {conversation: "c2", title: "Questions about the lease renewal", status: "done", updated: now() - 86400}],
  "/api/conversations/c1": {tasks: [{id: "t1", prompt: "What does shop.example charge for the Aeropress Go?", status: "running", created: now()}],
                            events: [{task: "t1", seq: 1, type: "activity", event: "approval.requested", ts: now(), ...ASK}]},
  "/api/remote": {on: false, retry_options: [{host: "api.openai.com", model: "sample-model", token: "test"}]},
  "/api/conversations/citations": {
    tasks: [{id: "tref", prompt: "Compare the timetable with the two reports.", status: "done", created: now() - 10}],
    events: [
      {task: "tref", seq: 1, type: "started", files_only: true},
      {task: "tref", seq: 2, type: "document_read", path: "/Shared/Station/Weekend board.pdf", label: "Weekend board.pdf"},
      {task: "tref", seq: 3, type: "document_read", path: "/North/Logs/April.txt", label: "April.txt"},
      {task: "tref", seq: 4, type: "document_read", path: "/South/Logs/April.txt", label: "April.txt"},
      {task: "tref", seq: 5, type: "tool", id: "date1", name: "calendar_term", ts: now() - 1,
       arguments: {start: "2027-07-11", lengths: [6, 9], unit: "months", timing: "concurrent"}},
      {task: "tref", seq: 6, type: "tool_done", id: "date1", name: "calendar_term", ok: true, ts: now()},
      {task: "tref", seq: 7, type: "tool", name: "browser_batch", id: "form", arguments: {}, ts: now() - 1},
      {task: "tref", seq: 8, type: "tool_done", name: "browser_batch", id: "form", ok: false, ts: now(),
       preview: '<untrusted source="browser_batch">\nError: batch stopped.\nStep 2 (click [9]) Error: Control disappeared; steps 3-4 were not taken\n\nAlready completed (do not repeat):\nStep 1 (click [6])</untrusted>'},
      {task: "tref", seq: 9, type: "shot", name: "fixture.png", url: "https://example.org/saved"},
      {task: "tref", seq: 10, type: "done", ts: now(),
       reply: "The [timetable](/Other/Station/Weekend%20board.pdf) lists a 17:30 train. " +
         "The [April log](/Archives/Logs/April.txt) needs clarification. " +
         "I couldn't verify the [draft](/Archives/Notes/May.txt). " +
         "See [North](/North/Logs/April.txt) and [service information](https://trains.example/info)."},
    ],
  },
  "/api/conversations/long": {
    tasks: [{id: "tlong", prompt: "Describe the walking route.", status: "done", created: now() - 12}],
    events: [
      {task: "tlong", seq: 1, type: "started"},
      {task: "tlong", seq: 2, type: "done", ts: now(), reply: "Start at the old station.\n\n" +
        Array.from({length: 12}, (_, i) => `${i + 1}. Follow the marked trail through the park to checkpoint ${i + 1}. Watch for bicycles at the crossing.`).join("\n")},
    ],
  },
  "/api/conversations/mixed": {
    tasks: [{id: "tmix", prompt: "Find the cheapest train, the last ferry and my pass expiry.", status: "done", created: now() - 12}],
    events: [
      {task: "tmix", seq: 1, type: "started"},
      {task: "tmix", seq: 2, type: "document_read", path: "/Shared/Travel/Annual pass.pdf", label: "Annual pass.pdf"},
      {task: "tmix", seq: 3, type: "done", ts: now(), reply:
        "1. [Harbour Express](https://rail.example/timetable) departs at **17:35** for **£23**.\n" +
        "2. The [last ferry](https://port.example/hours) leaves at **20:45**, weather permitting.\n" +
        "3. Your [annual pass](/Shared/Travel/Annual%20pass.pdf) expires on **4 July 2029**."},
    ],
  },
  "/api/conversations/recipe": {
    tasks: [{id: "t3", prompt: "Give me a recipe", status: "done", created: now() - 10}],
    events: [
      {task: "t3", seq: 1, type: "started"},
      {task: "t3", seq: 2, type: "done", ts: now(),
       reply: "## Rice recipe\n1. Soak the rice for **20 minutes**.\n2. Cook for 3–4 minutes.\n3. Rest for 2 seconds.\n\n```html\n<script>window.unsafeArtifact = true</script>\n```"},
    ],
  },
  "/api/conversations/remote-confirmed": {
    tasks: [{id: "t5", prompt: "Edited request", status: "running", created: now()}],
    events: [{task: "t5", seq: 1, type: "started", remote: "sample-model", destination: {host: "api.openai.com"}}],
  },
  "/api/conversations/partial": {
    tasks: [{id: "t4", prompt: "Find two train times", status: "done", created: now() - 10}],
    events: [{task: "t4", seq: 1, type: "started"},
             {task: "t4", seq: 2, type: "done", ts: now(), incomplete: true, reply: "I couldn’t verify both trains."}],
  },
  "/api/conversations/expired": {
    tasks: [{id: "tdoc", prompt: "Compare the two proposals", status: "done", created: now() - 30}],
    events: [{task: "tdoc", seq: 1, type: "started", files_only: true, depth: "quick",
              attachments: [{id: "old-file", name: "estimate.pdf", size: 129, kind: "file"}]},
             {task: "tdoc", seq: 2, type: "done", incomplete: true, reply: "I could only read one proposal."}],
  },
  "/api/conversations/work": {
    tasks: [{id: "files", prompt: "Make a travel guide from these notes.", status: "done", created: now() - 15}],
    events: [
      {task: "files", seq: 1, type: "started", attachments: [
        {id: "pic", name: "Icon.png", kind: "image", inline: true, url: "/api/uploads/pic"},
        {id: "notes", name: "Travel notes.txt", size: 45, kind: "text", url: "/api/uploads/notes"}]},
      {task: "files", seq: 2, type: "done", reply: "I put the outbound and return trips on separate pages."},
      {task: "files", seq: 3, type: "files", files: [
        {name: "Weekend guide.pdf", size: 2100, kind: "document", inline: true, url: "/api/outputs/Weekend%20guide.pdf"},
        {name: "Guide.wav", size: 16044, kind: "audio", inline: true, url: "/api/outputs/Guide.wav"},
        {name: "Long.txt", kind: "text", url: "/api/outputs/Long.txt"}]},
    ],
  },
  "/api/conversations/c2": {
    tasks: [{id: "t2", prompt: "Check the lease dates.", status: "done", created: now() - 60}],
    events: [
      {task: "t2", seq: 1, type: "started", destination: {host: "api.openai.com", hosted: true}, depth: "quick"},
      {task: "t2", seq: 2, type: "plan", steps: [{step: "Check notice period", status: "doing"}]},
      {task: "t2", seq: 3, type: "done", incomplete: true, reply: "I found the rent amount.", ts: now()},
      {task: "t2", seq: 4, type: "files", files: [{name: "rent.csv", kind: "file", size: 64, url: "/api/outputs/rent.csv"}]},
    ],
  },
  "/api/approvals": [ASK],
  "/api/computer": {available: false, running: false, state: "working", message: "Getting the computer ready…"},
  "/api/browser/mac": {available: true, sites: [{id: 1, site: "news.example"}], browsers: [{id: "chrome", name: "Chrome"}]},
};
const FILES_STATUS = {roots: ["/Users/owner/Documents"], sources: {chosen: [], enabled: [], indexed: {}}};
const FOUND = [{path: "/Users/owner/Documents/Home/Lease agreement 2025.pdf", kind: "doc", page: 3, snippet: "The rent is due on the first"},
               {path: "mail://inbox/4120", kind: "mail", snippet: "Your lease renewal"},
               {path: "/Users/owner/Documents/Notes/lease questions for the landlord and the building manager.md", kind: "text", line: 12},
               {path: "/Users/owner/Documents/Recordings/Call with landlord.m4a", kind: "audio", at: 83}];
const opened = [], submissions = [];
const TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2", ".png": "image/png", ".svg": "image/svg+xml"};
const PAGE = `<!doctype html><title>Aeropress Go</title><style>body{font:16px -apple-system,sans-serif;margin:32px;color:#222}
h1{font-size:26px} .price{font-size:22px;color:#0a6}</style><h1>Aeropress Go</h1><p class="price">$39.95</p><p>In stock.</p>`;

const site = http.createServer((request, response) => { response.writeHead(200, {"Content-Type": "text/html"}); response.end(PAGE); });
const checksSubmitted = [];
let eventStream;
const server = http.createServer((request, response) => {
  const url = new URL(request.url, "http://x");
  if (url.pathname.startsWith("/app/")) {
    const file = path.join(WEB, url.pathname.slice(5) || "index.html");
    if (!file.startsWith(WEB) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { response.writeHead(404); return response.end(); }
    response.writeHead(200, {"Content-Type": TYPES[path.extname(file)] || "application/octet-stream"});
    return response.end(fs.readFileSync(file));
  }
  if (url.pathname === "/api/uploads/notes") return response.end("Saturday <em>train</em>");
  if (url.pathname === "/api/outputs/Long.txt") return response.end("a".repeat(70000));
  if (url.pathname === "/api/outputs/Guide.wav") {
    const wav = Buffer.alloc(16044);
    wav.write("RIFF"); wav.writeUInt32LE(wav.length - 8, 4); wav.write("WAVEfmt ", 8);
    wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
    wav.writeUInt32LE(8000, 24); wav.writeUInt32LE(16000, 28); wav.writeUInt16LE(2, 32);
    wav.writeUInt16LE(16, 34); wav.write("data", 36); wav.writeUInt32LE(16000, 40);
    response.writeHead(200, {"Content-Type": "audio/wav", "Content-Length": wav.length});
    return response.end(wav);
  }
  if (url.pathname === "/api/shots/fixture.png" || url.pathname === "/api/uploads/pic" || url.pathname === "/api/outputs/Weekend%20guide.pdf") {
    response.writeHead(200, {"Content-Type": "image/png", "X-Page-Count": "2"});
    return response.end(fs.readFileSync(path.join(ROOT, "app", "icon.png")));
  }
  if (url.pathname === "/api/events") {
    response.writeHead(200, {"Content-Type": "text/event-stream"});
    response.write(": connected\n\n");
    eventStream = response;
    return;
  }
  // The search box's file search: the index's status, matches for what is typed, and the file asked to be opened.
  if (url.pathname === "/api/bench" && request.method === "POST") {
    let body = "";
    request.on("data", chunk => { body += chunk; });
    request.on("end", () => {
      const payload = JSON.parse(body);
      checksSubmitted.push(payload);
      if (payload.retry_of) {
        const bench = ANSWERS["/api/bench"];
        const original = bench.result.runs[0];
        const retry = {...original, run_id: "second", retry_of: original.run_id, passed: 1, total: 1,
          seconds: 7, tasks: [{name: "pending", passed: true, why: "Verified", seconds: 7}]};
        const full = {...original, passed: 8, tasks: original.tasks.map(t => ({...t, passed: true, why: "Verified"}))};
        bench.history = [
          {...full, run_id: "complete-1", fixture_date: "2027-01-06"},
          {...full, run_id: "complete-2", fixture_date: "2027-01-07"},
          {...full, run_id: "complete-2", fixture_date: "2027-01-07"},
          {...full, run_id: "different-runtime", runtime: "other-engine"},
          {...full, run_id: "different-build", build: "older"},
          {...full, run_id: "different-engine-version", runtime_version: "v1"},
          {...full, run_id: "failed-process", ok: false},
          {...full, run_id: "partial-result", tasks: full.tasks.map(t => ({...t, incomplete: true}))},
          {...full, run_id: "different-model", signature: "diagnostics|different|api.anthropic.com"},
          {...full, run_id: "different-version", task_suite: 15},
          {...full, run_id: "incomplete", tasks: full.tasks.slice(1)},
          {...full, run_id: "different-context", context: 4096},
          original, retry,
        ];
        bench.result = {runs: [retry]};
      }
      response.writeHead(200, {"Content-Type": "application/json"});
      response.end(JSON.stringify({state: "running"}));
    });
    return;
  }
  if (url.pathname === "/api/tasks" && request.method === "POST") {
    let body = "";
    request.on("data", chunk => { body += chunk; });
    request.on("end", () => {
      const task = JSON.parse(body);
      if (task.message === "Sample itinerary" && !(task.confirm_remote === true && task.remote_review === "sample-review")) {
        response.writeHead(409, {"Content-Type": "application/json"});
        return response.end(JSON.stringify({remote_review: "sample-review", destination: "model.example.org"}));
      }
      if (JSON.parse(body).attachments?.includes("old-file")) {
        const request = JSON.parse(body);
        if (!request.require_attachments || !request.files_only || request.depth !== "thorough") throw new Error("Lost retry constraints");
        response.writeHead(409, {"Content-Type": "application/json"});
        return response.end(JSON.stringify({error: "Missing attachments (1). Remove or replace them before sending.", missing_attachments: [1]}));
      }
      submissions.push(JSON.parse(body));
      response.writeHead(200, {"Content-Type": "application/json"});
      response.end(JSON.stringify({id: "t5", conversation: "remote-confirmed"}));
    });
    return;
  }
  if (url.pathname === "/api/files/open") {
    let body = "";
    request.on("data", (chunk) => { body += chunk; });
    request.on("end", () => { opened.push(JSON.parse(body || "{}").path); response.writeHead(200); response.end("{}"); });
    return;
  }
  if (url.pathname === "/api/files") {
    response.writeHead(200, {"Content-Type": "application/json"});
    return response.end(JSON.stringify(url.searchParams.get("q") ? FOUND : FILES_STATUS));
  }
  response.writeHead(200, {"Content-Type": "application/json"});
  response.end(JSON.stringify(ANSWERS[url.pathname] ?? {}));
});

// The shell reads its settings as it loads, before the app is ready (its switches count only then), so the
// stand-in's port is chosen first.
const port = 20000 + (process.pid % 20000);
fs.mkdirSync(path.join(HOME, "assistant"), {recursive: true});
fs.writeFileSync(path.join(HOME, "assistant", "config.json"), JSON.stringify({gateway: {admin_port: port}}));
Object.assign(process.env, {CODERUNNER_HOME: HOME, CODERUNNER_APP_HIDDEN: "1", CODERUNNER_APP_DATA: path.join(HOME, "electron")});
const shell = require(path.join(ROOT, "app", "main.js"));
const {app, BrowserWindow, nativeTheme} = require("electron");
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const step = (text) => process.stderr.write(`step: ${text}\n`);
const finish = require("./ui_lifecycle")({home: HOME, shell, server, site, timeout: 120000});

server.listen(port, "127.0.0.1", () => {

  // A PNG of a page through its own protocol connection: in a window that is never shown, capturePage has no
  // surface to read, while the page's renderer still draws.
  async function shot(contents) {
    const debuggee = contents.debugger, mine = !debuggee.isAttached();
    if (mine) debuggee.attach("1.3");
    try { return (await debuggee.sendCommand("Page.captureScreenshot", {format: "png"})).data; }
    finally { if (mine) debuggee.detach(); }
  }

  async function picture(name) {
    const win = shell.mainWindow();
    const browser = shell.browser();
    const tab = browser.tabs.get(browser.active);
    const box = browser.bounds;
    const [width, height] = win.getContentSize();
    const parts = [`<img src="data:image/png;base64,${await shot(win.webContents)}" style="position:absolute;left:0;top:0;width:${width}px;height:${height}px">`];
    if (tab && browser.shown)
      parts.push(`<img src="data:image/png;base64,${await shot(tab.view.webContents)}" style="position:absolute;left:${box.x}px;top:${box.y}px;width:${box.width}px;height:${box.height}px">`);
    // The page and the browser view drawn together, as the window shows them, in another window nobody sees.
    const paper = new BrowserWindow({show: false, width, height, useContentSize: true, paintWhenInitiallyHidden: true});
    try {
      await paper.loadURL("data:text/html;charset=utf-8," + encodeURIComponent(`<body style="margin:0">${parts.join("")}</body>`));
      await wait(500);
      fs.writeFileSync(path.join(OUT, name), Buffer.from(await shot(paper.webContents), "base64"));
    } finally {
      if (!paper.isDestroyed()) paper.destroy();
    }
  }

  app.whenReady().then(async () => {
    step("ready");
    await wait(500); step("paper");
    const win = shell.mainWindow();
    win.setContentSize(1440, 900);
    while (!win.webContents.getURL().includes("/app/")) await wait(200);
    step("page loaded");
    // Old installs could persist a hidden workspace and a terminal tab. Restore a real page
    // from that state, including the native browser bridge and the initial event stream.
    await win.webContents.executeJavaScript(`localStorage.setItem("coderunner.panes", JSON.stringify({computer:false}));
      localStorage.setItem("coderunner.computerView", "terminal"); true`);
    await new Promise(resolve => {
      win.webContents.once("did-finish-load", resolve);
      win.webContents.reload();
    });
    if (!await win.webContents.executeJavaScript(`document.querySelector("#computer").offsetWidth > 200 &&
        document.querySelector("#viewScreen").getAttribute("aria-selected") === "true"`))
      throw new Error("An older layout preference hid the sandbox on launch");
    await wait(1500);
    await new Promise((resolve) => site.listen(0, "127.0.0.1", resolve));
    const js = (code) => win.webContents.executeJavaScript(code);
    const until = async (condition) => {
      const deadline = Date.now() + 8000;
      while (!await js(condition)) {
        if (Date.now() >= deadline) throw new Error("Timed out waiting for " + condition);
        await wait(75);
      }
    };
    const press = (selector) => win.webContents.executeJavaScript(`document.querySelector(${JSON.stringify(selector)}).click(); true`);
    // A hash change resets the workspace. Wait for the conversation before
    // opening the native view, or a hidden browser can make every overlay pass.
    await js('location.hash = "#c=c1"; true');
    await until('!!document.querySelector("#thread .ask:not(.closed) .danger")');
    await shell.browser().createTab(`http://127.0.0.1:${site.address().port}/shop`);
    await press("#viewBrowser");
    await until('document.querySelector("#viewBrowser").getAttribute("aria-selected") === "true"');
    const deadline = Date.now() + 5000;
    while (!shell.browser().shown && Date.now() < deadline) await wait(50);
    const placed = shell.browser().shown;
    if (!placed) throw new Error("The Browser tab never showed the native page");
    nativeTheme.themeSource = "light";
    await wait(1200);
    await picture("app-ui-light.png");
    nativeTheme.themeSource = "dark";
    await wait(1200);
    await picture("app-ui-dark.png");
    // The "..." menu beside the address, then its two forms, in light.
    nativeTheme.themeSource = "light";
    await wait(800);
    await press("#bMore");
    await wait(800);
    const menu = await win.webContents.executeJavaScript(`document.getElementById("bMenu").innerText`);
    await picture("app-ui-menu.png");
    await win.webContents.executeJavaScript(`[...document.querySelectorAll("#bMenu .b-item")].find((b) => b.textContent.startsWith("Import")).click(); true`);
    await wait(800);
    await picture("app-ui-import.png");
    await win.webContents.executeJavaScript(`document.querySelector("#bMenu .btn:not(.primary)").click(); true`);
    await wait(600);
    await press("#bMore");
    await wait(600);
    await win.webContents.executeJavaScript(`document.querySelector("#bMenu .b-item.danger").click(); true`);
    await wait(500);
    await picture("app-ui-clear.png");
    const covered = !shell.browser().shown;
    if (!covered) throw new Error("The native page obscures the browser confirmation");
    const text = await win.webContents.executeJavaScript(`[...document.querySelectorAll(".ask")].map((c) => c.innerText).join("\\n---\\n")`);
    // The search box: the task that matches, then the files that do, in light and dark; a click opens the first.
    await win.webContents.executeJavaScript(`document.getElementById("navSearch").click();
      const box = document.getElementById("convSearch"); box.value = "lease"; box.dispatchEvent(new Event("input")); true`);
    await wait(1200);
    await picture("app-ui-search-light.png");
    nativeTheme.themeSource = "dark";
    await wait(1200);
    await picture("app-ui-search-dark.png");
    nativeTheme.themeSource = "light";
    const files = await win.webContents.executeJavaScript(`document.querySelector("#libraryBody")?.innerText || ""`);
    if (!files.includes("Your lease renewal") || !files.includes("page 3")) throw new Error("Missing search results: " + files);
    await press("#libraryBody .library-main");
    await wait(500);
    const cleared = await win.webContents.executeJavaScript(`!document.getElementById("library").open && !document.getElementById("convSearch").value`);
    if (!cleared || opened[0] !== FOUND[0].path) throw new Error("Search did not open the selected file");
    await press("#navSearch");
    await win.webContents.executeJavaScript(`box.value = "lease"; box.dispatchEvent(new Event("input")); true`);
    await until('document.querySelectorAll(".library-row input").length === 4');
    await win.webContents.executeJavaScript(`document.querySelectorAll(".library-row input").forEach(b => b.click()); true`);
    await press("#useSelection");
    await wait(300);
    const draft = await win.webContents.executeJavaScript(`document.getElementById("input").value`);
    if (!draft.includes("mail://inbox/4120") || !draft.includes("Lease agreement 2025.pdf") || draft.includes("Your lease renewal"))
      throw new Error("Missing references or copied private text");
    await press("#navOutputs");
    await until('!!document.querySelector("#libraryBody a[download]")');
    const url = await js('document.querySelector("#libraryBody a[download]").pathname');
    if (url !== "/api/outputs/report%201.csv") throw new Error("Incorrect output download URL");
    await press("#closeLibrary");
    await press("#newTask");
    await until('!!document.querySelector("#starterHint button")');
    await js('document.getElementById("input").value = ""; true');
    const homeSize = win.getContentSize();
    if (!await js('document.querySelector("#computer").getBoundingClientRect().width >= 300 && document.querySelector("#viewScreen").getAttribute("aria-selected") === "true"'))
      throw new Error("New tasks must open with the sandbox beside the conversation");
    win.setContentSize(1120, 760);
    await until('innerWidth === 1120 && document.querySelector("#starterList").children.length === 3');
    await wait(300);
    if (await js('/Bonsai|Qwen|Haiku|Active model|Benchmarks/.test(document.querySelector("#deckBody").innerText)'))
      throw new Error("The everyday workspace should not advertise models or diagnostics");
    if (!await js('[...document.querySelectorAll("#views button:not([hidden]) .ctab-label")].every(label => label.clientWidth > 1) && document.querySelector("#viewBrowserLabel").innerText === "Browser"'))
      throw new Error("Workspace tabs lost their names at normal window width");
    await picture("new-task-light.png");
    nativeTheme.themeSource = "dark";
    await wait(300);
    await picture("new-task-dark.png");
    nativeTheme.themeSource = "light";
    win.setContentSize(760, 520);
    await until('innerWidth === 760 && innerHeight === 520');
    await wait(250);
    if (!await js(`(() => {
      const thread = document.getElementById("thread"), input = document.getElementById("input");
      return thread.scrollWidth <= thread.clientWidth && input.getBoundingClientRect().bottom <= innerHeight &&
        document.getElementById("composer").getBoundingClientRect().bottom <= document.getElementById("starterList").getBoundingClientRect().top &&
        document.getElementById("starterHint").getBoundingClientRect().bottom <= innerHeight &&
        document.getElementById("starterActions").scrollWidth <= document.getElementById("starterActions").clientWidth;
    })()`)) throw new Error("New task controls overlap or overflow");
    await picture("new-task-compact.png");
    win.setContentSize(...homeSize);
    await until('innerWidth === ' + homeSize[0]);
    await press("#starterHint button");
    await wait(350);
    if (!await js('document.getElementById("input").value.includes("sample invoice") && document.body.innerText.includes("sample-invoice.txt")'))
      throw new Error("Invoice sample was not staged");
    await press("#attachments .att-tile");
    await until('!!document.querySelector(".lightbox pre")?.textContent.length');
    await press(".preview-close");
    await until('!document.querySelector(".lightbox") && !!document.querySelector("#attachments .wait.kept")');
    await press("#navRoutines");
    await until('!!document.querySelector(".routine-prompt")');
    await js('[...document.querySelectorAll(".set-chip")].find(b => b.innerText === "Price watch").click(); true');
    if (!await js('document.querySelector(".routine-prompt").value.includes("[target price]") && document.querySelector(".set-row .switch input").checked'))
      throw new Error("Routine template did not load");
    await js('[...document.querySelectorAll(".set-nav")].find(b => b.innerText.includes("Privacy")).click(); true');
    await until('document.body.textContent.includes("Where your data goes")');
    if (shell.browser().shown) throw new Error("Native browser covers Privacy settings");
    await picture("settings-privacy.png");
    await press(".set-close");
    await until('document.querySelector("#filesOnly").getAttribute("aria-pressed") === "true"');
    await js('location.hash = "#c=c2"; true');
    await until('!!document.querySelector("#thread .task-details")');
    if (!await js('!document.querySelector("#input").value && document.querySelector("#attachments").hidden && !document.querySelector("#taskDepth, #quickModelBtn, #quickModelPop") && document.querySelector("#filesOnly").getAttribute("aria-pressed") === "false"'))
      throw new Error("Draft leaked across conversations");
    const history = await js('document.getElementById("thread").innerText');
    if (!history.includes("Partial result") || !history.includes("Finish remaining steps") ||
        !history.includes("OpenAI API") || !history.includes("Check notice period") || history.includes("Done in"))
      throw new Error("Partial replay lost task or destination information: " + history);
    await press(".task-details summary");
    if (!await js('document.querySelector(".task-details").innerText.includes("Output · rent.csv")'))
      throw new Error("Late output missing from task details");
    await js('location.hash = "#c=expired"; true');
    await until('document.querySelector("#thread").innerText.includes("I could only read one proposal") && !!document.querySelector(".recovery-card .edit-retry")');
    await press(".recovery-card .primary");
    await until('document.querySelector(".recovery-card [role=alert]")?.innerText.includes("Missing attachments")');
    await js('document.querySelector("#input").value = "Unsent draft"; true');
    await press(".edit-retry");
    if (!await js('document.querySelector("#input").value === "Unsent draft"')) throw new Error("Lost the current draft");
    await js('document.querySelector("#input").value = ""; true');
    await press(".edit-retry");
    await until('document.querySelector("#input").value === "Compare the two proposals" && document.querySelector("#filesOnly").getAttribute("aria-pressed") === "true" && document.querySelector("#attachments").innerText.includes("estimate.pdf")');
    if (await js('!!document.querySelector(".review-remote")')) throw new Error("Files-only recovery offered a remote retry");
    if (!await js('document.querySelector("#bMenu").hidden && document.querySelector("#notice").hidden && document.querySelector("#send").disabled && !!document.querySelector("#attachments .wait.failed")'))
      throw new Error("Missing warning on restored file or stale notification after switching tasks");
    await wait(350);
    await picture("edit-retry.png");
    await press("#attachments .wait-remove");
    await until('document.querySelector("#attachments").hidden');
    await js('location.hash = "#c=citations"; true');
    await until('document.querySelectorAll(".source-chip").length === 3');
    if (!await js('document.querySelector(".source-list summary")?.innerText === "3 documents read" && !document.querySelector(".source-list").open'))
      throw new Error("Multiple documents should start in a labelled disclosure");
    await press(".source-list summary");
    await until('document.querySelector(".source-chip").clientHeight > 0');
    await until('!document.querySelector("#addressAction").hidden');
    if (!await js('document.querySelector("#shotFallback").hidden && document.querySelector("#viewScreen.on")'))
      throw new Error("Saved pages must never replace the sandbox automatically");
    await press("#addressAction");
    await until('document.querySelector("#shotFallback img")?.naturalWidth > 0 && document.querySelector("#control").hidden');
    await press("#addressAction");
    await until('document.querySelector("#shotFallback").hidden');
    await picture("document-citations.png");
    await press("#viewScreen");
    await until('document.querySelector("#deckTabActivity").getBoundingClientRect().width > 0');
    await press("#deckTabActivity");
    await until('document.querySelector("#deckBody").textContent.includes("Calculating dates")');
    if (!await js('document.querySelector("#deckBody").textContent.includes("6 and 9 months (concurrent)")'))
      throw new Error("Overlapping terms are missing from the activity details");
    const failedStep = "#deckBody .deck-row.err.clickable";
    if (!await js(`document.querySelector("${failedStep} .deck-row-sub")?.textContent === "Step 2 · Control disappeared"`))
      throw new Error("The collapsed activity row must explain which step failed and why");
    await js(`document.querySelector("${failedStep}").focus(); true`);
    await until(`document.activeElement.matches('${failedStep}')`);
    for (const [keyCode, expanded] of [["Enter", true], ["Space", false]]) {
      for (const type of ["keyDown", "keyUp"]) win.webContents.sendInputEvent({type, keyCode});
      await until(`document.activeElement.matches('${failedStep}[aria-expanded="${expanded}"]')
        && document.activeElement.textContent.includes("Already completed") === ${expanded}`);
    }
    await picture("failed-activity.png");
    const labels = await js('Array.from(document.querySelectorAll(".source-chip"), a => a.textContent)');
    if (JSON.stringify(labels) !== JSON.stringify(["Weekend board.pdf", "North/Logs/April.txt", "South/Logs/April.txt"]))
      throw new Error("Indistinguishable source labels: " + JSON.stringify(labels));
    const paths = await js('Array.from(document.querySelectorAll(".answer .file-link"), a => a.dataset.path)');
    if (JSON.stringify(paths) !== JSON.stringify(["/Shared/Station/Weekend board.pdf", "/North/Logs/April.txt"]))
      throw new Error("Document links do not match the records actually read: " + JSON.stringify(paths));
    const openedDocument = await js(`(() => {
      let path = "";
      const record = event => { event.stopImmediatePropagation(); path = event.detail.path; };
      document.addEventListener("open-file", record, {capture: true, once: true});
      document.querySelector(".answer .file-link").click();
      document.removeEventListener("open-file", record, true);
      return path;
    })()`);
    if (openedDocument !== paths[0]) throw new Error("Visible document link and click target disagree");
    if (!await js('document.querySelector(".answer").innerText.includes("April log") && document.querySelector(".answer").innerText.includes("draft") && !!document.querySelector(\'.answer a[href="https://trains.example/info"]\')'))
      throw new Error("Lost a citation label or web link");
    const normalSize = win.getContentSize();
    win.setContentSize(760, 520);
    await js('location.hash = "#c=mixed"; true');
    await until('innerWidth === 760 && document.querySelectorAll(".answer ol li").length === 3');
    if (!await js(`(() => {
      const a = document.querySelector(".answer");
      return a.clientWidth > 0 && a.scrollWidth <= a.clientWidth + 1 &&
        a.querySelectorAll('a[href^="https://"]').length === 2 &&
        a.querySelector('a[href="https://rail.example/timetable"]')?.innerText === "Harbour Express" &&
        a.querySelector(".file-link")?.dataset.path === "/Shared/Travel/Annual pass.pdf" &&
        a.innerText.includes("weather permitting") && !a.querySelector(".recipe-timer");
    })()`)) throw new Error("Compact mixed answer lost a source, a caveat, or the expected layout");
    await picture("mixed-answer-compact.png");
    await js('location.hash = "#c=long"; true');
    await until('document.querySelector(".answer")?.innerText.includes("old station")');
    await wait(350);
    if (!await js(`(() => {
      const a = document.querySelector(".answer"), t = document.querySelector("#thread");
      const style = getComputedStyle(a.querySelector(".say"));
      const top = a.getBoundingClientRect().top - t.getBoundingClientRect().top;
      return a.offsetHeight > t.clientHeight && top >= 0 && top <= 24 && parseFloat(style.fontSize) >= 16 &&
        parseFloat(style.lineHeight) >= 1.5 * parseFloat(style.fontSize) && t.scrollWidth <= t.clientWidth;
    })()`)) throw new Error("Long reply must open at the beginning in a compact window");
    win.setContentSize(...normalSize);
    await until('innerWidth === ' + normalSize[0]);
    await js('location.hash = "#c=recipe"; true');
    await until('document.querySelectorAll(".recipe-timer").length === 2');
    await press(".recipe-timer");
    await until('!!document.querySelector(".active-timer")');
    if (!await js('document.querySelector(".active-timer span").textContent === "Soak"'))
      throw new Error("Active timer should show the duration only once");
    await until('document.querySelector(".recipe-timer").getAttribute("aria-label").startsWith("Pause ")');
    await press(".recipe-timer");
    await until('document.querySelector(".active-timer button").textContent === "Resume"');
    await press(".recipe-timer");
    await until('document.querySelector(".active-timer button").textContent === "Pause"');
    await press(".active-timer button");
    await until('document.querySelector(".active-timer button").textContent === "Resume"');
    await press(".active-timer button");
    await until('document.querySelector(".active-timer button").textContent === "Pause"');
    await until('document.querySelector(".recipe-timer").textContent.includes("19:")');
    await picture("recipe.png");
    await press("ol li:last-child .recipe-timer");
    await until('!!document.querySelector(".active-timer.finished")');
    await press(".active-timer.finished button:last-child");
    await until('document.querySelector("ol li:last-child .recipe-timer").dataset.action === "Start"');
    await press("#thread .art-btn");
    await until('!!document.querySelector(".artifact-view[open]")');
    if (!await js('!window.unsafeArtifact && document.querySelector(".artifact-view pre").textContent.includes("<script>")'))
      throw new Error("Unsafe artifact handling");
    await press(".artifact-view .btn:last-child");
    await js('location.hash = "#c=partial"; true');
    await until('!!document.querySelector(".review-remote")');
    await press(".review-remote");
    await until('document.querySelector("#remoteReview").open && document.activeElement.id === "retryCancel"');
    if (!await js('document.querySelector("#retryWarning").textContent.includes("api.openai.com") && document.querySelector("#retryMessage").value === "Find two train times"'))
      throw new Error("Missing privacy warning or request");
    await picture("remote-review.png");
    const priorSize = win.getContentSize();
    win.setContentSize(760, 520);
    await until('innerWidth === 760 && innerHeight === 520');
    await picture("remote-review-compact.png");
    if (!await js(`(() => {
      const d = document.querySelector("#remoteReview");
      const ids = ["retryHeading", "retryModel", "retryWarning", "retryMessage", "retryCancel", "retrySend"];
      return d.scrollHeight <= d.clientHeight + 1 && d.scrollWidth <= d.clientWidth + 1 &&
        ids.every(id => {
          const r = document.getElementById(id).getBoundingClientRect();
          return r.top >= 0 && r.bottom <= innerHeight && r.height > 0;
        }) && document.activeElement.id === "retryCancel";
    })()`)) throw new Error("Remote review hides consent details or actions at minimum window size");
    win.setContentSize(...priorSize);
    await until('innerWidth === ' + priorSize[0]);
    // Cancel, reopen and edit in a single frame, before the asynchronous
    // close event from the first review can be delivered.
    await js(`document.querySelector("#retryCancel").click();
      document.querySelector(".review-remote").click();
      document.querySelector("#retryMessage").value = "Edited request"; true`);
    await js('new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve(true))))');
    if (submissions.length) throw new Error("A cancelled dialog sent a task");
    if (!await js('document.querySelector("#retryMessage").value === "Edited request"'))
      throw new Error("A previous dialog cleared the new review draft");
    await press("#retrySend");
    await until('document.querySelector("#input").readOnly && document.querySelector("#thread").innerText.includes("OpenAI API")');
    if (submissions.length !== 1 || submissions[0].message !== "Edited request" || submissions[0].retry_target !== "test" ||
        submissions[0].confirm_remote !== true || Object.keys(submissions[0]).length !== 3)
      throw new Error("Unexpected data left the retry dialog");
    ANSWERS["/api/remote"].retry_options = [];
    await js('location.hash = "#c=partial"; true');
    await until('!!document.querySelector(".recovery-card")');
    await wait(250);
    if (await js('!!document.querySelector(".review-remote")')) throw new Error("Offered a model without a saved profile");
    await press(".active-timer button:last-child");
    await until('document.querySelector("#timerBar").hidden');
    await press('.conv-act[aria-label="Rename task"]');
    await until('document.querySelector("#editConversation").open && document.activeElement.id === "editTitle" && !!document.activeElement.value');
    await press("#editCancel");
    await press(".conv-act.danger");
    await until('document.querySelector("#editConversation").open && document.activeElement.id === "editCancel"');
    await press("#editCancel");
    await press("#newTask");
    await until('document.querySelector("#input").value.includes("sample invoice") && !document.querySelector("#attachments").hidden && document.querySelector("#filesOnly").getAttribute("aria-pressed") === "true"');
    // At minimum Mac window size, switching panes must never strand navigation off screen.
    ANSWERS["/api/profiles"] = {profiles: [{id: "test-haiku", kind: "claude", name: "Test Haiku", model: "test"}]};
    ANSWERS["/api/bench"] = {diagnostic_suite: 16,
      diagnostic_tasks: ["basket", "pending", "reconcile", "terms", "flex", "units", "booking", "errands"], diagnostic_target: {host: "api.anthropic.com", model: "test"}, kind: "diagnostics", state: "done",
      summary: {rows: Array.from({length: 6}, (_, i) => ({label: "Setup " + i, signature: String(i), suite: "tier2"}))},
      result: {runs: [{suite: "diagnostics", model: "test", stack: {label: "Test model"}, passed: 7, total: 8, seconds: 123,
        task_suite: 16, runtime: "anthropic", context: 16384, thinking: "off", fixture_date: "2027-01-08", run_id: "original", signature: "diagnostics|test|api.anthropic.com",
        tasks: [...["flex", "units", "reconcile", "terms", "booking", "basket", "errands"].map(name => ({name, passed: true, seconds: 12,
          browser_failures: name === "errands" ? 2 : 0})),
                {name: "pending", passed: false, why: "invented date", seconds: 5, browser_failures: 1}]}]}};
    win.setContentSize(760, 520);
    await until('innerWidth === 760');
    const expanded = id => 'document.getElementById("' + id + '").getAttribute("aria-expanded") === "true"';
    await until('document.querySelector("#computer").getBoundingClientRect().width > 200');
    if (!await js('document.querySelector("#views").scrollWidth <= document.querySelector("#views").clientWidth + 1'))
      throw new Error("Workspace tabs overflow at minimum window size");
    await until('document.querySelector("#shell").classList.contains("no-sidebar")');
    await press("#toggleSidebar");
    await until(expanded("toggleSidebar") + ' && document.querySelector("#sidebar").getBoundingClientRect().width > 150 && document.querySelector("#computer").getBoundingClientRect().width > 200');
    const choose = async label => {
      await press("#modelsLine");
      await until('!!document.querySelector(".set-advanced:not([open])")');
      await press(".set-advanced > summary");
      const query = '[...document.querySelectorAll(".quick-opt")].find(b => b.textContent.includes(' + JSON.stringify(label) + '))';
      await until('!!' + query);
      await js(query + ".click(); true");
    };
    await choose("Test Haiku");
    await until('document.querySelector("#switchReview").open && document.querySelector("#switchWarning").innerText.includes("Anthropic") && document.activeElement.value === "cancel"');
    await press('#switchReview [value="cancel"]');
    await until('!document.querySelector("#switchReview").open && document.activeElement.id === "modelsLine"');
    await choose("Set up Claude");
    await until('!!document.querySelector(".set-sheet input[type=password]") && document.querySelector("#shell").inert');
    await press(".set-close");
    await choose("Benchmarks");
    await until('document.querySelector("#benchLabSection")?.innerText.includes("Multi-step checks") && document.querySelector(".set-board")?.innerText.includes("invented date")');
    if (!await js('document.querySelector(".set-pane-body").scrollWidth <= document.querySelector(".set-pane-body").clientWidth + 1'))
      throw new Error("Benchmarks overflow at minimum window size");
    if (await js('/undefined|NaN/.test(document.querySelector(".set-board").innerText)'))
      throw new Error("Incomplete benchmark scores must have a readable fallback");
    if (!await js(`document.querySelector("#benchLabSection").innerText.includes("8 checks")
        && document.querySelector(".set-board").innerText.includes("Suite 16")
        && !!document.querySelector('[aria-label="Passed Permit dates"]')
        && !!document.querySelector('[aria-label="Passed Group pricing"]')`))
      throw new Error("Missing check count, suite version, permit dates or group pricing result");
    if (!await js(`document.querySelector(".set-bench-recent").innerText.includes("Last full run · 7/8 checks passed")
        && document.querySelector(".set-bench-item").getAttribute("aria-label") === "Failed Missing date"
        && document.querySelector(".set-board .linkish").getAttribute("aria-label").includes("2027-01-08")`))
      throw new Error("Full run, failed check or accessible details are missing");
    if (!await js(`document.querySelector(".set-bench-item.ok[title*='2 browser calls failed']") &&
        document.querySelector(".set-bench-item.fail[title*='1 browser call failed']") &&
        !document.querySelector(".set-board").innerText.includes("0 browser calls failed")`))
      throw new Error("Missing browser action counts for recovered and failed checks");
    await js(`document.querySelector(".set-bench-item.ok[title*='2 browser calls failed']").scrollIntoView({block:"center"}); true`);
    await wait(250);
    await picture("browser-recoveries.png");
    const runChecks = '[...document.querySelectorAll("#benchLabSection button")].find(b=>b.innerText==="Run checks").click(); true';
    await js('window.confirm = msg => { window.reviewedBench = msg; return false; }; true');
    await js(runChecks);
    if (!await js('window.reviewedBench.includes("Run 8 checks") && window.reviewedBench.includes("api.anthropic.com") && window.reviewedBench.includes("charges")') || checksSubmitted.length)
      throw new Error("Missing benchmark disclosure or submitted after cancel");
    await press(".retry-checks");
    if (checksSubmitted.length || !await js('window.reviewedBench.includes("Missing date")'))
      throw new Error("Cancelled benchmark retry started a run");
    await js('window.confirm = msg => { window.reviewedBench = msg; return true; }; true');
    await js('document.querySelector(".retry-checks").scrollIntoView({block:"center"}); document.querySelector(".retry-checks").focus(); true');
    await wait(250);
    await picture("benchmark-retry.png");
    await press(".retry-checks");
    if (!await js('window.reviewedBench.includes("Missing date") && window.reviewedBench.includes("2027-01-08") && window.reviewedBench.includes("api.anthropic.com")'))
      throw new Error("The failed check, original scenario or remote destination is missing");
    await until('document.querySelector(".set-bench-status")?.innerText.includes("1 of 1 check")');
    const results = await js('document.querySelector(".set-board").innerText');
    if (!await js(`document.querySelectorAll('.set-board time[datetime="2027-01-08"]').length === 2 &&
        [...document.querySelectorAll(".set-board time")].every(t => t.getClientRects().length === 1)`))
      throw new Error("A retry lost its scenario date or split the date across lines");
    if (!results.includes("Retry · Unranked · 1/1 passed") || !results.includes("Original · Unranked · 7/8 passed") ||
        (results.match(/1\/1 passed/g) || []).length !== 1 || results.includes("Setup 5"))
      throw new Error("Retry must preserve the separate original result: " + results);
    const trend = await js('document.querySelector(".set-bench-recent").innerText');
    if (!trend.includes("2 of the last 3 full runs passed every check") || !trend.includes("3 scenario dates") ||
        !trend.includes("Retries excluded") || !trend.includes("Failed in the last full run · Missing date"))
      throw new Error("Mixed incompatible attempts or replaced a failure with a retry: " + trend);
    const benchHistory = await js(`[...document.querySelectorAll(".set-bench-recent li")].map(item => item.innerText)`);
    if (benchHistory.length !== 3 || !benchHistory[0].includes("2027-01-08") || !benchHistory[0].includes("7/8") ||
        !benchHistory[1].includes("2027-01-07") || !benchHistory[2].includes("2027-01-06") || !benchHistory[2].includes("8/8"))
      throw new Error("Wrong or missing individual full-run results: " + JSON.stringify(benchHistory));
    if (!await js(`[...document.querySelectorAll(".set-bench-recent li")].every(item => item.scrollWidth <= item.clientWidth)`))
      throw new Error("History overflows the compact settings panel");
    await js('document.querySelector(".set-bench-recent").scrollIntoView({block:"start"}); true');
    await wait(200);
    await picture("benchmark-history.png");
    await js('document.querySelector(".set-board").scrollIntoView({block:"start"}); true');
    await wait(200);
    await picture("benchmark-result.png");
    await js('document.querySelector(".set-board").nextElementSibling.click(); true');
    await until('document.querySelector(".set-board").innerText.includes("Setup 5")');
    if (checksSubmitted.length !== 1 || !checksSubmitted[0].confirm_remote ||
        checksSubmitted[0].target.host !== "api.anthropic.com" || checksSubmitted[0].action !== "diagnostics" || checksSubmitted[0].retry_of !== "original")
      throw new Error("Unexpected benchmark submission");
    await press(".set-close");
    await until('!document.querySelector("#shell").inert && document.activeElement.id === "modelsLine"');
    // Exercise the same task events the live sandbox streams. A background task
    // must not move the current task's pane, even if a tab opens on the Mac.
    await js('location.hash = "#c=work"; true');
    await until('!!document.querySelector(".attached .att-media img")?.naturalWidth');
    await press("#viewBrowser");
    const tiles = await js('Array.from(document.querySelectorAll(".attached button"), b => b.getBoundingClientRect().top)');
    if (tiles.length !== 2 || tiles[0] !== tiles[1]) throw new Error("Small attachments did not fit side by side");
    await until('!!document.querySelector(".produced .att-page")?.naturalWidth');
    await picture("attachment-tiles.png");
    await press(".attached .att-media");
    await until('!!document.querySelector(".lightbox img")?.naturalWidth && document.activeElement.matches(".preview-close")');
    await until('document.querySelector(".preview-info")?.textContent.includes(" × ")');
    await wait(130);
    if (shell.browser().shown) throw new Error("The Mac browser covers a preview");
    await picture("image-preview.png");
    await press('.preview-files [aria-label="Next file"]');
    await until('document.querySelector(".preview-files span")?.textContent === "File 2 of 2" && !!document.querySelector(".preview-copy")');
    for (const type of ["keyDown", "keyUp"]) win.webContents.sendInputEvent({type, keyCode: "Left"});
    await until('document.querySelector(".preview-files span")?.textContent === "File 1 of 2" && !!document.querySelector(".lightbox img")?.naturalWidth');
    await press(".preview-close");
    await until('!document.querySelector(".lightbox")');
    await js('document.querySelector(".attached .att-file").focus(); true');
    await press(".attached .att-file");
    await until('document.querySelector(".lightbox pre")?.textContent.includes("<em>") && !document.querySelector(".lightbox em")');
    await js('Object.defineProperty(navigator.clipboard, "writeText", {configurable: true, value: async value => { window.copiedPreview = value; }}); true');
    await press(".preview-copy");
    await until('window.copiedPreview === "Saturday <em>train</em>" && document.querySelector(".preview-copy").textContent === "Copied"');
    await js('delete navigator.clipboard.writeText; delete window.copiedPreview; true');
    for (const type of ["keyDown", "keyUp"]) win.webContents.sendInputEvent({type, keyCode: "Escape"});
    await until('!document.querySelector(".lightbox") && document.activeElement.matches(".attached .att-file")');
    await press(".produced .att-tile");
    await until('!!document.querySelector(".preview-page")?.naturalWidth');
    await press('.preview-pages [aria-label="Next page"]');
    await until('document.querySelector(".preview-pages span").textContent === "2 / 2" && !!document.querySelector(".preview-page")?.naturalWidth');
    await wait(180);
    await picture("document-preview.png");
    await press(".preview-close");
    await until('!document.querySelector(".lightbox")');
    await press('.produced [aria-label="Preview Long.txt"]');
    await until('document.querySelector(".lightbox pre span")?.textContent.includes("Partial preview")');
    if (await js('!!document.querySelector(".preview-copy")')) throw new Error("Offered to copy a partial file");
    await press(".preview-close");
    await until('!document.querySelector(".lightbox")');
    await press('.produced [aria-label="Preview Guide.wav"]');
    await until('document.querySelector(".preview-info")?.textContent === "0:01"');
    if (!await js('window.testAudio = document.querySelector(".lightbox audio"); testAudio.controls && testAudio.paused'))
      throw new Error("Audio should have playback controls and wait for the owner");
    if (await js('document.querySelector(".lightbox").offsetHeight > 200')) throw new Error("Oversized audio dialog");
    await wait(180);
    await picture("audio-preview.png");
    await press('.preview-files [aria-label="Next file"]');
    await until('!testAudio.hasAttribute("src") && !!document.querySelector(".lightbox pre span")');
    await press('.preview-files [aria-label="Previous file"]');
    await until('document.querySelector(".preview-info")?.textContent === "0:01"');
    await js('window.testAudio = document.querySelector(".lightbox audio"); true');
    await press(".preview-close");
    await until('!document.querySelector(".lightbox") && !testAudio.hasAttribute("src")');
    let stepNo = 100;
    const emitStep = event => eventStream.write("data: " + JSON.stringify({
      conversation: "work", task: "repair", seq: ++stepNo, ts: now(), ...event,
    }) + "\n\n");
    ANSWERS["/api/conversations"].push({conversation: "work", title: "Fare calculation", status: "running", task: "repair", updated: now()});
    emitStep({type: "started", prompt: "Fix the fare calculation and check the result."});
    await until('document.querySelector(".now-what[role=status]") && document.querySelector(".now .wrap-now").hidden');
    emitStep({type: "slowdown", gen_tok_s: 8, swap_used_gb: 2.1});
    await until('document.querySelector(".checkpoint")?.innerText.includes("low on memory")');
    if (await js('/tok\\/s|swap|Take control/.test(document.querySelector(".checkpoint").innerText)'))
      throw new Error("Technical details or irrelevant controls in slow task notice");
    await press(".checkpoint-actions button");
    await until('!document.querySelector(".checkpoint") && document.activeElement.matches(".now .stop")');
    const workflow = [
      {type: "tool", id: "w", name: "write_file", arguments: {path: "fare.py"}},
      {type: "file", op: "created", path: "fare.py", body: "def fare(rides):\n    return 3 * (rides + 1)", lines: 2},
      {type: "tool_done", id: "w", name: "write_file", ok: true},
      {type: "tool", id: "t", name: "run_shell", arguments: {command: "python3 fare.py"}},
      {type: "tool_done", id: "t", name: "run_shell", ok: false, preview: "AssertionError\n[exit code 1; cwd /workspace]"},
      {type: "tool", id: "e", name: "edit_file", arguments: {path: "fare.py"}},
      {type: "file", op: "edited", path: "fare.py", body: "def fare(rides):\n    return 3 * rides", line: 2, lines: 2},
      {type: "tool_done", id: "e", name: "edit_file", ok: true},
      {type: "tool", id: "v", name: "run_shell", arguments: {command: "python3 fare.py"}},
      {type: "tool_done", id: "v", name: "run_shell", ok: true, preview: "Fare check passed\n[exit code 0; cwd /workspace]"},
    ];
    const replay = process.env.CODERUNNER_TEST_SANDBOX_EVENTS;
    for (const event of replay ? JSON.parse(fs.readFileSync(replay, "utf8")) : workflow) {
      emitStep(event);
      if (event.type === "file") {
        await until('!document.querySelector("#codePane").hidden && document.querySelector("#codePath").innerText.includes("fare.py")');
        if (event.op === "edited") {
          await until('document.querySelector("#codeView").innerText.includes("3 * rides")');
          await picture("sandbox-edit.png");
        }
      }
      if (event.type === "tool" && event.name === "run_shell") {
        await until('!document.querySelector("#commandLog").hidden && document.querySelector(".command-row.running") !== null');
        emitStep({conversation: "c1", task: "t1", type: "tool", name: "browser_click", arguments: {}});
        await wait(100);
        if (!await js('document.querySelector("#viewTerminal.working.on") && document.querySelector("#term").hidden'))
          throw new Error("Another task took over the workspace or opened the owner shell");
      }
      if (event.type === "tool_done" && event.name === "run_shell" && !event.ok)
        await until('document.querySelector(".command-row.err")?.innerText.includes("AssertionError")');
    }
    await until('document.querySelector("#commandLog").innerText.includes("Fare check passed")');
    await picture("sandbox-test.png");
    emitStep({type: "tool", id: "b", name: "browser_open", arguments: {url: "https://example.org"}});
    await until('!!document.querySelector("#viewScreen.on, #viewBrowser.on")');
    await press("#viewCode");
    shell.browser().onFront();
    emitStep({type: "tool_done", id: "b", name: "browser_open", ok: true});
    await until('document.querySelector(".now-what")?.textContent.includes("Reviewing the page") && !document.querySelector(".now .wrap-now").hidden');
    emitStep({type: "slowdown", gen_tok_s: 5, swap_used_gb: 0});
    await wait(150);
    if (await js('!!document.querySelector(".checkpoint") || document.querySelector(".now").scrollWidth > document.querySelector(".now").clientWidth'))
      throw new Error("Dismissed notice returned or status row overflows");
    if (!await js('new Set([...document.querySelectorAll(".now .stop")].map(b => b.getBoundingClientRect().top)).size === 1'))
      throw new Error("Slow task controls split across lines");
    // Optional real wait between simulated events. Keep useful controls,
    // the user's pane selection and a live clock during a long generation.
    if (process.env.CODERUNNER_TEST_SLOW_REPLY) {
      const before = await js('document.querySelector(".now-time").textContent');
      await wait(10000); // 150 output tokens at 15 tokens per second
      if (before === await js('document.querySelector(".now-time").textContent') ||
          !await js('document.querySelector("#viewCode.on") && document.querySelectorAll(".now button:enabled:not([hidden])").length === 2'))
        throw new Error("A delayed reply stalled the clock or disrupted user controls");
    }
    await picture("slow-progress.png");
    emitStep({type: "tool", id: "r", name: "run_shell", arguments: {command: "python -m unittest"}});
    await until('document.querySelector(".now-what")?.innerText.includes("Running tests")');
    if (!await js('!!document.querySelector("#viewCode.on")')) throw new Error("Lost manually selected tab");
    await until('!document.querySelector("#followTask").hidden');
    await press("#followTask");
    await until('document.querySelector("#viewTerminal.on") && document.querySelector("#followTask").hidden');
    emitStep({type: "tool_done", id: "r", name: "run_shell", ok: true, preview: "OK"});
    emitStep({type: "tool", id: "prepare", name: "run_python", arguments: {code: "import csv\nrows = []"}});
    await until('document.querySelector(".now-what")?.innerText.includes("Working in the sandbox")');
    await until('document.querySelector("#commandLog")?.innerText.includes("rows = []")');
    emitStep({type: "tool_done", id: "prepare", name: "run_python", ok: true, preview: "saved"});
    emitStep({type: "tool", id: "inspect", name: "check_file", arguments: {name: "preview.pdf"}});
    await until('document.querySelector(".now-what")?.innerText.includes("Checking preview.pdf")');
    emitStep({type: "tool_done", id: "inspect", name: "check_file", ok: true,
      preview: '<untrusted source="check_file">\nFile needs review. Blank page\n</untrusted>'});
    await until('document.querySelector(".now-what")?.innerText.includes("Checking what needs fixing")');
    await until('document.querySelector(".deck-row.review")?.textContent.includes("Needs review")');
    if (await js('document.querySelector(".deck-row.review").textContent.includes("✓")'))
      throw new Error("Output with a warning has a success checkmark");
    emitStep({type: "tool", id: "fix", name: "run_python", arguments: {code: "rows = [1]"}});
    await until('document.querySelector(".now-what")?.innerText.includes("Trying again in the sandbox")');
    await picture("file-retry.png");
    emitStep({type: "tool_done", id: "fix", name: "run_python", ok: true, preview: "done"});
    ANSWERS["/api/conversations"].pop();
    emitStep({type: "done", reply: "The fare check passed."});
    await until('!document.querySelector(".now-what")');
    // A provider switch can happen while a conversation is open. The next new
    // task must disclose the new destination even if the start view was detached.
    await js('location.hash = "#c=mixed"; true');
    await until('!document.querySelector("#empty") && document.querySelectorAll(".answer ol li").length === 3');
    ANSWERS["/api/status"].remote = {provider: "anthropic", model: "sample-model"};
    eventStream.end();
    await until('document.querySelector("#dataDestination").innerText.includes("Anthropic")');
    await press("#newTask");
    await until('document.querySelector("#empty p.away")?.innerText.includes("Anthropic")');
    if (!await js(`document.querySelector("#filesOnly").getAttribute("aria-pressed") === "true" &&
        document.querySelector("#send").disabled && !document.querySelector("#fileModeNote").hidden &&
        document.querySelector("#input").value.includes("sample invoice") &&
        !document.querySelector("#empty").innerText.includes("Replies are generated on")`))
      throw new Error("Provider change lost a local-only draft or left it sendable");
    await js('document.querySelector("#composer").requestSubmit(); true');
    await until('document.activeElement.id === "dataDestination" && document.querySelector("#fileModeNote").innerText.includes("local processing")');
    if (submissions.length !== 1) throw new Error("Submitted a protected local draft after a remote switch");
    await picture("new-task-remote.png");
    if (!await js(`(() => {
      const input = document.getElementById("input"), draft = input.value;
      input.value = draft.repeat(45);
      input.dispatchEvent(new Event("input"));
      const fits = document.getElementById("send").getBoundingClientRect().bottom <= innerHeight &&
        document.getElementById("fileModeNote").getBoundingClientRect().top >= 0 &&
        document.getElementById("starterActions").offsetHeight === 0;
      input.value = draft;
      input.dispatchEvent(new Event("input"));
      return fits;
    })()`)) throw new Error("A long protected draft hid the privacy warning or submit controls");
    delete ANSWERS["/api/status"].remote;
    eventStream.end();
    await until('!document.querySelector("#send").disabled && !document.querySelector("#empty p.away")');
    if (!await js('document.querySelector("#input").value.includes("sample invoice") && document.querySelector("#starterList").offsetHeight > 0'))
      throw new Error("Local model did not restore the draft and shortcuts");
    // The daemon switched after the most recent status poll. A cancelled task stays editable.
    await press("#filesOnly");
    await js(`window.warnings = []; window.confirm = text => { window.warnings.push(text); return false; };
      document.querySelector("#input").value = "Sample itinerary";
      document.querySelector("#composer").requestSubmit(); true`);
    await until('window.warnings.length === 1 && !document.querySelector("#send").disabled');
    if (submissions.length !== 1 || !await js('window.warnings[0].includes("model.example.org") && window.warnings[0].includes("recognized text") && document.querySelector("#input").value === "Sample itinerary"'))
      throw new Error("Cancelled remote review submitted a task, lost a draft or omitted the recipient");
    await js('window.confirm = text => { window.warnings.push(text); return true; }; document.querySelector("#composer").requestSubmit(); true');
    await until('window.warnings.length === 2 && !document.querySelector("#input").value');
    if (submissions.length !== 2 || submissions[1].remote_review !== "sample-review" || submissions[1].confirm_remote !== true)
      throw new Error("Remote review did not send exactly one confirmed request");
    step("partial and interrupted checks");
    const checks = ["question", "spreadsheet", "website"].map(name => ({name, what: name, long: false}));
    const report = {date: new Date().toISOString(), model: "bonsai-2-9b", ok: true,
                    tasks: checks.map(t => ({...t, state: "passed", state_final: "passed"}))};
    ANSWERS["/api/check"] = {state: "done", suite: "check", names: checks, result: report};
    const expectCheck = async heading => {
      win.webContents.send("test-this-mac");
      await until(`document.querySelector(".checkup h1")?.innerText === ${JSON.stringify(heading)}`);
    };
    await expectCheck("3 of 3 checks passed");
    report.tasks[1].state = "skipped";
    report.tasks[1].why = "Sandbox unavailable";
    report.tasks[2].state_final = "failed";
    report.tasks[2].why_final = "Could not finish";
    await expectCheck("1 of 3 checks passed");
    if (!await js('document.querySelector(".check-row.failed")?.innerText.includes("Could not finish")'))
      throw new Error("A failed final result kept its passing mark");
    report.error = "Test interrupted";
    await expectCheck("Test interrupted");
    console.log(JSON.stringify({placed, covered, menu, bounds: shell.browser().bounds, ask: text, files, opened, cleared,
                                tabs: await win.webContents.executeJavaScript(`document.getElementById("bTabs").innerText`)}));
    await finish();
  });
});
