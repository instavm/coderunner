// CodeRunner app: tasks run in the background on the daemon; this page shows what each one does as it happens,
// and the sandbox computer's screen, which the owner can watch or take over.
import RFB from "./novnc/core/rfb.js";
import {el, richText, inline, fileLink, markdown, answer as answered, itemCards, setHost, onMac, thisMachine, yourMachine, hostBrowser} from "./render.js";
import {enhanceAnswer, watchTimers} from "./rich.js";
import {destination, reviewRemote} from "./destination.js";
import {createSettings} from "./settings.js";
import {fileURL, previewFile} from "./preview.js";
import {createLibrary} from "./library.js";

const $ = (id) => document.getElementById(id);
// In the desktop app on a Mac the window's own buttons sit over the page's top-left corner.
if (window.coderunnerShell && /Mac/i.test(navigator.platform || "")) document.documentElement.classList.add("mac-shell");
watchTimers();
const HEADERS = {"Content-Type": "application/json", "X-CodeRunner": "1"};

// The daemon restarts now and then (a setting changed, the Mac slept, it was stopped). While it does not
// answer the app keeps what is on screen, says one calm thing, tries again quietly and picks everything up
// by itself when it is back. No request's own error text is ever shown for this.
const link = {down: false, since: 0, timer: null, wait: 1000, asked: false};

class Offline extends Error {
  constructor() { super(""); this.offline = true; }
}

async function api(path, options = {}) {
  let response;
  try { response = await fetch(path, {credentials: "same-origin", headers: HEADERS, ...options}); }
  catch (err) {
    if (options.signal?.aborted) throw err;
    setOffline(true); throw new Offline();
  }
  if (response.status >= 502 && response.status <= 504) { setOffline(true); throw new Offline(); }
  setOffline(false);
  const data = await response.json().catch(() => ({}));
  options.signal?.throwIfAborted();
  const reviewed = reviewRemote(path, options, response, data);
  if (reviewed) return api(path, reviewed);
  if (!response.ok) {
    const err = new Error(data.error || "That did not work. Try again.");
    err.status = response.status;
    if (Array.isArray(data.missing_attachments)) err.missingAttachments = data.missing_attachments;
    throw err;
  }
  return data;
}

function setOffline(down) {
  if (down === link.down) return;
  link.down = down;
  clearTimeout(link.timer);
  if (down) {
    link.since = Date.now(); link.wait = 1000; link.asked = false;
    $("offlineText").textContent = "Reconnecting…";
    document.querySelector("#offline button")?.remove();
    $("offline").hidden = false;
    document.body.classList.add("is-offline");
    link.timer = setTimeout(probe, link.wait);
    return;
  }
  $("offline").hidden = true;
  document.body.classList.remove("is-offline");
  recover();
}

async function probe() {
  let up = false;
  try { up = (await fetch("/health", {cache: "no-store"})).ok; } catch { /* still away */ }
  if (up) { setOffline(false); return; }
  link.wait = Math.min(link.wait * 1.6, 8000);
  // Gone for a while: in the desktop app, where the assistant can be started from here, say so and offer it.
  if (Date.now() - link.since > 12000 && window.coderunnerShell?.startAssistant && !link.asked) {
    link.asked = true;
    $("offlineText").textContent = "The assistant is not running.";
    const start = el("button", "linkish", "Start it");
    start.type = "button";
    start.onclick = () => { start.remove(); $("offlineText").textContent = "Starting…"; window.coderunnerShell.startAssistant(); };
    $("offline").appendChild(start);
  }
  link.timer = setTimeout(probe, link.wait);
}

// Back: the models, the task list, the thread on screen (a task may have ended meanwhile) and the screen.
function recover() {
  if (!link.since) return;
  link.since = 0;
  if (state.setup) { checkSetup(); return; }
  loadModels();
  pollApprovals();
  if (state.conversation && state.conversation !== "check") openConversation(state.conversation, $("title").textContent, true);
  else loadConversations();
  if (!rfb) connectScreen();
}

// Something the owner should know that is not part of a task: said above the task box, in the app's own
// style, and gone by itself.
let noticeTimer = null;
function notice(text) {
  if (!text) return;                  // an Offline error: the reconnecting line already says it
  const box = $("notice");
  box.textContent = text;
  box.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { box.hidden = true; }, 7000);
}

// A note the daemon keeps for a day ("Tidied the assistant's computer"): said once, not on every look.
const NOTE_KEY = "coderunner.note";
function noteOnce(note) {
  let seen = "";
  try { seen = localStorage.getItem(NOTE_KEY) || ""; } catch { /* said, and maybe again */ }
  if (seen === String(note.at)) return;
  try { localStorage.setItem(NOTE_KEY, String(note.at)); } catch { /* not remembered */ }
  notice(note.text);
}

// Tool results wrap page content in <untrusted> tags for the model; the owner sees the words only.
const plain = (s) => String(s ?? "").replace(/<\/?untrusted[^>]*>/g, "").trim();
const trunc = (s, n) => { s = String(s ?? ""); return s.length > n ? s.slice(0, n - 1) + "…" : s; };
const host = (u) => { try { return new URL(u).host.replace(/^www\./, ""); } catch { return trunc(u, 60); } };
const base = (p) => String(p ?? "").split("/").pop();
const clock = (seconds) => {
  seconds = Math.max(0, Math.round(seconds));
  const m = Math.floor(seconds / 60), s = seconds % 60;
  return m ? `${m}:${String(s).padStart(2, "0")}` : `${s}s`;
};
function args(raw) {
  if (raw && typeof raw === "object") return raw;
  try { return JSON.parse(raw || "{}"); } catch { return {}; }
}

function codeSummaryLine(code) {
  const lines = String(code || "").split("\n").map((l) => l.trim()).filter(Boolean);
  // Skip boilerplate imports/shebangs so Python/shell rows show what the script actually does.
  const comment = lines.find((l) => l.startsWith("#") && !l.startsWith("#!") && l.length > 3);
  if (comment) return trunc(comment.replace(/^#+\s*/, ""), 68);
  const url = /https?:\/\/([^\s"'`]+)/.exec(String(code || ""));
  if (url) return `Fetching ${trunc(url[1].replace(/^www\./, ""), 52)}`;
  const body = lines.find((l) => !/^(?:import\s|from\s+\S+\s+import\b|set\s+-|export\s+|cd\s+)/.test(l));
  return trunc(body || lines[0] || "", 68);
}

function toolSurface(name) {
  if (name === "run_python" || name === "run_shell" || name === "shell_job") return "terminal";
  if (name === "write_file" || name === "edit_file") return "code";
  if (String(name || "").startsWith("browser_") || name === "web_read") return "screen";
  if (["files_search", "files_copy", "check_file"].includes(name) || String(name || "").startsWith("file_")) return "files";
  if (String(name || "").startsWith("memory_") || name === "profile_update") return "memory";
  return "";
}

function toolBadge(name) {
  if (name === "calendar_term") return {label: "Dates", cls: ""};
  if (name === "run_python") return {label: "Python", cls: "terminal"};
  if (name === "run_shell" || name === "shell_job") return {label: "Terminal", cls: "terminal"};
  if (name === "write_file" || name === "edit_file") return {label: "Code", cls: "terminal"};
  if (name === "web_read") return {label: "Reader", cls: ""};
  if (String(name || "").startsWith("browser_")) return {label: "Browser", cls: ""};
  if (["files_search", "files_copy", "check_file"].includes(name) || String(name || "").startsWith("file_")) return {label: "Files", cls: ""};
  if (String(name || "").startsWith("memory_") || name === "profile_update") return {label: "Profile", cls: ""};
  return null;
}

function describeTool(name, raw) {
  const a = args(raw);
  const said = typeof a.say === "string" && a.say.trim() ? trunc(a.say.trim(), 72) : "";
  switch (name) {
    case "browser_open": case "browser_navigate": return `Opening ${host(a.url)}`;
    case "write_file": return `Writing ${trunc(String(a.path || "a file").split("/").pop(), 60)}`;
    case "edit_file": return `Editing ${trunc(String(a.path || "a file").split("/").pop(), 60)}`;
    case "browser_search": return `Searching the web for “${String(a.query || "").slice(0, 60)}”`;
    case "browser_snapshot": return said || "Reading the page";
    case "browser_list": return said || "Reading the results on the page";
    case "browser_click": return said || "Working on the page";
    case "browser_type": return a.text ? `Typing “${trunc(a.text, 40)}”` : (said || "Typing");
    case "browser_batch": return said || "Filling in the page";
    case "browser_find": return `Looking for “${trunc(a.text || a.query, 40)}” on the page`;
    case "browser_select": return `Choosing “${trunc(a.option, 40)}”`;
    case "browser_press": return said || "Working on the page";
    case "browser_scroll": return said || "Reading further down the page";
    case "browser_back": return "Going back";
    case "browser_tabs": return "Looking at the open pages";
    case "browser_screenshot": return "Looking at the screen";
    case "browser_handoff": return "Asking you to take over";
    case "browser_task": return `Working in the browser: ${trunc(a.goal || a.task || "", 90)}`;
    case "web_read": {
      const urls = Array.isArray(a.urls) ? a.urls : (a.url ? [a.url] : []);
      return said || (urls.length > 1 ? `Reading ${urls.length} pages in parallel` : urls[0] ? `Reading ${host(urls[0])}` : "Reading web pages");
    }
    case "profile_update": return "Updating your profile";
    case "run_shell": {
      if (said) return said;
      const cmd = String(a.command || "").trim();
      if (/\b(pytest|unittest|vitest|jest)\b|\b(?:npm|cargo|go|swift|yarn|pnpm|make)\s+(?:run\s+)?test\b/.test(cmd)) return "Running tests";
      if (/\b(?:npm run|cargo|swift|yarn|pnpm|go) build\b/.test(cmd)) return "Building the project";
      return "Running a command";
    }
    case "shell_job": return said || "Checking terminal job";
    case "run_python": return said || "Working in the sandbox";
    case "check_file": return `Checking ${trunc(base(a.name) || "the output file", 58)}`;
    case "files_search": return `Searching your files for “${trunc(a.query, 50)}”`;
    case "calendar_term": return "Calculating dates";
    case "files_copy": return a.text_only ? "Recognizing text on this device" : "Preparing files in the sandbox";
    case "file_read": return `Reading ${base(a.path)}`;
    case "file_view": return `Looking at ${base(a.path)}`;
    case "file_listen": return `Listening to ${base(a.path)}`;
    case "memory_search": return "Checking what I remember";
    case "memory_save": return "Remembering this";
    case "plan_update": return "Updating the plan";
    case "tell_owner": return "Working";
    case "schedule_create": return "Setting up the routine";
    case "schedule_update": return "Changing the routine";
    case "schedule_delete": return "Removing the routine";
    case "schedule_list": return "Looking at your routines";
    case "send_message": return "Sending a message";
    default: return said || "Working";
  }
}

// What was clicked or typed into, as it reads on the page: without the kind of control or the page's own text.
const plainLabel = (label) => trunc(String(label || "").replace(/^(button|link|option|textbox|searchbox|combobox|checkbox|radio|tab|menuitem|switch|listitem|heading)\s+/i, "")
  .replace(/\s*\(page text .*$/i, "").replace(/^"(.*)"$/, "$1").replace(/"\s*->.*$/, "").replace(/^"|"$/g, ""), 60);

function describeActivity(e) {
  const ok = e.ok !== false;
  switch (e.event) {
    case "browser.started": return "Started the computer's browser";
    case "browser.open": case "browser.navigate": return ok ? `Opened ${host(e.url || e.page)}` : null;
    case "browser.click": return e.label ? `Chose “${plainLabel(e.label)}”` : "Working on the page";
    case "browser.type": return e.label ? `Filling in “${plainLabel(e.label)}”` : "Filling in the page";
    case "browser.select": return `Chose “${trunc(e.option, 60)}”`;
    case "browser.press": return "Working on the page";
    case "browser.click_at": return "Working on the page";
    case "browser.type_focused": return "Filling in the page";
    case "browser.scroll": case "browser.wheel": return "Reading further down the page";
    case "driver.start": return "Working through the page";
    case "driver.finish": return "Reading what came of it";
    default: return null;
  }
}

// ---- state ------------------------------------------------------------------

const state = {
  conversation: null,           // "app:…" or null for a new task
  views: new Map(),             // task id -> TaskView (current conversation only)
  approvals: new Map(),         // approval id -> {conversation, view}
  pending: new Set(),           // approval ids still waiting
  running: new Map(),           // task id -> {conversation, label}
  loading: null,                // {id, events}: the thread being read, and its live events held meanwhile
  lastSeq: 0,
  developer: false,             // developer mode (the desktop app's Help menu): the thread's "Export trace"
  deckTab: "activity",          // activity | pages | files (below the top-pinned VNC screen)
  deckPlanOpen: false,
  status: null,                 // latest /api/status snapshot for the idle companion deck
};

// ---- a task in the thread ----------------------------------------------------

// A task reads as a conversation: the request, one line for what it is doing now, its plan ticking off, and the
// answer. The calls it makes (which tool, with what arguments) are not shown; they are in the audit trail for
// whoever wants them. Nor are pictures of the pages it works ("shot" events): the live screen is beside the
// thread, and a stack of booking.com pages buried the request and the answer.
// Scrolling eases only for those who have not asked their computer for less motion.
const gently = () => matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";

// What went wrong in plain words: a program's own message after it (an exit code, a trace) is left to Details.
function plainError(text) {
  const [first, ...rest] = String(text || "").split(/:\s+/);
  return rest.length && /exit|code \d|errno|traceback|exception|http|refused|timed out|\.py\b|server/i.test(rest.join(": "))
    ? first.replace(/[.\s]*$/, ".") : String(text || "");
}

const picture = (name) => `/api/shots/${encodeURIComponent(name)}`;

// Use the shortest distinct folder suffix for duplicate names. Internal
// upload directories are opaque, so distinguish those by reading order.
function sourceLabel(source, sources) {
  const {path, label, upload} = source;
  const matches = sources.filter(s => s.label === label);
  if (matches.length === 1) return label;
  if (!upload && path.startsWith("/")) {
    const parts = path.split("/");
    for (let i = parts.length - 2; i > 0; --i) {
      const suffix = parts.slice(i).join("/");
      if (!matches.some(s => s !== source && s.path.endsWith("/" + suffix))) return suffix;
    }
    return path;
  }
  return label + " (" + (matches.indexOf(source) + 1) + ")";
}

class TaskView {
  constructor(task) {
    this.id = task.id;
    this.started = task.created || Date.now() / 1000;
    this.finished = task.finished || null;
    this.status = task.status || "running";
    this.seq = 0;
    this.steps = 0;
    this.access = new Set();
    this.sources = new Map();
    this.feed = [];               // step-by-step entries for the Workspace Companion Deck
    this.toolById = new Map();
    this.pages = new Map();       // normalized url -> {url, host, path, title, status, visits}
    this.planSteps = [];
    this.root = el("article", "task");
    this.prompt = task.prompt || "";
    this.bubble = el("div", "bubble-user", task.prompt);
    this.bubble.hidden = !task.prompt;          // files alone, with no words
    this.root.appendChild(this.bubble);
    this.flow = el("div", "flow");
    this.root.appendChild(this.flow);
    this.now = null;              // the line that says what is happening
    this.plan = null;             // the plan, kept in one place and updated
    $("thread").appendChild(this.root);
    const queued = this.status === "queued";            // waiting for a place: other tasks are running
    if (queued) this.status = "running";
    if (this.status === "running") this.setNow(queued ? "Waiting its turn" : "Thinking");
  }

  // Something to read, placed above the line that says what is happening now.
  say(node) {
    if (this.now) this.flow.insertBefore(node, this.now.row); else this.flow.appendChild(node);
    return node;
  }

  setNow(text) {
    if (this.status !== "running" || !text) return;
    if (!this.now) {
      const row = el("div", "now"), stop = el("button", "stop", "Stop");
      const what = el("span", "now-what"), time = el("span", "now-time");
      const wrap = el("button", "stop wrap-now", "Answer now");
      what.setAttribute("role", "status");
      what.setAttribute("aria-atomic", "true");
      wrap.hidden = true;
      wrap.title = "Finish with the findings so far";
      wrap.onclick = () => this.requestWrap();
      stop.onclick = async () => {
        stop.disabled = true;
        try { await api(`/api/tasks/${this.id}/cancel`, {method: "POST", body: "{}"}); }
        catch (err) { stop.disabled = false; notice(err.message || "Couldn’t stop the task."); }
      };
      const actions = el("div", "now-actions");
      actions.append(wrap, stop);
      row.append(el("span", "now-dot"), what, time, actions);
      this.flow.appendChild(row);
      this.now = {row, what, time, wrap};
    }
    this.now.what.textContent = text.replace(/…$/, "") + "…";
    setNow(text);
  }

  showPlan(steps) {
    if (!Array.isArray(steps) || !steps.length) return;
    this.planSteps = steps.map((item) => ({
      step: item.step || item.content || "",
      status: item.status === "done" ? "done" : ["doing", "in_progress", "active"].includes(item.status) ? "doing" : "todo",
    }));
    if (!this.plan) this.plan = this.say(el("div", "plan"));
    this.plan.replaceChildren();
    for (const item of this.planSteps) {
      const row = el("div", "plan-step " + item.status);
      row.append(el("span", "plan-mark", item.status === "done" ? "✓" : item.status === "doing" ? "•" : ""), el("span", "", item.step));
      this.plan.appendChild(row);
    }
    scheduleDeck();
  }

  recordPage(rawUrl, title = "", status = "ok", fromPreview = false, countVisit = false) {
    if (!rawUrl || !/^https?:\/\//i.test(rawUrl)) return;
    let parsed;
    try { parsed = new URL(rawUrl); } catch { return; }
    const h = parsed.hostname.replace(/^www\./, "");
    if (/^(?:www\.)?(?:bing\.com|duckduckgo\.com|html\.duckduckgo\.com|google\.com)$/i.test(h) && /\/search|\/html/i.test(parsed.pathname)) return;
    const key = `${parsed.origin}${parsed.pathname.replace(/\/$/, "")}${parsed.search}`.slice(0, 260);
    // Avoid recording a mid-word truncated URL from a 300-char tool preview if the full URL is already known.
    if (fromPreview) {
      for (const [existingKey, existing] of this.pages) {
        if (existingKey.startsWith(key) && existingKey.length > key.length) {
          if (title && !existing.title) existing.title = title;
          if (status !== "ok") existing.status = status;
          return;
        }
      }
    }
    const prev = this.pages.get(key);
    if (prev) {
      if (countVisit) prev.visits += 1;
      if (title && !prev.title) prev.title = title;
      if (status !== "ok") prev.status = status;
    } else {
      const pathPart = (parsed.pathname === "/" ? "" : parsed.pathname) + (parsed.search ? parsed.search.slice(0, 40) : "");
      this.pages.set(key, {url: rawUrl, host: h, path: pathPart || "/", title: title || "", status, visits: 1});
    }
  }

  // A run of a routine: its request reads as the routine's name, the task it was given in full on hover.
  showRoutineRun(routine) {
    this.bubble.classList.add("routine-run");
    this.bubble.title = this.prompt;
    this.bubble.replaceChildren(icon(CLOCK), el("span", "", routine.name || "Routine"));
    this.bubble.hidden = false;
  }

  // What the owner attached, above their words: pictures and videos as themselves, anything else by name.
  showAttached(files) {
    if (!Array.isArray(files) || !files.length || this.attached) return;
    this.attached = el("div", "attached");
    this.threadFiles = [...(this.threadFiles || []), ...files.map((f) => ({...f, url: `/api/uploads/${encodeURIComponent(f.id)}`, role: "Attached", kind: f.kind || "file"}))];
    for (const file of files) this.attached.appendChild(attachedFile(file, files));
    this.root.insertBefore(this.attached, this.bubble);
    refreshThreadFiles();
    scheduleDeck();
  }

  // What the task made (a chart, a sheet, a document its code wrote), under its answer.
  showProduced(files) {
    if (!Array.isArray(files) || !files.length || this.produced) return;
    this.produced = el("div", "produced");
    this.threadFiles = [...(this.threadFiles || []), ...files.map((f) => ({...f, url: `/api/outputs/${encodeURIComponent(f.name)}`, role: "Output", kind: f.kind || "file"}))];
    const details = this.flow.querySelector(".task-details");
    for (const file of files) {
      this.produced.appendChild(attachedFile(file, files));
      if (details) details.insertBefore(el("div", "", "Output · " + file.name), details.lastChild);
    }
    this.flow.insertBefore(this.produced, this.flow.querySelector(".took-row, .took"));
    refreshThreadFiles();
    scheduleDeck();
  }

  hasFindings() {
    if (!this.now || this.canWrap) return;
    this.canWrap = true;
    this.now.wrap.hidden = false;
    scheduleDeck();
  }

  async requestWrap() {
    if (this.wrapping) return;
    this.wrapping = true;
    const refresh = () => {
      for (const button of this.root.querySelectorAll(".wrap-now")) {
        button.disabled = this.wrapping;
        button.textContent = this.wrapping ? "Wrapping…" : "Answer now";
      }
      scheduleDeck();
    };
    refresh();
    try {
      const result = await api(`/api/tasks/${this.id}/wrap`, {method: "POST", body: "{}"});
      if (!result.wrapping) throw new Error("This task can’t wrap up right now.");
    } catch (err) {
      this.wrapping = false;
      refresh();
      notice(err.message || "Couldn’t request an answer. Try again.");
    }
  }

  showCheckpoint(reason) {
    // Non-blocking progress notice: the task keeps running in the background without pausing.
    if (this.checkpoint || this.checkpointDismissed || this.status !== "running") return;
    const card = el("div", "checkpoint");
    const lead = el("div", "checkpoint-lead");
    lead.append(el("span", "now-dot"), el("span", "", reason || "Still working in the background."));
    const actions = el("div", "checkpoint-actions");
    lead.setAttribute("role", "status");
    const keepBtn = el("button", "linkish small", "Dismiss");
    keepBtn.type = "button";
    keepBtn.title = "Hide this notice — the task keeps running in the background";
    keepBtn.onclick = () => {
      card.remove();
      this.checkpointDismissed = true;
      this.now?.row.querySelector("button:not([hidden]):enabled")?.focus();
    };
    actions.append(keepBtn);
    card.append(lead, actions);
    this.checkpoint = this.say(card);
  }

  apply(e) {
    if (e.seq && e.seq <= this.seq) return;
    if (e.seq) this.seq = e.seq;
    switch (e.type) {
      case "started":
        this.originalFiles = (e.attachments || []).filter(f => f.id);
        this.showAttached(e.attachments);
        if (e.routine) this.showRoutineRun(e.routine);
        this.depth = e.depth;
        this.filesOnly = Boolean(e.files_only);
        this.oneOff = Boolean(e.remote && e.destination);
        this.destination = e.destination ? destination({remote: e.destination}).label : e.remote;
        if (e.remote || e.destination) {
          const label = e.destination ? this.destination : "Claude · " + e.remote;
          this.root.insertBefore(el("div", "on-claude muted small", `Model requests sent to ${label}`), this.flow);
        }
        break;
      // What it says as it works is the line saying what it is doing now, not a message: the owner reads the
      // question, the plan and the answer, not every page it opened on the way.
      case "note": this.setNow(trunc(String(e.text || "").split(/(?<=[.!?])\s/)[0], 90)); break;
      case "shot":
        if (e.name) this.lastShot = {name: e.name, url: e.url || ""};
        if (e.url) { this.recordPage(e.url); scheduleDeck(); }
        break;
      case "slowdown":
        this.showCheckpoint(e.swap_used_gb >= 1.5
          ? "Your Mac is low on memory. You can switch chats while I keep working."
          : "This is taking longer than usual. You can switch chats while I keep working.");
        break;
      case "items":
        if (e.items?.length) this.hasFindings(); // shown as they come; the answer places them with its words
        this.shown = [...(this.shown || []), ...(e.items || [])];
        this.items?.remove();
        this.items = this.say(itemCards(this.shown, picture));
        break;
      case "plan": this.showPlan(e.steps); break;
      case "document_read":
        this.hasFindings();
        this.sources.set(e.path, e);
        break;
      case "file": case "files_changed": codeSaw(e, state.running.has(this.id), this.id); break;
      case "routine": this.say(routineLine(e)); break;
      case "tool": {
        if (e.name === "load_tools") { this.setNow("Preparing the next step"); break; }
        if (e.name === "plan_update" || e.name === "tell_owner" || e.name === "show_items") break;
        this.steps += 1;
        const last = this.feed.at(-1);
        const retrying = e.name === "run_python" && !args(e.arguments).say &&
          (last?.state === "review" || (last?.state === "err" && ["run_python", "check_file"].includes(last.name)));
        const label = retrying ? "Trying again in the sandbox" : describeTool(e.name, e.arguments);
        const surf = toolSurface(e.name);
        const live = this.status === "running" && state.running.has(this.id);
        if (live) state.running.get(this.id).surface = surf || "thinking";
        this.setNow(label);
        const a = args(e.arguments);
        if (surf === "files" && e.name !== "check_file") {
          if (e.name === "files_copy") this.access.add(a.text_only ? "Local text extraction requested" : "Sandbox file copy requested");
          else this.access.add(e.name === "files_search" ? "Searched the local index" : "File requested · " + (a.path || e.name));
        }
        if (e.name === "web_read" && Array.isArray(a.urls))
          for (const url of a.urls) { const site = hostOf(url); if (site) this.access.add("Reader request · " + site); }
        if (a.url && (e.name === "browser_open" || e.name === "browser_navigate")) this.recordPage(a.url, "", "ok", false, true);
        const entry = {
          id: e.id || `step-${this.steps}`,
          name: e.name,
          title: label,
          sub: toolDetail(e.name, a, label),
          badge: toolBadge(e.name),
          preview: "",
          state: "running",
          ts: e.ts || Date.now() / 1000,
          duration: null,
          step: this.steps,
        };
        this.feed.push(entry);
        if (e.id) this.toolById.set(e.id, entry);
        if (surf === "terminal") commandStep(entry, this.id);
        if (live) followTo(e.name, this.id);
        scheduleDeck();
        break;
      }
      case "tool_done": {
        const entry = (e.id && this.toolById.get(e.id)) || [...this.feed].reverse().find((x) => x.state === "running" && x.name === e.name);
        if (this.status === "running" && state.running.has(this.id)) {
          state.running.get(this.id).surface = "thinking";
          refreshNow();
        }
        const rawPreview = plain(e.preview || "");
        const urlMatch = /^url:\s*(\S+)/m.exec(rawPreview);
        const titleMatch = /^title:\s*(.+)$/m.exec(rawPreview);
        if (urlMatch) {
          const dead = /404|not found|fehler 404/i.test(rawPreview.slice(0, 220)) ? "404"
            : /just a moment|access denied|bot check|captcha/i.test(rawPreview.slice(0, 220)) ? "blocked" : "ok";
          this.recordPage(urlMatch[1], titleMatch ? titleMatch[1].trim() : "", dead, true);
        }
        if (entry) {
          const needsReview = e.name === "check_file" && e.ok === true && rawPreview.startsWith("File needs review.");
          entry.state = e.ok === false ? "err" : needsReview ? "review" : "ok";
          if (needsReview) entry.sub = "Needs review";
          if (e.ts && entry.ts) entry.duration = Math.max(0.1, e.ts - entry.ts);
          entry.preview = rawPreview.slice(0, 400);
          const surface = toolSurface(e.name);
          if (e.ok === true && (surface || e.name === "calendar_term")) this.hasFindings();
          if (surface === "terminal" && view === "terminal" && commands.rows.includes(entry)) drawCommands();
          if (this.status === "running" && ["terminal", "code"].includes(surface)) {
            const tests = entry.title === "Running tests";
            const label = e.ok === false ? (surface === "code" ? "File change failed" : tests ? "Tests failed" : "Command failed") :
              e.ok !== true ? "Checking the result" : surface === "code" ? "Reviewing changes to " + base(entry.sub || "the file") :
              backgroundCommand(entry) ? "Job running in the background" : tests ? "Reviewing test results" : "Reviewing output";
            this.setNow(label);
          }
          if (this.status === "running" && !this.feed.some(item => item.state === "running")) {
            if (e.ok === true && surface === "screen") this.setNow("Reviewing the page");
            if (e.ok === true && surface === "files")
              this.setNow(needsReview ? "Checking what needs fixing" : e.name === "files_search" ? "Checking the matches" :
                e.name === "check_file" ? "Reviewing the result" : "Reviewing the file");
            if (e.ok === true && e.name === "calendar_term") this.setNow("Checking the dates");
            if (e.ok === false && ["screen", "files"].includes(surface)) this.setNow("Checking what’s available");
          }
          if (e.ok === false && rawPreview) entry.sub = trunc(failureLine(rawPreview, e.name), 90);
          else if (titleMatch && !entry.sub) entry.sub = trunc(titleMatch[1].trim(), 90);
        }
        scheduleDeck();
        break;
      }
      case "activity":
        if (e.event === "approval.requested") {
          this.ask(e);
          this.feed.push({id: `appr-${e.id}`, name: "approval", title: e.kind === "files.password" ? "Asked for a password" : "Requested your approval", sub: trunc(e.summary || e.kind || "", 90), state: "pivot", ts: e.ts || Date.now() / 1000, duration: null});
          scheduleDeck();
        } else if (e.event === "approval.again") {
          state.approvals.get(e.id)?.again?.();     // the password typed did not open the file: asked once more
        } else if (e.event === "approval.decided") {
          closeAsk(e.id, e.status === "approved" ? true : e.status === "denied" ? false : e.status === "failed" ? "failed" : "late");
          const item = this.feed.find((x) => x.id === `appr-${e.id}`);
          if (item) item.state = e.status === "approved" ? "ok" : "err";
          scheduleDeck();
        } else if (e.event === "agent.pivot" || e.event === "agent.verify") {
          // Keep an active tool's status. Site-specific failure details belong in the activity list.
          if (e.reason && (e.event === "agent.verify" || (!e.host && !this.feed.some(item => item.state === "running"))))
            this.setNow(e.reason);
          this.feed.push({id: `piv-${this.feed.length}`, name: e.event, title: e.reason || "Adjusted strategy", sub: e.host || "", state: "pivot", ts: e.ts || Date.now() / 1000, duration: null});
          scheduleDeck();
        } else {
          if ((e.event === "browser.open" || e.event === "browser.navigate") && (e.url || e.page)) {
            this.recordPage(e.url || e.page, "", e.ok === false ? "blocked" : "ok");
            scheduleDeck();
          }
          if (e.ok !== false) this.setNow(describeActivity(e));
        }
        break;
      case "interim": if (e.text) this.hasFindings(); this.showInterim(e.text, e.answer); break;
      case "done": case "failed": case "cancelled": this.finish(e); break;
      case "queued": this.setNow(e.model ? "Waiting for the model" : "Waiting its turn"); break;
      case "paused": this.setNow(e.text || "Paused while you have control"); break;
      case "resumed": this.setNow("Thinking"); break;
      case "files": this.showProduced(e.files); break;
      case "steer": this.addSteer(e); break;
      // Read by the task at its step: its line says so until its next step says what it does.
      case "steer_taken": if (this.now && e.ts && Date.now() / 1000 - e.ts < 5) this.now.what.textContent = "Got it"; break;
      case "steer_moved": this.steers?.get(e.id)?.remove(); this.steers?.delete(e.id); break;   // a task of its own now
      case "talk": this.addTalk(e); break;
      case "voice_utterance":
        if (e.utterance) playUtterance(e.utterance);
        break;
    }
    this.tick();
  }

  // What the owner sent while it works: a small bubble under the line that says what it is doing.
  addSteer(e) {
    this.steers = this.steers || new Map();
    if (this.steers.has(e.id)) return;
    const box = el("div", "steer");
    if (Array.isArray(e.attachments) && e.attachments.length) {
      const files = el("div", "attached");
      for (const file of e.attachments) files.appendChild(attachedFile(file, e.attachments));
      box.appendChild(files);
    }
    if (e.text) box.appendChild(el("div", "bubble-user", e.text));
    this.steers.set(e.id, box);
    this.flow.appendChild(box);
  }

  // A Talk turn: what was said back out loud, under the owner's words (the request, their message to the task
  // at work, or words that sent nothing, shown here with it).
  addTalk(e) {
    const said = e.say ? el("div", "say talk-said", e.say) : null;
    if (e.steer) { if (said) this.steers?.get(e.steer)?.appendChild(said); return; }
    if (e.heard) {
      const box = el("div", "steer");
      box.appendChild(el("div", "bubble-user", e.heard));
      if (said) box.appendChild(said);
      this.flow.appendChild(box);
    } else if (said) this.say(said);
  }

  showAsk(e, card, row, options) {
    if (!this.flow.querySelector(".ask:not(.closed)")) this.beforeApproval = this.now?.what.textContent || "Working";
    this.say(card);
    this.setNow("Waiting for you");
    const waiting = this.now?.what.textContent;
    const resume = () => {
      if (card.isConnected && this.now && this.now.what.textContent === waiting &&
          !this.flow.querySelector(".ask:not(.closed)")) this.setNow(this.beforeApproval);
    };
    state.approvals.set(e.id, {conversation: state.conversation, card, row, resume, ...options});
    if (!state.pending.has(e.id) && e.ts && Date.now() / 1000 - e.ts > 5) closeAsk(e.id, null);
    else if (options.secret) card.querySelector("input")?.focus({preventScroll: true});
    card.scrollIntoView({block: "nearest", behavior: gently()});
  }

  ask(e) {
    if (e.kind === "files.password") return this.askPassword(e);
    const handoff = e.kind === "browser.handoff";
    const mac = e.kind === "browser.mac";               // a blocked site, to go on in the browser on this Mac
    const onMac = handoff && e.detail?.browser === "mac" && shellBrowser;     // a step that is the owner's, there
    const card = el("div", "ask");
    card.appendChild(el("div", "ask-title", handoff ? "Your turn on the computer" : "Needs your approval"));
    // One sentence says what is asked; the step itself (a script, a form) is shown small under it.
    const [first, ...rest] = String(e.summary || e.kind).split(/\n+/);
    const share = e.kind === "data.share";
    // What it holds is said as the policy names it: your files, your memory, your mail.
    const holds = (/holds data from your ([^;]+);/.exec(first) || [])[1] || "files";
    // A step on a page is asked as a person would ask it: the control's own name, cut where its description
    // starts, and the site. The whole of what the page calls it is under the question.
    const act = /^(Click|Double-click|Triple-click) (.+) on ([\w.-]+)$/s.exec(first);
    const named = act && plainLabel(act[2].replace(/&amp;/g, "&")).split(/, |\s[·|-]\s/)[0];
    // The owner's turn is asked in the assistant's own words, once.
    const turn = handoff && first.replace(/^Please finish in the CodeRunner browser: /, "").replace(/^please /i, "")
      .replace(/^./, (c) => c.toUpperCase());
    const question = handoff ? turn : share ? `This task holds data from your ${holds}. Allow it to use that data on ${e.target}?` :
      act ? `${act[1]} “${named}” on ${act[3].replace(/^www\./, "")}?` : first;
    card.appendChild(richText(el("div", ""), question));
    const whole = act && plainLabel(act[2]) !== named ? act[2].replace(/&amp;/g, "&") : "";
    const step = (share ? rest.join("\n").replace(/^First step: /, "") : [whole, ...rest].filter(Boolean).join("\n")).trim();
    // What a high-risk step would send or change (a message, a setting, a call) is shown whole, as written:
    // nothing is allowed on the strength of its first two lines. Anything else is two small lines that open.
    const grave = e.risk === "high" && !act;
    if (grave) this.showWhole(card, String(e.summary || ""));
    else if (step) {
      const more = el("button", "ask-step", step);
      more.type = "button";
      more.setAttribute("aria-expanded", "false");
      more.title = "Show full details";
      more.onclick = () => {
        const expanded = more.classList.toggle("open");
        more.setAttribute("aria-expanded", String(expanded));
        more.title = expanded ? "Collapse details" : "Show full details";
      };
      card.appendChild(more);
    }
    const row = el("div", "row");
    const decide = (allow, scope = "once") => submitApproval(e.id, card, {allow, scope});
    if (mac) {
      // Their sign-in for the site may come along, the first time only, and only if they tick it.
      const signIn = e.detail?.sign_in && shellBrowser ? el("label", "ask-check") : null;
      if (signIn) {
        const box = el("input", "");
        box.type = "checkbox";
        signIn.append(box, el("span", "", `Use my ${BROWSER_NAMES[e.detail.sign_in] || "browser"} sign-in for ${e.target}`));
        card.appendChild(signIn);
      }
      const yes = async (scope) => {
        if (signIn?.querySelector("input").checked) {
          try { await api("/api/browser/mac/import", {method: "POST", body: JSON.stringify({domains: [e.target], browser: e.detail.sign_in})}); }
          catch (err) { notice(err.message); }
        }
        await decide(true, scope);
        if (shellBrowser) { setView("browser"); }
      };
      const once = el("button", "btn primary", "Allow once");
      once.onclick = () => yes("once");
      const always = el("button", "btn", "Always for this site");
      always.onclick = () => yes("always");
      const no = el("button", "btn danger", "No");
      no.onclick = () => decide(false);
      row.append(once, always, no);
    } else if (onMac) {
      // The page is in the browser on this Mac: the Browser tab is where the owner does it.
      const look = el("button", "btn primary", "Show");
      const done = el("button", "btn", "I'm done");
      look.onclick = () => { setView("browser"); look.remove(); done.classList.add("primary"); };
      done.onclick = () => decide(true);
      const skip = el("button", "btn danger", "Skip");
      skip.onclick = () => decide(false);
      row.append(look, done, skip);
      setView("browser");
    } else if (handoff) {
      const take = el("button", "btn primary", "Take control");
      const done = el("button", "btn", "I'm done");
      const finish = () => { setControl(false); setExpanded(false); decide(true); };
      // One button leads: taking the screen first, handing it back after (always switching off Terminal).
      take.onclick = () => { setView("screen"); setControl(true); setExpanded(true); take.remove(); done.classList.add("primary"); };
      done.onclick = finish;
      const skip = el("button", "btn danger", "Skip");
      skip.onclick = () => decide(false);
      row.append(take, done, skip);
      $("turnText").textContent = turn;
      $("turnDone").onclick = finish;
      $("turn").hidden = false;
      $("turn").dataset.ask = e.id;
    } else {
      const allow = el("button", "btn primary", "Allow");
      allow.onclick = () => decide(true);
      const deny = el("button", "btn danger", "Deny");
      deny.onclick = () => decide(false);
      row.append(allow);
      if (share) {                    // a task that reads several sites asks once, not once a site
        const all = el("button", "btn", "Allow for this task");
        all.title = "Every site this task opens, until it ends";
        all.onclick = () => decide(true, "task");
        row.append(all);
      }
      row.append(deny);
    }
    card.appendChild(row);
    this.showAsk(e, card, row, {handoff});
  }

  // A protected file's password, typed here and sent to the task alone (never to the model): the file's name, its
  // folder small under it, the field, Remember, Open. Enter opens; a password that did not open it is asked again
  // on this card, at most three times in all.
  askPassword(e) {
    const path = String(e.target || ""), cut = path.lastIndexOf("/");
    const name = path.slice(cut + 1) || String(e.summary || "").replace(/^Password for /, "");
    const card = el("div", "ask ask-password");
    card.appendChild(el("div", "ask-title", "Needs a password"));
    card.appendChild(el("div", "", `Password for ${name}`));
    if (cut > 0) {
      const where = el("div", "ask-where", path.slice(0, cut).split("/").slice(-2).join("/"));
      where.title = path.slice(0, cut);
      card.appendChild(where);
    }
    const form = el("form", "ask-secret"), field = el("input", "ask-field-input");
    field.type = "password";
    field.autocomplete = "off";
    field.spellcheck = false;
    field.placeholder = "Password";
    field.setAttribute("aria-label", `Password for ${name}`);
    const remember = el("label", "ask-check"), box = el("input", "");
    box.type = "checkbox";
    remember.append(box, el("span", "", "Remember"));
    remember.title = "Keep it in your Keychain for this folder";
    const wrong = el("div", "ask-wrong", "That password didn't open it.");
    wrong.hidden = true;
    wrong.setAttribute("role", "alert");
    form.append(field, wrong, remember);
    const row = el("div", "row");
    const open = el("button", "btn primary", "Open"), skip = el("button", "btn danger", "Skip");
    open.type = "submit";
    skip.type = "button";
    row.append(open, skip);
    form.appendChild(row);
    card.appendChild(form);
    form.onsubmit = (event) => {
      event.preventDefault();
      const password = field.value;
      if (!password) { field.focus(); return; }
      field.value = "";             // out of the page once read: the request carries it, nothing keeps it
      wrong.hidden = true;
      submitApproval(e.id, card, {allow: true, password, remember: box.checked});
    };
    skip.onclick = () => submitApproval(e.id, card, {allow: false});
    const again = () => {
      if (card.classList.contains("closed")) return;
      const entry = state.approvals.get(e.id);
      wrong.hidden = false;
      retryApproval(entry, field);
      this.setNow("Waiting for you");
    };
    this.showAsk(e, card, row, {secret: true, again});
  }

  // What a message, a call or a setting change will be, in full: who it reaches on lines of their own, then
  // every word as written (it scrolls inside the card when long), and a caution about a recipient the owner
  // never named set apart under it.
  showWhole(card, summary) {
    let rest = summary.includes("\n") ? summary.slice(summary.indexOf("\n") + 1) : "";
    const check = /\n\n(Check [^\n]+: not in what you asked, nor in your contacts\.)\s*$/.exec(rest);
    if (check) rest = rest.slice(0, check.index);
    if (rest.trim()) {
      const body = el("div", "ask-body");
      const lines = rest.split("\n");
      while (lines.length && /^(To|Cc|Bcc|From|Subject|Number|Name): /.test(lines[0])) {
        const [, label, value] = /^(\w+): (.*)$/.exec(lines.shift());
        const line = el("div", "ask-field");
        line.append(el("span", "ask-label", label), el("span", "", value));
        body.appendChild(line);
      }
      if (lines[0] === "Body:") lines.shift();
      const text = lines.join("\n").replace(/^\n+|\s+$/g, "");
      if (text) body.appendChild(el("div", "ask-text", text));
      card.appendChild(body);
    }
    if (check) card.appendChild(el("div", "ask-caution", check[1]));
  }

  // Model-written paths can have a guessed home directory. A document
  // citation may use a different root only when the parent folder and
  // filename identify one source read by this task. Never guess between
  // matching records or turn an upload into a file on the Mac.
  bindDocumentLinks(answer) {
    if (!this.sources.size && !this.filesOnly) return;
    const files = [...this.sources.values()].filter(s => s.path.startsWith("/"));
    for (const link of answer.querySelectorAll("a.file-link[data-path]")) {
      const path = link.dataset.path;
      const exact = this.sources.get(path);
      if (exact) {
        if (exact.upload) link.replaceWith(document.createTextNode(link.textContent));
        continue;
      }
      const parts = path.split("/");
      const canMatch = parts.length >= 3 && !parts.includes("..") && !parts.includes(".");
      const suffix = "/" + parts.slice(-2).join("/");
      const matches = canMatch ? files.filter(s => s.path.endsWith(suffix)) : [];
      if (matches.length === 1 && !matches[0].upload) {
        const source = matches[0];
        const verified = fileLink(encodeURI(source.path), link.textContent);
        verified.setAttribute("aria-label", link.textContent + " — " + (source.label || parts.at(-1)));
        link.replaceWith(verified);
      } else if (matches.length || this.filesOnly) {
        link.replaceWith(document.createTextNode(link.textContent));
      }
    }
  }

  // An answer written at the time limit or the step budget while the task carries on: chat messages like the
  // answer, above the line that still says it is working. The final answer, whole, follows as the next ones.
  // whole: the answer to a message before the owner's follow-up, which the task takes next (not a "so far").
  showInterim(text, whole) {
    if (!text) return;
    const answer = el("div", "answer interim");
    for (const part of answered(text, [], picture)) answer.appendChild(part);
    this.bindDocumentLinks(answer);
    if (!whole) answer.appendChild(el("div", "so-far muted small", "So far"));
    this.say(answer);
    this.interim = {answer, text};
  }

  finish(e) {
    this.partial = e.type === "done" && Boolean(e.incomplete);
    this.status = this.partial ? "partial" : e.type;
    this.finished = e.ts;
    // Ending the run does not establish that the remaining steps succeeded.
    if (this.planSteps.length && this.status !== "done")
      this.showPlan(this.planSteps.map((s) => s.status === "doing" ? {...s, status: "pending"} : s));
    this.now?.row.remove();
    this.now = null;
    this.checkpoint?.remove();
    this.checkpoint = null;
    // The answer is a few chat messages, not a document in a box.
    const answer = el("div", "answer" + (e.type === "failed" ? " failed" : ""));
    for (const part of answered(e.reply || "", this.shown, picture)) answer.appendChild(part);
    this.bindDocumentLinks(answer);
    // Nothing was missing after the interim answer: it is the answer, not said twice.
    const same = e.type === "done" && this.interim && this.interim.text.trim() === String(e.reply || "").trim();
    if (same) this.interim.answer.querySelector(".so-far")?.remove();
    else { this.items?.remove(); this.flow.appendChild(answer); }
    this.answer = same ? this.interim.answer : answer;
    if (e.type === "done" && !this.partial)
      enhanceAnswer(this.answer, {id: this.id, conversation: state.conversation, placeBrowser});
    const elapsed = (this.finished || Date.now() / 1000) - this.started;
    const took = clock(elapsed);
    const metaParts = [this.partial ? `Partial result · ${took}` : e.type === "cancelled" ? `Stopped after ${took}` : e.type === "failed" ? `Failed after ${took}` : `Done in ${took}`];
    if (this.filesOnly) metaParts.push("Files only");
    if (this.depth) metaParts.push(this.depth === "quick" ? "Quick" : "Thorough");
    const stepCount = this.steps || e.steps;      // the same count as "Step N" while it ran and the side panel
    if (stepCount > 0) metaParts.push(`${stepCount} ${stepCount === 1 ? "step" : "steps"}`);
    if (e.slowed) metaParts.push("memory was tight");
    const tookRow = el("div", "took-row");
    tookRow.appendChild(el("div", "took muted small", metaParts.join("\u00a0· ")));   // wraps after a dot, never before
    if (e.reply) {
      const acts = el("div", "ans-actions");
      const copy = el("button", "copy-btn", "Copy");
      copy.type = "button";
      copy.onclick = () => { navigator.clipboard?.writeText(String(e.reply || "")); copy.textContent = "Copied"; setTimeout(() => { copy.textContent = "Copy"; }, 1400); };
      acts.appendChild(copy);
      const listen = el("button", "copy-btn listen-btn", "Listen");
      listen.type = "button";
      listen.hidden = !state.voiceOmni?.ready;
      listen.onclick = async () => {
        listen.disabled = true; listen.textContent = "Preparing…";
        try {
          const meta = await api("/api/voice/speak", {method: "POST", body: JSON.stringify({
            text: String(e.reply || ""), conversation: state.conversation, kind: "listen"})});
          clearSpeech();
          playUtterance(meta);
        } catch (err) { notice(err.message); }
        listen.disabled = false; listen.textContent = "Listen";
      };
      acts.appendChild(listen);
      const saveNote = el("button", "copy-btn", "Save to Notes");
      saveNote.type = "button";
      saveNote.onclick = async () => {
        saveNote.disabled = true; saveNote.textContent = "Saving…";
        try {
          await api("/api/actions/quick", {method: "POST", body: JSON.stringify({
            kind: "note", title: $("title")?.textContent || trunc(this.prompt || "CodeRunner note", 60), body: String(e.reply || ""),
          })});
          saveNote.textContent = "Saved"; setTimeout(() => { saveNote.textContent = "Save to Notes"; saveNote.disabled = false; }, 1600);
        } catch (err) { saveNote.disabled = false; saveNote.textContent = "Save to Notes"; notice(err.message); }
      };
      if (onMac()) acts.appendChild(saveNote);          // Apple Notes: nowhere to save it off a Mac
      if (/\b(?:subject:|dear\s+\w|regards,|sincerely,)/i.test(String(e.reply || ""))) {
        const draftMail = el("button", "copy-btn", "Draft in Mail");
        draftMail.type = "button";
        draftMail.onclick = async () => {
          draftMail.disabled = true; draftMail.textContent = "Drafting…";
          try {
            await api("/api/actions/quick", {method: "POST", body: JSON.stringify({
              kind: "mail_draft", title: $("title")?.textContent || "Draft from CodeRunner", body: String(e.reply || ""),
            })});
            draftMail.textContent = "Drafted"; setTimeout(() => { draftMail.textContent = "Draft in Mail"; draftMail.disabled = false; }, 1600);
          } catch (err) { draftMail.disabled = false; draftMail.textContent = "Draft in Mail"; notice(err.message); }
        };
        acts.appendChild(draftMail);
      }
      const printBtn = el("button", "copy-btn", "Print / PDF");
      printBtn.type = "button";
      printBtn.onclick = () => window.print();
      acts.appendChild(printBtn);
      tookRow.appendChild(acts);
    }
    if (this.sources.size) {
      const used = el("div", "read-sources");
      const sources = [...this.sources.values()];
      if (sources.length === 1) used.append(el("span", "muted small", "Document read"));
      for (const source of sources) {
        const {path, upload} = source;
        const label = sourceLabel(source, sources);
        const canOpen = !upload && path.startsWith("/");
        const chip = el(canOpen ? "button" : "span", "source-chip", label);
        chip.title = upload ? label : path;
        if (canOpen) {
          chip.type = "button";
          chip.onclick = () => document.dispatchEvent(new CustomEvent("open-file", {detail: {path}}));
        }
        used.appendChild(chip);
      }
      if (sources.length > 1) {
        const group = el("details", "source-list");
        group.append(el("summary", "", `${sources.length} documents read`), used);
        this.flow.appendChild(group);
      } else this.flow.appendChild(used);
    }
    const details = el("details", "task-details");
    details.append(el("summary", "", "Task details"));
    const facts = new Set(this.access);
    if (this.filesOnly) facts.add("Local model · File search and reading only");
    if (this.depth) facts.add("Task depth · " + this.depth);
    for (const file of this.threadFiles || []) facts.add(file.role + " · " + file.name);
    for (const page of this.pages.values()) facts.add("Browser request · " + page.host);
    for (const item of this.feed.filter((f) => f.name === "approval"))
      facts.add("Approval · " + item.sub + " · " + (item.state === "ok" ? "Allowed" : item.state === "err" ? "Not allowed" : "Requested"));
    if (e.model || this.destination) facts.add("Model · " + [e.model, this.destination].filter(Boolean).join(" · "));
    for (const fact of facts) details.append(el("div", "", fact));
    details.append(el("p", "muted small", "From the recorded task steps. This list may omit background network requests."));
    this.flow.append(tookRow, details);
    // Local-first recovery when a run failed, stopped, or was incomplete (only under the latest answer).
    $("thread").querySelectorAll(".retry, .recovery-card").forEach((row) => row.remove());
    if ((e.incomplete || e.type === "failed" || e.type === "cancelled") && this.prompt) {
      this.flow.appendChild(recoveryCard(this.prompt, {...e, files_only: this.filesOnly || e.files_only,
        remote: this.destination || e.remote, depth: this.depth, files: this.originalFiles || []}));
    }
    state.running.delete(this.id);
    for (const item of this.feed) if (item.state === "running") item.state = "unknown";
    if (commands.task === this.id && view === "terminal") drawCommands();
    refreshNow();
    scheduleDeck();
  }

  tick() {
    if (!this.now) return;
    const elapsed = Date.now() / 1000 - this.started;
    this.now.time.replaceChildren();
    if (this.steps) this.now.time.append(el("span", "now-step", `Step ${this.steps} · `));
    this.now.time.append(clock(elapsed));
    updateDeckClock(this, elapsed);
    if (elapsed >= 45 && !this.checkpoint && !this.checkpointDismissed) {
      this.showCheckpoint("You can switch chats while I keep working on this.");
    }
  }
}

const CLOCK = "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18 M12 7v5l3 2";
const ROUTINE_DONE = {created: "Created routine", updated: "Updated routine", removed: "Removed routine"};

// A routine set up, changed or removed: clickable to view or pause it in Settings -> Routines.
function routineLine(e) {
  const line = el("div", "routine-line clickable muted small",
                  [ROUTINE_DONE[e.action] || "Routine", e.name, e.spec].filter(Boolean).join(" · "));
  line.title = "Open Routines in Settings";
  line.onclick = () => settingsUI.open("routines");
  return line;
}

function retryApproval(entry, target) {
  entry.card.querySelectorAll(".row button, input").forEach(b => b.disabled = false);
  entry.sending = false;
  if (entry.hadFocus && document.activeElement === document.body) target?.focus();
  entry.hadFocus = false;
}

async function submitApproval(id, card, answer) {
  const entry = state.approvals.get(id);
  if (!entry || entry.card !== card || entry.sending || card.classList.contains("closed")) return;
  const target = document.activeElement;
  entry.hadFocus = card.contains(target);
  entry.sending = true;
  card.querySelectorAll(".row button, input").forEach(b => b.disabled = true);
  try {
    await api(`/api/approvals/${id}`, {method: "POST", body: JSON.stringify(answer)});
  } catch (err) {
    // Another window may already have answered. A 404 can also mean a
    // password is being tried, so reconcile before offering another attempt.
    if (err.status === 404) await pollApprovals();
    if (state.approvals.get(id) !== entry || card.classList.contains("closed")) return;
    retryApproval(entry, target);
    notice(err.message);
    return;
  }
  // A submitted password still needs to be tried. The decision or retry
  // event can arrive before this request returns.
  if (!entry.secret || !answer.allow) closeAsk(id, answer.allow);
}

function closeAsk(id, allowed) {
  const entry = state.approvals.get(id);
  state.pending.delete(id);
  if ($("turn").dataset.ask === id) $("turn").hidden = true;
  // A later, authoritative event can refine the result inferred from polling.
  if (!entry || (entry.card.classList.contains("closed") && (allowed === null || entry.final))) return;
  const {card, row, handoff, secret} = entry;
  const moveFocus = (card.contains(document.activeElement) && !document.activeElement.matches(".ask-step")) ||
    (entry.hadFocus && document.activeElement === document.body);
  entry.final = allowed !== null;
  entry.hadFocus = false;
  card.classList.add("closed");
  card.querySelector(".ask-title").textContent = secret ? "File access" : handoff ? "Computer control" : "Approval";
  if (secret) card.querySelector("form")?.replaceWith(row);
  card.querySelector(".ask-check")?.remove();
  if (handoff && control && card.isConnected) setControl(false);
  let outcome = row.querySelector("[role=status]");
  if (!outcome) {
    outcome = el("span", "muted small");
    outcome.tabIndex = -1;
    outcome.setAttribute("role", "status");
    row.replaceChildren(outcome);
  }
  outcome.textContent = allowed === "late" ? "Not answered in time" : allowed === null ? "No longer pending" :
    allowed === "failed" ? "Didn’t open" : secret ? (allowed ? "Opened" : "Skipped") :
    handoff ? (allowed ? "Done" : "Skipped") : allowed ? "Allowed" : "Declined";
  entry.resume?.();
  // A late decision only needs the outcome, not the task or password form.
  entry.resume = entry.again = null;
  if (moveFocus && card.isConnected) outcome.focus();
}

// ---- conversations ----------------------------------------------------------

// Not api(): with no file index the daemon answers 503, which api() takes for the daemon being away.
async function askQuietly(path, signal) {
  const response = await fetch(path, {credentials: "same-origin", headers: HEADERS, signal});
  if (!response.ok) throw new Error(String(response.status));
  return response.json();
}

// Electron does not implement window.prompt. Use a native modal with safe initial focus.
function editConversation(id, title, deleting) {
  const dialog = $("editConversation"), field = $("editTitle"), submit = $("editConfirm");
  const cancel = $("editCancel"), error = $("editError");
  $("editHeading").textContent = deleting ? "Delete task?" : "Rename task";
  $("editDescription").textContent = deleting
    ? "“" + title + "” and its messages, screenshots and unique attachments will be deleted. You can’t undo this."
    : "Give this task a name you can find later.";
  field.hidden = field.disabled = deleting;
  field.value = title;
  error.textContent = "";
  submit.textContent = deleting ? "Delete task" : "Save";
  submit.className = deleting ? "btn danger" : "btn primary";
  submit.disabled = cancel.disabled = false;
  cancel.onclick = () => dialog.close();
  dialog.oncancel = (event) => { if (cancel.disabled) event.preventDefault(); };
  dialog.onclose = () => { if (!dialog.open) { field.value = ""; placeBrowser(); } };
  dialog.querySelector("form").onsubmit = async (event) => {
    event.preventDefault();
    if (submit.disabled) return;
    const next = field.value.trim();
    if (!deleting && !next) { error.textContent = "Enter a name."; field.focus(); return; }
    cancel.disabled = submit.disabled = true;
    try {
      await api("/api/conversations/" + encodeURIComponent(id), deleting ? {method: "DELETE"} :
        {method: "PATCH", body: JSON.stringify({title: next})});
      if (deleting) {
        if (id === state.conversation) openConversation(null);
        discardDraft(id);
      } else if (state.conversation === id) $("title").textContent = trunc(next, 90);
      dialog.close();
      loadConversations();
    } catch (err) {
      error.textContent = deleting ? "Couldn’t delete this task. Check that it has stopped and try again." : err.message;
      cancel.disabled = submit.disabled = false;
    }
  };
  dialog.showModal();
  placeBrowser();
  if (deleting) cancel.focus();
  else { field.focus(); field.select(); }
}

let convCache = [];
function drawConversations(list) {
  const box = $("conversations");
  const nav = document.createDocumentFragment();
  let group = "";
  for (const c of list) {
    // The check's own tasks are on the Check screen; here only the one running now, or the one being read.
    if (c.conversation.startsWith("app:check-") && c.status !== "running" && c.conversation !== state.conversation) continue;
    const title = c.title || "Attached files";
    const wrap = el("div", "conv-row");
    const button = el("button", "conv" + (c.conversation === state.conversation ? " on" : ""));
    const t = el("div", "t");
    const waiting = [...state.approvals.values()].some((a) => a.conversation === c.conversation &&
                                                       !a.card.classList.contains("closed"));
    const status = waiting || c.waiting ? "waiting" : c.status;
    const day = dayGroup(c.updated);
    if (day !== group) { nav.appendChild(el("div", "conv-group", day)); group = day; }
    const label = el("span", "label", trunc(title, 60));
    t.append(label);
    if (["running", "waiting", "queued", "failed"].includes(status)) t.append(el("span", "dot " + status));
    button.title = (status === "running" ? "Working… " : status === "waiting" ? "Needs you. " : status === "queued" ? "Queued. " :
                    status === "failed" ? "Failed. " : "") + (c.prompt || title);
    button.append(t);
    const saved = drafts.get(c.conversation);
    const notes = [];
    if (status === "waiting") notes.push("Needs you");
    if (c.incomplete) notes.push("Partial result");
    if ((saved?.text || saved?.files.length || saved?.dictating) && c.conversation !== state.conversation)
      notes.push("Draft");
    if (notes.length) {
      const summary = el("div", notes[0] === "Draft" ? "s draft-label" : "s", notes.join(" · "));
      summary.title = summary.textContent;
      button.append(summary);
    }
    button.onclick = () => openConversation(c.conversation, title);
    wrap.appendChild(button);
    if (!["running", "queued"].includes(c.status)) {
      const acts = el("span", "conv-actions");
      const ren = el("button", "conv-act");
      ren.type = "button"; ren.title = "Rename"; ren.setAttribute("aria-label", "Rename task");
      ren.appendChild(icon("M4 20h4l10.5-10.5a2 2 0 0 0-4-4L4 16v4z"));
      ren.onclick = () => editConversation(c.conversation, title, false);
      const del = el("button", "conv-act danger");
      del.type = "button"; del.title = "Delete"; del.setAttribute("aria-label", "Delete task");
      del.appendChild(icon("M6 6l12 12 M18 6L6 18"));
      del.onclick = () => editConversation(c.conversation, title, true);
      acts.append(ren, del);
      wrap.appendChild(acts);
    }
    nav.appendChild(wrap);
  }
  box.replaceChildren(nav);
}

function updateApprovalBar(list) {
  const bar = $("approvalBar");
  if (!bar) return;
  const need = list.find((c) => c.waiting && c.conversation !== state.conversation);
  if (!need) { bar.hidden = true; bar.replaceChildren(); return; }
  bar.hidden = false;
  const go = el("button", "linkish", "Open");
  go.type = "button";
  go.onclick = () => openConversation(need.conversation, need.title || "Task");
  bar.replaceChildren(el("span", "", `“${trunc(need.title || "Another task", 48)}” needs your approval.`), go);
}

async function loadConversations() {
  const list = await api("/api/conversations").catch(() => null);
  if (!list) return;
  convCache = list;
  // What is running comes from the list too: a task started before this window opened (or while it was
  // reconnecting) sends no "started" here, and the computer panel said "Idle" while it worked.
  const now = new Map(list.filter((c) => c.task && ["running", "queued"].includes(c.status))
                         .map((c) => [c.task, {...(state.running.get(c.task) || {label: ""}), conversation: c.conversation,
                                               title: c.title || ""}]));
  state.running.clear();
  for (const [id, info] of now) state.running.set(id, info);
  state.othersWaiting = list.some((c) => c.waiting && c.conversation !== state.conversation);
  updateApprovalBar(list);
  refreshNow();
  drawConversations(list);
  scheduleDeck();
}
function refreshThreadFiles() {
  const btn = $("threadFilesBtn"), pop = $("threadFilesPop");
  if (!btn || !pop) return;
  const all = [];
  for (const v of state.views.values()) if (v.threadFiles) all.push(...v.threadFiles);
  btn.hidden = !all.length;
  if (!all.length) { pop.hidden = true; pop.replaceChildren(); return; }
  btn.textContent = `Files (${all.length})`;
  pop.replaceChildren(...all.map((f) => {
    const a = el("a", "", f.name);
    a.href = fileURL(f);
    a.onclick = (event) => { event.preventDefault(); previewFile(f, placeBrowser); };
    return a;
  }));
}
$("threadFilesBtn")?.addEventListener("click", () => { $("threadFilesPop").hidden = !$("threadFilesPop").hidden; });

function updateScreenScope(focusInfo) {
  const fb = $("shotFallback"), ctx = $("screenContext");
  if (!fb || !ctx) return;
  const openRunning = [...state.running.values()].some((r) => r.conversation === state.conversation);
  let lastShot = null;
  for (const v of state.views.values()) if (v.lastShot) lastShot = v.lastShot;
  // A saved page is available on request. Never cover a live desktop with an old image
  // or let a click on a still frame reach the VM.
  const action = $("addressAction"), address = $("addressText");
  const current = focusInfo?.current_url?.replace(/^https?:\/\//, "") || "";
  ctx.hidden = true;
  ctx.replaceChildren();
  const canReplay = lastShot && !openRunning && state.conversation && !focusInfo?.shown;
  function display(saved) {
    fb.hidden = !saved;
    fb.replaceChildren();
    $("viewScreenLabel").textContent = "Sandbox";
    address.textContent = current ? trunc(current, 44) : "Assistant's computer";
    action.hidden = !canReplay;
    action.textContent = "Last page";
    action.setAttribute("aria-pressed", String(saved));
    if (saved) {
      if (control) setControl(false);
      const img = el("img");
      img.src = picture(lastShot.name);
      img.alt = "Last page from this task";
      img.onerror = () => {
        if (fb.contains(img)) { display(false); action.hidden = true; notice("This saved page is unavailable."); }
      };
      fb.appendChild(img);
      address.textContent = "Saved page";
      action.textContent = "Back to sandbox";
    }
    $("control").hidden = saved || view !== "screen" || !rfb?.connected;
  }
  display(false);
  action.onclick = canReplay ? () => display(fb.hidden) : null;
}

// Threads are grouped the way a person thinks of them: today, yesterday, this week, then by month.
function dayGroup(seconds) {
  const then = new Date(seconds * 1000), now = new Date();
  const start = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const days = Math.round((start(now) - start(then)) / 86400000);
  if (days <= 0) return "Today";
  if (days === 1) return "Yesterday";
  if (days < 7) return "Previous 7 days";
  return then.toLocaleDateString([], {month: "long", year: then.getFullYear() === now.getFullYear() ? undefined : "numeric"});
}

async function openConversation(id, title, again) {
  if (state.setup) return;        // the first-run screen holds the page until a model is set up
  let data = null;
  if (id && again) {              // the same thread, read again after a reconnect: what is shown stays until it is here
    try { data = await api(`/api/conversations/${encodeURIComponent(id)}`); } catch { return; }
    if (state.conversation !== id) return;
  }
  const kept = again ? $("thread").scrollTop : null;
  $("composer").hidden = false;
  switchDraft(id);
  state.conversation = id;
  drawConversations(convCache);
  if (compactLayout.matches) showSidebar(false);
  if (!again && !control && view !== "screen" && !$("shell").classList.contains("expanded")) setView("screen");
  showTraceButton();
  window.coderunnerShell?.threadOpen?.(id || "");       // the desktop app does not tell the owner about this one
  // The task being read comes to the front on the assistant's computer and goes first at the model.
  const focusPromise = api("/api/focus", {method: "POST", body: JSON.stringify({conversation: id || ""})}).catch(() => null);
  state.views.clear();
  state.nowText = "";
  commands.rows = [];
  commands.task = "";
  commands.interactive = false;
  $("commandLog").replaceChildren();
  if (view === "terminal") drawCommands();
  refreshNow();
  codeReset(id);
  refreshThreadFiles();
  $("thread").replaceChildren();
  $("title").textContent = id ? trunc(title || "Task", 90) : "New task";
  if (!id) { state.loading = null; $("thread").appendChild(emptyState); refreshStarters(); updateScreenScope(null); loadConversations(); setDeckTab("activity"); $("input").focus(); return; }
  // Live events for this thread that arrive while it is read are held, then applied after what was read:
  // drawn as they came, a task just started would be drawn twice.
  const loading = state.loading = {id, events: []};
  try { data = data || await api(`/api/conversations/${encodeURIComponent(id)}`); }
  catch (err) { if (state.loading === loading) state.loading = null; notice(err.message); return; }
  if (state.loading !== loading) return;      // another thread was opened meanwhile
  state.loading = null;
  for (const task of data.tasks) state.views.set(task.id, new TaskView(task));
  for (const e of data.events) state.views.get(e.task)?.apply(e);
  const latest = [...state.views.values()].at(-1);
  if (latest?.filesOnly && currentDraft.filesOnly == null) currentDraft.filesOnly = true;
  refreshNow();
  const read = Math.max(0, ...data.events.map((e) => e.seq || 0));
  for (const e of loading.events) if ((e.seq || 0) > read) showEvent(e);
  refreshThreadFiles();
  const focus = await focusPromise;
  if (state.conversation !== id) return;
  updateScreenScope(focus);
  if (!again && !control && !$("shell").classList.contains("expanded")) {
    const current = [...state.views.values()].reverse().find(task => state.running.has(task.id));
    const step = current?.feed.findLast(entry => entry.state === "running");
    if (step) followTo(step.name, current.id);
  }
  loadConversations();
  scheduleDeck();
  if (kept !== null) $("thread").scrollTop = kept;
  else showLatestReply([...state.views.values()].at(-1)?.answer);
}

// ---- test this Mac: one of each kind of task, done here and checked ----------------------------------------
// The benches on real websites and the long tasks are the developers' (`coderunner check`); here, one question:
// does everything work on this Mac?

let checkTimer = null;
const CHECK_MARKS = {passed: "✓", failed: "✕", blocked: "!", needs_you: "→", skipped: "–", invalid: "–", waiting: "", running: ""};

async function showCheck() {
  if (state.setup) return;
  switchDraft("check");
  state.conversation = "check";             // not a conversation: no task's events belong to it
  showTraceButton();
  state.loading = null;
  state.views.clear();
  $("title").textContent = `Test ${thisMachine()}`;
  $("composer").hidden = true;
  loadConversations();
  const box = el("section", "checkup");
  $("thread").replaceChildren(box);
  const run = async (body) => {
    try { draw(await api("/api/check", {method: "POST", body: JSON.stringify(body)})); }
    catch (err) { await poll(); if (err.message) box.appendChild(el("p", "setup-error", err.message)); return; }
    poll();
  };
  const draw = (data) => {
    const running = data.state === "running" && (data.suite || "check") === "check";
    const other = data.state === "running" && !running;
    let result = (data.suite || "check") === "check" ? data.result || data.check : data.check;
    const quick = data.names.filter((n) => !n.long);
    // Only compare like-for-like quick checks. The daemon strips the local model prefix.
    if (result && (result.model !== state.model && result.model !== (state.model || "").replace(/^coderunner-/, "") ||
        !Array.isArray(result.tasks) || result.tasks.some(t => !quick.some(n => n.name === t.name)))) result = null;
    const rows = running ? data.tasks : (result?.tasks || []).map(task =>
      task.state === "passed" && task.state_final && task.state_final !== "passed"
        ? {...task, state: task.state_final, why: task.why_final, seconds: task.seconds_final} : task);
    const passed = quick.filter(n => rows.filter(t => t.name === n.name).length === 1 &&
      rows.some(t => t.name === n.name && t.state === "passed")).length;
    const head = running ? "Testing…" : !result ? `Test ${thisMachine()}` :
      result.error ? "Test interrupted" : `${passed} of ${quick.length} checks passed`;
    box.replaceChildren(el("h1", "", head));
    if (!running && !result)
      box.appendChild(el("p", "muted", `Does one of each kind of task here (${quick.length} in all) and checks the answers. About two minutes.`));
    if (rows.length) {
      const list = el("div", "check-list");
      for (const task of rows) {
        const row = el(task.conversation ? "button" : "div", "check-row " + task.state);
        const what = el("span", "check-what", task.what.charAt(0).toUpperCase() + task.what.slice(1));
        if (task.why && task.state !== "passed") what.appendChild(el("span", "check-why", task.why));
        row.append(el("span", "check-mark", CHECK_MARKS[task.state]), what,
                   el("span", "check-time", task.seconds != null ? clock(task.seconds) : ""));
        if (task.conversation) { row.type = "button"; row.onclick = () => openConversation(task.conversation, what.firstChild.textContent); }
        list.appendChild(row);
      }
      box.appendChild(list);
    }
    const foot = el("div", "check-foot");
    if (running) {
      const stop = el("button", "btn", "Stop");
      stop.onclick = () => { stop.disabled = true; run({action: "stop"}); };
      foot.append(el("span", "muted", "You can leave this screen."), stop);
    } else {
      if (result) foot.appendChild(el("span", "muted", new Date(result.date).toLocaleString([], {month: "short", day: "numeric", hour: "numeric", minute: "2-digit"})));
      const go = el("button", "btn primary", result ? "Test again" : "Test");
      go.disabled = other;
      go.onclick = () => { go.disabled = true; run({}); };
      foot.appendChild(go);
    }
    box.appendChild(foot);
  };
  const poll = async () => {
    clearTimeout(checkTimer);
    if (state.conversation !== "check") return;
    let data;
    try { data = await api("/api/check"); } catch { checkTimer = setTimeout(poll, 4000); return; }
    if (state.conversation !== "check") return;
    draw(data);
    if (data.state === "running") checkTimer = setTimeout(poll, 2000);
  };
  await poll();
}
// Opened from the app's Help menu (Test this Mac); the page has no button for it.
window.coderunnerShell?.onTestThisMac?.(() => showCheck());

// ---- developer mode: a thread's trace for the developers ----------------------------------------------------
// Off unless the desktop app's Help menu turns it on. Then the open thread's header has "Export trace": a file of
// what each task was asked, planned, did and answered (server/trace.py), keys and contact details removed. The
// first time, one line says what is in it before it is saved.
const TRACE_EXPLAINED = "coderunner.traceExplained";
function showTraceButton() {
  const on = state.developer && typeof state.conversation === "string" && state.conversation.startsWith("app:");
  $("exportTrace").hidden = !on;
  if (!on) $("traceAsk").hidden = true;
}
function setDeveloper(on) { state.developer = on === true; showTraceButton(); }
function saveTrace() {
  $("traceAsk").hidden = true;
  const id = state.conversation;
  if (!state.developer || typeof id !== "string" || !id.startsWith("app:")) return;
  try { localStorage.setItem(TRACE_EXPLAINED, "1"); } catch { /* said again next time */ }
  const link = el("a");
  link.href = `/api/conversations/${encodeURIComponent(id)}/trace`;
  link.download = "";
  document.body.appendChild(link);
  link.click();
  link.remove();
}
$("exportTrace").onclick = () => {
  let explained = false;
  try { explained = localStorage.getItem(TRACE_EXPLAINED) === "1"; } catch { /* asked */ }
  if (explained) { saveTrace(); return; }
  $("traceAsk").hidden = !$("traceAsk").hidden;
  if (!$("traceAsk").hidden) $("traceSave").focus();
};
$("traceSave").onclick = saveTrace;
$("traceCancel").onclick = () => { $("traceAsk").hidden = true; };
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("traceAsk").hidden) $("traceAsk").hidden = true; });
window.coderunnerShell?.onDeveloperMode?.((on) => setDeveloper(on));
window.coderunnerShell?.developerMode?.().then(setDeveloper, () => {});


// Keep the first line of a long reply visible, including when its sources
// and actions would otherwise push the answer above a short window.
function showLatestReply(answer) {
  const thread = $("thread");
  const start = answer?.isConnected && answer.offsetHeight
    ? thread.scrollTop + answer.getBoundingClientRect().top - thread.getBoundingClientRect().top - 16
    : thread.scrollHeight;
  thread.scrollTop = Math.min(start, thread.scrollHeight - thread.clientHeight);
}

// ---- live events ---------------------------------------------------------------

// One live event of the thread on screen, drawn into its task.
function showEvent(e) {
  let view = state.views.get(e.task);
  if (!view && e.type === "started") {
    view = new TaskView({id: e.task, prompt: e.prompt, created: e.ts, status: "running"});
    state.views.set(e.task, view);
  }
  const nearBottom = $("thread").scrollHeight - $("thread").scrollTop - $("thread").clientHeight < 160;
  view?.apply(e);
  // The reader at the end follows what arrives. An answer longer than the window is shown from its first
  // line, not its last: they were waiting to read it.
  if (nearBottom) showLatestReply(["done", "failed"].includes(e.type) ? view?.answer : null);
}

// A file an answer links to: opened on this computer by the assistant (only from the shared folders).
document.addEventListener("open-file", async (event) => {
  try {
    const done = await api("/api/files/open", {method: "POST", body: JSON.stringify({path: event.detail.path})});
    if (done?.saved) notice(`Saved to Downloads: ${done.saved.split("/").pop()}`);
  } catch (err) { notice(err.message); }
});

function listen() {
  const source = new EventSource(`/api/events?since=${state.lastSeq || -1}`);
  source.onmessage = (message) => {
    const e = JSON.parse(message.data);
    state.lastSeq = Math.max(state.lastSeq, e.seq || 0);
    if (e.type === "started") state.running.set(e.task, {conversation: e.conversation, label: "", title: e.prompt || ""});
    // Another thread's status line is kept, so the panel can say what that task is doing rather than only that it is.
    if ((e.type === "note" || e.type === "paused") && state.running.has(e.task))
      state.running.get(e.task).label = trunc(String(e.text || "").split(/(?<=[.!?])\s/)[0], 90);
    if (e.type === "resumed" && state.running.has(e.task)) state.running.get(e.task).label = "";
    if (["done", "failed", "cancelled"].includes(e.type)) {
      state.running.delete(e.task);
    }
    talkSees(e);
    if (e.type === "voice_utterance" && e.utterance) {
      if (!e.conversation || e.conversation === state.conversation) playUtterance(e.utterance);
    } else if (e.conversation === state.conversation) {
      if (state.loading?.id === e.conversation) state.loading.events.push(e);
      else showEvent(e);
    } else if (e.type === "activity" && e.event === "approval.requested") {
      notify("CodeRunner needs you", e.summary || "A task is waiting for you");
    }
    if (["started", "done", "failed", "cancelled"].includes(e.type) ||
        (e.type === "activity" && ["approval.requested", "approval.decided"].includes(e.event))) {
      if (["done", "failed", "cancelled"].includes(e.type) && e.conversation !== state.conversation)
        notify(e.type === "failed" ? "Task failed" : e.type === "cancelled" ? "Task stopped" :
          e.incomplete ? "Partial result" : "Task finished", trunc(e.reply || "", 120));
      loadConversations();
    }
    if (e.type === "title") {             // a thread got its short name: the list, and the header when it is open
      loadConversations();
      if (e.conversation === state.conversation) $("title").textContent = e.title;
    }
    refreshNow();
  };
  // Back after the assistant restarted (a model switch restarts it in a few seconds, too quickly for the offline
  // probe): the old window kept the previous model's name and a finished thread while a new task worked.
  source.onopen = () => {
    if (!listen.lost) return;
    listen.lost = false;
    loadModels();
    if (state.conversation && state.conversation !== "check") openConversation(state.conversation, $("title").textContent, true);
    else loadConversations();
  };
  source.onerror = () => { listen.lost = true; source.close(); setTimeout(listen, 2000); };
}

// In the desktop app the shell tells the owner (a click there opens the thread), even with this window closed.
function notify(title, body) {
  if (window.coderunnerShell?.notifies || document.hasFocus() || !("Notification" in window)) return;
  if (Notification.permission === "granted") new Notification(title, {body});
}

async function pollApprovals() {
  try {
    const items = await api("/api/approvals");
    const ids = new Set(items.map((a) => a.id));
    for (const id of state.approvals.keys()) if (!ids.has(id)) closeAsk(id, null);
    state.pending = ids;
  } catch { /* the daemon restarts now and then */ }
}

// ---- files attached to a task -----------------------------------------------------

const FILE_ICON = "M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z M14 3v5h5";
const CLIP_ICON = "M20.5 11.5l-8.2 8.2a5 5 0 0 1-7.1-7.1l8.5-8.5a3.4 3.4 0 0 1 4.8 4.8l-8.4 8.4a1.8 1.8 0 0 1-2.6-2.6l7.6-7.6";
const MAX_ATTACHED = 8;
const sizeText = (n) => n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e5 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(Math.round(n / 1000), 1)} KB`;
const mediaKind = (type) => /^image\/(?!svg)/.test(type) ? "image" : /^video\//.test(type) ? "video" : /^audio\//.test(type) ? "audio" : "file";

function pdfThumbnail(tile, file) {
  const url = fileURL(file);
  if (!url || !/\.pdf$/i.test(file.name) || file.size > (8 << 20)) return;
  const page = el("img", "att-page");
  page.loading = "lazy";
  page.alt = "";
  page.onerror = () => page.remove();
  page.src = url + "?page=1&thumbnail=1";
  tile.prepend(page);
}

// One keyboard-accessible target per file. The composer's remove button stays outside it.
function attachedFile(file, group) {
  const tile = el("button", "att-tile");
  tile.type = "button";
  tile.title = file.name;
  tile.setAttribute("aria-label", "Preview " + file.name);
  tile.onclick = () => previewFile(file, placeBrowser, group);
  const label = () => {
    const words = el("span", "att-words");
    const ext = file.name.match(/\.([a-z0-9]{1,6})$/i)?.[1]?.toUpperCase();
    const detail = [ext, Number.isFinite(file.size) && sizeText(file.size)].filter(Boolean);
    words.append(el("span", "att-name", file.name), el("span", "att-size", detail.join(" · ")));
    tile.replaceChildren(icon(FILE_ICON), words);
    tile.classList.remove("att-media");
    tile.classList.add("att-file");
  };
  const url = file.local ? file.thumbnail : fileURL(file);
  if (url && file.inline && ["image", "video"].includes(file.kind)) {
    const video = file.kind === "video", media = el(video ? "video" : "img");
    if (video) { media.muted = true; media.preload = "metadata"; }
    else { media.alt = file.name; media.loading = "lazy"; }
    media.onerror = label;
    media.src = url + (video ? "#t=0.1" : "");
    tile.classList.add("att-media");
    tile.appendChild(media);
    if (video) tile.appendChild(el("span", "wait-play"));
  } else {
    label();
    pdfThumbnail(tile, file);
  }
  return tile;
}

// What is waiting in the composer: each file is sent to the daemon as soon as it is chosen, and shown small
// with how far it has got. {file, id, tile, request, failed}
// Keep drafts in this window only. Upload callbacks and send receipts belong to the draft
// that started them, even after the owner has switched to a different conversation.
const drafts = new Map();
const newDraft = () => ({text: "", depth: "auto", filesOnly: null, files: [], sending: false});
let currentDraft = newDraft();
let waiting = currentDraft.files;

function usingLocalModel() {
  return state.status && destination(state.status).kind === "local";
}

function syncFileMode() {
  const control = $("filesOnly");
  const active = Boolean(currentDraft.filesOnly);
  const eligible = usingLocalModel();
  const blocked = active && !eligible;
  $("send").disabled = blocked || currentDraft.sending || waiting.some((item) => !item.id || item.failed);
  control.hidden = !active && !eligible;
  control.setAttribute("aria-pressed", String(active));
  control.disabled = state.steering || currentDraft.sending;
  $("talkBtn").disabled = active || $("input").readOnly;
  if ($("talkBtn").disabled && talk.open) closeTalk();
  const note = $("fileModeNote");
  note.hidden = !active;
  note.classList.toggle("blocked", blocked);
  if (blocked) $("dataDestination").setAttribute("aria-describedby", note.id);
  else $("dataDestination").removeAttribute("aria-describedby");
  const message = eligible
    ? "Only shared files on this computer will be searched and read. No web browsing or changes."
    : "Files only keeps this draft on your computer. Switch back to local processing in Settings to send it.";
  if (note.textContent !== message) note.textContent = message;
}

$("filesOnly").onclick = () => {
  currentDraft.filesOnly = !currentDraft.filesOnly;
  syncFileMode();
  $("input").focus();
};

function preferFileMode() {
  if (currentDraft.filesOnly == null && !$("input").value.trim() && !state.steering && usingLocalModel()) {
    currentDraft.filesOnly = true;
    syncFileMode();
  }
}

function switchDraft(id) {
  if (id === state.conversation) return;
  if (!$("bMenu").hidden) closeBrowserMenu();
  if (talk.pending) cancelTalkTurn();
  if (dictation.recorder) stopDictation(true);
  const input = $("input");
  currentDraft.text = input.value;
  if (currentDraft.text || waiting.length || currentDraft.sending || currentDraft.dictating ||
      currentDraft.depth !== "auto" || currentDraft.filesOnly === true) drafts.set(state.conversation, currentDraft);
  else drafts.delete(state.conversation);
  currentDraft = drafts.get(id) || newDraft();
  drafts.delete(id);
  waiting = currentDraft.files;
  input.value = currentDraft.text;
  $("attachments").replaceChildren(...waiting.map((item) => item.tile));
  refreshComposer();
}

function discardDraft(id) {
  const draft = drafts.get(id);
  if (!draft) return;
  for (const item of [...draft.files]) dropWaiting(item, draft);
  drafts.delete(id);
}

function refreshComposer() {
  $("attachments").hidden = !waiting.length;
  syncFileMode();
  grow();
}

function flagMissing(item) {
  item.failed = "File unavailable";
  item.tile.classList.add("failed");
  item.tile.title = item.file.name + " · Remove this file or attach a new copy";
  const label = item.tile.querySelector(".att-size");
  if (label) label.textContent = item.failed;
}

function dropWaiting(item, draft = currentDraft) {
  const index = draft.files.indexOf(item);
  if (index < 0) return;
  item.request?.abort();
  if (item.preview) URL.revokeObjectURL(item.preview);
  item.tile.remove();
  draft.files.splice(index, 1);
  if (currentDraft === draft) refreshComposer();
}

function attach(files) {
  const draft = currentDraft;
  for (const file of files) {
    if (waiting.length >= MAX_ATTACHED) { notice(`At most ${MAX_ATTACHED} files to a message.`); break; }
    const kind = mediaKind(file.type), name = file.name || `pasted.${(file.type.split("/")[1] || "bin").replace(/\W.*/, "")}`;
    const item = {file, id: "", failed: "", preview: kind === "image" || kind === "video" ? URL.createObjectURL(file) : ""};
    const tile = item.tile = el("div", "wait " + kind), remove = el("button", "wait-remove", "×"), bar = el("span", "wait-bar");
    remove.type = "button"; remove.title = "Remove"; remove.setAttribute("aria-label", `Remove ${name}`);
    remove.onclick = () => dropWaiting(item, draft);
    const staged = {name, size: file.size, kind, inline: true, local: file, thumbnail: item.preview};
    tile.appendChild(attachedFile(staged));
    tile.title = `${name} · ${sizeText(file.size)}`;
    tile.append(bar, remove);
    $("attachments").appendChild(tile);
    waiting.push(item);
    const request = item.request = new XMLHttpRequest();
    request.open("POST", "/api/uploads");
    request.setRequestHeader("X-CodeRunner", "1");
    request.setRequestHeader("X-File-Name", encodeURIComponent(name));
    request.setRequestHeader("Content-Type", file.type || "application/octet-stream");
    request.upload.onprogress = (event) => { if (event.lengthComputable) bar.style.width = `${event.loaded / event.total * 100}%`; };
    // A file that was not kept says so in words, not only in the colour of its tile.
    const fail = (why) => {
      if (!draft.files.includes(item)) return;
      item.failed = why; tile.classList.add("failed"); tile.title = `${name}: ${why}`; refreshComposer();
      if (draft === currentDraft) notice(`${name} was not attached. ${why}`);
    };
    request.onload = () => {
      let data = {};
      try { data = JSON.parse(request.responseText); } catch { /* not ours */ }
      if (request.status >= 300 || !data.id) return fail(data.error || "It was not kept.");
      item.id = data.id;
      staged.id = data.id;
      pdfThumbnail(tile.querySelector(".att-tile"), staged);
      tile.classList.add("kept");
      refreshComposer();
    };
    request.onerror = () => fail("The upload did not go through.");
    request.send(file);
  }
  refreshComposer();
  $("input").focus();
}

$("attach").appendChild(icon(CLIP_ICON));
$("attach").onclick = () => $("filePick").click();
$("filePick").onchange = () => { attach([...$("filePick").files]); $("filePick").value = ""; };
$("input").addEventListener("paste", (event) => {
  const files = [...(event.clipboardData?.files || [])];
  if (files.length) { event.preventDefault(); attach(files); }
});
// Files dragged over the window are attached wherever they are dropped.
let dragging = 0;
const carriesFiles = (event) => [...(event.dataTransfer?.types || [])].includes("Files") && !$("composer").hidden;
window.addEventListener("dragenter", (event) => { if (carriesFiles(event)) { dragging += 1; $("main").classList.add("dropping"); } });
window.addEventListener("dragleave", (event) => { if (carriesFiles(event) && --dragging <= 0) { dragging = 0; $("main").classList.remove("dropping"); } });
window.addEventListener("dragover", (event) => { if (carriesFiles(event)) event.preventDefault(); });
window.addEventListener("drop", (event) => {
  if (!carriesFiles(event)) return;
  event.preventDefault();
  dragging = 0;
  $("main").classList.remove("dropping");
  attach([...event.dataTransfer.files]);
});

// ---- composer ------------------------------------------------------------------

const emptyState = $("empty");
$("composer").onsubmit = async (event) => {
  event.preventDefault();
  const draft = currentDraft, conversation = state.conversation;
  if (draft.sending || state.setup || conversation === "check") return;
  if (draft.filesOnly && !usingLocalModel()) {
    $("dataDestination").focus();
    return;
  }
  if ([...state.views.values()].some(view => view.oneOff && view.status === "running")) {
    notice("A remote retry is running. Wait for it or start a new local task.");
    return;
  }
  const original = $("input").value, message = original.trim();
  const files = [...draft.files], attachments = files.map((item) => item.id);
  const failed = files.find((item) => item.failed);
  if (failed) { notice(`${failed.file.name || "A file"} was not attached. Remove it or try again.`); return; }
  if ((!message && !files.length) || files.some((item) => !item.id)) return;
  const depth = state.steering ? "auto" : currentDraft.depth;
  draft.sending = true;
  refreshComposer();
  try {
    const task = await api("/api/tasks", {method: "POST",
      body: JSON.stringify({message, conversation: conversation || "", attachments, require_attachments: true,
                            depth, files_only: Boolean(draft.filesOnly)})});
    for (const item of files) dropWaiting(item, draft);
    if (currentDraft !== draft) {
      if (draft.text === original) draft.text = "";
      if (draft.depth === depth) draft.depth = "auto";
      if (!draft.text && !draft.files.length && !draft.dictating && draft.depth === "auto") drafts.delete(conversation);
      loadConversations();
      return;
    }
    if ($("input").value === original) $("input").value = "";
    if (currentDraft.depth === depth) currentDraft.depth = "auto";
    if (task.steer && !attachments.length) state.views.get(task.id)?.addSteer({id: task.steer, text: message});
    draft.sending = false;
    if (task.conversation !== conversation) {
      draft.filesOnly = null;
      await openConversation(task.conversation, message || "Attached files");
    }
  } catch (err) {
    for (const position of err.missingAttachments || []) {
      const item = files[position - 1];
      if (item) flagMissing(item);
    }
    if (currentDraft === draft) notice(err.message);
  } finally { draft.sending = false; refreshComposer(); }
};
function grow() {
  const i = $("input");
  i.style.height = "auto";
  i.style.height = Math.min(i.scrollHeight, 200) + "px";
  $("send")?.classList.toggle("ready", Boolean(i.value.trim() || waiting.length));
}
$("input").addEventListener("input", grow);
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("composer").requestSubmit(); }
});
// ---- dictation ----------------------------------------------------------------------
// The owner speaks a task instead of typing it. The recording goes to the daemon (POST /api/voice), which
// transcribes it on this computer; the words are put in the box for the owner to read and send themselves.
const MIC_ICON = "M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3z M6 11a6 6 0 0 0 12 0 M12 17v4";
const STOP_ICON = "M8 8h8v8H8z";
const DICTATION_S = 180;                  // one dictation: three minutes is a megabyte, far under the daemon's limit
const NO_MICROPHONE = "CodeRunner cannot use the microphone. Allow it in System Settings, Privacy & Security, Microphone.";
const dictation = {recorder: null, stream: null, audio: null, chunks: [], started: 0, timer: null, keep: true, busy: false};
const setMic = (d, label) => { $("mic").replaceChildren(icon(d)); $("mic").setAttribute("aria-label", label); };
setMic(MIC_ICON, "Dictate");

async function startDictation() {
  const draft = currentDraft;
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({audio: true}); }
  catch (err) { notice(err?.name === "NotFoundError" ? "No microphone was found on this computer." : NO_MICROPHONE); return; }
  if (draft !== currentDraft || dictation.recorder) { stream.getTracks().forEach((t) => t.stop()); return; }
  draft.dictating = true;
  const recorder = new MediaRecorder(stream);
  Object.assign(dictation, {recorder, stream, chunks: [], started: Date.now(), keep: true});
  recorder.ondataavailable = (event) => { if (event.data.size) dictation.chunks.push(event.data); };
  recorder.onstop = () => finishDictation(recorder.mimeType, draft);
  recorder.start(1000);
  // A small live level, so the owner sees it hears them.
  try {
    const audio = new AudioContext(), meter = audio.createAnalyser(), heard = new Uint8Array(512);
    meter.fftSize = 512;
    audio.createMediaStreamSource(stream).connect(meter);
    dictation.audio = audio;
    dictation.level = () => {
      meter.getByteTimeDomainData(heard);
      let sum = 0;
      for (const v of heard) sum += (v - 128) * (v - 128);
      return Math.min(1, Math.sqrt(sum / heard.length) / 40);
    };
  } catch { dictation.level = () => 0; }
  setMic(STOP_ICON, "Stop dictating");
  $("mic").classList.add("recording");
  $("micState").hidden = false;
  $("micState").classList.remove("working");
  dictation.timer = setInterval(() => {
    const seconds = (Date.now() - dictation.started) / 1000;
    $("micTime").textContent = clock(seconds).replace(/^(\d+)s$/, (m, s) => `0:${s.padStart(2, "0")}`);
    $("micLevel").style.transform = `scaleX(${Math.max(0.06, dictation.level()).toFixed(2)})`;
    if (seconds >= DICTATION_S) { notice("Stopped at three minutes, the longest one dictation can be."); stopDictation(true); }
  }, 120);
  document.addEventListener("keydown", dictationKeys, true);
}

function dictationKeys(event) {                       // Enter stops and keeps; Escape discards
  if (event.key !== "Enter" && event.key !== "Escape") return;
  event.preventDefault(); event.stopPropagation();
  stopDictation(event.key === "Enter");
}

function stopDictation(keep) {
  if (!dictation.recorder) return;
  dictation.keep = keep;
  clearInterval(dictation.timer);
  document.removeEventListener("keydown", dictationKeys, true);
  const recorder = dictation.recorder;
  dictation.recorder = null;
  if (recorder.state !== "inactive") recorder.stop(); else finishDictation(recorder.mimeType);
  dictation.stream?.getTracks().forEach((track) => track.stop());
  dictation.audio?.close().catch(() => {});
}

async function finishDictation(kind, draft) {
  const idle = () => {
    draft.dictating = false;
    dictation.busy = false;
    setMic(MIC_ICON, "Dictate");
    $("mic").classList.remove("recording");
    $("mic").disabled = false;
    $("micState").hidden = true;
  };
  const sound = new Blob(dictation.chunks, {type: kind || "audio/webm"});
  dictation.chunks = [];
  if (!dictation.keep) { idle(); return; }
  if (!sound.size) { idle(); notice("Nothing was heard. Try again, closer to the microphone."); return; }
  dictation.busy = true;
  setMic(MIC_ICON, "Transcribing");
  $("mic").classList.remove("recording");
  $("mic").disabled = true;
  $("micState").classList.add("working");
  $("micTime").textContent = "Transcribing…";
  let said = "", wrong = "";
  try {
    const response = await fetch("/api/voice", {method: "POST", credentials: "same-origin", body: sound,
                                                headers: {"X-CodeRunner": "1", "Content-Type": sound.type}});
    const data = await response.json().catch(() => ({}));
    if (response.status === 503) wrong = "Voice is not set up on this computer yet.";
    else if (response.status === 413) wrong = "That recording is too long. Dictate up to three minutes at a time.";
    else if (!response.ok) wrong = "That could not be turned into words. Try again.";
    else said = String(data.text || "").trim();
  } catch { wrong = "That could not be turned into words. Try again."; }
  idle();
  if (wrong) { notice(wrong); return; }
  if (!said) { notice("Nothing was heard. Try again, closer to the microphone."); return; }
  if (draft !== currentDraft) {
    draft.text = (draft.text.trimEnd() + " " + said).trim();
    return;
  }
  // Into the box where the cursor is, for the owner to read and send; a second dictation goes on from there.
  const box = $("input"), at = box.selectionStart ?? box.value.length, before = box.value.slice(0, at);
  box.setRangeText((before && !/\s$/.test(before) ? " " : "") + said, at, box.selectionEnd ?? at, "end");
  box.dispatchEvent(new Event("input", {bubbles: true}));
  box.focus();
}

$("mic").onclick = () => { if (dictation.recorder) stopDictation(true); else if (!dictation.busy) startDictation(); };

// ---- Talk and spoken replies ---------------------------------------------------------------
// Talk: hold the strip (or Space) and speak. The words are transcribed on this computer (POST /api/voice) and
// sent as a task in the open thread, as if typed: the assistant does the work with its tools. While it works,
// the daemon says what it is doing (voice/narrator.py), and the strip shows the same: working, needs you,
// speaking. Speaking again while it works goes to the task, as a typed message would.
const TALK_ICON = "M6 10v4 M9 7v10 M12 5v14 M15 8v8 M18 10v4";
const SPEAKER_ICON = "M11 5L6 9H3v6h3l5 4V5z M16 9a4 4 0 0 1 0 6 M18.5 7a7 7 0 0 1 0 10";
const SPEAKER_OFF_ICON = "M11 5L6 9H3v6h3l5 4V5z M16 9l5 6 M21 9l-5 6";
const TALK_READY = "Hold to talk, or hold Space";
const FINAL_SPEECH = new Set(["done", "failed", "cancelled", "listen", "interim", "talk"]);
const talk = {open: false, want: false, recorder: null, stream: null, pending: null, meter: null, timer: null,
              sending: false, conversations: new Set(), base: ["Ready", TALK_READY]};
const speechPlayer = {audio: null, source: null, id: "", queue: [], text: ""};

function setTalkUi(label, caption) {
  const strip = $("talkStrip");
  strip.dataset.state = label.toLowerCase().replace(/\s+/g, "-");
  $("talkState").textContent = label;
  $("talkCaption").textContent = caption || "";
  $("talkCaption").classList.toggle("reply", label === "Speaking");
  $("talkHold").disabled = talk.sending;
  $("talkHold").setAttribute("aria-label", label === "Listening" ? "Release to send" : "Hold to talk");
}

// What the task is doing; shown whenever nothing is being said or heard.
function talkBase(label, caption) {
  talk.base = [label, caption];
  if (talk.open && !talk.recorder && !talk.sending && !speechPlayer.source) setTalkUi(label, caption);
}

function setTalkLevel(level) {
  $("talkStrip")?.style.setProperty("--talk-level", Math.max(0.12, Math.min(1, level)).toFixed(3));
}

function syncSpeakToggle(on) {
  const btn = $("speakToggle");
  if (!btn) return;
  btn.classList.toggle("on", Boolean(on));
  btn.setAttribute("aria-pressed", on ? "true" : "false");
  if (!btn.classList.contains("playing")) drawSpeakToggle();
}

function drawSpeakToggle() {
  const btn = $("speakToggle"), on = btn.classList.contains("on");
  if (btn.classList.contains("playing")) {
    btn.replaceChildren(icon(SPEAKER_ICON), el("span", "speak-label", "Stop"));
    btn.title = "Stop speaking";
    btn.setAttribute("aria-label", "Stop speaking");
  } else {
    btn.replaceChildren(icon(on ? SPEAKER_ICON : SPEAKER_OFF_ICON));
    btn.title = on ? "Spoken replies are on" : "Spoken replies are off";
    btn.setAttribute("aria-label", "Spoken replies");
  }
}

function talkFollow(action, conversations) {
  const list = [...conversations].filter((c) => String(c).startsWith("app:"));
  if (!list.length) return;
  api("/api/voice/talk", {method: "POST", body: JSON.stringify({action, conversations: list})}).catch(() => {});
}

function openTalk() {
  if (talk.open) { closeTalk(); return; }
  talk.open = true;
  $("talkStrip").hidden = false;
  $("talkBtn").classList.add("on");
  const busy = [...state.running.values()].some((r) => r.conversation === state.conversation);
  talk.base = busy ? ["Working", "…"] : ["Ready", TALK_READY];
  setTalkUi(...talk.base);
  setTalkLevel(0.18);
  if (state.conversation) { talk.conversations.add(state.conversation); talkFollow("open", [state.conversation]); }
}

// A recording owns its audio and all later callbacks. Ending Talk or leaving
// the thread invalidates it even if the microphone or decoder resolves late.
function cancelTalkTurn() {
  talk.pending?.abort();
  talk.pending = null;
  talk.want = false;
  stopTalkRecording(false);
  talk.sending = false;
  if (talk.open) talkBase("Ready", TALK_READY);
}

function closeTalk() {
  talk.open = false;
  cancelTalkTurn();
  clearSpeech();
  talkFollow("close", talk.conversations);
  talk.conversations.clear();
  $("talkStrip").hidden = true;
  $("talkBtn")?.classList.remove("on");
}

async function talkHold(start) {
  if (!talk.open) return;
  if (!start) {
    if (talk.want && !talk.recorder) { cancelTalkTurn(); return; }
    talk.want = false;
    stopTalkRecording(true);
    return;
  }
  if (talk.recorder || talk.sending || talk.want) return;
  const turn = talk.pending = new AbortController();
  talk.want = true;
  clearSpeech();                                    // the owner talks: the assistant stops
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({audio: true}); }
  catch (err) {
    if (turn.signal.aborted) return;
    cancelTalkTurn();
    notice(err?.name === "NotFoundError" ? "No microphone was found on this computer." : NO_MICROPHONE);
    return;
  }
  if (turn.signal.aborted) { stream.getTracks().forEach((t) => t.stop()); return; }   // let go meanwhile
  const recorder = new MediaRecorder(stream);
  const chunks = [];
  Object.assign(talk, {recorder, stream, started: Date.now()});
  recorder.ondataavailable = e => { if (!turn.signal.aborted && e.data.size) chunks.push(e.data); };
  const conversation = state.conversation;
  recorder.onstop = () => {
    if (turn.signal.aborted) return;
    if (talk.recorder === recorder) { cancelTalkTurn(); return; }
    sendTalk(new Blob(chunks, {type: recorder.mimeType || "audio/webm"}), conversation, turn.signal);
  };
  recorder.start(250);
  try {
    const audio = new AudioContext(), meter = audio.createAnalyser(), heard = new Uint8Array(512);
    meter.fftSize = 512;
    audio.createMediaStreamSource(stream).connect(meter);
    talk.meter = audio;
    talk.timer = setInterval(() => {
      meter.getByteTimeDomainData(heard);
      let sum = 0; for (const v of heard) sum += (v - 128) * (v - 128);
      setTalkLevel(Math.min(1, Math.sqrt(sum / heard.length) / 40));
      if (Date.now() - talk.started > DICTATION_S * 1000) talkHold(false);
    }, 80);
  } catch {}
  setTalkUi("Listening", "Release to send");
}

function stopTalkRecording(keep) {
  clearInterval(talk.timer); talk.timer = null;
  talk.meter?.close().catch(() => {}); talk.meter = null;
  const recorder = talk.recorder;
  talk.recorder = null;
  if (!recorder) return;
  talk.sending = keep;
  if (keep) setTalkUi("Sending", "…");
  if (recorder.state !== "inactive") recorder.stop();
  talk.stream?.getTracks().forEach((t) => t.stop());
  talk.stream = null;
  setTalkLevel(0.18);
}

async function sendTalk(sound, conversation, signal) {
  const done = (label, caption) => {
    if (signal.aborted) return;
    talk.pending = null;
    talk.sending = false;
    if (talk.open) setTalkUi(label, caption);
  };
  if (sound.size < 2000) { done(...talk.base); return; }        // a tap, not words
  // LFM3-Omni hears it and answers at once; the work, if any, starts as a task in this thread.
  let turn = null;
  try {
    const at = conversation ? `?conversation=${encodeURIComponent(conversation)}` : "";
    const response = await fetch(`/api/voice/turn${at}`, {method: "POST", credentials: "same-origin", signal, body: sound,
                                                         headers: {"X-CodeRunner": "1", "Content-Type": sound.type}});
    const data = await response.json().catch(() => ({}));
    if (signal.aborted) return;
    if (response.ok) turn = data;
    else if (response.status !== 503) { done(...talk.base); notice(data.error || "That could not be heard. Try again."); return; }
  } catch { if (signal.aborted) return; done(...talk.base); notice("That could not be heard. Try again."); return; }
  if (!turn) turn = await talkByDictation(sound, conversation, signal);                  // where the voice model cannot hear
  if (signal.aborted) return;
  if (turn?.review_task) {
    try {
      turn.task = await api("/api/tasks", {method: "POST", signal,
        body: JSON.stringify({message: turn.heard, conversation: turn.conversation, talk: true})});
      if (signal.aborted) return;
    } catch (err) { if (signal.aborted) return; done(...talk.base); notice(err.message); return; }
  }
  if (!turn) { done(...talk.base); return; }
  if (conversation !== state.conversation) { done(...talk.base); loadConversations(); return; }
  if (turn.say) playUtterance({...turn.say, kind: "talk"});
  const task = turn.task;
  if (task) {
    talk.conversations.add(task.conversation);
    if (task.steer) state.views.get(task.id)?.addSteer({id: task.steer, text: turn.heard});
    talk.base = ["Working", `“${trunc(turn.heard, 80)}”`];
  } else if (!talk.base[0] || talk.base[0] === "Ready") talk.base = ["Ready", `“${trunc(turn.heard, 80)}”`];
  const where = task?.conversation || turn.conversation;
  done(...talk.base);
  if (task && where && where !== state.conversation) await openConversation(where, turn.heard);
  if (turn.say && talk.open && !talk.pending && speechPlayer.id === turn.say.id) setTalkUi("Speaking", turn.say.text);
}

async function talkByDictation(sound, conversation, signal) {
  let heard = "";
  try {
    const response = await fetch("/api/voice", {method: "POST", credentials: "same-origin", signal, body: sound,
                                                headers: {"X-CodeRunner": "1", "Content-Type": sound.type}});
    heard = response.ok ? String((await response.json().catch(() => ({}))).text || "").trim() : "";
  } catch {}
  if (signal.aborted) return null;
  if (!heard) { notice("Nothing was heard. Hold the strip while you speak."); return null; }
  try {
    const task = await api("/api/tasks", {method: "POST", signal,
      body: JSON.stringify({message: heard, conversation: conversation || "", talk: true})});
    return {heard, say: null, task, conversation: task.conversation};
  } catch (err) { if (!signal.aborted) notice(err.message); return null; }
}

// The open thread's events, as the strip shows them.
function talkSees(e) {
  if (!talk.open || e.conversation !== state.conversation) return;
  if (e.type === "started" || e.type === "resumed") talkBase("Working", talk.base[0] === "Working" ? talk.base[1] : "…");
  else if (e.type === "note" && e.text) talkBase("Working", trunc(String(e.text).split(/(?<=[.!?])\s/)[0], 90));
  else if (e.type === "activity" && e.event === "approval.requested") talkBase("Needs you", trunc(e.summary || "Waiting for your OK", 90));
  else if (e.type === "activity" && e.event === "browser.handoff") talkBase("Needs you", trunc(e.reason || "Finish this on the screen", 90));
  else if (e.type === "activity" && e.event === "approval.decided") talkBase("Working", "…");
  else if (["done", "failed", "cancelled"].includes(e.type)) talkBase("Ready", TALK_READY);
}

$("talkBtn").replaceChildren(icon(TALK_ICON));
$("talkBtn").onclick = () => openTalk();
$("talkHold").onpointerdown = (e) => { e.preventDefault(); $("talkHold").setPointerCapture?.(e.pointerId); talkHold(true); };
$("talkHold").onpointerup = (e) => { e.preventDefault(); talkHold(false); };
$("talkHold").onpointercancel = () => { if (talk.want) cancelTalkTurn(); };
$("talkEnd").onclick = () => closeTalk();
const typing = (target) => target instanceof HTMLElement && (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName));
document.addEventListener("keydown", (e) => {
  if ($("talkStrip").hidden || typing(e.target)) return;
  if (e.code === "Space") { e.preventDefault(); if (!e.repeat) talkHold(true); }
  else if (e.key === "Escape" && !document.querySelector(".set-backdrop")) closeTalk();
});
document.addEventListener("keyup", (e) => {
  if ($("talkStrip").hidden || e.code !== "Space" || typing(e.target)) return;
  e.preventDefault(); talkHold(false);
});

// Spoken lines play one after another; a newer progress line replaces one still waiting, answers always wait
// their turn. Nothing plays over the owner while they talk.
function playUtterance(meta) {
  if (!meta?.id || meta.id === speechPlayer.id || speechPlayer.queue.some((m) => m.id === meta.id)) return;
  if (!FINAL_SPEECH.has(meta.kind)) speechPlayer.queue = speechPlayer.queue.filter((m) => FINAL_SPEECH.has(m.kind));
  speechPlayer.queue.push(meta);
  if (!speechPlayer.source && !talk.recorder && !talk.want) playNext();
}

async function playNext() {
  const meta = speechPlayer.queue.shift();
  if (!meta) { setSpeaking(false); return; }
  speechPlayer.id = meta.id;
  let buf, rate = meta.rate || 24000;
  try {
    const res = await fetch(`/api/voice/speech/${meta.id}`, {credentials: "same-origin", headers: {"X-CodeRunner": "1"}});
    if (!res.ok) throw new Error("gone");
    buf = await res.arrayBuffer();
    rate = Number((/rate=(\d+)/.exec(res.headers.get("content-type") || "") || [])[1] || rate);
  } catch { playNext(); return; }
  if (speechPlayer.id !== meta.id || talk.recorder || talk.want) return;      // stopped meanwhile
  const ctx = new AudioContext({sampleRate: rate});
  const samples = new Int16Array(buf, 0, buf.byteLength >> 1);
  const audioBuf = ctx.createBuffer(1, Math.max(1, samples.length), rate);
  const ch = audioBuf.getChannelData(0);
  for (let i = 0; i < samples.length; i++) ch[i] = samples[i] / 32768;
  const src = ctx.createBufferSource();
  src.buffer = audioBuf;
  src.connect(ctx.destination);
  speechPlayer.audio = ctx; speechPlayer.source = src; speechPlayer.text = meta.text || "";
  setSpeaking(true);
  src.onended = () => {
    if (speechPlayer.source !== src) return;
    speechPlayer.source = null; speechPlayer.audio = null;
    ctx.close().catch(() => {});
    playNext();
  };
  src.start();
}

function stopUtterance() {
  const {source, audio} = speechPlayer;
  speechPlayer.source = null; speechPlayer.audio = null;
  try { source?.stop(); } catch {}
  audio?.close().catch(() => {});
}

function clearSpeech() {
  speechPlayer.queue = [];
  stopUtterance();
  setSpeaking(false);
}

function setSpeaking(on) {
  const btn = $("speakToggle");
  btn.classList.toggle("playing", on);
  btn.hidden = on ? false : !state.voiceOmni?.ready;
  drawSpeakToggle();
  if (!talk.open || talk.recorder || talk.sending) return;
  if (on) setTalkUi("Speaking", speechPlayer.text);
  else setTalkUi(...talk.base);
}

async function toggleSpeakTasks() {
  if ($("speakToggle").classList.contains("playing")) { clearSpeech(); return; }
  const on = !$("speakToggle").classList.contains("on");
  try {
    await api("/api/voice/settings", {method: "POST", body: JSON.stringify({action: "config", speak_tasks: on})});
    syncSpeakToggle(on);
    if (state.voiceOmni) state.voiceOmni.speak_tasks = on;
  } catch (err) { notice(err.message); }
}
drawSpeakToggle();
$("speakToggle").onclick = () => toggleSpeakTasks();

refreshStarters();         // the starters from the first paint, not only after "New task"
// Shortcut hints name the keys of the machine the app runs on: ⌘ on a Mac, Ctrl anywhere else.
if (!/Mac/i.test(navigator.platform || "")) {
  for (const node of document.querySelectorAll(".nav-kbd")) node.textContent = node.textContent.replace("⌘", "Ctrl+");
  for (const node of document.querySelectorAll("[title*='⌘']")) node.title = node.title.replace("⌘", "Ctrl+");
}
$("newTask").onclick = () => openConversation(null);
document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "n") { e.preventDefault(); openConversation(null); }
  // Escape in the terminal is the shell's (vim, less), not the big screen's.
  if (e.key === "Escape" && $("shell").classList.contains("expanded") && !control && !e.target.closest?.("#term")) setExpanded(false);
});

// ---- the computer ----------------------------------------------------------------

let rfb = null;
let control = false;
let retry = null;

let screenNoteTimer = null;
let screenWord = "";                // why there is no screen, while there is none
function setNote(text) {
  const note = $("screenNote");
  note.replaceChildren();
  if (text) note.append(icon(NAV_ICONS.monitor), el("span", "", text));
  $("screenStage").classList.toggle("awaiting-screen", Boolean(text));
}
function setScreenWord(word) {
  if (screenWord !== word) scheduleDeck();
  screenWord = word;
  $("computerState").textContent = word;
}

// The daemon keeps the computer up by itself (started, repaired, given its desktop): there is nothing here to press.
// While there is no screen the panel says only how that stands, and looks again, less often the longer it waits.
let screenWait = 2000;
const SCREEN_WORDS = {failed: "Unavailable", disk_full: "Low disk space", absent: "Not installed", disabled: "Off"};
async function connectScreen() {
  clearTimeout(retry);
  let info;
  try { info = await api("/api/computer", {method: "POST", body: "{}"}); }
  catch {                             // the daemon is away: the line above the thread says so, and it comes back
    setNote("Reconnecting to the screen…");
    setScreenWord("Reconnecting");
    retry = setTimeout(connectScreen, 4000);
    return;
  }
  if (info.note) noteOnce(info.note);
  if (!info.available || !info.running) {
    setNote(info.message || "Getting the sandbox ready…");
    setScreenWord(SCREEN_WORDS[info.state] || "Getting ready");
    const resting = info.state in SCREEN_WORDS;
    screenWait = resting ? 30000 : Math.min(screenWait * 1.5, 15000);
    retry = setTimeout(connectScreen, screenWait);
    return;
  }
  screenWait = 2000;
  const url = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/computer/screen`;
  screenWord = "";
  rfb = new RFB($("screen"), url, {credentials: {password: info.password}, wsProtocols: ["binary"], shared: true});
  rfb.scaleViewport = true;
  rfb.resizeSession = false;
  rfb.background = "#0d0d0c";
  rfb.viewOnly = !control;
  rfb.focusOnClick = control;
  // A connection that opens but never finishes (no picture, no close) is given up on and made again: without this
  // the panel could say "Reconnecting" for as long as nothing closed it.
  const mine = rfb;
  const watchdog = setTimeout(() => { if (rfb === mine && !mine.connected) mine.disconnect(); }, 12000);
  rfb.addEventListener("connect", () => {
    clearTimeout(watchdog); mine.connected = true; clearTimeout(screenNoteTimer);
    setNote(""); showSwitch(true); refreshNow(); syncVncRatio(); scheduleDeck();
    api("/api/status").then((st) => {
      if (st && typeof st === "object") { state.status = st; scheduleDeck(); }
    }).catch(() => {});
  });
  rfb.addEventListener("desktopname", () => syncVncRatio());
  rfb.addEventListener("credentialsrequired", () => rfb.sendCredentials({password: info.password}));
  rfb.addEventListener("disconnect", () => {
    clearTimeout(watchdog);
    if (rfb !== mine) return;
    rfb = null;
    showSwitch(false);
    // A drop that is over in a moment is not announced; one that lasts says so.
    clearTimeout(screenNoteTimer);
    screenNoteTimer = setTimeout(() => { if (!rfb?.connected) { setNote("Reconnecting to the screen…"); setScreenWord("Reconnecting"); } }, 3000);
    retry = setTimeout(connectScreen, 1500);
  });
}

// Taking control is only offered while the screen is connected: with no screen there is nothing to take, and the
// tasks would wait for an owner who cannot see them.
function showSwitch(connected) {
  $("control").hidden = !connected || view !== "screen" || !$("shotFallback").hidden;
  if (!connected && control) setControl(false);
}
function setControl(on) {
  if (on && (!rfb?.connected || !$("shotFallback").hidden)) on = false;
  control = on;
  $("watching").classList.toggle("on", !on);
  $("takeControl").classList.toggle("on", on);
  $("screenWrap").classList.toggle("in-control", on);
  if (rfb) { rfb.viewOnly = !on; rfb.focusOnClick = on; if (on) rfb.focus(); }
  refreshNow();
  scheduleDeck();
  tellControl(on);
}
// The daemon is told too: while the owner has the screen, the tasks' browser steps wait for them. If it does not
// answer, the switch still works for the screen.
function tellControl(on) {
  api("/api/control", {method: "POST", body: JSON.stringify({on})}).catch(() => {});
}
function setExpanded(on) {
  if (!on && control) setControl(false);     // leaving the big screen hands it back
  $("shell").classList.toggle("expanded", on);
  $("expand").replaceChildren(icon(on ? SHRINK_ICON : EXPAND_ICON));
  $("expand").title = on ? "Restore split view" : "Expand workspace";
  $("expand").setAttribute("aria-label", $("expand").title);
}
// The sandbox is part of every task. Ignore legacy hidden-pane and tab preferences.
// A narrow window uses the sidebar as a drawer over chat, never over the workspace.
const PANES_KEY = "coderunner.panes";
function savedPanes() { try { return JSON.parse(localStorage.getItem(PANES_KEY) || "{}") || {}; } catch { return {}; } }
const compactLayout = window.matchMedia("(max-width: 1049px)");
function fitPanes() {
  showSidebar(!compactLayout.matches && savedPanes().sidebar !== false, false);
}
function showSidebar(on, remember = true) {
  if (remember && !compactLayout.matches) {
    try { localStorage.setItem(PANES_KEY, JSON.stringify({sidebar: on})); } catch { /* private window */ }
  }
  $("shell").classList.toggle("no-sidebar", !on);
  $("toggleSidebar").setAttribute("aria-expanded", String(on));
  placeBrowser();
}
compactLayout.addEventListener("change", fitPanes);
$("main").addEventListener("pointerdown", () => {
  if (compactLayout.matches && !$("shell").classList.contains("no-sidebar")) showSidebar(false);
});

// ---- following the task: the panel shows where it works ------------------------------
// While a task of the open thread works, the panel turns to where it is: its terminal for a command, its screen
// for the browser, its code for a file it writes. A tab the owner picks holds for the rest of that task.
const follow = {paused: ""};

function ownerPicked() {
  const mine = [...state.running.entries()].find(([, run]) => run.conversation === state.conversation);
  if (mine) {
    follow.paused = mine[0];
    $("followTask").hidden = false;
  }
}

function followTo(tool, task) {
  const run = state.running.get(task);
  if (!run || run.conversation !== state.conversation || follow.paused === task || control) return;
  const surface = toolSurface(tool);
  const macActive = shellBrowser && (browserState.tabs || []).some((t) => t.assistant);
  if (surface === "code" && !code.files.size) return;  // wait for the first file, keep the current tab
  const next = surface === "terminal" ? "terminal"
    : surface === "code" ? "code"
    : String(tool).startsWith("browser_") ? (macActive ? "browser" : "screen")
    : "";
  if (!next) return;
  if (next !== view) setView(next);
}

// The interactive PTY belongs to the owner. The assistant's separate shell and Python
// sessions report through task events. Never replay their input in the owner's shell.
const commands = {rows: [], interactive: false, task: ""};

function backgroundCommand(entry) {
  return /^Started job |^Job \S+ \(running\)/.test(entry.preview);
}

function commandStep(entry, task) {
  if (commands.task !== task) {
    commands.task = task;
    commands.rows = [];
    if (follow.paused !== task) commands.interactive = false;
  }
  entry.command = entry.sub || entry.title;
  commands.rows.unshift(entry);
  commands.rows.length = Math.min(commands.rows.length, 12);
  if (view === "terminal") drawCommands();
}

function drawCommands() {
  const available = commands.rows.length > 0;
  const log = $("commandLog"), own = commands.interactive || !available;
  $("term").hidden = view !== "terminal" || !own;
  $("termSwitch").hidden = view !== "terminal" || !available;
  $("termShell").setAttribute("aria-pressed", String(own));
  $("termOutput").setAttribute("aria-pressed", String(!own));
  log.hidden = view !== "terminal" || own;
  if (log.hidden) {
    if (!$("term").hidden) openTerminal();
    return;
  }
  log.replaceChildren(...commands.rows.map(entry => {
    const row = el("section", "command-row " + entry.state);
    const what = entry.name === "run_python" ? "Python" : entry.name === "shell_job" ? "Background job" : "Shell";
    const state = entry.state === "running" ? "Running" : entry.state === "err" ? "Failed" :
      entry.state === "unknown" ? "No result" : backgroundCommand(entry) ? "In background" : "Finished";
    const head = el("div", "command-head");
    head.append(el("span", "", what), el("span", "", state));
    row.append(head, el("code", "", entry.command));
    if (entry.preview) row.appendChild(el("pre", "", entry.preview));
    return row;
  }));
}

// ---- Code: the files the task writes on its computer ------------------------------
// Each write_file and edit_file arrives with the file as it now is; files a command made are named, and read from
// the sandbox when opened. Shown as text, read-only: nothing here runs or renders what the assistant wrote.
// A tab is keyed by the file's name as the owner knows it (e.name: the workspace by one name where its two names are
// one folder); file.at is the path it is read again from, which the sandbox gave.
const code = {conversation: "", files: new Map(), open: "", picked: false};

function codeReset(conversation) {
  if (code.conversation === conversation) return;
  Object.assign(code, {conversation, files: new Map(), open: "", picked: false});
  $("viewCode").hidden = true;
  if (view === "code") setView("screen");
}

function codeSaw(e, live, task) {
  if (e.conversation && e.conversation !== state.conversation) return;
  if (code.conversation !== state.conversation) codeReset(state.conversation);
  if (live && task !== follow.paused) code.picked = false;
  const paths = e.type === "file" ? [e.path] : (e.paths || []);
  const names = e.type === "file" ? [e.name || e.path] : paths.map((path, i) => (e.names || [])[i] || path);
  names.forEach((name, i) => {
    const known = code.files.get(name) || {};
    code.files.delete(name);                     // the latest goes last, as the newest tab
    // A live file cut to its preview is read whole when opened; one read back with the thread stays as it was then.
    code.files.set(name, e.type === "file"
      ? {at: paths[i], body: e.body || "", lines: e.lines || 0, cut: !!e.cut, more: live && !!e.cut, line: e.line || 0, until: e.until || 0, op: e.op, made: false, fresh: live}
      : {...known, at: paths[i], body: null, more: false, made: !known.op, op: known.op, fresh: live, line: 0, until: 0});
  });
  while (code.files.size > 30) code.files.delete(code.files.keys().next().value);
  if (code.open && !code.files.has(code.open)) Object.assign(code, {open: "", picked: false});   // its tab went
  $("viewCode").hidden = false;
  if (e.type === "file" && (!code.picked || !live)) code.open = names[0];
  else if (!code.open) code.open = names.find((name) => code.files.has(name)) || [...code.files.keys()].pop() || "";
  if (view === "code") drawCode();
  else if (e.type === "file" && live) followTo("write_file", task);   // its tool event came first, with nothing to show yet
}

async function drawCode() {
  const strip = $("codeFiles");
  strip.replaceChildren(...[...code.files.entries()].reverse().map(([path, file]) => {
    const tab = el("button", "code-tab" + (path === code.open ? " on" : "") + (file.made ? " made" : "") + (file.fresh && path !== code.open ? " fresh" : ""));
    tab.type = "button";
    tab.setAttribute("role", "tab");
    tab.textContent = path.split("/").pop();
    tab.title = file.made ? `${path} (made by a command)` : path;
    tab.setAttribute("aria-selected", String(path === code.open));
    tab.onclick = () => { ownerPicked(); code.open = path; code.picked = true; drawCode(); };
    return tab;
  }));
  const file = code.files.get(code.open);
  $("codePath").textContent = code.open || "";
  const box = $("codeView");
  if (!file) { box.replaceChildren(); return; }
  file.fresh = false;
  if (file.body === null || file.more) {
    const wanted = code.open, preview = file.body !== null;
    file.more = false;                           // a cut preview is read whole once; it shows meanwhile
    if (preview) paintCode(box, strip, file);
    else box.replaceChildren(el("div", "code-note", "Reading…"));
    try {
      const got = await api(`/api/sandbox/file?path=${encodeURIComponent(file.at || wanted)}`);
      if (code.files.get(wanted) !== file) return;   // a newer write of the file came while it was read
      Object.assign(file, {body: got.body, lines: got.lines, cut: got.cut});
    } catch (err) {
      if (!preview && code.open === wanted && code.files.get(wanted) === file) box.replaceChildren(el("div", "code-note", err.message));
      return;
    }
    if (code.open !== wanted) return;
  }
  paintCode(box, strip, file);
}

function paintCode(box, strip, file) {
  const rows = file.body.split("\n");
  if (rows.length > 1 && rows[rows.length - 1] === "") rows.pop();
  const from = file.line || 0, to = file.until || from;
  const frag = document.createDocumentFragment();
  rows.forEach((text, i) => {
    const row = el("div", "code-line" + (from && i + 1 >= from && i + 1 <= to ? " changed" : ""));
    row.append(el("span", "n", String(i + 1)), el("span", "t", text || " "));
    frag.appendChild(row);
  });
  if (file.cut) frag.appendChild(el("div", "code-note", `Only the start is shown: the file has ${file.lines} lines.`));
  box.replaceChildren(frag);
  const mark = box.querySelector(".code-line.changed");
  if (mark) box.scrollTop = Math.max(0, mark.offsetTop - box.clientHeight / 3);
  else box.scrollTop = 0;
  strip.querySelector(".code-tab.on")?.scrollIntoView({block: "nearest", inline: "nearest"});
}

// ---- the computer's terminal: a tab beside the screen ------------------------------
// A shell on the assistant's computer (the VM's own PTY, kept running between visits), with the assistant's commands
// shown in it, dim, as they run. xterm.js is loaded and the socket opened only when the tab is first opened; the
// socket comes back quietly by itself, and the server replays what the shell printed meanwhile.

const termState = {term: null, fit: null, ws: null, wait: 1000, timer: null, loading: null, size: ""};
let view = "screen";
// The browser on this Mac (the Browser tab): only in the desktop app, whose shell holds the browser itself.
const shellBrowser = window.coderunnerShell?.browser || null;

function setView(next) {
  view = next === "terminal" ? "terminal"
    : next === "browser" && shellBrowser ? "browser"
    : next === "code" && code.files.size ? "code"
    : "screen";
  const terminal = view === "terminal", browsing = view === "browser", screen = view === "screen";
  const coding = view === "code";
  if (!screen && control) setControl(false);   // the screen is handed back: nothing waits on the owner
  for (const [id, name] of [["viewScreen", "screen"], ["viewTerminal", "terminal"], ["viewCode", "code"], ["viewBrowser", "browser"]]) {
    $(id)?.classList.toggle("on", view === name);
    $(id)?.setAttribute("aria-selected", String(view === name));
  }
  $("screenWrap").classList.toggle("terminal", terminal);
  $("screenWrap").classList.toggle("browsing", browsing);
  $("screenWrap").classList.toggle("code-on", coding);
  $("computer").classList.toggle("terminal-on", terminal || browsing || coding);   // light or dark like the app, not the desktop
  $("codePane").hidden = !coding;
  drawCommands();
  if ($("browser")) $("browser").hidden = !browsing;
  // Screen and terminal are the sandbox VM's; Mac browser has its own inline bar directly below the 44px tab strip.
  if ($("panelTitle")) $("panelTitle").textContent = browsing ? `Browser on ${thisMachine()}` : "Assistant's computer";
  if ($("panelBar")) $("panelBar").hidden = !screen;
  if ($("computerState")) $("computerState").hidden = browsing;
  if ($("computerDot")) $("computerDot").hidden = browsing;
  if ($("addressPill")) $("addressPill").hidden = browsing;
  if ($("control")) $("control").hidden = !screen || !rfb?.connected || !$("shotFallback").hidden;
  if ($("macState")) $("macState").hidden = !browsing;
  if (coding) drawCode();
  setPanelWidth();
  placeBrowser();
}

// The panel's width: its default from the stylesheet, 15% wider with the terminal or the browser open (they want columns),
// or what the owner dragged its edge to, kept for each tab.
const WIDTH_KEY = "coderunner.panelWidth";
function savedWidths() { try { return JSON.parse(localStorage.getItem(WIDTH_KEY) || "{}"); } catch { return {}; } }
function panelBounds() { return [300, Math.max(320, Math.min(window.innerWidth * 0.6, window.innerWidth - 640))]; }
function setPanelWidth(px) {
  const shell = $("shell");
  if (px === undefined) {
    const saved = savedWidths()[view];
    if (!saved) {
      shell.style.removeProperty("--panel");
      if (view === "screen") return;
      px = parseFloat(getComputedStyle($("computer")).width) * 1.15;
    } else px = saved;
  }
  const [low, high] = panelBounds();
  shell.style.setProperty("--panel", `${Math.round(Math.min(high, Math.max(low, px)))}px`);
}
(function resizablePanel() {
  const grip = el("div", "panel-grip");
  grip.setAttribute("role", "separator"); grip.setAttribute("aria-orientation", "vertical");
  grip.title = "Drag to resize";
  $("computer").prepend(grip);
  grip.addEventListener("pointerdown", (event) => {
    if ($("shell").classList.contains("expanded")) return;
    event.preventDefault();
    grip.setPointerCapture(event.pointerId);
    document.body.classList.add("resizing");
    const right = $("computer").getBoundingClientRect().right;
    const move = (e) => { setPanelWidth(right - e.clientX); fitTerminal(); };
    const up = () => {
      grip.removeEventListener("pointermove", move);
      document.body.classList.remove("resizing");
      const widths = savedWidths();
      widths[view] = Math.round(parseFloat(getComputedStyle($("computer")).width));
      try { localStorage.setItem(WIDTH_KEY, JSON.stringify(widths)); } catch { /* not remembered */ }
    };
    grip.addEventListener("pointermove", move);
    grip.addEventListener("pointerup", up, {once: true});
  });
  grip.addEventListener("dblclick", () => {             // back to the default for this tab
    const widths = savedWidths(); delete widths[view];
    try { localStorage.setItem(WIDTH_KEY, JSON.stringify(widths)); } catch { /* not remembered */ }
    $("shell").style.removeProperty("--panel");
    setPanelWidth(); fitTerminal();
  });
})();

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const tag = document.createElement("script");
    tag.src = src; tag.onload = resolve; tag.onerror = reject;
    document.head.appendChild(tag);
  });
}

function loadXterm() {
  if (!termState.loading) {
    const css = document.createElement("link");
    css.rel = "stylesheet"; css.href = "xterm/xterm.css";
    document.head.appendChild(css);
    termState.loading = loadScript("xterm/xterm.js").then(() => loadScript("xterm/addon-fit.js"));
    termState.loading.catch(() => { termState.loading = null; });
  }
  return termState.loading;
}

// Light or dark like the app: a theme set on the page first, otherwise the system's; the colours are the app's own.
const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");
function isDark() {
  const set = document.documentElement.dataset.theme;
  return set === "dark" || (set !== "light" && darkQuery.matches);
}
const ANSI = {
  light: {black: "#1f1e1b", red: "#c0392f", green: "#1f7a45", yellow: "#946200", blue: "#2563eb", magenta: "#9b3fb5", cyan: "#0e7490", white: "#75736d",
          brightBlack: "#75736d", brightRed: "#d9473c", brightGreen: "#23914f", brightYellow: "#a87000", brightBlue: "#3b74f0", brightMagenta: "#b052cc", brightCyan: "#1590a8", brightWhite: "#1f1e1b"},
  dark: {black: "#34322f", red: "#ef7d74", green: "#5fcf8d", yellow: "#e0b25a", blue: "#7aa2ff", magenta: "#d38cf0", cyan: "#5cc8dc", white: "#ecebe8",
         brightBlack: "#9c9a94", brightRed: "#f59a92", brightGreen: "#7fe0a6", brightYellow: "#f0c878", brightBlue: "#9dbbff", brightMagenta: "#e2a9f6", brightCyan: "#82d9e8", brightWhite: "#ffffff"},
};
function termTheme() {
  const css = getComputedStyle(document.documentElement), token = (name) => css.getPropertyValue(name).trim();
  return {...ANSI[isDark() ? "dark" : "light"], background: token("--surface"), foreground: token("--text"),
          cursor: token("--accent"), cursorAccent: token("--surface"), selectionBackground: token("--accent-soft")};
}
function applyTermTheme() { if (termState.term) termState.term.options.theme = termTheme(); }
darkQuery.addEventListener?.("change", applyTermTheme);
new MutationObserver(applyTermTheme).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});

async function openTerminal() {
  if (!termState.term) {
    try { await loadXterm(); } catch { return; }       // tried again the next time the tab opens
    if (termState.term) return;
    const term = new window.Terminal({fontFamily: "ui-monospace, Menlo, monospace", fontSize: 12.5, cursorBlink: true,
                                      scrollback: 5000, allowProposedApi: false, theme: termTheme()});
    const fit = new window.FitAddon.FitAddon();
    term.loadAddon(fit);
    term.open($("term"));
    const encoder = new TextEncoder();
    const send = (bytes) => { if (termState.ws?.readyState === WebSocket.OPEN) termState.ws.send(bytes); };
    term.onData((text) => send(encoder.encode(text)));
    term.onBinary((text) => send(Uint8Array.from(text, (c) => c.charCodeAt(0) & 255)));
    Object.assign(termState, {term, fit});
    new ResizeObserver(() => fitTerminal()).observe($("term"));
    connectTerminal();
  }
  fitTerminal();
  if (view === "terminal" && !$("term").hidden && !document.querySelector("dialog[open]") && document.activeElement !== $("input")) termState.term.focus();
}

function fitTerminal() {
  const {term, fit, ws} = termState;
  if (!term || $("term").hidden) return;
  try { fit.fit(); } catch { return; }
  const size = `${term.cols}x${term.rows}`;
  if (ws?.readyState === WebSocket.OPEN && size !== termState.size) {
    termState.size = size;
    ws.send(JSON.stringify({type: "resize", cols: term.cols, rows: term.rows}));
  }
}

function connectTerminal() {
  clearTimeout(termState.timer);
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/computer/terminal`);
  ws.binaryType = "arraybuffer";
  termState.ws = ws;
  ws.onopen = () => {
    termState.wait = 1000;
    termState.size = "";
    termState.term.reset();                           // the server replays what the shell printed so far
    $("termNote").hidden = true;
    fitTerminal();
  };
  ws.onmessage = (event) => termState.term.write(typeof event.data === "string" ? event.data : new Uint8Array(event.data));
  ws.onclose = () => {
    if (termState.ws !== ws) return;
    termState.ws = null;
    $("termNote").hidden = false;
    termState.timer = setTimeout(connectTerminal, termState.wait);
    termState.wait = Math.min(termState.wait * 1.6, 15000);
  };
}

$("followTask").onclick = () => {
  const task = follow.paused;
  const current = state.views.get(task);
  follow.paused = "";
  $("followTask").hidden = true;
  if (!current || control || state.running.get(task)?.conversation !== state.conversation) return;
  const last = current.feed.findLast(entry => ["terminal", "code"].includes(toolSurface(entry.name)) ||
    String(entry.name).startsWith("browser_"));
  if (last) followTo(last.name, task);
  else setView("screen");
};
$("viewScreen").onclick = () => { ownerPicked(); setView("screen"); };
$("viewTerminal").onclick = () => {
  ownerPicked();
  if (!commands.rows.length) commands.interactive = true;
  setView("terminal");
};
$("termOutput").onclick = () => { ownerPicked(); commands.interactive = false; drawCommands(); };
$("termShell").onclick = () => { ownerPicked(); commands.interactive = true; drawCommands(); };
$("viewCode").onclick = () => { ownerPicked(); setView("code"); };
$("viewBrowser").onclick = () => { ownerPicked(); setView("browser"); };
setPanelWidth();                  // the width the owner left it at
window.addEventListener("resize", () => { if (savedWidths()[view] || view !== "screen") setPanelWidth(); });

$("watching").onclick = () => setControl(false);
$("takeControl").onclick = () => setControl(true);
$("expand").onclick = () => setExpanded(!$("shell").classList.contains("expanded"));
$("toggleSidebar").onclick = () => showSidebar($("shell").classList.contains("no-sidebar"));
$("newTaskHead").onclick = () => $("newTask").click();

function setNow(text) { state.nowText = text; refreshNow(); }
function refreshNow() {
  const busy = state.running.size > 0;
  const macActive = (browserState.tabs || []).some((t) => t.assistant);
  const active = [...state.running.values()].find(run => run.conversation === state.conversation);
  if (active && !$("addressAction").hidden) updateScreenScope(null);
  $("followTask").hidden = !active || state.running.get(follow.paused) !== active || control;
  const surface = !active ? "" : macActive && active.surface === "screen" ? "browser" : (active.surface || "thinking");
  $("viewScreen")?.classList.toggle("working", busy && surface === "screen");
  $("viewTerminal")?.classList.toggle("working", busy && surface === "terminal");
  $("viewCode")?.classList.toggle("working", busy && surface === "code");
  $("viewBrowser")?.classList.toggle("working", busy && surface === "browser");
  const whereLabel = surface === "terminal" ? "In terminal"
    : surface === "code" ? "Editing code"
    : surface === "files" ? "Reading files"
    : surface === "browser" ? `In ${hostBrowser()}`
    : surface === "screen" ? "In browser"
    : "Thinking";
  // Without a screen the word is why (getting ready, unavailable, disk full), not "Connecting" every few seconds.
  $("computerState").textContent = control ? "In control" : active && (rfb || view !== "screen") ? whereLabel : rfb ? "Idle" : screenWord || "Connecting";
  const statusWrap = $("computerState")?.parentElement;
  if (statusWrap) {
    const canJumpTerm = busy && surface === "terminal" && view !== "terminal";
    const canJumpMac = busy && surface === "browser" && shellBrowser && view !== "browser";
    statusWrap.classList.toggle("clickable", canJumpTerm || canJumpMac);
    statusWrap.title = canJumpTerm ? "Running in the sandbox terminal — click to open Terminal"
      : canJumpMac ? `Working in ${hostBrowser()} — click to open` : "";
    statusWrap.onclick = canJumpTerm ? () => setView("terminal") : canJumpMac ? () => setView("browser") : null;
  }
  const cdot = $("computerDot");
  if (cdot) cdot.className = "status-dot" + (control ? " control" : busy ? " busy" : rfb ? " live" : "");
  // The line speaks for the open task while it runs; otherwise for the others (its last words went stale).
  const open = Boolean(active);
  state.steering = Boolean(open && state.conversation);
  const oneOff = [...state.views.values()].find(view => view.oneOff && view.status === "running");
  $("input").readOnly = Boolean(oneOff);
  syncFileMode();
  $("input").placeholder = oneOff ? "Remote retry in progress · " + oneOff.destination : open && state.conversation ? "Add to this task…" : "Ask a question or describe a task…";
  // Another task at work: what it is doing, and a click opens its thread.
  const other = !open && busy ? [...state.running.values()][0] : null;
  const line = $("nowLine");
  line.textContent = !busy ? "Idle" : open ? (state.nowText || "Working…") :
    state.othersWaiting ? "Another task needs you" : other.label || `Working on “${trunc(other.title || "another task", 50)}”`;
  line.hidden = !busy;               // idle is said once, under the panel's title
  line.classList.toggle("link", !!other);
  line.onclick = other ? () => openConversation(other.conversation, other.title) : null;
}

// A model's id as an owner reads it: coderunner-bonsai-2-27b -> Bonsai 2 27B.
const MODEL_NAMES = {"embeddinggemma-2": "EmbeddingGemma 2", "embeddinggemma-300m": "EmbeddingGemma 300M", "tev1-4b": "tev1 4B",
                     "lfm3-omni-2b": "LFM3-Omni 2B"};
function modelName(id) {
  if (!id) return "";
  const claude = /^claude-([a-z]+)-(\d+)(?:-(\d+))?$/.exec(String(id));       // claude-haiku-5-5 -> Claude Haiku 5.5
  if (claude) return `Claude ${claude[1][0].toUpperCase()}${claude[1].slice(1)} ${claude[2]}${claude[3] ? "." + claude[3] : ""}`;
  const base = String(id).split("/").pop().split(":")[0].replace(/^coderunner-/, "").replace(/^hf-/, "");
  if (base.startsWith("gpt-")) return "GPT-" + base.slice(4);
  if (MODEL_NAMES[base]) return MODEL_NAMES[base];
  return base.replace(/([a-z])(\d)/gi, "$1 $2").split(/[-\s]+/).filter(Boolean).map((word) =>
    /^[ae]?\d+(\.\d+)?[bm]$/i.test(word) ? word.toUpperCase() :
    /^\d+bit$/.test(word) ? word.replace("bit", "-bit") : word[0].toUpperCase() + word.slice(1)).join(" ");
}
// What the page says about the machine the assistant runs on, once the daemon has said which it is (render.js).
function nameHost(os) {
  setHost(os);
  if ($("viewBrowser")) $("viewBrowser").title = `Browser on ${thisMachine()} — its own profile, apart from your browser`;
  if ($("bNote")) $("bNote").textContent = `Pages open here on ${yourMachine()}`;
}

async function loadModels() {
  try {
    const status = await api("/api/status");
    nameHost(status.os);
    state.status = status;
    syncFileMode();
    showModelState(status);
    scheduleDeck();
    $("mic").hidden = !(status.voice || []).length;      // dictation only where a voice engine is set up
    const omni = status.voice_omni || {};
    state.voiceOmni = omni;
    $("talkBtn").hidden = !(omni.ready && (status.voice || []).length);   // hears with dictation, speaks with LFM3-Omni
    if ($("talkBtn").hidden && talk.open) closeTalk();
    $("speakToggle").hidden = !omni.ready && !speechPlayer.source;
    syncSpeakToggle(Boolean(omni.speak_tasks));
    document.querySelectorAll(".listen-btn").forEach((b) => { b.hidden = !omni.ready; });
    const models = status.models || {}, remote = status.remote;
    const dest = destination(status);
    state.model = remote?.model || models.chat || status.model?.model || "";
    const line = $("modelsLine");
    line.replaceChildren();
    const leadWrap = el("span", "side-models-lead");
    const kind = dest.kind;
    const device = el("span", `side-device ${kind}`);
    device.appendChild(icon(kind === "local" ? NAV_ICONS.monitor : NAV_ICONS.globe));
    const shortName = dest.target || "On " + thisMachine();
    // A 16 GB Mac that started short of memory runs its smaller model: said under its name, with why on hover.
    const short = kind === "local" && models.low_memory;
    const textCol = el("span", "side-models-text");
    textCol.append(el("span", "side-models-name", kind === "local" ? `On ${thisMachine()}` : dest.target || dest.label));
    if (short) textCol.append(el("span", "side-models-sub", "Using less memory"));
    leadWrap.append(device, textCol);
    if (dest.cloud) leadWrap.appendChild(el("span", "not-private", "Cloud"));
    const chev = el("span", "side-chevron");
    chev.appendChild(icon("M10 7l5 5-5 5"));
    line.append(leadWrap, chev);
    const privacy = dest.target ? `Requests and task context go to ${dest.target}.` :
      short ? "Using the smaller local model while memory is short." : "Model runs on this computer.";
    line.title = shortName + " · " + privacy + " Open assistant settings.";
    line.setAttribute("aria-label", "Assistant settings. " + shortName + ". " + privacy);
    const indicator = $("dataDestination");
    indicator.hidden = !dest.target;
    indicator.textContent = dest.target ? "Via " + dest.target : "";
    indicator.title = privacy + " Open privacy settings.";
    indicator.setAttribute("aria-label", indicator.title);
    indicator.onclick = () => settingsUI.open("models");
    // Keep the destination current even while the new-task view is offscreen.
    const lead = emptyState.querySelector("p");
    lead.classList.toggle("away", Boolean(dest.target));
    lead.textContent = dest.target
      ? `Messages, file excerpts and tool results may go to ${dest.target}.`
      : `Replies are generated on ${yourMachine()}. You choose what to share.`;
  } catch { /* shown once the daemon answers */ }
}

// The local model loading after a login or a restart (the app opens before it is in): one quiet line over the task
// box, read again every 2 s until the model answers. A task sent meanwhile waits for it. If it did not start: one
// way to try again, and why on hover.
const modelWait = {timer: null};
function showModelState(status) {
  const box = $("modelState"), model = status?.model || {};
  clearTimeout(modelWait.timer);
  box.replaceChildren();
  box.title = "";
  box.hidden = !["starting", "failed"].includes(model.state);
  if (model.state === "starting") {
    box.append(el("span", "offline-dot"), el("span", "", "Getting your assistant ready…"));
    modelWait.timer = setTimeout(watchModel, 2000);
  } else if (model.state === "failed") {
    const again = el("button", "linkish small", "Try again");
    again.type = "button";
    again.onclick = async () => {
      again.disabled = true;
      await api("/api/model/start", {method: "POST", body: "{}"}).catch((err) => notice(err.message));
      watchModel();
    };
    box.title = model.error || "";
    box.append(el("span", "", "The model did not start."), again);
  }
}

// Only the status while it loads; everything that shows the model is drawn again once it has.
async function watchModel() {
  const status = await api("/api/status").catch(() => null);
  if (!status) { modelWait.timer = setTimeout(watchModel, 2000); return; }    // the daemon is away: asked again
  if (status.model?.state === "starting") showModelState(status);
  else loadModels();
}

// A retry draft reuses the upload handles, without reading or uploading any file again.
const DRAFT_CONFLICT = "Your draft is still here. Send or clear it before editing an earlier request.";
function editRetry(prompt, e) {
  const input = $("input"), draft = currentDraft;
  if (input.readOnly || draft.sending || draft.dictating || state.steering) {
    notice("Wait for the current task or recording to finish before editing.");
    return;
  }
  if (input.value.trim() || draft.files.length) {
    notice(DRAFT_CONFLICT);
    input.focus();
    return;
  }
  if ($("notice").textContent === DRAFT_CONFLICT) $("notice").hidden = true;
  input.value = prompt;
  currentDraft.depth = e.depth || "auto";
  draft.filesOnly = Boolean(e.files_only || draft.filesOnly);
  for (const [index, file] of e.files.entries()) {
    const tile = el("div", "wait file"), remove = el("button", "wait-remove", "×");
    const item = {file, id: file.id, tile};
    remove.type = "button";
    remove.setAttribute("aria-label", "Remove " + file.name);
    remove.onclick = () => dropWaiting(item, draft);
    tile.append(attachedFile(file), remove);
    if (e.missingAttachments?.includes(index + 1)) flagMissing(item);
    $("attachments").appendChild(tile);
    draft.files.push(item);
  }
  refreshComposer();
  input.focus();
  input.setSelectionRange(prompt.length, prompt.length);
}

function recoveryCard(prompt, e) {
  const card = el("div", "recovery-card");
  const actions = el("div", "recovery-actions");
  const why = e.slowed ? "This run slowed down while memory was tight." :
    e.type === "failed" ? "Something interrupted this run." :
    e.type === "cancelled" ? "Stopped before finishing." :
    e.files_only ? "I couldn’t verify every part. Check the sources or attach a readable copy." :
    "I couldn’t finish every part of this request.";
  const warning = el("span", "muted", why);
  const conversation = state.conversation;
  const reviewNeeded = () => {
    if (!state.status) return true;
    const dest = destination(state.status);
    return dest.kind !== "local" && (e.files_only || dest.label !== e.remote);
  };
  const submit = async resume => {
    if (!card.isConnected || conversation !== state.conversation || card.inert) return;
    if (reviewNeeded()) {
      editRetry(prompt, e);
      notice("The model destination changed. Review the request and attachments before sending.");
      return;
    }
    card.inert = true;
    try {
      await api("/api/tasks", {method: "POST", body: JSON.stringify({
        message: resume && !e.files_only
          ? "Continue the following request. Check what is already done before taking any action. " +
            "Finish only what remains or say exactly what is missing.\n\n" + prompt
          : prompt,
        attachments: e.files.map(f => f.id), require_attachments: true,
        depth: resume ? "thorough" : e.depth || "auto",
        conversation, files_only: Boolean(e.files_only),
      })});
      card.remove();
    } catch (err) {
      card.inert = false;
      e.missingAttachments = err.missingAttachments;
      if (e.missingAttachments?.length) {
        actions.querySelector(".primary")?.remove();
        actions.querySelector(".edit-retry")?.classList.add("primary");
      }
      warning.textContent = err.message || "Reconnect to try again.";
      warning.setAttribute("role", "alert");
    }
  };
  const button = (label, cls, action) => {
    const b = el("button", cls, label);
    b.type = "button";
    b.onclick = action;
    actions.appendChild(b);
  };
  const review = reviewNeeded();
  if (review) {
    warning.textContent = e.files_only ? "Switch to a local model to retry in Files only." :
      "The model destination changed. Review your request and attachments before sending.";
  } else if (e.incomplete || e.type === "cancelled") {
    button(e.type === "cancelled" ? "Resume task" : "Finish remaining steps", "btn primary", () => submit(true));
  } else {
    button("Try again", "btn primary", () => submit(false));
  }
  button("Edit request", "btn edit-retry" + (review ? " primary" : ""), () => editRetry(prompt, e));
  button("Assistant settings…", "linkish small", () => settingsUI.open("models"));
  if ((e.incomplete || e.type === "failed") && !e.remote && !e.files_only)
    offerRemoteRetry(actions, prompt);
  card.append(warning, actions);
  return card;
}

// A one-time retry always starts in a new conversation. The user can redact the request first.
async function offerRemoteRetry(actions, prompt) {
  await Promise.resolve();
  if (!actions.isConnected) return;
  const info = await api("/api/remote").catch(() => null);
  if (!info?.retry_options?.length || info.on || !actions.isConnected || destination(state.status).kind !== "local") return;
  const review = el("button", "btn review-remote", "Review remote retry…");
  review.type = "button";
  review.onclick = () => {
    const dialog = $("remoteReview"), select = $("retryModel"), field = $("retryMessage");
    const cancel = $("retryCancel"), submit = $("retrySend"), error = $("retryError");
    const options = info.retry_options;
    select.replaceChildren(...options.map(item => new Option(item.model + " · " + item.host, item.token)));
    const describe = () => {
      const item = options[select.selectedIndex];
      $("retryWarning").textContent = "This task leaves your computer. " + item.host +
        " receives the edited request, your assistant settings and any pages, file contents or tool results the model uses. API charges may apply.";
    };
    select.onchange = describe;
    describe();
    field.value = prompt;
    error.textContent = "";
    cancel.disabled = submit.disabled = false;
    dialog.oncancel = event => { if (submit.disabled) event.preventDefault(); };
    cancel.onclick = () => dialog.close();
    // The close event is queued. A quick reopen must keep the new draft intact.
    dialog.onclose = () => { if (!dialog.open) { field.value = ""; placeBrowser(); } };
    dialog.querySelector("form").onsubmit = async event => {
      event.preventDefault();
      if (submit.disabled || !field.value.trim()) return;
      const origin = state.conversation;
      cancel.disabled = submit.disabled = true;
      try {
        const task = await api("/api/tasks", {method: "POST", body: JSON.stringify({
          message: field.value.trim(), retry_target: select.value, confirm_remote: true,
        })});
        dialog.close();
        if (origin === state.conversation) await openConversation(task.conversation);
      } catch (err) {
        cancel.disabled = submit.disabled = false;
        error.textContent = err.message || "Couldn’t start the remote task.";
      }
    };
    dialog.showModal();
    placeBrowser();
    cancel.focus();
  };
  actions.append(review);
}

// The form that turns remote mode on: what it means in one sentence, the key (unless one is kept), one button.
function remoteForm(remote, change, cancel) {
  const form = el("form", "remote-form"), key = el("input"), go = el("button", "btn primary", "Use Claude"), no = el("button", "linkish small", "Cancel");
  key.type = "password"; key.placeholder = "Anthropic API key"; key.autocomplete = "off"; key.spellcheck = false;
  key.setAttribute("aria-label", "Anthropic API key");
  no.type = "button"; no.onclick = () => cancel();
  form.appendChild(el("p", "remote-warning", remote.warning));
  if (!remote.has_key) form.appendChild(key);
  const row = el("div", "row"); row.append(go, no);
  form.appendChild(row);
  form.onsubmit = (event) => {
    event.preventDefault();
    if (!remote.has_key && !key.value.trim()) { key.focus(); return; }
    change({action: "on", ...(remote.has_key ? {} : {key: key.value.trim()})}, go);
  };
  return form;
}

// The daemon starts again in place after a change of model: wait for it to go, then to answer.
function whenDaemonReturns(then, gone = false, tries = 0) {
  setTimeout(async () => {
    let up = true;
    try { await api("/api/setup"); } catch { up = false; }
    if ((gone || tries > 12) && up) { then(); return; }
    whenDaemonReturns(then, gone || !up, tries + 1);
  }, 1000);
}

// ---- first run: no model yet ----------------------------------------------------------
// What `coderunner setup` does in a terminal, from here: the plan for this computer and what it downloads, then
// setup itself with its progress. The daemon starts again with the model when setup is done.

const gb = (n) => n == null ? "size not known" : n < 0.1 ? `${Math.round(n * 1000)} MB` : `${n >= 100 ? n.toFixed(0) : n.toFixed(1).replace(/\.0$/, "")} GB`;
let setupTimer = null;
let setupDone = 0;

// The first-run screens have the page to themselves: no task list, no computer panel, one thing to read.
function setupCard(title, lead) {
  state.setup = true;
  const card = el("section", "setup"), logo = el("span", "logo setup-logo");
  logo.setAttribute("aria-hidden", "true");
  const mark = el("div", "setup-mark"), words = el("div", "setup-words");
  words.append(el("div", "setup-name", "CodeRunner"), el("div", "setup-by", "by InstaVM"));
  mark.append(logo, words);
  card.append(mark, el("h1", "", title));
  if (lead) card.appendChild(el("p", "setup-lead", lead));
  $("thread").replaceChildren(card);
  $("composer").hidden = true;
  $("title").textContent = "";
  $("shell").classList.add("first-run");
  return card;
}

function setupButton(label, action) {
  const button = el("button", "btn primary setup-go", label);
  button.onclick = () => { button.disabled = true; action(); };
  return button;
}

const PLUS_ICON = "M12 5v14 M5 12h14";
const EXPAND_ICON = "M14 4h6v6 M20 4l-7 7 M10 20H4v-6 M4 20l7-7";
const SHRINK_ICON = "M4 14h6v6 M10 14l-7 7 M20 10h-6V4 M14 10l7-7";
const CLOSE_ICON = "M6 6l12 12 M18 6L6 18";
const SEND_ICON = "M12 19V5 M6 11l6-6l6 6";
const SIDEBAR_ICON = "M4 5h16v14H4z M9 5v14";
const TRACE_ICON = "M12 4v11 M7 10l5 5l5-5 M5 20h14";
const NAV_ICONS = {
  plus: "M12 5v14 M5 12h14",
  search: "M11 4a7 7 0 1 0 0 14a7 7 0 1 0 0-14 M20 20l-3.8-3.8",
  outputs: "M4 4h16v16H4z M8 4v5h8V4 M8 15h8",
  files: "M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z",
  routines: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18 M12 7v5l3 2",
  customize: "M4 6h16 M4 12h16 M4 18h16 M9 4v4 M15 10v4 M11 16v4",
  globe: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18 M3 12h18 M12 3a14 14 0 0 1 0 18 M12 3a14 14 0 0 0 0 18",
  monitor: "M3 5h18v12H3z M8 21h8 M12 17v4",
  term: "M5 8l4 4-4 4 M12 16h7",
  code: "M8 7l-5 5 5 5 M16 7l5 5-5 5",
  chip: "M9 3v2M15 3v2M9 19v2M15 19v2M3 9h2M3 15h2M19 9h2M19 15h2 M7 7h10v10H7z",
  chevRight: "M9 6l6 6l-6 6",
};
for (const [id, d] of [["expand", EXPAND_ICON], ["send", SEND_ICON],
                       ["toggleSidebar", SIDEBAR_ICON], ["collapseSidebar", SIDEBAR_ICON],
                       ["newTaskHead", PLUS_ICON], ["exportTrace", TRACE_ICON]])
  document.getElementById(id)?.replaceChildren(icon(d));
for (const slot of document.querySelectorAll("[data-ico]")) {
  const d = NAV_ICONS[slot.dataset.ico];
  if (d) slot.replaceChildren(icon(d));
}

// A small line icon, drawn with strokes on a 24 by 24 grid.
function icon(d) {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg"), path = document.createElementNS(NS, "path");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "ico");
  svg.setAttribute("aria-hidden", "true");
  path.setAttribute("d", d);
  svg.appendChild(path);
  return svg;
}

const ROLE_ICONS = {
  planner: "M9 7h10 M9 12h10 M9 17h10 M5 7h.01 M5 12h.01 M5 17h.01",
  eyes: "M3 12s3.5-6 9-6s9 6 9 6s-3.5 6-9 6s-9-6-9-6z M12 9.5a2.5 2.5 0 1 0 0 5a2.5 2.5 0 1 0 0-5",
  search: "M11 5a6 6 0 1 0 0 12a6 6 0 1 0 0-12 M20 20l-4.6-4.6",
  voice: "M6 10v4 M9 7v10 M12 5v14 M15 8v8 M18 10v4",
  checker: "M12 4l7 3v5c0 4-3 7-7 8c-4-1-7-4-7-8V7z M9 12l2 2l4-4",
};

// The planning model's name as a button that lists the models that fit, best first: how long a step takes with
// each, and what it would still download. Choosing one asks for the plan again, made for it.
function modelPicker(plan, choose) {
  const box = el("span", "role-model pick"), button = el("button", "pick-button"), menu = el("div", "pick-menu");
  button.type = "button";
  button.append(el("span", "", plan.model.name), icon("M7 10l5 5l5-5"));
  button.setAttribute("aria-haspopup", "listbox");
  menu.setAttribute("role", "listbox");
  menu.hidden = true;
  for (const choice of plan.choices) {
    const item = el("button", "pick-item" + (choice.id === plan.model.id ? " on" : ""));
    item.type = "button";
    item.setAttribute("role", "option");
    item.setAttribute("aria-selected", String(choice.id === plan.model.id));
    const name = el("span", "pick-name", choice.name);
    if (choice.id === plan.recommended) name.appendChild(el("i", "", "Recommended"));
    item.append(name, el("span", "pick-meta", `~${Math.round(choice.step_s)} s a step`),
                el("span", "pick-meta", choice.download_gb === 0 ? "Installed" : gb(choice.download_gb)));
    item.onclick = () => { menu.hidden = true; if (choice.id !== plan.model.id) { button.disabled = true; choose(choice.id); } };
    menu.appendChild(item);
  }
  const close = (event) => {
    if (box.contains(event.target)) return;
    menu.hidden = true;
    button.setAttribute("aria-expanded", "false");
    document.removeEventListener("click", close);
  };
  button.onclick = () => {
    menu.hidden = !menu.hidden;
    button.setAttribute("aria-expanded", String(!menu.hidden));
    if (!menu.hidden) document.addEventListener("click", close);
  };
  box.onkeydown = (event) => { if (event.key === "Escape") { menu.hidden = true; button.focus(); } };
  box.append(button, menu);
  return box;
}

async function showPlan() {
  const card = setupCard("Set up your assistant", "Looking at this computer and the models that suit it…");
  const bar = el("div", "bar busy looking");
  bar.appendChild(el("span"));
  card.appendChild(bar);
  try { renderPlan(await api("/api/setup", {method: "POST", body: JSON.stringify({action: "plan"})})); }
  catch (err) { bar.remove(); card.append(el("p", "setup-error", err.message), setupButton("Try again", showPlan)); }
}

// A graphics card with its own memory, which models go into (the plan's budget is that memory, not the system's).
const discreteGpu = (hw) => ["nvidia", "amd"].includes(hw?.gpu) && !hw?.unified;

// The one screen before anything is fetched: this computer in four figures, a model for each job, the space it
// takes and where, and one button. How it was all chosen is a click away, not on the screen.
function renderPlan(plan, problem) {
  const hw = plan.hardware, speed = plan.speed, here = hw.os === "mac" ? "this Mac" : "this computer";
  const card = setupCard("Set up your assistant", `CodeRunner picks a setup that fits ${here}. Replies run locally. Web searches send queries to websites.`);

  const tiles = el("div", "tiles");
  const tile = (value, label, hint) => {
    const box = el("div", "tile");
    box.append(el("div", "tile-value", value), el("div", "tile-label", label));
    box.title = hint || value;
    tiles.appendChild(box);
  };
  tile(hw.chip, "Chip");
  tile(`${hw.ram_gb} GB`, "Memory", hw.budget_gb && !discreteGpu(hw) ? `${hw.budget_gb} GB of it can go to models` : "");
  const ane = plan.ane || {};
  // Short enough for its tile; the Neural Engine's size is in the tile's hover text.
  tile(hw.gpu === "apple" ? "GPU + ANE" :
       hw.gpu === "none" ? "None" : `${hw.gpu === "nvidia" ? "NVIDIA" : "AMD"} ${hw.vram_gb} GB`, "Graphics",
       hw.gpu === "apple" ? `Apple GPU and ${ane.cores ? `${ane.cores}-core ` : ""}Neural Engine, sharing unified memory`
         : hw.gpu === "none" ? "Models will run on the processor, slowly"
         : hw.budget_gb ? `${hw.budget_gb} GB of it can go to models` : "");
  if (speed?.step_s > 0) tile(`~${Math.round(speed.step_s)} s`, speed.measured ? "Per step, measured" : "Per step, estimated",
                  "How long each step of a task takes here");
  card.appendChild(tiles);
  if (!plan.model && plan.declined) {
    // No local model on this machine (no graphics card that runs one well): say why in a line, then the two ways
    // that work anywhere.
    card.appendChild(el("p", "setup-note", plan.declined_reason));
    const row = el("div", "row");
    row.append(setupButton("Use your own server", () => renderServerSetup(plan)),
               setupButton("Use Claude with your key", () => renderRemoteSetup(plan)));
    card.appendChild(row);
    return;
  }
  if (!plan.model) {
    const msg = hw.ram_gb && hw.ram_gb <= 8
      ? `With ${hw.ram_gb} GB of memory and current apps open, a local model is too tight right now. You can connect your own model server or use Claude with your API key.`
      : "No local model fits the available memory right now. Close a few apps to retry, or connect your own server or Claude.";
    card.appendChild(el("p", "setup-error", msg));
    const row = el("div", "row");
    row.append(setupButton("Try again", showPlan), setupButton("Use your own server", () => renderServerSetup(plan)));
    const claudeBtn = el("button", "linkish setup-other", "Use an Anthropic key instead");
    claudeBtn.type = "button";
    claudeBtn.onclick = () => renderRemoteSetup(plan);
    card.append(row, claudeBtn);
    return;
  }

  const own = plan.recommended && plan.model.id !== plan.recommended;      // the owner chose another model
  // Without a choice of the owner's, the plan is made afresh (a new folder may have room for a bigger model).
  const replan = async (extra) => {
    try { renderPlan(await api("/api/setup", {method: "POST", body: JSON.stringify({model: own ? plan.model.id : "", ...extra})})); }
    catch (err) { renderPlan(plan, err.message); }
  };
  const advanced = el("details", "setup-options");
  advanced.append(el("summary", "", "Advanced model settings"), tiles);
  if ((plan.presets || []).length > 1) {
    const pGrid = el("div", "preset-grid");
    pGrid.style.gridTemplateColumns = `repeat(${plan.presets.length}, minmax(0, 1fr))`;   // two cards fill the row
    for (const p of plan.presets) {
      const btn = el("button", "preset-card" + (p.model === plan.model.id ? " on" : ""));
      btn.type = "button";
      btn.append(el("div", "preset-head", p.label), el("div", "preset-model", p.name || modelName(p.model)),
                 el("div", "preset-meta muted small", (p.step_s > 0 ? "~" + Math.max(1, Math.round(p.step_s)) + " s/step · " : "") + (p.vision ? "Vision" : "Text only")));
      btn.onclick = () => { if (p.model !== plan.model.id) replan({action: "plan", model: p.model}); };
      pGrid.appendChild(btn);
    }
    advanced.appendChild(pGrid);
  }
  const roleHeading = el("div", "setup-label", own ? `Your choice for ${here}` : `Recommended for ${here}`);
  advanced.appendChild(roleHeading);
  const roles = el("div", "roles");
  for (const role of plan.roles || []) {
    const row = el("div", "role" + (role.shared ? " shared" : "") + (role.missing ? " missing" : ""));
    row.title = [role.job, role.on].filter(Boolean).join(" · ");
    let model = el("span", "role-model", role.shared ? "Same model" : role.model);
    if (role.key === "planner" && (plan.choices || []).length > 1) model = modelPicker(plan, (id) => replan({action: "plan", model: id}));
    row.append(icon(ROLE_ICONS[role.key] || ROLE_ICONS.planner), el("span", "role-job", role.short || role.job), model,
               el("span", "role-size", role.shared || role.missing ? "" : role.download_gb ? gb(role.download_gb) : "Installed"));
    roles.appendChild(row);
  }
  advanced.appendChild(roles);
  // 16 GB Macs: a smaller model is set up too, and used at a start that finds too little memory free.
  // When it is short right now, the note under the disk bar says so instead (below).
  if (plan.low_memory && !plan.memory?.short)
    advanced.appendChild(el("p", "roles-note muted small", `${plan.low_memory.name} is used when memory is short.`));

  // The free space as one bar, with what this takes of it. Then where it all goes.
  const disk = el("div", "disk"), line = el("div", "disk-line"), sizes = el("span", "disk-sizes");
  const tight = plan.download_gb > plan.room_gb;          // it would take the disk under what is always left free
  if (plan.download_gb && plan.free_gb > 0) {
    const bar = el("div", "diskbar" + (tight ? " tight" : "")), take = el("span", "take");
    take.style.width = `${Math.min(plan.download_gb / plan.free_gb * 100, 100)}%`;
    bar.appendChild(take);
    bar.title = `${gb(plan.free_gb)} free` + (plan.disk_gb ? ` of ${gb(plan.disk_gb)}` : "");
    disk.appendChild(bar);
  }
  sizes.append(el("i", "dot" + (tight ? " tight" : "")),
               el("b", "", plan.downloads.length ? `${gb(plan.download_gb)} to download` : "Nothing to download"),
               el("span", "muted", tight ? ` · ${gb(plan.free_gb)} free` : ` · ${gb(Math.max(plan.after_gb, 0))} free afterwards`));
  const place = el("span", "place"), change = el("button", "linkish", "Change"), standard = el("button", "linkish", "Reset");
  change.type = standard.type = "button";
  standard.title = "Use the usual folder";
  const path = el("span", "place-path", plan.models_dir_short || plan.models_dir);
  path.title = plan.models_dir;
  place.append(path, change);
  if (!plan.models_dir_default) place.appendChild(standard);
  line.append(sizes, place);
  disk.appendChild(line);
  const form = el("form", "place-form"), box = el("input"), save = el("button", "btn", "Keep them here");
  box.type = "text"; box.value = plan.models_dir; box.setAttribute("aria-label", "Folder for the models"); box.spellcheck = false;
  form.append(box, save);
  form.hidden = true;
  const move = (path) => {
    change.disabled = save.disabled = standard.disabled = true;
    return replan({action: "location", path});
  };
  change.onclick = async () => {
    if (window.coderunnerShell?.pickFolder) {
      const picked = await window.coderunnerShell.pickFolder(plan.models_dir);
      if (picked) move(picked);
    } else { form.hidden = !form.hidden; if (!form.hidden) box.focus(); }
  };
  form.onsubmit = (event) => { event.preventDefault(); move(box.value); };
  standard.onclick = () => move("");
  disk.appendChild(form);
  if (problem) disk.appendChild(el("p", "setup-error", problem));
  if (tight) {
    change.textContent = "Change folder";
    const need = gb(plan.download_gb + plan.floor_gb - plan.free_gb);
    disk.appendChild(el("p", "setup-error", `Free ${need} or choose another disk. Setup keeps ${gb(plan.floor_gb)} free.`));
    const recheck = setupButton("Recheck space", () => replan({action: "plan"}));
    recheck.classList.add("recheck-space");
    disk.appendChild(recheck);
  }
  card.appendChild(disk);
  if (plan.disk_pick) {                   // the best model for this Mac needs more free space than there is
    card.appendChild(el("p", "setup-note", `A more capable setup is available for ${here}. ` +
                                           `Free ${gb(plan.disk_pick.free_more_gb)} to use it.`));
  }

  if (plan.memory?.short) {
    // With a low-memory model beside it setup does not stop: it starts on that one, and says so here.
    card.appendChild(el("p", "setup-note", `The recommended setup needs ${gb(plan.memory.need_gb)} of ` +
                                           `${plan.memory.graphics ? "graphics memory" : "memory"} and ` +
                                           `${gb(plan.memory.free_gb)} is free right now. ` +
                                           (plan.low_memory ? `A smaller model will run until there is room.`
                                                            : "Close a few apps before you start.")));
  }
  for (const note of plan.notes) card.appendChild(el("p", "setup-note", note));
  const go = setupButton(plan.downloads.length ? "Download and set up" : "Set up", async () => {
    // A model shown because the best one does not fit the disk is named: setup would otherwise take the best.
    await api("/api/setup", {method: "POST", body: JSON.stringify({action: "start", model: own || plan.disk_pick ? plan.model.id : ""})})
      .catch(() => {});                                                                             // 409: one is running
    watchSetup();
  });
  if (!tight) card.appendChild(go);

  const why = el("details", "setup-why"), list = el("dl", "why");
  const say = (name, text) => list.append(el("dt", "", name), el("dd", "", text));
  say(plan.model.name, plan.model.reasons.join(" · "));
  if (speed) {
    const rates = `reads ${Math.round(speed.read_tok_s)} and writes ${Math.round(speed.tok_s)} tokens a second`;
    const tasks = speed.tasks ? ` It finished ${speed.tasks.passed} of ${speed.tasks.total} sample tasks.` : "";
    say("Speed", speed.measured ? `Measured here${speed.when ? ` (${speed.when})` : ""}: it ${rates}.${tasks}` :
        `Estimated from this chip's memory speed (${Math.round(speed.bandwidth_gbs)} GB/s): it ${rates}. ` +
        "Setup measures it for real, and picks a smaller model if this one is too slow.");
  }
  if (hw.budget_gb) say("Memory", discreteGpu(hw) ? `${hw.budget_gb} of the ${hw.vram_gb} GB of graphics memory can go to models.` :
                         `${hw.budget_gb} of ${hw.ram_gb} GB can go to models; the rest stays with the system and your apps.`);
  const others = (plan.alternatives || []).map((a) => `${a.name} (${Math.round(a.step_s)} s a step)`).join(", ");
  if (others) say("Also fit", others);
  if (plan.downloads.length) say("Downloads", plan.downloads.map((d) => `${d.label || d.what} ${gb(d.gb)}`).join(" · "));
  say("Disk", `${gb(plan.free_gb)} free now; ${plan.floor_gb} GB is always left free.`);
  why.append(el("summary", "", "How these were chosen"), list);
  why.addEventListener("toggle", () => { if (why.open) why.scrollIntoView({behavior: gently(), block: "end"}); });
  advanced.appendChild(why);
  const otherRow = el("div", "setup-connections");
  const srv = el("button", "linkish setup-other", "Connect your own model server");
  srv.type = "button";
  srv.onclick = () => renderServerSetup(plan);
  const other = el("button", "linkish setup-other", "Use an Anthropic key instead");
  other.type = "button";
  other.onclick = () => renderRemoteSetup(plan);
  otherRow.append(srv, other);
  if (tight || (plan.memory?.short && !plan.low_memory)) card.appendChild(otherRow);
  else advanced.querySelector("summary").after(otherRow);
  card.appendChild(advanced);
}

// Connect an OpenAI-compatible server on another machine (e.g. llama-server on a GPU box over Tailscale).
function renderServerSetup(plan, problem) {
  const here = plan.hardware.os === "mac" ? "this Mac" : "this computer";
  const card = setupCard("Connect your own server", "Runs planning on your server; file search and voice stay on this computer.");
  const form = el("form", "set-group server-form");
  const urlIn = el("input", "set-input"); urlIn.placeholder = "http://100.64.0.5:8080/v1"; urlIn.style.maxWidth = "100%";
  const modIn = el("input", "set-input"); modIn.placeholder = "Model name (e.g. bonsai2.5-27b)"; modIn.style.maxWidth = "100%";
  const keyIn = el("input", "set-input"); keyIn.type = "password"; keyIn.placeholder = "API key (optional)"; keyIn.style.maxWidth = "100%";
  urlIn.setAttribute("aria-label", "Server address"); modIn.setAttribute("aria-label", "Model name");
  keyIn.setAttribute("aria-label", "API key");
  form.append(urlIn, modIn, keyIn);
  form.onsubmit = (event) => { event.preventDefault(); go.click(); };     // Enter sends, never reloads the page
  card.appendChild(form);
  if (problem) card.appendChild(el("p", "setup-error", problem));
  const go = setupButton("Connect and start", async () => {
    if (!urlIn.value.trim() || !modIn.value.trim()) { go.disabled = false; return; }
    try {
      await api("/api/remote", {method: "POST", body: JSON.stringify({
        action: "server", base_url: urlIn.value.trim(), model: modIn.value.trim(), key: keyIn.value.trim(),
      })});
    } catch (err) { renderServerSetup(plan, err.message); return; }
    go.textContent = "Starting…";
    whenDaemonReturns(() => location.reload());
  });
  const back = el("button", "linkish setup-other", `Run a model on ${here} instead`);
  back.type = "button";
  back.onclick = () => renderPlan(plan);
  card.append(go, back);
}

// Moment 3 of progressive onboarding: optional 1-screen folder & macOS app opt-in (1-click skip).
async function renderReachStep() {
  const [cfgData, connData] = await Promise.all([
    api("/api/settings").catch(() => ({})),
    api("/api/connectors").catch(() => ({connectors: []})),
  ]);
  const card = setupCard("What can CodeRunner search?", "Choose sources to index on this computer. This grants read access only. You can change it later in Files & Search.");
  const entries = [];
  const addGroup = (title, choices) => {
    if (!choices.length) return;
    const list = el("div", "set-list");
    for (const {name, body} of choices) {
      const row = el("label", "set-row"), box = el("input"), info = el("span", "muted small");
      box.type = "checkbox";
      row.append(el("span", "set-row-label", name), info, box);
      list.appendChild(row);
      entries.push({name, body, box, info});
    }
    card.append(el("div", "setup-label", title), list);
  };
  addGroup("Folders", (cfgData.suggestions || []).filter((s) => !s.added).map((s) => ({name: s.name, body: {add: s.path}})));
  if (connData.supported !== false) {
    addGroup("Mac apps · search only", (connData.connectors || []).filter((c) => ["calendar", "notes", "mail"].includes(c.name))
      .map((c) => ({name: c.label, body: {source_add: c.name, search_only: true}})));
  }
  const problem = el("p", "setup-error");
  problem.setAttribute("role", "alert");
  const finish = async (apply) => {
    skip.disabled = go.disabled = true;
    problem.textContent = "";
    const failures = [];
    for (const entry of entries) entry.box.disabled = true;
    if (apply) {
      for (const entry of entries.filter((e) => e.box.checked && !e.saved)) {
        try {
          await api("/api/files", {method: "POST", body: JSON.stringify(entry.body)});
          entry.info.textContent = "Added";
          entry.saved = true;
        } catch (err) {
          entry.info.textContent = "Couldn’t add";
          failures.push(entry.name + " — " + (err.message || "Check your connection."));
        }
      }
    }
    if (!failures.length) {
      try {
        await api("/api/settings", {method: "PATCH", body: JSON.stringify({"owner.onboarded": true})});
        location.reload();
        return;
      } catch (err) { failures.push(err.message || "Couldn’t save setup."); }
    }
    for (const entry of entries) entry.box.disabled = Boolean(entry.saved);
    problem.textContent = failures.join(" · ");
    go.textContent = "Try again";
    skip.textContent = "Continue with saved sources";
    skip.disabled = go.disabled = false;
  };
  const go = setupButton("Start using CodeRunner", () => finish(true));
  const skip = el("button", "linkish setup-other", "Skip for now");
  skip.type = "button";
  skip.onclick = () => finish(false);
  card.append(problem, go, skip);
}

function addDraft(text) {
  const input = $("input");
  input.value = input.value.trim() ? input.value.trimEnd() + "\n\n" + text : text;
  input.dispatchEvent(new Event("input"));
  input.focus();
  input.setSelectionRange(input.value.length, input.value.length);
}

async function refreshStarters() {
  const list = $("starterList"), hint = $("starterHint");
  if (!list || !hint || !$("empty")) return;
  const files = await askQuietly("/api/files").catch(() => null);
  if (!$("empty")) return;
  const shared = files?.roots?.length || files?.sources?.enabled?.length;
  list.replaceChildren();
  const choice = (symbol, label, detail, action) => {
    const b = el("button", "example"), ic = el("span", "example-ico"), copy = el("span", "example-txt");
    b.type = "button";
    ic.appendChild(icon(NAV_ICONS[symbol]));
    copy.append(el("strong", "", label), el("span", "muted", detail));
    b.append(ic, copy, icon(NAV_ICONS.chevRight));
    b.onclick = action;
    list.appendChild(b);
  };
  choice("search", shared ? "Search files and apps" : "Choose folders and apps",
    shared ? "Find a name, date or phrase." : "Choose where CodeRunner can search.",
    () => shared ? openLibrary() : settingsUI.open("files"));
  choice("files", "Attach a document", "Ask about a bill, contract or notes.", () => $("filePick").click());
  choice("routines", "Schedule a task", "Get a daily briefing or track a price.", () => settingsUI.open("routines"));
  hint.replaceChildren();
  const sample = el("button", "linkish", "Try a sample invoice");
  sample.type = "button";
  sample.onclick = () => {
    if (waiting.length >= MAX_ATTACHED) { notice("Remove an attachment before adding a sample."); return; }
    preferFileMode();
    if (!waiting.some((w) => w.file.name === "sample-invoice.txt")) {
      const invoice = "Sample invoice #1042 · Example Studio\nIssued 7 April 2026 · Due 21 April 2026\nDesign work $240\nPrinting $60\nDeposit paid $100\n";
      attach([new File([invoice], "sample-invoice.txt", {type: "text/plain"})]);
    }
    if (!$("input").value.trim()) addDraft("How much is still due on the sample invoice, and when? Show the calculation.");
  };
  const research = el("button", "linkish", "Compare products online");
  research.type = "button";
  research.onclick = () => addDraft("Compare three options using current prices and links to the pages you read. My budget and requirements are ");
  hint.append(sample, research);
}

// The other way to start: Claude on Anthropic's API with the owner's key. Nothing to download, and not private,
// which this screen says in place of the promise the local one makes.
async function renderRemoteSetup(plan, problem) {
  const here = plan.hardware.os === "mac" ? "this Mac" : "this computer";
  const card = setupCard("Use Claude with your key", "Use your Anthropic account for replies. API charges may apply.");
  let remote;
  try {
    remote = await api("/api/remote");
    if (!remote?.models?.length) throw new Error("Claude is not available from here right now.");
  } catch (err) { card.append(el("p", "setup-error", err.message), setupButton("Back", () => renderPlan(plan))); return; }
  const model = modelName(remote.models[0].id);
  card.appendChild(el("div", "setup-label", "With an Anthropic key"));
  const roles = el("div", "roles");
  for (const [key, job, name, size] of [["planner", "Planning", model, "Anthropic"], ["eyes", "Vision", "Same model", ""],
                                         ["checker", "Safety check", "Same model", ""],
                                         ["search", "File search", `On ${here}`, "Set up later"], ["voice", "Voice", `On ${here}`, "Set up later"]]) {
    const row = el("div", "role" + (name === model ? "" : " shared"));
    row.append(icon(ROLE_ICONS[key]), el("span", "role-job", job), el("span", "role-model", name), el("span", "role-size", size));
    roles.appendChild(row);
  }
  card.appendChild(roles);
  card.appendChild(el("p", "setup-note", remote.warning));
  const form = el("form", "place-form remote-key"), key = el("input");
  key.type = "password"; key.placeholder = "Anthropic API key"; key.autocomplete = "off"; key.spellcheck = false;
  key.setAttribute("aria-label", "Anthropic API key");
  if (!remote.has_key) form.appendChild(key);
  card.appendChild(form);
  if (problem) card.appendChild(el("p", "setup-error", problem));
  const start = async () => {
    if (!remote.has_key && !key.value.trim()) { go.disabled = false; key.focus(); return; }
    try { await api("/api/remote", {method: "POST", body: JSON.stringify({action: "on", ...(remote.has_key ? {} : {key: key.value.trim()})})}); }
    catch (err) { renderRemoteSetup(plan, err.message); return; }
    go.textContent = "Starting…";
    whenDaemonReturns(() => location.reload());
  };
  const go = setupButton("Use Claude", start);
  form.onsubmit = (event) => { event.preventDefault(); go.click(); };
  card.appendChild(go);
  const back = el("button", "linkish setup-other", `Run a model on ${here} instead`);
  back.type = "button";
  back.onclick = () => renderPlan(plan);
  card.appendChild(back);
  key.focus();
}

// How long a download has left, from how its percentage has moved: [[seconds, percent], ...] at each change,
// oldest first, and the time now. Nothing until it has moved for a while, so the first guess is not a wild
// one; a download that stalls is given longer as it stalls.
function timeLeft(seen, now) {
  if (seen.length < 2) return "";
  const [t0, p0] = seen[0], p1 = seen[seen.length - 1][1];
  if (p1 >= 100 || p1 - p0 < 2 || now - t0 < 20) return "";
  const seconds = (100 - p1) * (now - t0) / (p1 - p0);
  if (seconds < 50) return "less than a minute left";
  if (seconds < 3300) return `about ${Math.max(1, Math.round(seconds / 60))} min left`;
  const hours = seconds / 3600;
  if (hours >= 24) return "more than a day left";
  return `about ${hours < 9.5 ? Math.round(hours * 2) / 2 : Math.round(hours)} hr left`;
}

// The stages of a setup, one row each, kept and filled in as setup goes on (so a bar moves instead of being
// drawn again): done, running (with a bar, counted while something downloads) or failed.
function showStages(box, job) {
  const rows = box.rows || (box.rows = new Map());
  for (const stage of job.stages || []) {
    let r = rows.get(stage.key);
    if (!r) {
      r = {row: el("div", "stage"), mark: el("span", "stage-mark"), label: el("div", "stage-label"), amount: el("span"),
           left: el("span"), meta: el("div", "stage-meta"), bar: el("div", "bar"), fill: el("span"),
           detail: el("div", "muted small"), seen: []};
      const body = el("div", "stage-body");
      r.meta.append(r.amount, r.left);
      r.bar.appendChild(r.fill);
      body.append(r.label, r.bar, r.meta, r.detail);
      r.row.append(r.mark, body);
      box.appendChild(r.row);
      rows.set(stage.key, r);
    }
    const running = stage.state === "running", counted = running && stage.percent != null;
    r.row.className = "stage " + stage.state;
    r.mark.textContent = stage.state === "done" ? "✓" : stage.state === "failed" ? "!" : "";
    if (r.label.textContent !== stage.label) { r.label.textContent = stage.label; r.seen = []; }   // another download
    let left = "";
    if (counted) {
      const now = Date.now() / 1000, last = r.seen[r.seen.length - 1];
      if (last && stage.percent < last[1]) r.seen = [];
      if (!last || stage.percent !== last[1]) r.seen.push([now, stage.percent]);
      while (r.seen.length > 2 && now - r.seen[1][0] > 180) r.seen.shift();     // the last three minutes' pace
      left = timeLeft(r.seen, now);
    }
    r.amount.textContent = counted ? `${stage.percent}%` + (stage.of_gb ? ` of ${gb(stage.of_gb)}` : "") : "";
    r.left.textContent = left;
    r.meta.hidden = !counted;
    r.bar.hidden = !counted;                        // a step with no percentage has its spinner: a bar there
                                                    // looked like progress that had stopped
    r.fill.style.width = counted ? `${stage.percent}%` : "";
    r.detail.hidden = true;                         // setup's own last line is under Details, not here
  }
  box.hidden = !rows.size;
}

// While setup runs: the app itself, in small. A request is typed and sent, the assistant says what it is doing,
// what it found and its answer come in as they would in a real task, and the next request slides over. What it
// shows is what the assistant is for; none of it is said in a caption.
const DEMOS = [
  {title: "Your files", icon: "M8 4h6l4 4v12H8z M14 4v4h4", ask: "When does my lease end?", doing: ["Searching your files", "Reading Lease-2024.pdf"],
   show: [{file: "Lease-2024.pdf", where: "Documents › Home"}],
   answer: "It ends on **31 March 2027**. Notice is two months, so tell them by 31 January."},
  {title: "The web", icon: "M12 4a8 8 0 1 0 0 16a8 8 0 1 0 0-16 M4 12h16 M12 4c3 3 3 13 0 16 M12 4c-3 3-3 13 0 16",
   ask: "Cheapest Pixel 9 on Amazon or eBay?", doing: ["Opening amazon.com", "Opening ebay.com"],
   show: [{page: "ebay.com", rows: [["eBay", "$549", "4.8★"], ["Amazon", "$599", "4.6★"]]}],
   answer: "**eBay**, by $50. The same 128 GB model, new and sealed on both."},
  {title: "Asks before it sends", icon: "M12 4l7 3v5c0 4-3 7-7 8c-4-1-7-4-7-8V7z M9 12l2 2l4-4",
   ask: "Email Sam that I'll be ten minutes late", doing: ["Writing the email"],
   show: [{approve: "Send this to Sam Lee?", text: "Running ten minutes late, please start without me."}],
   answer: "Sent to Sam."},
  {title: "Your day", icon: "M5 7h14v12H5z M5 10h14 M9 5v3 M15 5v3", ask: "What's on tomorrow?", doing: ["Checking your calendar"],
   show: [{list: [["10:00", "Design review"], ["13:00", "Lunch with Priya"], ["17:30", "Dentist"]]}],
   answer: "Three things. The dentist runs into your 5 pm call: shall I move the call?"},
  {title: "By voice", icon: "M6 10v4 M9 7v10 M12 5v14 M15 8v8 M18 10v4", voice: true, ask: "Remind me to call mum at six", doing: ["Setting a reminder"], show: [],
   answer: "Done. I'll remind you at **6:00 pm**."},
];

function demoItem(item) {
  if (item.file) {
    const row = el("div", "demo-file");
    const text = el("div", "");
    text.append(el("div", "demo-strong", item.file), el("div", "muted", item.where));
    row.append(icon("M8 4h6l4 4v12H8z M14 4v4h4"), text);
    return row;
  }
  const table = (rows) => {
    const made = el("table", "md-table demo-table");
    rows.forEach((cells, i) => {
      const row = made.insertRow();
      if (i === 0) row.className = "best";
      for (const cell of cells) row.insertCell().textContent = cell;
    });
    return made;
  };
  if (item.page) {            // a page's picture, as a task's thread carries one, beside what was read off it
    const row = el("div", "demo-page"), figure = el("div", ""), sheet = el("div", "demo-sheet");
    sheet.append(el("i", "bar-a"), el("i", "tile"), el("i", "tile"), el("i", "tile"), el("i", "line"), el("i", "line short"));
    figure.append(sheet, el("div", "demo-host muted", item.page));
    row.append(figure, table(item.rows));
    return row;
  }
  if (item.list) {
    const list = el("div", "demo-list");
    for (const [time, what] of item.list) { const row = el("div", ""); row.append(el("span", "muted", time), el("span", "", what)); list.appendChild(row); }
    return list;
  }
  const card = el("div", "ask demo-ask"), row = el("div", "row");
  row.append(el("span", "btn primary", "Allow"), el("span", "btn", "Deny"));
  card.append(el("div", "ask-title", item.approve), el("div", "muted", `“${item.text}”`), row);
  return card;
}

function showcase() {
  const wrap = el("div", "showcase"), box = el("div", "demo"), stage = el("div", "demo-stage");
  const composer = el("div", "demo-composer"), typed = el("span", "demo-typed"), send = el("span", "demo-send", "↑");
  const mic = el("span", "demo-mic"), dots = el("div", "demo-dots");
  for (let i = 0; i < 4; i++) mic.appendChild(el("i"));
  composer.append(mic, typed, el("span", "demo-caret"), send);
  DEMOS.forEach(() => dots.appendChild(el("i")));
  const bar = el("div", "demo-bar"), label = el("span", "demo-label");
  bar.appendChild(label);
  box.append(bar, stage, composer);
  wrap.append(box, dots);
  wrap.setAttribute("aria-hidden", "true");       // decoration: setup's progress above is what is read out
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const add = (panel, node) => { if (!calm) node.classList.add("demo-in"); panel.appendChild(node); return node; };

  // The answer comes in word by word; **bold** is made as it arrives, not shown as asterisks first.
  async function stream(node, text) {
    const parts = text.split("**");
    for (let i = 0; i < parts.length; i++) {
      const into = i % 2 ? node.appendChild(el("strong")) : node;
      for (const word of parts[i].split(/(?<= )/)) {
        if (!word) continue;
        into.appendChild(document.createTextNode(word));
        if (!calm) await wait(55);
      }
    }
  }

  async function play(index) {
    const demo = DEMOS[index], panel = el("div", "demo-panel enter"), before = stage.firstElementChild;
    [...dots.children].forEach((dot, i) => dot.classList.toggle("on", i === index));
    label.replaceChildren(icon(demo.icon), el("span", "", demo.title));
    stage.appendChild(panel);
    if (before) { before.classList.add("leave"); setTimeout(() => before.remove(), 650); }
    panel.getBoundingClientRect();                 // placed off to the right first, so that it slides in
    panel.classList.remove("enter");
    composer.classList.toggle("voice", Boolean(demo.voice));
    typed.textContent = "";
    await wait(calm ? 200 : 500);
    for (const piece of demo.voice ? demo.ask.split(/(?<= )/) : demo.ask) {       // spoken: a word at a time
      typed.textContent += piece;
      if (!calm) await wait(demo.voice ? 190 : 24 + Math.random() * 34);
      if (!wrap.isConnected) return;
    }
    await wait(420);
    send.classList.add("go");
    await wait(170);
    send.classList.remove("go");
    typed.textContent = "";
    composer.classList.remove("voice");
    add(panel, el("div", "bubble-user", demo.ask));
    await wait(520);
    const now = add(panel, el("div", "now"));
    now.append(el("span", "now-dot"), el("span", "now-what"));
    for (const doing of demo.doing) { now.lastChild.textContent = `${doing}…`; await wait(1150); }
    for (const item of demo.show) {
      const node = add(panel, demoItem(item));
      panel.insertBefore(node, now);                // what is found goes above the line that says what is happening
      await wait(850);
      if (item.approve) {                           // the owner's yes, before anything is sent
        now.lastChild.textContent = "Waiting for you…";
        await wait(900);
        node.querySelector(".btn.primary").classList.add("pressed");
        await wait(380);
        node.classList.add("closed");
        node.querySelector(".row").replaceChildren(el("span", "muted", "Allowed"));
        await wait(350);
      }
    }
    now.remove();
    await stream(add(panel, el("div", "answer")), demo.answer);
    await wait(3600);
  }

  (async () => {
    await wait(80);                                 // the card is on the page by now
    for (let i = 0; wrap.isConnected; i = (i + 1) % DEMOS.length) await play(i);
  })();
  return wrap;
}

// While setup runs the same card is kept and only what changed is filled in, so what is on it does not flicker.
let progressView = null;

function renderProgress(job) {
  const running = job.state === "running";
  if (running && progressView?.card.isConnected) {
    showStages(progressView.stages, job);
    progressView.log.replaceChildren(...job.lines.map((line) => el("div", "", line)));
    progressView.details.hidden = !job.lines.length;
    if (progressView.details.open) progressView.log.scrollTop = progressView.log.scrollHeight;
    return;
  }
  const license = job.state === "failed" ? job.result?.needs_license : null;
  if (license) { progressView = null; renderLicense(license); return; }
  const short = job.state === "failed" ? job.result?.memory_short : null;
  if (short) { progressView = null; renderMemory(short, job.result.next); return; }
  const card = setupCard(running ? "Setting up your assistant" : job.state === "done" ? "Ready" : "Setup did not finish",
                         running ? "This takes a while the first time. It keeps going if you close the window." :
                         job.state === "done" ? "Starting the assistant with its model…" : "");
  const stages = el("div", "stages");
  showStages(stages, job);
  // What setup itself printed, for whoever wants it; open when there are no stages to show instead.
  const details = el("details", "setup-why"), log = el("div", "setup-log");
  details.open = !stages.children.length && job.lines.length > 0;
  details.hidden = !job.lines.length;
  log.append(...job.lines.map((line) => el("div", "", line)));
  details.append(el("summary", "", "Details"), log);
  if (running) {
    // The steps, done and still to come, beside the app in small: how far along it is, and what it is for.
    const cols = el("div", "setup-cols");
    cols.append(stages, showcase());
    card.classList.add("setup-wide");
    card.append(cols, details);
    progressView = {card, stages, details, log};
    return;
  }
  card.appendChild(stages);
  progressView = null;
  if (job.state === "failed") {
    // What went wrong, once, and the ways on: the same again, the next choice where setup named one, or back.
    const again = (model) => async () => {
      await api("/api/setup", {method: "POST", body: JSON.stringify({action: "start", ...(model ? {model} : {})})}).catch(() => {});
      watchSetup();
    };
    const next = job.result?.next, back = el("button", "linkish setup-other", "Back");
    back.type = "button";
    back.onclick = showPlan;
    card.append(el("p", "setup-error", plainError(job.result?.error) || "Setup did not finish."), setupButton("Try again", again(null)));
    if (next) {
      const other = el("button", "btn setup-next", `Use ${next.name || modelName(next.model)}` +
                                                   (next.download_gb ? ` (${gb(next.download_gb)} download)` : ""));
      other.onclick = () => { other.disabled = true; again(next.model)(); };
      card.appendChild(other);
    }
    card.append(el("div", "", ""), back);
  }
  card.appendChild(details);
}

// Setup stopped at a model whose licence asks to be agreed to: say which and why, link to it, and go on from
// here on a yes.
function renderLicense(license) {
  const card = setupCard("One thing to agree to", `${license.name || modelName(license.model)} comes with a licence that asks for your agreement.`);
  const box = el("div", "roles license");
  const reason = (license.reason || "").replace(/;?\s*review \S+ and accept it once/, "");
  box.appendChild(el("div", "", reason ? `${reason}.` : "Its licence has terms to accept before it is downloaded."));
  if (/^https?:\/\//.test(license.link || "")) {
    const link = el("a", "linkish", "Read the licence");
    link.href = license.link; link.target = "_blank"; link.rel = "noopener";
    box.appendChild(link);
  }
  card.appendChild(box);
  const agree = setupButton("Agree and continue", async () => {
    await api("/api/setup", {method: "POST", body: JSON.stringify({action: "start", model: license.model, accept_license: true})}).catch(() => {});
    watchSetup();
  });
  const other = el("button", "linkish setup-other", "Back");
  other.type = "button";
  other.onclick = showPlan;
  card.append(agree, el("div", "", ""), other);
}

// The model suits this computer but not this moment: other apps hold the memory it needs. Say how much, and
// offer the two ways on: make room and try again, or take the smaller model that fits now.
function renderMemory(short, next) {
  const card = setupCard(`Not enough ${short.graphics ? "graphics memory" : "memory"} free right now`,
                         `${modelName(short.model)} needs ${gb(short.need_gb)}${short.graphics ? " of graphics memory" : ""} ` +
                         `and ${gb(short.free_gb)} is free. Close a few apps, then try again.`);
  const start = (model) => async () => {
    await api("/api/setup", {method: "POST", body: JSON.stringify({action: "start", ...(model ? {model} : {})})}).catch(() => {});
    watchSetup();
  };
  const bar = el("div", "diskbar membar"), have = el("span", "take");
  have.style.width = `${Math.min(short.free_gb / short.need_gb * 100, 100)}%`;
  bar.appendChild(have);
  bar.title = `${gb(short.free_gb)} free of the ${gb(short.need_gb)} it needs`;
  card.append(bar, setupButton("Try again", start(null)));
  if (next) {
    const other = el("button", "linkish setup-other", `Use ${next.name || modelName(next.model)} instead` +
                                                      (next.download_gb ? ` (${gb(next.download_gb)} download)` : ""));
    other.type = "button";
    other.onclick = () => { other.disabled = true; start(next.model)(); };
    card.append(el("div", "", ""), other);
  }
}

async function watchSetup() {
  clearTimeout(setupTimer);
  let job;
  try { job = await api("/api/setup"); }
  catch { setupTimer = setTimeout(watchSetup, 1500); return; }      // the daemon is starting again
  if (job.state === "failed") { renderProgress(job); return; }
  if (job.state === "running" || (job.state === "done" && setupDone++ < 40)) {
    renderProgress(job);
    setupTimer = setTimeout(watchSetup, 1500);
    return;
  }
  // After first-run local setup completes, offer the 1-screen optional folder & Mac apps reach step once.
  location.reload();              // set up, and the daemon that answers now was started with the model; the page
                                  // then shows the reach step if it is still owed (checkSetup)
}

// Whether the "what can it reach" step is still to be shown: a local model is set up, the step was never
// answered, and nothing is shared yet (an install from before the step, with its folders chosen, is left alone).
// Not in remote mode: the step promises that everything stays on this computer.
async function reachPending() {
  const cfg = await api("/api/settings").catch(() => null);
  if (!cfg?.settings || cfg.settings["owner.onboarded"]) return false;
  const [files, status] = await Promise.all([api("/api/files").catch(() => null), api("/api/status").catch(() => null)]);
  return Boolean(files && status) && !status.remote && !(files.roots || []).length;
}

// True when the page shows the first-run screen instead of tasks.
async function checkSetup() {
  let job;
  try { job = await api("/api/setup"); } catch { return false; }
  if (job.state === "running") { renderProgress(job); watchSetup(); return true; }
  if (job.configured) {
    // Setup finished while the window was closed or the page was loaded again: the step after it is still owed.
    if (!(await reachPending())) return false;
    await renderReachStep();
    return true;
  }
  if (job.state === "failed") renderProgress(job);
  else if (job.plan) renderPlan(job.plan);
  else showPlan();
  return true;
}

// ---- the browser on this Mac: a tab beside the screen and the terminal --------------------------------
// The shell keeps the browser itself (app/browser.js); this page draws its tabs, the address and three buttons,
// and says where it goes. A site that blocks the sandbox's browser continues here once the owner allows it.

const BROWSER_NAMES = {chrome: "Chrome", brave: "Brave", edge: "Edge", chromium: "Chromium", firefox: "Firefox"};
const BACK_ICON = "M15 6l-6 6l6 6";
const FORWARD_ICON = "M9 6l6 6l-6 6";
const RELOAD_ICON = "M19 12a7 7 0 1 1-2-4.9 M19 4v4h-4";
const MORE_ICON = "M5 12h.01 M12 12h.01 M19 12h.01";
const browserState = {tabs: [], canBack: false, canForward: false, connected: false, keep: "always", placed: "", timer: null,
                      menuPage: null};

function placeBrowser() {
  if (!shellBrowser) return;
  const r = $("bView").getBoundingClientRect();
  const shown = view === "browser" && !document.hidden &&
    !document.querySelector(".lightbox, .set-backdrop, dialog[open]") && !browserState.menuPage && r.width > 0 && r.height > 0;
  const placed = `${Math.round(r.left)},${Math.round(r.top)},${Math.round(r.width)},${Math.round(r.height)},${shown}`;
  if (placed === browserState.placed) return;
  browserState.placed = placed;
  shellBrowser.place({x: r.left, y: r.top, width: r.width, height: r.height}, shown);
}

const hostOf = (url) => { try { return new URL(url).host.replace(/^www\./, ""); } catch { return ""; } };

function drawBrowser(next) {
  Object.assign(browserState, next || {});
  const tabs = browserState.tabs || [];
  const row = $("bTabs");
  row.replaceChildren();
  for (const tab of tabs) {
    const item = el("div", "b-tab" + (tab.active ? " on" : "") + (tab.assistant ? " assistant" : ""));
    item.setAttribute("role", "tab");
    item.setAttribute("aria-selected", String(tab.active));
    const name = tab.title || hostOf(tab.url) || "New tab";
    item.title = tab.assistant ? `${name} · in use by the assistant` : name;
    const label = el("span", "b-tab-name", name);
    item.onclick = () => shellBrowser.act({action: "select", id: tab.id});
    const close = el("button", "b-tab-close");
    close.type = "button";
    close.setAttribute("aria-label", `Close ${name}`);
    close.replaceChildren(icon(CLOSE_ICON));
    close.onclick = (event) => { event.stopPropagation(); shellBrowser.act({action: "close", id: tab.id}); };
    item.append(label, close);
    row.appendChild(item);
  }
  const add = el("button", "b-btn b-new");
  add.type = "button";
  add.title = "New tab";
  add.setAttribute("aria-label", "New tab");
  add.replaceChildren(icon(PLUS_ICON));
  add.onclick = () => { shellBrowser.act({action: "new"}); $("bUrl").focus(); };
  row.appendChild(add);
  const active = tabs.find((tab) => tab.active);
  const menuPage = browserState.menuPage;
  if (menuPage && (menuPage.id !== active?.id || menuPage.url !== active?.url)) closeBrowserMenu();
  $("browser").classList.toggle("single-tab", tabs.length <= 1);
  // Keep the workspace tool in a predictable place. The current site
  // belongs in the address bar and the tab's tooltip.
  const site = active && active.url !== "about:blank" ? hostOf(active.url) : "";
  $("viewBrowser").title = [hostBrowser(true), site].filter(Boolean).join(" · ");
  if (document.activeElement !== $("bUrl")) $("bUrl").value = active && active.url !== "about:blank" ? active.url : "";
  $("bBack").disabled = !browserState.canBack;
  $("bForward").disabled = !browserState.canForward;
  $("bReload").classList.toggle("loading", Boolean(active?.loading));
  $("bNote").hidden = tabs.length > 0;
  placeBrowser();
}

function startBrowser() {
  if (!shellBrowser) return;
  $("viewBrowser").hidden = false;
  $("viewsGap").hidden = false;
  for (const [id, d] of [["bBack", BACK_ICON], ["bForward", FORWARD_ICON], ["bReload", RELOAD_ICON], ["bNewInline", PLUS_ICON], ["bMore", MORE_ICON]])
    $(id)?.replaceChildren(icon(d));
  if ($("bNewInline")) $("bNewInline").onclick = () => { shellBrowser.act({action: "new"}); $("bUrl").focus(); };
  $("bMore").onclick = () => ($("bMenu").hidden ? openBrowserMenu() : closeBrowserMenu());
  document.addEventListener("keydown", (event) => { if (event.key === "Escape" && !$("bMenu").hidden) closeBrowserMenu(); });
  document.addEventListener("pointerdown", (event) => {
    if (!$("bMenu").hidden && !event.target.closest?.("#bMenu, #bMore")) closeBrowserMenu();
  });
  const navigate = (action, url) => {
    const active = browserState.tabs.find(tab => tab.active);
    if (active) shellBrowser.act({action, id: active.id, url});
    else if (action === "go") shellBrowser.act({action: "new", url});
  };
  $("bBack").onclick = () => navigate("back");
  $("bForward").onclick = () => navigate("forward");
  $("bReload").onclick = () => navigate("reload");
  $("bBar").onsubmit = (event) => {
    event.preventDefault();
    const typed = $("bUrl").value.trim();
    if (typed) navigate("go", typed);
    $("bUrl").blur();
  };
  shellBrowser.onState((next) => drawBrowser(next));
  // The assistant went on with a page here: the tab is shown, unless the owner has the sandbox's screen.
  shellBrowser.onFront(() => {
    const active = [...state.running.entries()].find(([, run]) => run.conversation === state.conversation);
    if (active && active[0] !== follow.paused && active[1].surface === "screen" && !control) setView("browser");
  });
  shellBrowser.state().then((first) => drawBrowser(first)).catch(() => {});
  new ResizeObserver(() => placeBrowser()).observe($("bView"));
  $("computer").addEventListener("scroll", placeBrowser, {passive: true});
  window.addEventListener("resize", placeBrowser);
  document.addEventListener("visibilitychange", placeBrowser);
  // A move with no change of size (the sidebar put away, the panel scrolled by a fold opening) is caught here.
  browserState.timer = setInterval(() => { if (view === "browser" || browserState.placed.endsWith("true")) placeBrowser(); }, 400);
}

// The "..." menu beside the address: the page's address out (the default browser, the clipboard), its cookies in
// (import, for the sites the owner names), how long cookies stay, and a clean slate. The page itself is a view
// drawn over everything here, so while the menu is open the page is shown as a still in its place.
function menuItem(label, onclick, {danger = false, disabled = false} = {}) {
  const item = el("button", "b-item" + (danger ? " danger" : ""), label);
  item.type = "button";
  item.setAttribute("role", "menuitem");
  item.disabled = disabled;
  item.onclick = onclick;
  return item;
}

function openBrowserMenu() {
  const menu = $("bMenu"), active = (browserState.tabs || []).find((tab) => tab.active);
  const web = /^https?:/.test(active?.url || "");
  // Each opening owns its capture, even if the same tab is reopened before it arrives.
  const page = {id: active?.id, url: active?.url};
  browserState.menuPage = page;
  if (active) shellBrowser.act({action: "still", ...page}).then(still => {
    if (still && browserState.menuPage === page) $("bView").style.backgroundImage = `url("${still}")`;
  }).catch(() => {});
  placeBrowser();
  const sendLink = async action => {
    if (browserState.menuPage !== page) return;
    closeBrowserMenu();
    const sent = await shellBrowser.act({action, ...page}).catch(() => false);
    if (!sent) notice(action === "copy" ? "Couldn’t copy the link. Check the current page." : "Couldn’t open the link. Check the current page.");
    else if (action === "copy") notice("Link copied.");
  };
  const keep = el("div", "b-item");
  const choice = el("div", "b-keep");
  for (const [mode, label] of [["quit", "Until quit"], ["always", "Always"]]) {
    const button = el("button", browserState.keep === mode ? "on" : "", label);
    button.type = "button";
    button.setAttribute("aria-pressed", String(browserState.keep === mode));
    button.onclick = async () => {
      browserState.keep = await shellBrowser.act({action: "keep", url: mode});
      choice.querySelectorAll("button").forEach((b) => { b.classList.toggle("on", b === button); b.setAttribute("aria-pressed", String(b === button)); });
    };
    choice.appendChild(button);
  }
  keep.append(el("span", "", "Keep cookies"), choice);
  menu.replaceChildren(
    menuItem("Open in default browser", () => sendLink("open-outside"), {disabled: !web}),
    menuItem("Copy link", () => sendLink("copy"), {disabled: !web}),
    el("div", "b-sep"),
    menuItem("Import cookies…", () => importForm(active?.url)),
    keep,
    el("div", "b-sep"),
    menuItem("Clear browsing data", () => clearForm(), {danger: true}));
  menu.hidden = false;
  $("bMore").setAttribute("aria-expanded", "true");
}

function closeBrowserMenu() {
  $("bMenu").hidden = true;
  $("bMore").setAttribute("aria-expanded", "false");
  browserState.menuPage = null;
  $("bView").style.backgroundImage = "";
  placeBrowser();
}

function formRow(...buttons) {
  const row = el("div", "row");
  row.append(...buttons);
  return row;
}

// Asked once, then done: this browser's cookies, site data, cache and history; nothing of the owner's own browser.
function clearForm() {
  const form = el("div", "b-form");
  const cancel = el("button", "btn", "Cancel");
  const clear = el("button", "btn danger-fill", "Clear");
  cancel.type = clear.type = "button";
  cancel.onclick = () => closeBrowserMenu();
  clear.onclick = async () => {
    clear.disabled = true;
    try { await shellBrowser.act({action: "clear"}); notice("Browsing data cleared."); }
    catch { notice("That did not work. Try again."); }
    closeBrowserMenu();
  };
  form.append(el("p", "", "Clear cookies, site data and history in this browser? You will be signed out of its sites."),
              formRow(cancel, clear));
  $("bMenu").replaceChildren(form);
}

// Cookies from the owner's own browser, for the one site they name (the page's site to start with).
async function importForm(url) {
  const form = el("form", "b-form");
  const site = el("input", "");
  site.placeholder = "example.com";
  site.setAttribute("aria-label", "Site");
  try { site.value = new URL(url || "").hostname.replace(/^www\./, ""); } catch { /* no page: the owner types the site */ }
  const from = el("select", "");
  from.setAttribute("aria-label", "From");
  let info = {};
  try { info = await api("/api/browser/mac"); } catch { /* said below */ }
  for (const browser of info.browsers || []) from.appendChild(Object.assign(el("option", "", browser.name), {value: browser.id}));
  const cancel = el("button", "btn", "Cancel");
  const go = el("button", "btn primary", "Import");
  cancel.type = "button";
  go.type = "submit";
  cancel.onclick = () => closeBrowserMenu();
  const none = !(info.browsers || []).length;
  go.disabled = none;
  form.onsubmit = async (event) => {
    event.preventDefault();
    const name = site.value.trim();
    if (!name) return;
    go.disabled = true;
    try {
      const done = await api("/api/browser/mac/import", {method: "POST", body: JSON.stringify({domains: [name], browser: from.value})});
      notice(done.imported ? `Imported ${done.imported} cookies for ${name}.` : `No ${done.browser} cookies for ${name}.`);
      closeBrowserMenu();
    } catch (err) { notice(err.message); go.disabled = false; }
  };
  form.append(el("p", "", none ? `No Chrome or Firefox cookies were found on ${thisMachine()}.` :
                 "Your sign-in for one site, from your own browser. macOS asks first."),
              site, from, formRow(cancel, go));
  $("bMenu").replaceChildren(form);
  site.focus();
}

// ---- start -------------------------------------------------------------------------

// A thread opened by id: #c=<id> in the address (the desktop app's menu bar or a notification, as the window
// opens), or the shell's word once the page is here. #computer=expanded, or the shell's word, opens the
// assistant's computer on its screen, as large as the window (the popover's live screen, expanded).
function threadInAddress() {
  if (location.hash === "#computer=expanded") {
    history.replaceState(null, "", location.pathname + location.search);
    expandComputer();
    return "";
  }
  const found = location.hash.match(/^#c=([^&]+)$/);
  if (!found) return "";
  history.replaceState(null, "", location.pathname + location.search);
  try { return decodeURIComponent(found[1]); } catch { return ""; }
}
async function openById(id) {
  if (!id || state.setup) return;
  if ($("shell").classList.contains("expanded")) setExpanded(false);    // the thread is what was asked for
  const list = await api("/api/conversations").catch(() => []);
  await openConversation(id, list.find((c) => c.conversation === id)?.title || "Task");
}
function expandComputer() {
  if (state.setup) return;
  setView("screen");
  setExpanded(true);
}
function reviewProfile(profile, target) {
  const dialog = $("switchReview");
  $("switchHeading").textContent = "Switch to " + profile.name + "?";
  $("switchWarning").textContent = "New requests, conversation context, file excerpts and tool results will go to "
    + target + " until you switch back. Usage charges may apply.";
  dialog.returnValue = "";
  dialog.onclose = async () => {
    placeBrowser();
    $("modelsLine").focus();
    if (dialog.returnValue !== "switch") return;
    try { await api("/api/profiles", {method: "POST", body: JSON.stringify({action: "switch", id: profile.id})}); }
    catch (err) { notice(err.message); return; }
    notice("Switching…");
    whenDaemonReturns(() => location.reload());
  };
  dialog.showModal();
  placeBrowser();
}

async function renderChoices(pop, data) {
  const saved = await api("/api/profiles").catch(() => null);
  if (!pop.isConnected) return;
  const heading = label => pop.appendChild(el("div", "quick-heading", label));
  const opt = (label, side, on, title) => {
    const b = el("button", "quick-opt" + (on ? " on" : ""));
    b.type = "button";
    b.append(el("span", "", label), el("span", "muted small", side || ""));
    if (on) { b.setAttribute("aria-current", "true"); b.appendChild(icon("M5 12l4 4L19 6")); }
    if (title) b.title = title;
    pop.appendChild(b);
    return b;
  };
  const profiles = (saved?.profiles || []).filter(p => p.kind !== "local");
  const choices = data?.choices || [];
  const dest = destination(state.status);
  if (!profiles.some(p => p.active) && !choices.some(c => c.active) && state.model) {
    heading("Current model");
    opt(modelName(state.model), dest.label, true).onclick = () => settingsUI.close();
  }
  if (choices.length) heading(onMac() ? "On this Mac" : "On this computer");
  for (const c of choices) {
    const timing = c.step_s > 0 ? "~" + Math.max(1, Math.round(c.step_s)) + "s/step" : "Installed";
    const side = (c.recommended ? "Recommended · " : "") + (c.installed ? timing : "Download") +
                 (c.warning ? " · small" : "");
    opt(c.name, side, c.active, c.warning || "").onclick = () => { settingsUI.close(); if (!c.active) switchLocal(c); };
  }
  if (profiles.length) heading("Saved connections");
  for (const p of profiles) {
    const where = destination({remote: {...p, provider: p.kind === "claude" ? "anthropic" : "openai"}});
    opt(p.name, where.label, p.active).onclick = () => {
      settingsUI.close();
      if (!p.active) reviewProfile(p, where.target || where.label);
    };
  }
  if (!data || !saved) pop.appendChild(el("p", "muted small", "Some models could not be loaded."));
  if (pop.childElementCount) pop.appendChild(el("div", "quick-sep"));
  const settings = (label, section) => {
    opt(label).onclick = () => { settingsUI.close(); settingsUI.open(section); };
  };
  settings("Set up Claude…", "claude");
  const openai = opt("Add an OpenAI key…");
  openai.onclick = (e) => { e.stopPropagation(); pop.replaceChildren(openaiForm(pop)); };
}

// A model on this computer: set up (downloaded first when it is not here yet), then used. Progress and any
// failure are shown, since setup runs in the background (/api/setup).
async function switchLocal(choice, acceptLicense = false) {
  try {
    await api("/api/models", {method: "POST", body: JSON.stringify({action: choice.automatic ? "automatic" : "switch", model: choice.id,
                                                                     accept_license: acceptLicense})});
  } catch (err) { notice(err.message); return; }
  notice(`Setting up ${choice.name}…`);
  for (;;) {
    await new Promise((r) => setTimeout(r, 1500));
    const job = await api("/api/setup").catch(() => null);
    if (!job) continue;
    if (job.state === "running") {
      const last = (job.lines || []).slice(-1)[0];
      if (last) notice(`${choice.name}: ${last}`);
      continue;
    }
    const result = job.result || {};
    if (result.ok) { notice("Switching…"); whenDaemonReturns(() => location.reload()); return; }
    if (result.needs_license && !acceptLicense) {
      const lic = result.needs_license;
      if (confirm(`${lic.name}: ${lic.reason}\n\nAccept this license and set it up?`)) switchLocal(choice, true);
      else notice(`${lic.name} was not set up: its license was not accepted.`);
      return;
    }
    notice(result.error || `${choice.name} could not be set up.`);
    return;
  }
}

function openaiForm(pop) {
  const form = el("form", "quick-form");
  const model = el("input", "");
  model.placeholder = "Model, e.g. gpt-5-mini";
  const key = el("input", "");
  key.type = "password";
  key.placeholder = "OpenAI API key";
  key.autocomplete = "off";
  const add = el("button", "btn primary", "Add and use");
  add.type = "submit";
  form.append(el("div", "muted small", "Not private: requests go to OpenAI."), model, key, add);
  form.onsubmit = async (e) => {
    e.preventDefault();
    add.disabled = true;
    try {
      const done = await api("/api/profiles", {method: "POST", body: JSON.stringify(
        {action: "add", kind: "openai", model: model.value.trim(), key: key.value.trim()})});
      key.value = "";
      await api("/api/profiles", {method: "POST", body: JSON.stringify({action: "switch", id: done.added})});
    } catch (err) { notice(err.message); add.disabled = false; return; }
    settingsUI.close();
    notice("Switching…");
    whenDaemonReturns(() => location.reload());
  };
  setTimeout(() => model.focus(), 0);
  return form;
}

$("collapseSidebar")?.addEventListener("click", () => showSidebar(false));
const openLibrary = createLibrary({
  get: askQuietly, conversations: () => convCache, openConversation, placeBrowser, sizeText,
  draft: (text, documents) => { if (documents) preferFileMode(); addDraft(text); }, openSettings: () => settingsUI.open("files"),
});
$("navSearch").onclick = () => openLibrary();
$("navOutputs").onclick = () => openLibrary(true);
$("navFiles")?.addEventListener("click", () => settingsUI.open("files"));
$("navRoutines")?.addEventListener("click", () => settingsUI.open("routines"));
$("navCustomize")?.addEventListener("click", () => settingsUI.open("models"));
document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    if (!state.setup && !document.querySelector(".set-backdrop, dialog[open]")) openLibrary();
  }
});


// ---- Workspace Companion Deck (fills the space cleanly below the top-pinned VNC screen) ----

// A failed step's own words: its error line, else its first line that is not one of the browser tools' headers
// (tab, url, title), which mean nothing to the owner.
function failureLine(preview, tool) {
  const lines = String(preview || "").split("\n").map((l) => l.trim()).filter(Boolean);
  const said = lines.find((l) => /^(error|reason|failed)\s*:/i.test(l));
  if (tool === "browser_batch" && said === "Error: batch stopped.") {
    const step = /^Step (\d+) \([^)]+\) Error:\s*(.+)$/i.exec(lines[lines.indexOf(said) + 1] || "");
    if (step) return `Step ${step[1]} · ${step[2].replace(/; steps \d+-\d+ were not taken$/, "")}`;
  }
  if (said) return said.replace(/^[^:]+:\s*/, "");
  return lines.find((l) => !/^(tab|url|title|page|status|ok)\s*:/i.test(l)) || "That did not work";
}

function toolDetail(name, a, title = "") {
  if (!a || typeof a !== "object") return "";
  let sub = "";
  switch (name) {
    case "browser_open": case "browser_navigate": sub = trunc(String(a.url || "").replace(/^https?:\/\/(www\.)?/, ""), 72); break;
    case "browser_search": sub = trunc(String(a.query || ""), 72); break;
    case "browser_batch": sub = Array.isArray(a.steps) ? `${a.steps.length} batched actions` : ""; break;
    case "browser_find": sub = a.text ? `“${trunc(a.text, 50)}”` : ""; break;
    case "browser_select": sub = a.option ? trunc(a.option, 50) : ""; break;
    case "browser_type": sub = a.text ? `“${trunc(a.text, 44)}”` : ""; break;
    case "calendar_term":
      if (Array.isArray(a.lengths) && a.lengths.every(Number.isInteger)) {
        const overlap = a.timing === "concurrent" && a.lengths.length > 1;
        sub = trunc(`${a.start} · ${a.lengths.join(overlap ? " and " : " + ")} ${a.unit}${overlap ? " (concurrent)" : ""}`, 72);
      }
      break;
    case "run_python": sub = codeSummaryLine(a.code); break;
    case "run_shell": sub = codeSummaryLine(a.command); break;
    case "files_search": sub = trunc(String(a.query || ""), 60); break;
    case "file_read": case "file_view": case "file_listen": case "write_file": case "edit_file":
      sub = trunc(String(a.path || ""), 68); break;
    case "browser_task": sub = trunc(String(a.goal || ""), 72); break;
    default: sub = a.say ? trunc(String(a.say), 72) : ""; break;
  }
  return sub && sub !== title ? sub : "";
}

let vncRatioObserver = null;
function syncVncRatio() {
  const wrap = $("screenWrap"), scr = $("screen");
  if (!wrap || !scr) return;
  const apply = () => {
    const cv = scr.querySelector("canvas");
    if (cv && cv.width > 100 && cv.height > 100) {
      wrap.style.setProperty("--vnc-ratio", `${cv.width} / ${cv.height}`);
    }
  };
  apply();
  if (!vncRatioObserver) {
    vncRatioObserver = new MutationObserver(apply);
    vncRatioObserver.observe(scr, {childList: true, subtree: true, attributes: true, attributeFilter: ["width", "height"]});
  }
}

let deckScheduled = false;
function scheduleDeck() {
  if (deckScheduled) return;
  deckScheduled = true;
  requestAnimationFrame(() => { deckScheduled = false; renderDeck(); });
}

function activeDeckData() {
  const views = [...state.views.values()];
  const runningView = views.find((v) => v.status === "running") || null;
  const latestView = views.length ? views[views.length - 1] : null;
  const feed = [];
  const pages = new Map();
  const files = [];
  let planSteps = [];
  for (const v of views) {
    for (const item of v.feed || []) feed.push(item);
    for (const [k, p] of (v.pages || new Map())) {
      const prev = pages.get(k);
      if (prev) prev.visits += p.visits; else pages.set(k, {...p});
    }
    for (const f of v.threadFiles || []) files.push(f);
    if (v === (runningView || latestView)) planSteps = v.planSteps || [];
  }
  return {views, runningView, latestView, feed, pages: [...pages.values()], files, planSteps};
}

function updateDeckClock(view, elapsed) {
  const clk = $("deckLiveClock");
  if (!clk || clk.dataset.task !== view.id) return;
  clk.textContent = (view.steps ? `Step ${view.steps} · ` : "") + clock(elapsed);
}

function setDeckTab(tab) {
  state.deckTab = ["activity", "pages", "files"].includes(tab) ? tab : "activity";
  for (const [id, name] of [["deckTabActivity", "activity"], ["deckTabPages", "pages"], ["deckTabFiles", "files"]]) {
    $(id)?.classList.toggle("on", state.deckTab === name);
    $(id)?.setAttribute("aria-selected", String(state.deckTab === name));
  }
  renderDeck();
}

function renderDeck() {
  const body = $("deckBody"), meta = $("deckMeta"), planBox = $("deckPlan");
  if (!body || !meta || !planBox) return;
  const {runningView, latestView, feed, pages, files, planSteps} = activeDeckData();

  // Tab count badges
  const setCount = (id, n) => { const node = $(id); if (!node) return; node.hidden = !n; node.textContent = String(n); };
  setCount("deckCountActivity", feed.length);
  setCount("deckCountPages", pages.length);
  setCount("deckCountFiles", files.length);

  // Header right meta: live clock + quick "Answer now" while running, or summary/Expand when idle
  meta.replaceChildren();
  if (runningView) {
    const clk = el("span", "", (runningView.steps ? `Step ${runningView.steps} · ` : "") + clock(Date.now() / 1000 - runningView.started));
    clk.id = "deckLiveClock";
    clk.dataset.task = runningView.id;
    const wrapBtn = el("button", "deck-wrap-btn", "Answer now");
    wrapBtn.type = "button";
    wrapBtn.title = "Ask the assistant to wrap up and answer with what it has found so far";
    wrapBtn.disabled = Boolean(runningView.wrapping);
    if (runningView.wrapping) wrapBtn.textContent = "Wrapping…";
    wrapBtn.onclick = () => runningView.requestWrap();
    meta.append(clk);
    if (runningView.canWrap) meta.append(wrapBtn);
  } else if (latestView && latestView.finished) {
    const took = clock(latestView.finished - latestView.started);
    meta.append(el("span", "", latestView.steps ? `${latestView.steps} steps · ${took}` : took));
  }

  // Compact expandable plan progress bar (only when this thread has a plan)
  if (planSteps.length && state.conversation && state.conversation !== "check") {
    const doneCount = planSteps.filter((s) => s.status === "done").length;
    const doing = planSteps.find((s) => s.status === "doing");
    const pct = Math.round((doneCount / planSteps.length) * 100);
    const allDone = doneCount === planSteps.length && !latestView?.partial;
    planBox.hidden = false;
    planBox.replaceChildren();
    const top = el("div", "deck-plan-top");
    top.title = "Click to expand or collapse plan steps";
    top.append(
      el("span", "deck-plan-label", latestView?.partial ? "Partial result" : doing ? doing.step : allDone ? "Plan complete" : planSteps.find((s) => s.status !== "done")?.step || "Plan"),
      el("span", "deck-plan-frac", `${doneCount}/${planSteps.length} steps`)
    );
    const bar = el("div", "deck-plan-bar" + (allDone ? " all-done" : ""));
    const fill = el("i"); fill.style.width = `${Math.max(pct, doneCount ? 10 : 6)}%`;
    bar.appendChild(fill);
    const list = el("div", "deck-plan-steps");
    list.hidden = !state.deckPlanOpen;
    for (const s of planSteps) {
      const item = el("div", "deck-plan-item " + s.status);
      item.append(el("span", "deck-plan-mk", s.status === "done" ? "✓" : s.status === "doing" ? "•" : "○"), el("span", "", s.step));
      list.appendChild(item);
    }
    top.onclick = () => { state.deckPlanOpen = !state.deckPlanOpen; list.hidden = !state.deckPlanOpen; };
    planBox.append(top, bar, list);
  } else {
    planBox.hidden = true;
    planBox.replaceChildren();
  }

  body.replaceChildren();
  if (control) {
    const note = el("div", "deck-control-note");
    const back = el("button", "linkish small", "Hand back");
    back.type = "button";
    back.onclick = () => setControl(false);
    note.append(el("span", "", "You have control — assistant browser steps pause until you hand back."), back);
    body.appendChild(note);
  }

  // ---- Tab: Pages ----
  if (state.deckTab === "pages") {
    if (!pages.length) {
      body.appendChild(el("div", "deck-empty", "Pages the assistant opens in this task appear here as clickable sources."));
      return;
    }
    for (const p of [...pages].reverse()) {
      const row = el("div", "deck-page");
      row.appendChild(el("span", "site-mark", (p.host[0] || "W").toUpperCase()));
      const info = el("div", "deck-page-info");
      info.append(el("div", "deck-page-host", p.title || p.host), el("div", "deck-page-path", p.host + (p.path && p.path !== "/" ? p.path : "")));
      info.title = p.url;
      row.appendChild(info);
      if (p.status === "404") row.appendChild(el("span", "deck-tag err", "404"));
      else if (p.status === "blocked") row.appendChild(el("span", "deck-tag warn", "Blocked"));
      else if (p.visits > 1) row.appendChild(el("span", "deck-tag", `×${p.visits}`));
      const cp = el("button", "deck-copy", "Copy");
      cp.type = "button";
      cp.onclick = () => { navigator.clipboard?.writeText(p.url); cp.textContent = "Copied"; setTimeout(() => { cp.textContent = "Copy"; }, 1200); };
      row.appendChild(cp);
      body.appendChild(row);
    }
    return;
  }

  // ---- Tab: Files ----
  if (state.deckTab === "files") {
    if (!files.length) {
      const empty = el("div", "deck-empty", "Attached files and outputs created by the assistant appear here.");
      const row = el("div", "deck-empty-actions");
      const attBtn = el("button", "btn", "Attach file");
      attBtn.type = "button"; attBtn.onclick = () => $("filePick")?.click();
      const foldBtn = el("button", "btn", "Shared folders");
      foldBtn.type = "button"; foldBtn.onclick = () => settingsUI.open("files");
      row.append(attBtn, foldBtn);
      empty.appendChild(row);
      body.appendChild(empty);
      return;
    }
    for (const f of files) {
      const a = el("a", "deck-file-row");
      a.href = fileURL(f);
      a.onclick = (event) => { event.preventDefault(); previewFile(f, placeBrowser); };
      a.append(el("span", "deck-file-name", f.name), el("span", "deck-tag", f.role || "File"));
      body.appendChild(a);
    }
    return;
  }

  // ---- Tab: Activity ----
  if (state.conversation && state.conversation !== "check" && (feed.length || runningView)) {
    const list = el("div", "deck-feed");
    for (const item of feed) {
      const row = el("div", "deck-row " + item.state + (item.preview ? " clickable" : ""));
      const glyph = el("span", "deck-glyph", item.state === "ok" ? "✓" : ["err", "review"].includes(item.state) ? "!" : item.state === "pivot" ? "↻" : "");
      const main = el("div", "deck-row-main");
      main.appendChild(el("div", "deck-row-title", item.title));
      const subText = item.sub || (item.preview ? trunc(item.preview.split("\n")[0], 80) : "");
      const sub = subText ? el("div", "deck-row-sub", subText) : null;
      if (sub) main.appendChild(sub);
      if (item.preview) {
        row.tabIndex = 0;
        row.setAttribute("role", "button");
        const showOutput = (open) => {
          row.classList.toggle("open", open);
          row.setAttribute("aria-expanded", String(open));
          row.title = open ? "Hide output" : "Inspect output";
          if (sub) sub.textContent = open ? item.preview : subText;
        };
        showOutput(Boolean(item.expanded));
        row.onclick = () => {
          item.expanded = !item.expanded;
          showOutput(item.expanded);
        };
        row.onkeydown = (event) => {
          if (event.key !== "Enter" && event.key !== " ") return;
          event.preventDefault();
          if (!event.repeat) row.click();
        };
      }
      const timeTxt = item.duration != null ? (item.duration < 10 ? `${item.duration.toFixed(1)}s` : clock(item.duration))
        : item.step ? `#${item.step}` : "";
      const right = el("span", "deck-row-time");
      if (item.badge) right.appendChild(el("span", "deck-src" + (item.badge.cls ? " " + item.badge.cls : ""), item.badge.label));
      if (timeTxt) right.appendChild(el("span", "", timeTxt));
      row.append(glyph, main, right);
      list.appendChild(row);
    }
    if (!feed.length && runningView) {
      const row = el("div", "deck-row running");
      const main = el("div", "deck-row-main");
      main.append(el("div", "deck-row-title", state.nowText || "Thinking…"), el("div", "deck-row-sub", "Waiting for the first workspace action"));
      row.append(el("span", "deck-glyph"), main, el("span", "deck-row-time", ""));
      list.appendChild(row);
    }
    body.appendChild(list);
    if (runningView) body.scrollTop = body.scrollHeight;
    return;
  }

  // Only describe the selected task. History stays in the sidebar.
  const idle = el("div", "deck-empty");
  idle.textContent = latestView
    ? "No workspace steps recorded."
    : "You’ll see each step here as the assistant works.";
  body.appendChild(idle);

  const acts = el("div", "deck-actions");
  const addAct = (icoKey, label, fn) => {
    const b = el("button", "deck-act");
    b.type = "button";
    b.append(icon(NAV_ICONS[icoKey] || NAV_ICONS.monitor), el("span", "", label));
    b.onclick = fn;
    acts.appendChild(b);
  };
  if (rfb?.connected && $("shotFallback").hidden) addAct("monitor", control ? "Watch screen" : "Take control", () => setControl(!control));
  if (shellBrowser) addAct("globe", "Open browser", () => { ownerPicked(); setView("browser"); });
  addAct("term", "Open terminal", () => { ownerPicked(); setView("terminal"); });
  body.appendChild(acts);
}

$("deckTabActivity")?.addEventListener("click", () => setDeckTab("activity"));
$("deckTabPages")?.addEventListener("click", () => setDeckTab("pages"));
$("deckTabFiles")?.addEventListener("click", () => setDeckTab("files"));

const settingsUI = createSettings({
  api,
  modelName,
  notice,
  onDraft: (prompt) => { openConversation(null); addDraft(prompt); },
  onOpen: placeBrowser,
  onClose: () => { if (!state.conversation) refreshStarters(); placeBrowser(); },
  onRestart: () => whenDaemonReturns(() => location.reload()),
  onRunCheck: () => showCheck(),
  onReloadModels: () => { checkSetup(); loadModels(); },
  renderChoices,
  onAutomatic: () => switchLocal({automatic: true, name: "your assistant"}),
  onOpenMacBrowser: () => { setView("browser"); },
});
$("modelsLine")?.addEventListener("click", () => settingsUI.open("models"));
window.coderunnerShell?.onOpenSettings?.((sec) => settingsUI.open(sec || "models"));

fitPanes();

window.addEventListener("hashchange", () => openById(threadInAddress()));
window.coderunnerShell?.onShowThread?.((id) => openById(id));
window.coderunnerShell?.onShowComputer?.(() => expandComputer());

setInterval(() => state.views.forEach((v) => v.tick()), 1000);
setInterval(pollApprovals, 2500);
if (!window.coderunnerShell?.notifies && "Notification" in window && Notification.permission === "default")
  Notification.requestPermission().catch(() => {});
pollApprovals();
loadModels();
checkSetup().then((firstRun) => {
  if (firstRun) return;
  const id = threadInAddress();
  if (id) openById(id); else openConversation(null);
});
listen();
connectScreen();
startBrowser();
tellControl(false);           // a window closed while it had the screen would otherwise keep the tasks waiting
