// The panel's Code tab (coderunner/server/web/app/app.js): the task's events replayed through the page's own
// follow and Code functions, taken from app.js, against small stand-ins for the page and the daemon.
// Usage: node tests/js/code_tab_test.mjs coderunner/server/web/app/app.js
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

const page = fs.readFileSync(process.argv[2], "utf8");
const cut = (from, to) => {
  const at = page.indexOf(from), end = page.indexOf(to, at + from.length);
  assert.ok(at >= 0 && end > at, `app.js has ${from}`);
  return page.slice(at, end);
};
const source = [
  cut("function toolSurface(", "\n}\n") + "\n}\n",
  cut("// ---- following the task", "// ---- the computer's terminal"),
  'let view = "screen";\nconst shellBrowser = null;\n',
  cut("function setView(", "\n}\n") + "\n}\n",
  "globalThis.t = {codeSaw, followTo, ownerPicked, setView, code, follow, view: () => view};",
].join("\n");

class Box {
  constructor(tag = "div", cls = "", text) { Object.assign(this, {tag, className: cls, kids: [], hidden: false, attrs: {}}); if (text !== undefined) this.text = String(text); }
  get classList() { return {toggle() {}, add() {}, contains: () => false}; }
  setAttribute(k, v) { this.attrs[k] = v; }
  append(...kids) { this.kids.push(...kids); }
  appendChild(kid) { this.kids.push(kid); return kid; }
  replaceChildren(...kids) { this.kids = kids.flatMap((k) => k.tag === "#frag" ? k.kids : [k]); }
  querySelector() { return null; }
  get textContent() { return this.text !== undefined ? this.text : this.kids.map((k) => k.textContent).join(""); }
  set textContent(v) { this.text = String(v); }
}

function load() {
  const ids = new Map(), asked = [];
  const ctx = {
    $: (id) => { if (!ids.has(id)) ids.set(id, new Box()); return ids.get(id); },
    el: (tag, cls, text) => new Box(tag, cls, text),
    document: {createDocumentFragment: () => new Box("#frag")},
    localStorage: {setItem() {}, getItem() { return null; }},
    api: (path) => new Promise((resolve, reject) => asked.push({path, resolve, reject})),
    state: {conversation: "c1", running: new Map([["t1", {conversation: "c1"}]])},
    control: false, rfb: null, browserState: {tabs: []},
    setControl() {}, setPanelWidth() {}, openTerminal() {}, refreshMacPane() {}, placeBrowser() {}, thisMachine: () => "Mac",
  };
  vm.createContext(ctx);
  vm.runInContext(source, ctx);
  const shown = () => ctx.$("codeView").kids.map((row) => row.kids?.[1]?.textContent ?? row.textContent).join("\n");
  return {...ctx.t, state: ctx.state, running: ctx.state.running, asked, shown, tabs: () => ctx.$("codeFiles").kids};
}
const settle = () => new Promise((resolve) => setImmediate(resolve));
const write = (path, body) => ({type: "file", conversation: "c1", path, body, lines: body.split("\n").length, op: "write"});

// The first write: its tool event comes before its file, so the panel turns to Code when the file arrives.
{
  const p = load();
  p.setView("terminal", false);
  p.followTo("write_file", "t1");
  assert.equal(p.view(), "terminal", "wait for the first file before switching");
  p.codeSaw(write("app.py", "print(1)"), true, "t1");
  assert.equal(p.view(), "code");
  assert.equal(p.shown(), "print(1)");
}
// Selecting a file pins that tab for the current task only. Other threads and
// background browser work do not replace the file the owner is reading.
{
  const p = load();
  p.codeSaw(write("app.py", "first"), true, "t1");
  p.tabs()[0].onclick();
  p.codeSaw(write("other.py", "second"), true, "t1");
  p.followTo("browser_open", "t1");
  p.codeSaw({...write("private.py", "third"), conversation: "c2"}, true, "t3");
  assert.equal(p.view(), "code");
  assert.equal(p.shown(), "first");
  assert.equal(p.tabs().length, 2);
  p.followTo("run_shell", "t2");
  assert.equal(p.view(), "code", "an unregistered task must not switch the workspace");
  p.running.delete("t1");
  p.running.set("t2", {conversation: "c1"});
  p.running.set("t3", {conversation: "c2"});
  p.codeSaw(write("new.py", "next task"), true, "t2");
  assert.equal(p.shown(), "next task");
  p.followTo("run_shell", "t2");
  assert.equal(p.view(), "terminal");
  p.followTo("browser_open", "t3");
  assert.equal(p.view(), "terminal", "another chat must not take over the foreground");
  p.followTo("web_read", "t2");
  assert.equal(p.view(), "terminal", "a background fetch has no visible browser");
  p.followTo("browser_open", "t2");
  assert.equal(p.view(), "screen");
}
// A tab the owner picked holds: the first file does not take the panel away from it.
{
  const p = load();
  p.ownerPicked();
  p.setView("terminal");
  p.followTo("write_file", "t1");
  p.codeSaw(write("app.py", "print(1)"), true, "t1");
  assert.equal(p.view(), "terminal");
}
// A file from a finished task, read back with the thread, does not turn the panel.
{
  const p = load();
  p.setView("terminal", false);
  p.codeSaw(write("app.py", "print(1)"), false, "t0");
  assert.equal(p.view(), "terminal");
}

// A read of a file a command changed is dropped when a newer write of that file lands first.
for (const ends of ["answers", "fails"]) {
  const p = load();
  p.codeSaw({type: "files_changed", conversation: "c1", paths: ["app.py"]}, true, "t1");
  p.setView("code", false);
  assert.equal(p.asked.length, 1);
  p.codeSaw(write("app.py", "new"), true, "t1");
  assert.equal(p.shown(), "new");
  if (ends === "answers") p.asked[0].resolve({body: "old", lines: 1, cut: false});
  else p.asked[0].reject(new Error("The file could not be read."));
  await settle();
  assert.equal(p.shown(), "new", ends);
}
// The read itself still shows when nothing newer came.
{
  const p = load();
  p.codeSaw({type: "files_changed", conversation: "c1", paths: ["made.txt"]}, true, "t1");
  p.setView("code", false);
  p.asked[0].resolve({body: "made", lines: 1, cut: false});
  await settle();
  assert.equal(p.shown(), "made");
}

// A live file cut to its preview is read whole when opened; the preview shows meanwhile.
const big = "x".repeat(64000);
const cutWrite = (path, conversation = "c1") => ({...write(path, big), conversation, cut: true, lines: 1});
const read = (path) => `/api/sandbox/file?path=${encodeURIComponent(path)}`;
{
  const p = load();
  p.codeSaw(cutWrite("big.js"), true, "t1");
  p.setView("code", false);
  assert.deepEqual(p.asked.map((a) => a.path), [read("big.js")]);
  assert.ok(p.shown().startsWith(big));
  p.asked[0].resolve({body: big + "end", lines: 1, cut: false});
  await settle();
  assert.equal(p.shown(), big + "end");
}
// A cut file read back with a finished task's thread stays as it was then.
{
  const p = load();
  p.codeSaw(cutWrite("big.js"), false, "t0");
  p.setView("code", false);
  assert.equal(p.asked.length, 0);
}
// The whole file arriving after an edit of it, or after the conversation changed, is dropped.
{
  const p = load();
  p.codeSaw(cutWrite("big.js"), true, "t1");
  p.setView("code", false);
  p.codeSaw(write("big.js", "edited"), true, "t1");
  p.asked[0].resolve({body: big + "end", lines: 1, cut: false});
  await settle();
  assert.equal(p.shown(), "edited");
}
{
  const p = load();
  p.codeSaw(cutWrite("big.js"), true, "t1");
  p.setView("code", false);
  p.codeSaw(write("other.py", "other"), true, "t2");
  p.state.conversation = "c2";   // The owner switched threads while the read was in flight.
  p.codeSaw({...write("next.py", "next"), conversation: "c2"}, true, "t3");
  p.asked[0].resolve({body: big + "end", lines: 1, cut: false});
  await settle();
  assert.ok(!p.shown().includes("end"));
  p.setView("code", false);
  assert.equal(p.shown(), "next");
  assert.deepEqual([...p.code.files.keys()], ["next.py"]);
}

// The open tab let go for newer ones (30 are kept): a file still there is shown.
{
  const p = load();
  p.codeSaw(write("a.py", "a"), true, "t1");
  p.setView("code", false);
  p.code.picked = true;
  const many = Array.from({length: 40}, (_, i) => `out/${String(i).padStart(2, "0")}.txt`);
  p.codeSaw({type: "files_changed", conversation: "c1", paths: many}, true, "t1");
  assert.equal(p.code.files.size, 30);
  assert.ok(p.code.files.has(p.code.open), p.code.open);
  assert.equal(p.code.open, "out/10.txt");
  assert.equal(p.code.picked, false);
}

// One folder by two names is one tab, read again from where the sandbox said the file is; two folders are two tabs.
{
  const p = load();
  p.codeSaw({...write("/data/workspace/a.py", "a = 1"), name: "/workspace/a.py"}, true, "t1");
  p.codeSaw({type: "files_changed", conversation: "c1", paths: ["/data/workspace/a.py"], names: ["/workspace/a.py"]}, true, "t1");
  assert.deepEqual([...p.code.files.keys()], ["/workspace/a.py"]);
  assert.equal(p.view(), "code");
  assert.deepEqual([...new Set(p.asked.map((a) => a.path))], [read("/data/workspace/a.py")]);
}
{
  const p = load();
  p.codeSaw(write("/data/workspace/a.py", "left"), true, "t1");
  p.codeSaw(write("/workspace/a.py", "host"), true, "t1");
  assert.deepEqual([...p.code.files.keys()], ["/data/workspace/a.py", "/workspace/a.py"]);
}
console.log("ok");
