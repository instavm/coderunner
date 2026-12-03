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
  return {...ctx.t, asked, shown};
}
const settle = () => new Promise((resolve) => setImmediate(resolve));
const write = (path, body) => ({type: "file", conversation: "c1", path, body, lines: body.split("\n").length, op: "write"});

// The first write: its tool event comes before its file, so the panel turns to Code when the file arrives.
{
  const p = load();
  p.setView("terminal", false);
  p.followTo("write_file", "t1");
  p.codeSaw(write("app.py", "print(1)"), true, "t1");
  assert.equal(p.view(), "code");
  assert.equal(p.shown(), "print(1)");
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
console.log("ok");
