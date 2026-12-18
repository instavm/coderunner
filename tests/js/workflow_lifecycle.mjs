// Replay the desktop entry points with separate profile directories and a shared Mac lock.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const source = fs.readFileSync("app/main.js", "utf8");
const lockCode = source.slice(source.indexOf("function claimWindow("), source.indexOf("app.whenReady().then("));
const locks = new Map();
let shown = 0;
function launch(profile, hidden = false) {
  let current = profile, exited = false;
  const app = {
    getPath: key => key === "appData" ? "/support" : current,
    setPath: (_, value) => { current = value; },
    requestSingleInstanceLock() {
      if (locks.has(current)) {
        locks.get(current).second();
        return false;
      }
      locks.set(current, this);
      return true;
    },
    on(name, callback) { if (name === "second-instance") this.second = callback; },
    quit() { exited = true; },
  };
  vm.runInNewContext(lockCode, {app, MAC: true, HIDDEN: hidden, path, fs: {mkdirSync() {}}, showMain: () => shown++});
  assert.equal(current, profile);
  return !exited;
}
for (const order of [["/monitor", "/support/CodeRunner"], ["/support/CodeRunner", "/monitor"]]) {
  locks.clear();
  assert.equal(launch(order[0]), true);
  assert.equal(launch(order[1]), false);
  assert.equal(launch("/test", true), true);
}
assert.equal(shown, 2);

// An inactive or interrupted panel must resume once, even when a request was hanging.
const page = fs.readFileSync("coderunner/server/web/app/settings.js", "utf8");
const start = page.indexOf("let timer, pending, stopped");
const end = page.indexOf("timer = setTimeout(refreshRuns, benchData.workflows", start);
assert.ok(start > 0 && end > start);
const events = new EventTarget(), timers = new Map(), calls = [], drawn = [];
let id = 0;
const ctx = {
  document: events, window: events, active: "models", backdrop: {}, workflows: {isConnected: true},
  progress: {}, AbortController, stopWorkflowUpdates() {},
  setTimeout(fn, delay) { timers.set(++id, {fn, delay}); return id; },
  clearTimeout(key) { timers.delete(key); },
  api(_, {signal}) {
    return new Promise((resolve, reject) => {
      calls.push({resolve, signal});
      signal.addEventListener("abort", () => reject(new Error("aborted")));
    });
  },
  drawRuns(items) { drawn.push(items.length); },
};
vm.runInNewContext(page.slice(start, end), ctx);
const tick = () => new Promise(resolve => setImmediate(resolve));
const wake = () => events.dispatchEvent(new Event("focus"));
wake();
events.dispatchEvent(new Event("visibilitychange"));
assert.equal(calls.length, 1);
[...timers.values()].find(t => t.delay === 10000).fn();
await tick();
assert.ok(calls[0].signal.aborted);
assert.match(ctx.progress.textContent, /Reconnecting/);
wake();
calls[1].resolve({workflows: [{state: "running"}]});
await tick();
assert.deepEqual(drawn, [1]);
assert.equal([...timers.values()][0].delay, 2500);
wake();
ctx.stopWorkflowUpdates();
await tick();
wake();
assert.equal(calls.length, 3);
assert.ok(calls[2].signal.aborted);
assert.equal(timers.size, 0);
console.log("ok");
