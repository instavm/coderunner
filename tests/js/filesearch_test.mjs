// The search box's file search (coderunner/server/web/app/filesearch.js): when the daemon is asked, which answer
// is kept, and how a match reads. A stand-in daemon answers; nothing real is searched.
// Usage: node tests/js/filesearch_test.mjs coderunner/server/web/app/filesearch.js
import assert from "node:assert/strict";

const {fileSearch, describeMatch, homeOf, timeAt} = await import(new URL(process.argv[2], `file://${process.cwd()}/`).href);
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// How a match reads: the name, then the folder with the home folder as ~ and where in the file.
assert.equal(homeOf(["/Users/Shared/Team", "/Users/ana/Documents"]), "/Users/ana");
assert.equal(homeOf(["/Volumes/Disk"]), "");
assert.deepEqual(describeMatch({path: "/Users/ana/Documents/Trips/Lease.pdf", page: 3, snippet: "rent due"}, "/Users/ana"),
                 {path: "/Users/ana/Documents/Trips/Lease.pdf", name: "Lease.pdf", sub: "~/Documents/Trips · page 3",
                  tip: "/Users/ana/Documents/Trips/Lease.pdf\nrent due"});
assert.equal(describeMatch({path: "/Users/ana/notes.txt", line: 12}, "/Users/ana").sub, "~ · line 12");
assert.equal(describeMatch({path: "/Volumes/Disk/talk.m4a", at: 83.4}, "/Users/ana").sub, "/Volumes/Disk · 1:23");
assert.equal(describeMatch({path: "/Users/anaconda/x.pdf"}, "/Users/ana").sub, "/Users/anaconda");   // not the home folder
assert.equal(describeMatch({path: "/Users/ana/a.pdf"}, "/Users/ana").tip, "/Users/ana/a.pdf");
assert.equal(timeAt(45), "0:45");
assert.equal(timeAt(3723), "1:02:03");

// A stand-in daemon: each request waits until the test answers it.
function daemon(status) {
  const asked = [];
  const get = (path, signal) => new Promise((resolve, reject) => {
    const request = {path, resolve, reject, signal};
    asked.push(request);
    if (path === "/api/files") status instanceof Error ? reject(status) : resolve(status);
  });
  return {asked, get, searches: () => asked.filter((r) => r.path.includes("?q="))};
}
const SHARED = {roots: ["/Users/ana/Documents"], sources: {chosen: [], enabled: [], indexed: {}}};
const match = (name, extra = {}) => ({path: `/Users/ana/Documents/${name}`, kind: "doc", ...extra});

// Typing: one search 250 ms after the last key, none below two characters, "Searching" until the first answer.
{
  const d = daemon(SHARED), seen = [];
  const finder = fileSearch({get: d.get, changed: (s) => seen.push(s.phase), wait: 30});
  finder.update("l");
  await pause(60);
  assert.equal(d.asked.length, 0);
  finder.update("le"); finder.update("lea"); finder.update("lease");
  await pause(10);
  assert.equal(d.asked.length, 0);                                      // still typing
  await pause(50);
  assert.equal(d.searches().length, 1);
  assert.equal(d.searches()[0].path, "/api/files?q=lease&limit=10");
  assert.equal(finder.state.phase, "waiting");
  d.searches()[0].resolve([match("Lease.pdf", {page: 2}), {path: "mail://inbox/41", kind: "mail"},
                           ...[1, 2, 3, 4, 5].map((n) => match(`Lease ${n}.pdf`))]);
  await pause(0);
  assert.equal(finder.state.phase, "found");
  assert.deepEqual(finder.state.items.map((f) => f.name), ["Lease.pdf", "Lease 1.pdf", "Lease 2.pdf", "Lease 3.pdf", "Lease 4.pdf"]);
  assert.equal(finder.state.items[0].sub, "~/Documents · page 2");

  // A redraw gives the same text again: nothing is asked and nothing changes.
  const changes = seen.length;
  finder.update("lease"); finder.update(" lease ");
  await pause(60);
  assert.equal(d.searches().length, 1);
  assert.equal(seen.length, changes);

  // A newer query keeps the rows on screen until its answer; an older answer arriving late is dropped.
  finder.update("lease 2025");
  await pause(50);
  finder.update("lease 2026");
  await pause(50);
  assert.equal(d.searches().length, 3);
  assert.ok(d.searches()[1].signal?.aborted);                          // the older request was given up
  assert.equal(finder.state.phase, "found");
  assert.equal(finder.state.items.length, 5);
  d.searches()[2].resolve([]);
  await pause(0);
  d.searches()[1].resolve([match("Old.pdf")]);
  await pause(0);
  assert.equal(finder.state.phase, "found");
  assert.deepEqual(finder.state.items, []);                             // "No files match", not the old answer

  // With no rows shown, a new query says it is searching again; clearing the box removes the group.
  finder.update("visa");
  await pause(50);
  assert.equal(finder.state.phase, "waiting");
  finder.update("");
  assert.equal(finder.state.phase, "off");
  d.searches()[3].resolve([match("Visa.pdf")]);
  await pause(0);
  assert.equal(finder.state.phase, "off");
  // The status was asked once for all of these.
  assert.equal(d.asked.filter((r) => r.path === "/api/files").length, 1);
}

// Nothing shared: one row that leads to the settings, and no search; asked again on the next query.
{
  const d = daemon({roots: [], sources: {chosen: [], enabled: [], indexed: {}}});
  const finder = fileSearch({get: d.get, changed: () => {}, wait: 5});
  finder.update("boarding pass");
  await pause(30);
  assert.equal(finder.state.phase, "unshared");
  assert.equal(d.searches().length, 0);
  finder.update("boarding passes");
  await pause(30);
  assert.equal(d.asked.filter((r) => r.path === "/api/files").length, 2);
}

// A source counts as something shared.
{
  const d = daemon({roots: [], sources: {chosen: ["notes"], enabled: ["notes"], indexed: {notes: 3}}});
  const finder = fileSearch({get: d.get, changed: () => {}, wait: 5});
  finder.update("recipe");
  await pause(30);
  assert.equal(finder.state.phase, "waiting");
  assert.equal(d.searches().length, 1);
}

// No index (503) or a failed search: no group at all.
{
  const d = daemon(new Error("503"));
  const finder = fileSearch({get: d.get, changed: () => {}, wait: 5});
  finder.update("lease");
  await pause(30);
  assert.equal(finder.state.phase, "off");
  const e = daemon(SHARED);
  const other = fileSearch({get: e.get, changed: () => {}, wait: 5});
  other.update("lease");
  await pause(30);
  e.searches()[0].reject(new Error("500"));
  await pause(0);
  assert.equal(other.state.phase, "off");
}

console.log("ok");
