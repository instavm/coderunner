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
  const searches = () => asked.filter((r) => r.path.includes("?q="));
  return {asked, get, searches, instants: () => searches().filter((r) => r.path.endsWith("&instant=1")),
          fulls: () => searches().filter((r) => r.path.endsWith("&typing=1"))};
}
const SHARED = {roots: ["/Users/ana/Documents"], sources: {chosen: [], enabled: [], indexed: {}}};
const match = (name, extra = {}) => ({path: `/Users/ana/Documents/${name}`, kind: "doc", ...extra});
const names = (finder) => finder.state.items.map((f) => f.name);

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
  // The instant answer and the full one are asked for together.
  assert.deepEqual(d.searches().map((r) => r.path), ["/api/files?q=lease&limit=10&instant=1",
                                                      "/api/files?q=lease&limit=10&typing=1"]);
  assert.equal(finder.state.phase, "waiting");
  d.fulls()[0].resolve([match("Lease.pdf", {page: 2}), {path: "mail://inbox/41", kind: "mail"},
                        ...[1, 2, 3, 4, 5].map((n) => match(`Lease ${n}.pdf`))]);
  await pause(0);
  assert.equal(finder.state.phase, "found");
  assert.deepEqual(names(finder), ["Lease.pdf", "Lease 1.pdf", "Lease 2.pdf", "Lease 3.pdf", "Lease 4.pdf"]);
  assert.equal(finder.state.items[0].sub, "~/Documents · page 2");
  // The instant answer arriving after the full one is dropped.
  d.instants()[0].resolve([match("Quick.pdf")]);
  await pause(0);
  assert.equal(names(finder)[0], "Lease.pdf");

  // A redraw gives the same text again: nothing is asked and nothing changes.
  const changes = seen.length;
  finder.update("lease"); finder.update(" lease");
  await pause(60);
  assert.equal(d.fulls().length, 1);
  assert.equal(seen.length, changes);

  // A newer query keeps the rows on screen until its answer; an older answer arriving late is dropped.
  finder.update("lease 2025");
  await pause(50);
  finder.update("lease 2026");
  await pause(50);
  assert.equal(d.fulls().length, 3);
  assert.ok(d.fulls()[1].signal?.aborted && d.instants()[1].signal?.aborted);   // the older requests were given up
  assert.equal(finder.state.phase, "found");
  assert.equal(finder.state.items.length, 5);
  d.fulls()[2].resolve([]);
  await pause(0);
  d.fulls()[1].resolve([match("Old.pdf")]);
  d.instants()[1].resolve([match("Old.pdf")]);
  await pause(0);
  assert.equal(finder.state.phase, "found");
  assert.deepEqual(finder.state.items, []);                             // "No files match", not the old answer

  // With no rows shown, a new query says it is searching again; clearing the box removes the group.
  finder.update("visa");
  await pause(50);
  assert.equal(finder.state.phase, "waiting");
  finder.update("");
  assert.equal(finder.state.phase, "off");
  d.fulls()[3].resolve([match("Visa.pdf")]);
  d.instants()[3].resolve([match("Visa.pdf")]);
  await pause(0);
  assert.equal(finder.state.phase, "off");
  // The status was asked once for all of these.
  assert.equal(d.asked.filter((r) => r.path === "/api/files").length, 1);
}

// The instant answer shows first and the full one replaces it; rows on screen are never blanked meanwhile.
{
  const d = daemon(SHARED), seen = [];
  const finder = fileSearch({get: d.get, changed: (s) => seen.push([s.phase, s.items.map((f) => f.name)]), wait: 5});
  finder.update("flower pho");
  await pause(20);
  assert.equal(finder.state.phase, "waiting");
  d.instants()[0].resolve([match("flowers.txt"), match("photo of a flower.jpg")]);
  await pause(0);
  assert.equal(finder.state.phase, "found");
  assert.deepEqual(names(finder), ["flowers.txt", "photo of a flower.jpg"]);
  d.fulls()[0].resolve([match("Tulips.HEIC"), match("flowers.txt")]);
  await pause(0);
  assert.deepEqual(names(finder), ["Tulips.HEIC", "flowers.txt"]);

  // The next query: an instant answer with no rows leaves the rows on screen; the full one then decides.
  finder.update("flower photos");
  await pause(20);
  d.instants()[1].resolve([]);
  await pause(0);
  assert.deepEqual(names(finder), ["Tulips.HEIC", "flowers.txt"]);
  // A newer query is asked while this one is in flight: its late answers never replace what the newer one shows.
  finder.update("flower photos 2024");
  await pause(20);
  d.instants()[2].resolve([match("2024 flowers.HEIC")]);
  await pause(0);
  assert.deepEqual(names(finder), ["2024 flowers.HEIC"]);
  d.fulls()[1].resolve([match("Older answer.pdf")]);
  await pause(0);
  assert.deepEqual(names(finder), ["2024 flowers.HEIC"]);
  d.fulls()[2].resolve([match("2024 flowers.HEIC"), match("Garden 2024.HEIC")]);
  await pause(0);
  assert.deepEqual(names(finder), ["2024 flowers.HEIC", "Garden 2024.HEIC"]);
  // The group never went back to "Searching" or empty once it had rows.
  const first = seen.findIndex(([phase]) => phase === "found");
  assert.ok(seen.slice(first).every(([phase, rows]) => phase === "found" && rows.length));

  // An instant answer with no rows and nothing on screen: still "Searching" until the full answer.
  finder.update("zebra");
  await pause(20);
  d.fulls()[3].resolve([]);
  await pause(0);
  finder.update("zebr");
  await pause(20);
  assert.equal(finder.state.phase, "waiting");
  d.instants()[4].resolve([]);
  await pause(0);
  assert.equal(finder.state.phase, "waiting");
  d.fulls()[4].resolve([match("zebra.jpg")]);
  await pause(0);
  assert.deepEqual([finder.state.phase, names(finder)], ["found", ["zebra.jpg"]]);
}

// A space after the last word is asked for again (the word is finished); more spaces count as one.
{
  const d = daemon(SHARED);
  const finder = fileSearch({get: d.get, changed: () => {}, wait: 5});
  finder.update("lease");
  await pause(20);
  finder.update("lease ");
  await pause(20);
  finder.update("lease   ");
  await pause(20);
  assert.deepEqual(d.fulls().map((r) => r.path), ["/api/files?q=lease&limit=10&typing=1",
                                                   "/api/files?q=lease%20&limit=10&typing=1"]);
  finder.update(" l ");
  await pause(20);
  assert.equal(finder.state.phase, "off");                              // still under two characters
}

// One answer failing: the other stands. Both failing: no group, and the status is asked again next time.
{
  const d = daemon(SHARED);
  const finder = fileSearch({get: d.get, changed: () => {}, wait: 5});
  finder.update("lease");
  await pause(20);
  d.instants()[0].resolve([match("Lease.pdf")]);
  await pause(0);
  d.fulls()[0].reject(new Error("500"));
  await pause(0);
  assert.deepEqual([finder.state.phase, names(finder)], ["found", ["Lease.pdf"]]);
  finder.update("visa");
  await pause(20);
  d.fulls()[1].reject(new Error("500"));
  await pause(0);
  assert.deepEqual([finder.state.phase, names(finder)], ["found", ["Lease.pdf"]]);   // the instant one may still come
  d.instants()[1].resolve([]);
  await pause(0);
  assert.deepEqual([finder.state.phase, finder.state.items], ["found", []]);
  finder.update("passport");
  await pause(20);
  d.instants()[2].reject(new Error("500"));
  await pause(0);
  assert.equal(finder.state.phase, "waiting");
  d.fulls()[2].resolve([match("Passport.pdf")]);
  await pause(0);
  assert.deepEqual(names(finder), ["Passport.pdf"]);
  finder.update("boarding");
  await pause(20);
  d.instants()[3].reject(new Error("500"));
  d.fulls()[3].reject(new Error("503"));
  await pause(0);
  assert.equal(finder.state.phase, "off");
  finder.update("boarding pass");
  await pause(20);
  assert.equal(d.asked.filter((r) => r.path === "/api/files").length, 2);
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
  assert.equal(d.fulls().length, 1);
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
  for (const request of e.searches()) request.reject(new Error("500"));
  await pause(0);
  assert.equal(other.state.phase, "off");
}

// The full search view retains non-filesystem results and changes the query when only the filter changes.
{
  const d = daemon(SHARED);
  const finder = fileSearch({get: d.get, changed: () => {}, wait: 0, expanded: true});
  finder.update("lease");
  await pause(15);
  finder.update("lease", "mail");
  await pause(15);
  assert.ok(d.fulls()[0].signal.aborted);
  assert.match(d.fulls()[1].path, /&kind=mail&/);
  d.fulls()[1].resolve([{path: "mail://inbox/9", kind: "mail", snippet: "Lease terms"}, {path: "unknown://x"}]);
  await pause(0);
  assert.deepEqual(names(finder), ["Mail"]);
  assert.equal(finder.state.items[0].snippet, "Lease terms");
}
const {destination} = await import(new URL("destination.js", new URL(process.argv[2], `file://${process.cwd()}/`)));
assert.equal(destination({remote: {provider:"openai", hosted:true}}).target, "OpenAI");
assert.equal(destination({remote: {provider:"openai", host:"api.openai.com"}}).cloud, true);
assert.equal(destination({remote: {provider:"openai", host:"models.lan"}}).label, "models.lan");
assert.equal(destination({remote: {host:"models.lan"}, model: {base_url:"http://localhost:8080"}}).label, "models.lan");
assert.equal(destination({remote: {provider:"openai", hosted:true, host:"other.example"}}).target, "other.example");
assert.equal(destination({remote: {provider:"anthropic"}}).target, "Anthropic");
assert.equal(destination({model: {base_url:"http://localhost:8080/v1"}}).kind, "local");
assert.equal(destination({model: {base_url:"https://inference.lan/v1"}}).kind, "server");
console.log("ok");
