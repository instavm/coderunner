// File and app search: when to ask the daemon, which answer to keep,
// and how a match reads as a row. No page here, so it runs under plain node (tests/js/filesearch_test.mjs).

export const FILE_ROWS = 5;
const ASK_FOR = 10;            // more than are shown: Mail, Notes and other entries that are not files are left out
const MIN_CHARS = 2;
const TRUST_STATUS = 60000;    // how long "something is shared" is believed before it is asked again

// Seconds into a recording as the player shows them: 1:23, or 1:02:03.
export function timeAt(seconds) {
  seconds = Math.max(0, Math.round(Number(seconds) || 0));
  const h = Math.floor(seconds / 3600), m = Math.floor(seconds / 60) % 60, s = String(seconds % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

// The owner's home folder, as the shared folders show it (the page is not told it otherwise).
export function homeOf(roots) {
  for (const root of roots || []) {
    const found = /^\/(?:Users|home)\/([^/]+)/.exec(String(root));
    if (found && found[1] !== "Shared") return found[0];
  }
  return "";
}

// A match as a row: the file's name, and under it its folder (the home folder as ~) and where in the file the
// match is. The whole path and the passage that matched are for the tooltip.
export function describeMatch(item, home) {
  const path = String(item.path || "");
  const cut = path.lastIndexOf("/");
  const name = path.slice(cut + 1) || path;
  let folder = cut > 0 ? path.slice(0, cut) : "/";
  if (home && (folder === home || folder.startsWith(home + "/"))) folder = "~" + folder.slice(home.length);
  // The sidebar is narrow and cuts a long line at its end, which is the part that tells folders apart: a deep
  // folder is shown by its last two names (the whole path is in the tooltip).
  const parts = folder.split("/").filter(Boolean);
  if (folder.length > 34 && parts.length > 2) folder = "…/" + parts.slice(-2).join("/");
  const where = item.page != null ? `page ${item.page}` : item.line != null ? `line ${item.line}`
              : item.at != null ? timeAt(item.at) : "";
  const snippet = String(item.snippet || "").trim();
  return {path, name, sub: [folder, where].filter(Boolean).join(" · "), tip: snippet ? `${path}\n${snippet}` : path};
}

function anythingShared(status) {
  const sources = status?.sources;
  const on = Array.isArray(sources) ? sources : sources?.enabled || [];
  return (status?.roots || []).length > 0 || on.length > 0;
}

// What the Files group shows, kept between the task list's redraws:
//   phase "off"       no group (nothing typed, too short, no index, or the search failed)
//   phase "unshared"  nothing is shared yet: one row that leads to the Files settings
//   phase "waiting"   the first answer for what is typed is on its way, and no rows are on screen
//   phase "found"     the rows (maybe none); kept on screen while a newer query is asked, so typing does not flicker
// Each query asks for two answers at once: the instant one (the word index alone, no model) is shown when it
// arrives, and the full one (meaning, words and names) replaces it. An instant answer with no rows leaves what is on
// screen as it is: the full one may still find something.
// `get(path, signal)` returns the daemon's JSON or throws; `changed(state)` is told after every change.
export function fileSearch({get, changed, wait = 250, now = Date.now, expanded = false}) {
  const state = {query: "", phase: "off", items: []};
  let kind = "";
  let timer = null, asked = 0, pending = null, known = "", knownAt = 0, home = "";

  const set = (next) => { Object.assign(state, next); changed(state); };

  const rowsOf = (found) => {
    if (!Array.isArray(found)) throw new Error("not a list");
    if (expanded) return found.flatMap((item) => {
      const path = String(item.path || "");
      const snippet = String(item.snippet || "").trim();
      if (path.startsWith("/")) return [{...describeMatch(item, home), kind: item.kind, snippet}];
      const app = {mail: "Mail", message: "Messages", note: "Notes", event: "Calendar"}[path.split("://")[0]];
      return app ? [{path, name: app, sub: path, kind: item.kind, snippet}] : [];
    });
    return found.filter((item) => String(item.path || "").startsWith("/")).slice(0, FILE_ROWS)
      .map((item) => describeMatch(item, home));
  };

  async function run(query, ask) {
    const current = () => ask === asked;
    pending = typeof AbortController === "function" ? new AbortController() : null;
    const signal = pending?.signal;
    try {
      if (known !== "shared" || now() - knownAt > TRUST_STATUS) {
        const status = await get("/api/files", signal);
        if (!current()) return;
        known = anythingShared(status) ? "shared" : "unshared";
        knownAt = now();
        home = homeOf(status?.roots);
      }
    } catch {
      if (!current()) return;          // given up when the box changed
      known = "";                       // asked again next time: the index may be back
      set({phase: "off", items: []});
      return;
    }
    if (known === "unshared") { set({phase: "unshared", items: []}); return; }
    if (state.phase !== "found" || !state.items.length) set({phase: "waiting", items: []});
    const base = `/api/files?q=${encodeURIComponent(query)}&limit=${expanded ? 30 : ASK_FOR}` + (kind ? "&kind=" + encodeURIComponent(kind) : "");
    let final = false, quick = null, failures = 0;
    const settle = (items) => { final = true; set({phase: "found", items}); };
    // An older query's answers, and answers given up when the box changed, are dropped. The search has failed only
    // when both answers have; when the full one fails, the instant one stands.
    const failed = () => {
      if (!current() || final) return;
      failures += 1;
      if (quick) settle(quick);
      else if (failures === 2) { known = ""; set({phase: "off", items: []}); }
    };
    const instant = get(`${base}&instant=1`, signal).then((found) => {
      if (!current() || final) return;
      quick = rowsOf(found);
      if (failures) settle(quick);
      else if (quick.length) set({phase: "found", items: quick});
    }).catch(failed);
    const full = get(`${base}&typing=1`, signal).then((found) => {
      if (current()) settle(rowsOf(found));
    }).catch(failed);
    await Promise.all([instant, full]);
  }

  // The box's text, on every keystroke and every redraw; the same text again changes nothing. Spaces after the last
  // word count as one: a space says the word is finished, so the daemon no longer reads it as the start of longer ones.
  function update(text, filter = "") {
    const query = String(text || "").trimStart().replace(/\s+$/, " ");
    if (query === state.query && kind === filter) return;
    const fresh = filter !== kind;
    kind = filter;
    state.query = query;
    clearTimeout(timer);
    pending?.abort();
    pending = null;
    const ask = ++asked;
    if (query.trim().length < MIN_CHARS) {
      if (state.phase !== "off") set({phase: "off", items: []});
      return;
    }
    if (fresh || expanded) set({phase: "waiting", items: []});
    timer = setTimeout(() => run(query, ask), wait);
  }

  return {state, update};
}
