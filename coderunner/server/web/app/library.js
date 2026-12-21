// Local search and outputs. Selecting a result only prepares an editable draft.
// File contents and search snippets are never put in a message automatically.
import {el} from "./render.js";
import {fileSearch} from "./filesearch.js";

const filters = {all: "All results", task: "Tasks", doc: "Documents", text: "Text & code", folder: "Folders",
  image: "Images", audio: "Audio", video: "Video", mail: "Mail", message: "Messages", note: "Notes", event: "Calendar"};

function highlight(text, query) {
  const line = el("span", "library-snippet");
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  for (const part of text.split(/([\p{L}\p{N}]+)/u)) {
    if (part && words.includes(part.toLowerCase())) line.append(el("mark", "", part));
    else line.append(part);
  }
  return line;
}

export function createLibrary({get, conversations, openConversation, openSettings, draft, placeBrowser, sizeText}) {
  const $ = (id) => document.getElementById(id);
  const dialog = $("library"), input = $("convSearch"), kind = $("libraryKind"), body = $("libraryBody");
  const count = $("libraryCount"), use = $("useSelection");
  const selected = new Map();
  let outputs = null, controller, finder;
  for (const [value, title] of Object.entries(filters)) kind.append(new Option(title, value));
  const button = (text, cls, action) => {
    const b = el("button", cls, text);
    b.type = "button";
    b.onclick = action;
    return b;
  };
  function sync() {
    use.hidden = !selected.size;
    use.textContent = "Ask about selected (" + selected.size + ")";
  }
  function ask(paths, kind) {
    dialog.close();
    draft((paths.length > 1 ? "Compare these sources" : "Summarize this source") +
      " and cite the relevant passages.\n" + paths.map((p) => "• " + JSON.stringify(p)).join("\n"),
      paths.every((p) => ["doc", "text", "note", "mail", "message", "event"].includes(kind || selected.get(p))));
  }
  function draw() {
    if (!dialog.open) return;
    const query = input.value.trim().toLowerCase();
    const content = document.createDocumentFragment();
    let total = 0;
    if (outputs) {
      for (const f of outputs.filter((f) => f.name.toLowerCase().includes(query))) {
        const row = el("div", "library-row"), link = el("a", "library-main");
        link.href = "/api/outputs/" + encodeURIComponent(f.name);
        link.download = f.name;
        link.append(el("strong", "", f.name), el("span", "muted small", sizeText(f.size) + " · " +
          new Date(f.modified * 1000).toLocaleString()));
        const save = el("a", "btn", "Download");
        save.href = link.href;
        save.download = f.name;
        row.append(link, save);
        content.append(row);
        total++;
      }
      if (!total) content.append(el("p", "muted", query ? "No matching outputs." : "Files the assistant saves in Outputs will appear here."));
    } else {
      if (["all", "task"].includes(kind.value)) {
        const tasks = conversations().filter((c) => !c.conversation.startsWith("app:check-") &&
          [c.title, c.prompt].some((v) => String(v || "").toLowerCase().includes(query)));
        if (tasks.length) content.append(el("div", "library-label", query ? "Tasks" : "Recent tasks"));
        for (const c of tasks.slice(0, kind.value === "task" ? 100 : 4)) {
          const row = button(c.title || c.prompt || "Attached files", "library-task", () => {
            dialog.close();
            openConversation(c.conversation, c.title);
          });
          content.append(row);
          total++;
        }
      }
      if (kind.value !== "task") {
        const {phase, items} = finder.state;
        content.append(el("div", "library-label", "Shared files & apps"));
        if (query.length < 2) content.append(el("p", "muted", "Type at least two characters to search your index."));
        else if (phase === "waiting") content.append(el("p", "muted", "Searching…"));
        else if (phase === "unshared" || phase === "off") {
          content.append(el("p", "muted", phase === "off" ? "Search is unavailable. Check your index." : "Choose a folder or app to search."),
            button("Manage sources", "btn", () => { dialog.close(); openSettings(); }));
        } else if (!items.length) content.append(el("p", "muted", "No matching sources."));
        for (const f of items) {
          const row = el("div", "library-row");
          const cb = el("input");
          cb.type = "checkbox";
          cb.checked = selected.has(f.path);
          cb.setAttribute("aria-label", "Select " + f.name + " " + f.sub);
          cb.onchange = () => { if (cb.checked) selected.set(f.path, f.kind); else selected.delete(f.path); sync(); };
          const file = f.path.startsWith("/");
          const main = button("", "library-main", () => {
            if (!file) { ask([f.path], f.kind); return; }
            dialog.close();
            document.dispatchEvent(new CustomEvent("open-file", {detail: {path: f.path}}));
          });
          main.title = file ? "Open " + f.path : "Ask about " + f.name;
          main.append(el("strong", "", f.name), el("span", "muted small", f.sub));
          if (f.snippet) main.append(highlight(f.snippet, query));
          row.append(cb, main, button("Ask", "btn", () => ask([f.path], f.kind)));
          content.append(row);
          total++;
        }
      }
    }
    body.replaceChildren(content);
    count.textContent = total + (total === 1 ? " result" : " results");
    sync();
  }
  function update() {
    if (!outputs) finder.update(kind.value === "task" ? "" : input.value, kind.value === "all" ? "" : kind.value);
    draw();
  }
  input.oninput = kind.onchange = update;
  input.onkeydown = (e) => {
    if (["ArrowDown", "Enter"].includes(e.key)) {
      e.preventDefault();
      body.querySelector(".library-task, .library-main")?.focus();
    }
  };
  use.onclick = () => ask([...selected.keys()]);
  $("closeLibrary").onclick = () => dialog.close();
  dialog.onclose = () => {
    controller?.abort();
    finder?.update("");
    body.replaceChildren();
    selected.clear();
    outputs = finder = null;
    input.value = "";
    placeBrowser();
  };
  return async function open(outputsOnly = false) {
    if (dialog.open) { input.focus(); return; }
    controller = new AbortController();
    const signal = controller.signal;
    $("libraryTitle").textContent = outputsOnly ? "Outputs" : "Search";
    kind.hidden = outputsOnly;
    kind.value = "all";
    input.placeholder = outputsOnly ? "Find an output…" : "Search tasks and files…";
    input.setAttribute("aria-label", input.placeholder);
    outputs = outputsOnly ? [] : null;
    finder = fileSearch({get, changed: draw, expanded: true});
    dialog.showModal();
    placeBrowser();
    input.focus();
    sync();
    if (!outputsOnly) { draw(); return; }
    count.textContent = "Loading…";
    try {
      const files = await get("/api/outputs", signal);
      if (signal.aborted) return;
      outputs = files;
      draw();
    } catch {
      if (!signal.aborted) count.textContent = "Couldn’t load outputs. Reopen to retry.";
    }
  };
}
