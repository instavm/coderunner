// Files stay on the device or its paired daemon. Never navigate a frame to file contents.
import {el} from "./render.js";

const TEXT_LIMIT = 64 * 1024;
const textFile = /\.(?:txt|md|markdown|csv|tsv|log|jsonl?|ya?ml|toml|xml|html?|svg|css|[jt]sx?|py|rb|rs|go|java|swift|sh|sql|c|cpp|h|ini|diff|patch)$/i;

export function fileURL(file) {
  const url = file.url || (file.id ? "/api/uploads/" + encodeURIComponent(file.id) : "");
  if (!/^\/api\/(?:uploads|outputs)\/[^/\\?#]+$/.test(url)) return "";
  const parsed = new URL(url, location.href);
  return parsed.pathname === url ? url : "";
}

async function readText(file, url, signal) {
  if (file.local) return {text: await file.local.slice(0, TEXT_LIMIT).text(), complete: file.local.size <= TEXT_LIMIT};
  const response = await fetch(url, {signal, redirect: "error", headers: {Range: "bytes=0-" + TEXT_LIMIT}});
  if (!response.ok) throw new Error();
  // Also bound older daemons which ignore the range.
  const reader = response.body.getReader(), bytes = new Uint8Array(TEXT_LIMIT + 1);
  let length = 0;
  try {
    while (length < bytes.length) {
      const {value, done} = await reader.read();
      if (done) break;
      const part = value.subarray(0, bytes.length - length);
      bytes.set(part, length);
      length += part.length;
    }
  } finally { await reader.cancel(); }
  const total = Number(response.headers.get("Content-Range")?.split("/").pop());
  const complete = length <= TEXT_LIMIT && (response.status !== 206 || total === length) &&
    !(file.size > TEXT_LIMIT);
  return {text: new TextDecoder().decode(bytes.subarray(0, Math.min(length, TEXT_LIMIT))), complete};
}

function button(label, text, action) {
  const b = el("button", "", text);
  b.type = "button";
  b.title = label;
  b.setAttribute("aria-label", label);
  b.onclick = action;
  return b;
}

export function previewFile(file, placeBrowser, group = [file]) {
  const box = el("dialog", "lightbox");
  const close = button("Close preview", "×", () => box.close());
  close.className = "preview-close";
  const heading = el("header"), stage = el("div", "preview-stage");
  box.append(heading, stage);
  let index = group.indexOf(file), release;
  const previous = button("Previous file", "‹", () => select(index - 1));
  const next = button("Next file", "›", () => select(index + 1));
  const position = el("span");
  if (group.length > 1) {
    const nav = el("div", "preview-files");
    position.setAttribute("role", "status");
    nav.append(previous, position, next);
    box.append(nav);
  }
  function select(i) {
    if (i < 0 || i >= group.length) return;
    const focused = document.activeElement;
    release?.();
    index = i;
    heading.replaceChildren();
    stage.replaceChildren();
    stage.scrollTop = stage.scrollLeft = 0;
    previous.disabled = index === 0;
    next.disabled = index === group.length - 1;
    position.textContent = "File " + (index + 1) + " of " + group.length;
    box.setAttribute("aria-label", group[index].name);
    const controller = new AbortController();
    release = () => controller.abort();
    showFile(group[index], heading, stage, close, controller.signal);
    if (box.open && (!box.contains(focused) || focused === close || focused.disabled))
      (focused === previous ? next : focused === next ? previous : close).focus();
  }
  box.onclose = () => {
    release?.();
    box.remove();
    placeBrowser();
  };
  box.onkeydown = (event) => {
    event.stopPropagation();
    if (event.metaKey || event.altKey || event.ctrlKey || event.shiftKey ||
        event.target.closest("audio,video,.preview-pages") || !["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    select(index + (event.key === "ArrowLeft" ? -1 : 1));
  };
  box.onclick = (event) => { if (event.target === box) box.close(); };
  select(index);
  document.body.appendChild(box);
  box.showModal();
  close.focus();
  placeBrowser();
}

function showFile(file, heading, stage, close, signal) {
  const url = fileURL(file);
  const title = el("strong", "", file.name);
  title.title = file.name;
  heading.append(title);
  const options = {signal, redirect: "error"};
  let pageURL = "";
  const original = file.local ? URL.createObjectURL(file.local) : url;
  if (original) {
    const save = el("a", "", "Download");
    save.href = original;
    save.download = file.name;
    heading.append(save);
  }
  heading.append(close);
  signal.addEventListener("abort", () => {
    const player = stage.querySelector("audio, video");
    if (player) {
      player.pause();
      player.onerror = null;
      player.removeAttribute("src");
      player.load();
    }
    if (pageURL) URL.revokeObjectURL(pageURL);
    if (file.local) URL.revokeObjectURL(original);
  }, {once: true});

  const fallback = () => {
    if (signal.aborted) return;
    stage.replaceChildren(el("p", "", original ? "Preview unavailable. Download the file to open it." : "This file is no longer available."));
  };
  if (!original) return fallback();
  if (file.inline && ["image", "audio", "video"].includes(file.kind)) {
    const media = el(file.kind === "image" ? "img" : file.kind);
    const info = el("span", "preview-info");
    heading.insertBefore(info, title.nextSibling);
    if (file.kind === "image") {
      media.alt = file.name;
      media.onload = () => { info.textContent = media.naturalWidth + " × " + media.naturalHeight; };
    } else {
      media.controls = true;
      media.preload = "metadata";
      media.setAttribute("aria-label", file.name);
      media.onloadedmetadata = () => {
        const seconds = Math.round(media.duration);
        const duration = Number.isFinite(seconds) ? Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0") : "";
        const size = media.videoWidth ? media.videoWidth + " × " + media.videoHeight : "";
        info.textContent = [size, duration].filter(Boolean).join(" · ");
      };
    }
    media.onerror = fallback;
    stage.appendChild(media);
    media.src = original;
  } else if (/\.pdf$/i.test(file.name) && url) {
    const pager = el("div", "preview-pages"), count = el("span");
    const prev = button("Previous page", "‹", () => page(current - 1));
    const next = button("Next page", "›", () => page(current + 1));
    let current = 1;
    prev.disabled = next.disabled = true;
    count.setAttribute("role", "status");
    pager.append(prev, count, next);
    heading.insertBefore(pager, title.nextSibling);
    async function page(n) {
      // Native disabling blurs the active button while the page is in flight.
      if (pager.hasAttribute("aria-busy")) return;
      pager.setAttribute("aria-busy", "true");
      for (const control of [prev, next]) control.setAttribute("aria-disabled", "true");
      stage.replaceChildren(el("p", "", "Loading page…"));
      try {
        const response = await fetch(url + "?page=" + n, options);
        if (!response.ok || response.headers.get("Content-Type") !== "image/png") throw new Error();
        const total = Number(response.headers.get("X-Page-Count"));
        const blob = await response.blob();
        if (signal.aborted) return;
        if (pageURL) URL.revokeObjectURL(pageURL);
        pageURL = URL.createObjectURL(blob);
        const image = el("img", "preview-page");
        image.alt = file.name + ", page " + n;
        image.src = pageURL;
        image.onerror = fallback;
        stage.replaceChildren(image);
        stage.scrollTop = 0;
        current = n;
        count.textContent = n + " / " + total;
        const focused = document.activeElement;
        prev.disabled = n <= 1;
        next.disabled = n >= total;
        for (const control of [prev, next]) control.removeAttribute("aria-disabled");
        pager.removeAttribute("aria-busy");
        if (focused === next && next.disabled) prev.focus();
        if (focused === prev && prev.disabled) next.focus();
      } catch {
        if (signal.aborted) return;
        if (pager.contains(document.activeElement)) close.focus();
        pager.remove();
        fallback();
      }
    }
    page(1);
  } else if (file.kind === "text" || textFile.test(file.name)) {
    stage.replaceChildren(el("p", "", "Loading preview…"));
    readText(file, url, signal).then(({text, complete}) => {
      if (signal.aborted) return;
      if (text.includes("\0")) return fallback();
      const pre = el("pre", "", text || "Empty file");
      if (!complete) pre.append(el("span", "", "\n\nPartial preview. Download the file to see all of it."));
      if (complete && text && !text.includes("\uFFFD") && navigator.clipboard?.writeText) {
        const copy = button("Copy text", "Copy", async () => {
          try {
            await navigator.clipboard.writeText(text);
            copy.textContent = "Copied";
            setTimeout(() => { copy.textContent = "Copy"; }, 1500);
          } catch { copy.textContent = "Copy failed"; }
        });
        copy.className = "preview-copy";
        heading.insertBefore(copy, title.nextSibling);
      }
      stage.replaceChildren(pre);
    }).catch(fallback);
  } else fallback();
}
