// Render only built-in controls. The assistant supplies ordinary text, never markup or executable UI.
import {el} from "./render.js";

const cook = /\b(?:soak|fry|saute|sauté|simmer|boil|cook|bake|roast|steam|marinate|knead|steep|grill|whisk|preheat|chill|blanch|toast|proof|broil|stir|poach|sear|braise|ferment|refrigerate|sweat|caramelize|reduce|rest|cool)\b/i;
const duration = /\b(\d{1,4})\s+(hours?|hrs?|minutes?|mins?|seconds?|secs?)\b/gi;

export function cookingTime(text) {
  if (!cook.test(text) || /\b(?:total|prep time|cook time|every|within|at least|up to|about|approximately|around|overnight|or until)\b/i.test(text)) return 0;
  const matches = [...text.matchAll(duration)];
  if (matches.length !== 1) return 0;
  const [match] = matches;
  if (/(?:[-–—~≈+/.,:⅓½¼¾]|\d\s+to|\d\s+or|between\s+\d+\s+and)\s*$/i.test(text.slice(0, match.index))) return 0;
  const scale = {h: 3600, m: 60, s: 1}[match[2][0].toLowerCase()];
  const seconds = Number(match[1]) * scale;
  return seconds > 0 && seconds <= 86400 ? seconds : 0;
}

function clock(seconds) {
  const pad = n => String(n).padStart(2, "0");
  return (seconds >= 3600 ? Math.floor(seconds / 3600) + ":" : "") +
    pad(Math.floor(seconds / 60) % 60) + ":" + pad(seconds % 60);
}

let current = [];
function remaining(timer) {
  if (!timer.left) return "Finished";
  const ms = timer.end ? Math.max(0, timer.end - Date.now()) : timer.left;
  return clock(Math.ceil(ms / 1000));
}

function paintTimers(timers) {
  current = timers;
  const bar = document.getElementById("timerBar");
  bar.hidden = !timers.length;
  for (const row of [...bar.children]) if (!timers.some(t => t.id === row.dataset.timer)) row.remove();
  for (const timer of timers) {
    let row = [...bar.children].find(r => r.dataset.timer === timer.id);
    if (!row) {
      row = el("div", "active-timer");
      row.dataset.timer = timer.id;
      const pause = el("button", "art-btn"), dismiss = el("button", "art-btn", "Dismiss");
      pause.onclick = () => command({id: timer.id, action: pause.dataset.action});
      dismiss.onclick = () => command({id: timer.id, action: "dismiss"});
      // The live countdown sits next to the name. Keep the full label for notifications.
      const name = timer.label.replace(/ · (?:\d+:)?\d{2}:\d{2}$/, "");
      row.append(el("span", "", name), el("b"), pause, dismiss);
      bar.append(row);
    }
    const [, time, pause] = row.children;
    const done = !timer.left;
    const value = remaining(timer);
    if (value !== time.textContent) time.textContent = value;
    if (done) time.setAttribute("role", "status");
    pause.hidden = done;
    pause.dataset.action = timer.end ? "pause" : "resume";
    pause.textContent = timer.end ? "Pause" : "Resume";
    row.classList.toggle("finished", done);
  }
  syncButtons(document);
}

function syncButtons(root) {
  for (const button of root.querySelectorAll(".recipe-timer")) {
    const running = current.find(t => t.id === button.dataset.timer);
    const action = !running ? "Start" : !running.left ? "Finished" : running.end ? "Pause" : "Resume";
    const time = running ? remaining(running) : button.dataset.time;
    const text = action === "Finished" ? time : (action === "Pause" ? "Ⅱ " : "▶ ") + time;
    if (button.textContent !== text) button.textContent = text;
    if (button.dataset.action === action) continue;
    button.dataset.action = action;
    button.disabled = action === "Finished";
    const label = action + " " + button.dataset.label;
    button.title = label + (action === "Start" ? ". Keep CodeRunner running. Alerts may wait until your Mac wakes." : "");
    button.setAttribute("aria-label", label);
  }
}

async function command(request) {
  try {
    const timers = await window.coderunnerShell.recipeTimers(request);
    paintTimers(timers);
    if (request?.action === "start" && !timers.some(t => t.id === request.id))
      throw new Error("Dismiss a timer before starting another.");
  } catch (error) {
    const notice = document.getElementById("notice");
    notice.textContent = error.message || "Timer unavailable";
    notice.hidden = false;
  }
}

export function watchTimers() {
  if (!window.coderunnerShell?.recipeTimers) return;
  window.coderunnerShell.onTimers(paintTimers);
  command();
}

function codePreview(pre, index, placeBrowser) {
  const source = pre.textContent;
  const bar = el("div", "art-bar");
  const open = el("button", "art-btn", "View code");
  open.onclick = () => {
    const dialog = el("dialog", "edit-task artifact-view");
    dialog.setAttribute("aria-label", "Code preview");
    const tools = el("div", "art-bar"), close = el("button", "btn", "Close");
    const copy = el("button", "btn", "Copy code"), save = el("button", "btn", "Save text");
    copy.onclick = async () => {
      try { await navigator.clipboard.writeText(source); copy.textContent = "Copied"; }
      catch { copy.textContent = "Select and copy manually"; }
    };
    save.onclick = () => {
      const file = el("a");
      file.href = URL.createObjectURL(new Blob([source], {type: "text/plain;charset=utf-8"}));
      file.download = "code-" + (index + 1) + ".txt";
      file.click();
      setTimeout(() => URL.revokeObjectURL(file.href), 1000);
    };
    close.onclick = () => dialog.close();
    dialog.onclose = () => { dialog.remove(); placeBrowser(); };
    tools.append(copy, save, close);
    dialog.append(el("h2", "", "Code preview"), el("p", "muted", "Text only. Code is never run here."), tools,
                  el("pre", "md-pre", source));
    document.body.append(dialog);
    dialog.showModal();
    close.focus();
    placeBrowser();
  };
  bar.append(open);
  pre.before(bar);
}

export function enhanceAnswer(root, {id, conversation, placeBrowser}) {
  root.querySelectorAll("pre[data-complete]").forEach((pre, i) => codePreview(pre, i, placeBrowser));
  if (!window.coderunnerShell?.recipeTimers) return;
  const content = root.innerText || root.textContent;
  if (!/\b(?:ingredients|recipe|tablespoons?|teaspoons?|tsp|tbsp|oven|skillet|saucepan)\b/i.test(content)) return;
  let count = 0;
  for (const step of root.querySelectorAll("li, p")) {
    if (count >= 24 || step.querySelector("code, a, br, li")) continue;
    const seconds = cookingTime(step.textContent);
    if (!seconds) continue;
    const timerId = id + "-" + (++count);
    const verb = step.textContent.match(cook)[0];
    const label = verb[0].toUpperCase() + verb.slice(1).toLowerCase() + " · " + clock(seconds);
    const button = el("button", "recipe-timer");
    button.type = "button";
    button.dataset.timer = timerId;
    button.dataset.time = clock(seconds);
    button.dataset.label = label;
    button.onclick = () => {
      const action = button.dataset.action.toLowerCase();
      command(action === "start" ? {action, id: timerId, duration: seconds * 1000, label, conversation}
                                 : {action, id: timerId});
    };
    step.append(button);
  }
  syncButtons(root);
}
