// What the page may ask of the desktop shell, and nothing else: a folder chosen by the owner in the system's own
// dialog (where to keep the models), the assistant started again when it has stopped, and the Help menu's
// "Test this Mac" and "Developer Mode". The page is the
// daemon's; it has no other reach into the computer.
const {contextBridge, ipcRenderer} = require("electron");

const text = (value) => (typeof value === "string" ? value : "");

contextBridge.exposeInMainWorld("coderunnerShell", {
  pickFolder: (startOrOpts) => ipcRenderer.invoke("pick-folder",
    typeof startOrOpts === "object" && startOrOpts
      ? {start: text(startOrOpts.start), title: text(startOrOpts.title), buttonLabel: text(startOrOpts.buttonLabel)}
      : text(startOrOpts)),
  startAssistant: () => ipcRenderer.invoke("start-assistant"),
  showInFinder: (target) => ipcRenderer.invoke("show-in-finder", text(target)),
  openSystemSettings: (pane) => ipcRenderer.invoke("open-system-settings", text(pane)),
  appSettings: (update) => ipcRenderer.invoke("app-settings", update && typeof update === "object" ? update : null),
  // The menu bar's popover and the quick ask (also the daemon's pages): a thread, the app or the computer's
  // screen opened, the panel put away, word that a task was started. The main page says which thread it shows
  // and is told what to open. The shell shows the notifications (notifies), so the page does not show them twice.
  notifies: true,
  openThread: (conversation) => ipcRenderer.send("open-thread", text(conversation)),
  openApp: () => ipcRenderer.send("open-app"),
  openComputer: () => ipcRenderer.send("open-computer"),
  openSettings: (section) => ipcRenderer.send("open-settings", text(section)),
  hidePanel: () => ipcRenderer.send("hide-panel"),
  taskStarted: () => ipcRenderer.send("task-started"),
  threadOpen: (conversation) => ipcRenderer.send("thread-open", text(conversation)),
  onShowThread: (callback) => ipcRenderer.on("show-thread", (_, conversation) => callback(text(conversation))),
  onShowComputer: (callback) => ipcRenderer.on("show-computer", () => callback()),
  onOpenSettings: (callback) => ipcRenderer.on("open-settings", (_, section) => callback(text(section))),
  onShown: (callback) => ipcRenderer.on("panel-shown", () => callback()),
  onTestThisMac: (callback) => ipcRenderer.on("test-this-mac", () => callback()),
  // Developer mode (the Help menu): whether it is on as the page loads, and word when it changes.
  developerMode: () => ipcRenderer.invoke("developer-mode"),
  onDeveloperMode: (callback) => ipcRenderer.on("developer-mode", (_, on) => callback(on === true)),
  recipeTimers: request => ipcRenderer.invoke("recipe-timers", request),
  onTimers: callback => ipcRenderer.on("timers-changed", (_, timers) => callback(timers)),
  // The computer panel's Browser tab: the page draws its tabs and buttons and says where the shell puts the
  // browser itself; it never touches the pages in it.
  browser: {
    place: (bounds, shown) => ipcRenderer.send("browser-view", box(bounds), shown === true),
    act: (request) => ipcRenderer.invoke("browser-act", {action: text(request?.action), id: Number(request?.id) || 0,
                                                          url: text(request?.url).slice(0, 4000)}),
    state: () => ipcRenderer.invoke("browser-state"),
    onState: (callback) => ipcRenderer.on("browser-state", (_, state) => callback(state)),
    onFront: (callback) => ipcRenderer.on("browser-front", () => callback()),
  },
});

function box(bounds) {
  const number = (value) => (Number.isFinite(value) ? value : 0);
  return {x: number(bounds?.x), y: number(bounds?.y), width: number(bounds?.width), height: number(bounds?.height)};
}
