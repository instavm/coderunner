// Opt-in integration check. Run with the installation's CODERUNNER_HOME and an already running desktop.
// Only the screen and its connection info are live. Do not load chats, start a VM or save any pixels.
"use strict";
const {app, BrowserWindow, session} = require("electron");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");
const {setTimeout: delay} = require("node:timers/promises");

const root = path.resolve(__dirname, "../../coderunner/server/web/app");
const types = {".js": "application/javascript", ".css": "text/css", ".html": "text/html", ".svg": "image/svg+xml"};
const home = process.env.CODERUNNER_HOME;
if (!home) throw new Error("Set CODERUNNER_HOME to the installation to check");
const config = JSON.parse(fs.readFileSync(path.join(home, "assistant/config.json"), "utf8"));
const port = config.gateway?.admin_port || 8224;
assert(Number.isInteger(port) && port > 0 && port < 65536);
const origin = "http://127.0.0.1:" + port;
const token = fs.readFileSync(path.join(home, "assistant/admin-token"), "utf8").trim();
assert(token);
const temp = fs.mkdtempSync(path.join(os.tmpdir(), "coderunner-screen-"));
app.setPath("userData", temp);
app.once("quit", () => fs.rmSync(temp, {recursive: true, force: true}));

async function check() {
  // The production noVNC client connects directly to the authenticated local relay.
  const isolated = session.fromPartition("screen-check");
  const screen = origin.replace("http:", "ws:") + "/api/computer/screen";
  isolated.webRequest.onBeforeSendHeaders({urls: [screen]}, (details, done) => {
    if (details.url === screen) details.requestHeaders.Authorization = "Bearer " + token;
    done({requestHeaders: details.requestHeaders});
  });
  isolated.protocol.handle("http", async (req) => {
    const url = new URL(req.url);
    if (url.origin !== origin) return new Response("", {status: 403});
    if (url.pathname.startsWith("/app/")) {
      const file = path.resolve(root, url.pathname.slice(5) || "index.html");
      if (!file.startsWith(root + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile())
        return new Response("", {status: 404});
      return new Response(fs.readFileSync(file), {headers: {"Content-Type": types[path.extname(file)] || "application/octet-stream"}});
    }
    if (url.pathname === "/api/computer") {
      const info = await fetch(origin + url.pathname, {
        headers: {Authorization: "Bearer " + token, "X-CodeRunner": "1"},
        redirect: "error", signal: AbortSignal.timeout(8000),
      });
      if (!info.ok) return new Response("", {status: info.status});
      return Response.json(await info.json());
    }
    if (url.pathname === "/api/status") return Response.json({ok: true, models: {chat: "local"}, setup: {configured: true}});
    if (url.pathname === "/api/setup") return Response.json({configured: true, state: "idle"});
    return Response.json({items: [], conversations: [], tasks: [], messages: [], configured: true});
  });
  const window = new BrowserWindow({show: false, width: 1160, height: 780,
    webPreferences: {session: isolated, contextIsolation: true, sandbox: true, nodeIntegration: false}});
  await window.loadURL(origin + "/app/");
  const deadline = Date.now() + 20000;
  while (Date.now() < deadline) {
    const frame = await window.webContents.executeJavaScript(`(() => {
      const canvas = document.querySelector("#screen canvas");
      if (!canvas || document.querySelector("#screenNote").textContent ||
          !document.querySelector("#viewScreen.on") || document.querySelector("#screenStage").offsetWidth < 200 ||
          !canvas.getBoundingClientRect().width || !canvas.getBoundingClientRect().height) return null;
      return [canvas.width, canvas.height];
    })()`);
    if (frame && frame.every(n => n > 100)) {
      console.log("Connected to the live desktop in the Sandbox tab at " + frame.join(" × "));
      return;
    }
    await delay(250);
  }
  throw new Error("No live desktop appeared in the sandbox pane within 20 seconds");
}

app.whenReady().then(check).then(() => app.quit(), (error) => {
  console.error(error.message);
  app.exit(1);
});
