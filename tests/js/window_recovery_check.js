// Exercise Electron's real window and navigation without killing a macOS renderer.
// Only the process-loss event and local daemon responses are simulated.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const os = require("node:os");
const path = require("node:path");
const {setTimeout: wait} = require("node:timers/promises");

const home = fs.mkdtempSync(path.join(os.tmpdir(), "cr-window-"));
const port = 20000 + process.pid % 20000;
fs.mkdirSync(path.join(home, "assistant"));
fs.writeFileSync(path.join(home, "assistant", "config.json"), JSON.stringify({gateway: {admin_port: port}}));
Object.assign(process.env, {CODERUNNER_HOME: home, CODERUNNER_APP_HIDDEN: "1", CODERUNNER_APP_DATA: path.join(home, "electron")});
let loads = 0;
const server = http.createServer((req, res) => {
  if (req.url === "/app/") {
    res.writeHead(200, {"Content-Type": "text/html", "Cache-Control": "no-store"});
    res.end("<main>Dashboard " + (++loads) + "</main>");
  } else {
    res.writeHead(200, {"Content-Type": "application/json"});
    res.end("{}");
  }
});
const shell = require("../../app/main");
const finish = require("./ui_lifecycle")({home, shell, server, timeout: 20000});
server.listen(port, "127.0.0.1", async () => {
  try {
    async function until(check) {
      for (let n = 0; n < 100; n++) {
        if (await check()) return;
        await wait(50);
      }
      throw Error("Missing window state: " + check);
    }
    await until(() => loads === 1);
    const win = shell.mainWindow();
    const page = win.webContents;
    const visible = text => !page.isLoading() && page.executeJavaScript(
      "document.body.innerText.includes(" + JSON.stringify(text) + ")");
    await until(() => visible("Dashboard 1"));
    for (let n = 1; n <= 3; n++) {
      await page.executeJavaScript("document.body.replaceChildren()");
      page.emit("render-process-gone", {}, {reason: "clean-exit", exitCode: 0});
      await until(() => visible(n < 3 ? "Dashboard " + (n + 1) : "Try again"));
    }
    assert.equal(loads, 3);
    await page.executeJavaScript("document.querySelector('a').click()");
    await until(() => visible("Dashboard 4"));
    assert.equal(shell.mainWindow(), win);
    assert.equal(win.isVisible(), false);
    console.log("Recovered twice, showed retry, reconnected in the same hidden window.");
    await finish();
  } catch (error) { await finish(error); }
});
