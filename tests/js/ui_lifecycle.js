"use strict";

const fs = require("node:fs");
const {app} = require("electron");

// Keep the profile until Electron has finished with its cache. An interrupted
// check, renderer crash or failed assertion must exit differently from success.
module.exports = ({home, shell, server, site, streams = [], timeout}) => {
  module.exports.installed = true;
  app.commandLine.appendSwitch("disable-http-cache");
  let closing = false, failed = false;
  async function finish(problem) {
    if (problem) {
      failed = true;
      console.error("UI check failed", problem);
    }
    if (closing) return;
    closing = true;
    clearTimeout(deadline);
    app.once("quit", () => fs.rmSync(home, {recursive: true, force: true}));
    for (const listener of [server, site]) if (listener?.listening) listener.close();
    for (const stream of streams) stream.end();
    try { shell.browser()?.stop(); }
    catch (err) { failed = true; console.error(err); }
    // Let the tab host and pending socket callbacks finish before Node teardown.
    await new Promise(resolve => setTimeout(resolve, 400));
    process.stdout.write("", () => app.exit(failed ? 1 : 0));
  }
  const deadline = setTimeout(() => finish(new Error("UI check timed out")), timeout);
  process.on("unhandledRejection", err => finish(err || new Error("Unhandled rejection")));
  process.on("uncaughtException", finish);
  app.on("web-contents-created", (_event, contents) => {
    contents.on("render-process-gone", (_event, details) => {
      if (!closing && details.reason !== "clean-exit") finish(new Error("Renderer " + details.reason));
    });
    contents.on("console-message", event => {
      if (/^Uncaught/.test(event.message))
        finish(new Error(`${event.message} at ${event.sourceId}:${event.lineNumber}`));
    });
  });
  return finish;
};
