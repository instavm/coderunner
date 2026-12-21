// Runs one of the hidden-window checks (tests/js/*_check.js) so that nothing it does can reach the screen when it
// fails: Electron shows an "Uncaught Exception" dialog for any error in its main script, even one that only hides
// windows, and a script with a syntax error never gets as far as hiding anything. Install the dialog override before
// loading the check. The check handles runtime failures and closes its own temporary profile.
// Usage: Electron tests/js/run_hidden.js tests/js/<name>_check.js [the check's own arguments...]
"use strict";
const path = require("path");
const {dialog} = require("electron");

const quit = (what, error) => {
  process.stderr.write(`${what}: ${error?.stack || error}\n`);
  process.exit(1);
};
dialog.showErrorBox = (title, content) => process.stderr.write(`error box suppressed: ${title}\n${content}\n`);
process.env.CODERUNNER_APP_HIDDEN = "1";      // set before any check loads app/main.js

const check = process.argv.slice(2).find((arg) => arg.endsWith("_check.js"));
if (!check) quit("usage", "Electron tests/js/run_hidden.js tests/js/<name>_check.js [args...]");
try {
  require(path.resolve(check));
  // Legacy checks without a lifecycle still need a nonzero exit on errors.
  if (!require("./ui_lifecycle").installed) {
    process.on("uncaughtException", error => quit("uncaught", error));
    process.on("unhandledRejection", error => quit("unhandled rejection", error));
  }
} catch (error) {
  quit("could not load the check", error);
}
