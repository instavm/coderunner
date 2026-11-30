"""Where the model is set up after ./install.sh: in the app on a desktop, in the terminal with a named model,
--terminal-setup or no screen (install.sh's setup_place), and what the CLI does for a home set up that way.
The installer is never run: its functions are taken from the file and run in bash with shims."""

import argparse
import os
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock

from coderunner import cli
from coderunner.core import paths
from coderunner.core.config import Config

ROOT = pathlib.Path(__file__).resolve().parent.parent
INSTALL = (ROOT / "install.sh").read_text()


def function(name: str) -> str:
    start = INSTALL.index(f"{name}() {{")
    return INSTALL[start:INSTALL.index("\n}\n", start) + 3]


# The defaults and the option loop, as the installer runs them before anything is installed.
OPTIONS = INSTALL[INSTALL.index('CPUS="${CODERUNNER_CPUS:-4}"'):INSTALL.index("\ndone\n", INSTALL.index('while [ "$#" -gt 0 ]')) + 6]


def bash(script: str, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    base = {"PATH": "/usr/bin:/bin", "HOME": tempfile.mkdtemp()}
    return subprocess.run(["bash", "-c", "set -u\n" + script, "install.sh", *args], capture_output=True, text=True,
                          env={**base, **(env or {})})


class PlaceTests(unittest.TestCase):
    def place(self, *args: str, ostype: str = "darwin25", **env: str) -> str:
        script = f'{OPTIONS}\n{function("setup_place")}\nOSTYPE={ostype}\necho "$(setup_place) $OPEN_APP"'
        done = bash(script, *args, env=env)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.strip()

    def test_a_desktop_sets_up_in_the_app(self):
        self.assertEqual(self.place(), "app 1")
        self.assertEqual(self.place("--no-open"), "app 0")
        self.assertEqual(self.place("--network", "proxy", "--cpus", "2"), "app 1")
        self.assertEqual(self.place(ostype="linux-gnu", DISPLAY=":0"), "app 1")
        self.assertEqual(self.place(ostype="linux-gnu", WAYLAND_DISPLAY="wayland-0"), "app 1")

    def test_a_named_model_the_flag_or_no_screen_keep_it_in_the_terminal(self):
        self.assertEqual(self.place("--model", "qwen3.6:27b"), "terminal 1")
        self.assertEqual(self.place("--terminal-setup"), "terminal 1")
        self.assertEqual(self.place("--terminal-setup", "--no-open"), "terminal 0")
        self.assertEqual(self.place(SSH_CONNECTION="10.0.0.2 52000 10.0.0.1 22"), "terminal 1")
        self.assertEqual(self.place(SSH_TTY="/dev/ttys004"), "terminal 1")
        self.assertEqual(self.place(ostype="linux-gnu"), "terminal 1")             # a server: no X11, no Wayland
        self.assertEqual(self.place(ostype="linux-gnu", DISPLAY=":0", SSH_TTY="/dev/pts/1"), "terminal 1")

    def test_unknown_options_are_still_refused_and_the_help_names_the_new_ones(self):
        done = bash(f"{OPTIONS}\necho parsed", "--terminal-setup", "--open-later")
        self.assertEqual(done.returncode, 2)
        self.assertIn("unknown option '--open-later'", done.stderr)
        usage = function("usage")
        self.assertIn("--terminal-setup", usage)
        self.assertIn("--no-open", usage)


class IntelMacTests(unittest.TestCase):
    """An Intel Mac cannot run the sandbox (Apple's container tool needs Apple silicon): the install stops before
    anything is downloaded or changed, and search mode still installs."""

    def decide(self, ostype: str, machine: str, translated: str = "0") -> bool:
        shims = pathlib.Path(tempfile.mkdtemp())
        (shims / "uname").write_text(f"#!/bin/sh\necho {machine}\n")
        (shims / "sysctl").write_text(f"#!/bin/sh\necho {translated}\n")
        for shim in shims.iterdir():
            shim.chmod(0o755)
        done = bash(f"OSTYPE={ostype}\n{function('mac_without_apple_silicon')}\nmac_without_apple_silicon",
                    env={"PATH": f"{shims}:/usr/bin:/bin"})
        return done.returncode == 0

    def test_only_an_intel_mac_is_turned_away(self):
        self.assertTrue(self.decide("darwin25", "x86_64"))
        self.assertFalse(self.decide("darwin25", "arm64"))
        self.assertFalse(self.decide("darwin25", "x86_64", translated="1"))      # a Rosetta shell on Apple silicon
        self.assertFalse(self.decide("linux-gnu", "x86_64"))

    def test_it_stops_before_the_sandbox_and_search_mode_is_not_stopped(self):
        tail = INSTALL[INSTALL.index('if [ "$SEARCH" = "1" ]; then\n    ASSISTANT=1'):]
        self.assertLess(tail.index("elif mac_without_apple_silicon"), tail.index("install_sandbox_macos"))
        self.assertLess(tail.index('echo "Search mode: no sandbox VM is installed."'),
                        tail.index("elif mac_without_apple_silicon"))
        self.assertIn("exit 1", tail[tail.index("elif mac_without_apple_silicon"):tail.index("install_sandbox_macos")])


class HostRuntimeTests(unittest.TestCase):
    """setup_host_runtime with a fake venv: the coderunner it calls logs its arguments."""

    def run_it(self, *args: str, fail_app: bool = False, ollama: str = "",
               **env: str) -> tuple[subprocess.CompletedProcess, list[str]]:
        home = pathlib.Path(tempfile.mkdtemp())
        crhome = home / ".coderunner"
        venv = crhome / "venv" / "bin"
        venv.mkdir(parents=True)
        if ollama:                      # an Ollama the owner has installed, of this version
            (home / ".local" / "bin").mkdir(parents=True)
            (home / ".local" / "bin" / "ollama").write_text(f"#!/bin/sh\necho 'ollama version is {ollama}'\n")
            (home / ".local" / "bin" / "ollama").chmod(0o755)
        log = home / "calls"
        for name in ("python", "pip"):
            (venv / name).write_text("#!/bin/sh\nexit 0\n")
        (venv / "coderunner").write_text(
            f'#!/bin/sh\necho "$*" >> {log}\n'
            f'if [ "$1" = app ] && [ "{int(fail_app)}" = 1 ]; then echo "Error: offline"; exit 1; fi\nexit 0\n')
        for name in ("python", "pip", "coderunner"):
            (venv / name).chmod(0o755)
        names = ("setup_place", "check_ollama_version", "find_python", "setup_host_runtime")
        script = (f'{OPTIONS}\nSCRIPT_DIR={ROOT}\nSEARCH=0\nCODERUNNER_HOME={crhome}\nOSTYPE=darwin25\nMIN_OLLAMA=0.36.0\n'
                  + "\n".join(function(n) for n in names) + "\nsetup_host_runtime\necho \"exit $?\"")
        done = bash(script, *args, env={"HOME": str(home), "PATH": f"{home}/.local/bin:/usr/bin:/bin", **env})
        calls = log.read_text().splitlines() if log.exists() else []
        return done, calls

    def test_the_default_path_sets_up_tokens_installs_the_service_then_opens_the_app(self):
        done, calls = self.run_it()
        self.assertEqual(calls, ["setup --no-models --network default", "service install", "app"])
        self.assertIn("choose Download and set up", done.stdout)
        self.assertTrue(done.stdout.strip().endswith("choose Download and set up to finish.\nexit 0"), done.stdout)

    def test_no_open_prints_the_command_instead(self):
        done, calls = self.run_it("--no-open", "--network", "none")
        self.assertEqual(calls, ["setup --no-models --network none", "service install"])
        self.assertIn("Open the app with: coderunner app", done.stdout)

    def test_an_app_that_does_not_open_leaves_the_install_done(self):
        done, calls = self.run_it(fail_app=True)
        self.assertEqual(calls[-1], "app")
        self.assertIn("exit 0", done.stdout)
        self.assertIn("The app did not open. Try again with: coderunner app", done.stdout)
        self.assertIn("in this terminal instead: coderunner setup", done.stdout)

    def test_the_terminal_path_is_what_it_was(self):
        done, calls = self.run_it("--model", "qwen3.6:27b")
        self.assertEqual(calls, ["setup --network default --model qwen3.6:27b", "service install"])
        self.assertNotIn("Download and set up", done.stdout)
        done, calls = self.run_it(SSH_CONNECTION="10.0.0.2 52000 10.0.0.1 22")
        self.assertEqual(calls, ["setup --network default --keep-model", "service install"])


    def test_ollama_is_checked_and_passed_on_only_when_it_is_named(self):
        done, calls = self.run_it(ollama="0.30.0")
        self.assertEqual(calls[0], "setup --no-models --network default")
        self.assertNotIn("Ollama", done.stdout)                  # llama.cpp serves the models: Ollama is left alone
        done, calls = self.run_it("--runtime", "ollama", ollama="0.30.0")
        self.assertEqual(calls[0], "setup --no-models --network default --runtime ollama")
        self.assertIn("Ollama 0.30.0 is older than 0.36.0", done.stdout)
        done, calls = self.run_it("--runtime", "ollama", SSH_CONNECTION="10.0.0.2 52000 10.0.0.1 22")
        self.assertEqual(calls[0], "setup --network default --runtime ollama --keep-model")


class HostRuntimeFailureTests(unittest.TestCase):
    """A step of the host runtime that fails ends the install with a non-zero exit that names it."""

    def run_it(self, *args: str, python: bool = False, venv: bool = False, pip: bool = True,
               setup: bool = True) -> subprocess.CompletedProcess:
        home = pathlib.Path(tempfile.mkdtemp())
        crhome = home / ".coderunner"
        bin_ = crhome / "venv" / "bin"
        bin_.mkdir(parents=True)
        if venv:                    # a venv from an earlier install, with its coderunner
            (bin_ / "python").write_text("#!/bin/sh\nexit 0\n")
            (bin_ / "coderunner").write_text(f"#!/bin/sh\n[ \"$1\" = setup ] && exit {0 if setup else 1}\nexit 0\n")
        (bin_ / "pip").write_text(f"#!/bin/sh\nexit {0 if pip else 1}\n")
        for path in bin_.iterdir():
            path.chmod(0o755)
        fake_python = home / "python3.12"
        fake_python.write_text(f"#!/bin/sh\nmkdir -p {bin_} && exit 0\n")
        fake_python.chmod(0o755)
        names = ("setup_place", "check_ollama_version", "host_runtime_failed", "setup_host_runtime")
        found = f"echo {fake_python}" if python else "return 1"
        script = (f'{OPTIONS}\nSCRIPT_DIR={ROOT}\nCODERUNNER_HOME={crhome}\nOSTYPE=darwin25\n'
                  f'[ "$SEARCH" = 1 ] && ASSISTANT=1\n'
                  f"find_python() {{ {found}; }}\nfetch_python() {{ return 1; }}\n"
                  + "\n".join(function(n) for n in names if f"{n}() {{" in INSTALL)
                  + "\nsetup_host_runtime\n")
        return bash(script, *args, env={"HOME": str(home), "PATH": f"{home}/.local/bin:/usr/bin:/bin"})

    def test_search_mode_without_python_installed_nothing_and_says_so(self):
        done = self.run_it("--search")
        self.assertNotEqual(done.returncode, 0, done.stdout)
        self.assertNotIn("sandbox is ready", done.stdout)
        self.assertIn("Python 3.10 or later", done.stdout)

    def test_the_default_mode_without_python_has_a_sandbox_but_no_assistant(self):
        done = self.run_it()
        self.assertNotEqual(done.returncode, 0, done.stdout)
        self.assertIn("The sandbox is ready, but the assistant is not", done.stdout)

    def test_a_venv_that_cannot_be_made_or_a_failed_pip_install_fail_the_install(self):
        done = self.run_it(python=True, pip=False)
        self.assertNotEqual(done.returncode, 0, done.stdout)
        self.assertIn("could not install it into", done.stdout)
        done = self.run_it("--no-assistant", python=True, pip=False)
        self.assertNotEqual(done.returncode, 0, done.stdout)
        self.assertIn("the coderunner CLI is not", done.stdout)

    def test_no_assistant_keeps_a_coderunner_already_installed_when_pip_cannot_refresh_it(self):
        # `coderunner sandbox reset` and the keeper run the installer with --no-assistant, offline too.
        done = self.run_it("--no-assistant", venv=True, pip=False)
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertIn("keeps the one already installed", done.stdout)

    def test_search_or_assistant_setup_that_does_not_finish_fails_the_install(self):
        done = self.run_it("--search", venv=True, setup=False)
        self.assertNotEqual(done.returncode, 0, done.stdout)
        self.assertIn("coderunner setup --search", done.stdout)
        done = self.run_it("--no-open", venv=True, setup=False)
        self.assertNotEqual(done.returncode, 0, done.stdout)
        self.assertIn("coderunner setup", done.stdout)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        env = mock.patch.dict(os.environ, {"CODERUNNER_HOME": self.home})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("CODERUNNER_API_TOKEN", None)    # an operator's own token (or another test's) makes no file
        paths.ensure_dirs()

    def test_the_app_opened_first_on_a_home_makes_its_tokens(self):
        with mock.patch("coderunner.appshell.launch", return_value=mock.Mock(pid=7)), mock.patch("builtins.print"):
            self.assertEqual(cli.cmd_app(argparse.Namespace(), Config.load()), 0)
        self.assertTrue(paths.admin_token_path().is_file())
        self.assertTrue(paths.api_token_path().is_file())

    def test_up_waits_for_the_daemon_the_service_is_starting_instead_of_restarting_it(self):
        answers = iter([False, False, True, True])
        with mock.patch.object(cli, "_daemon_up", side_effect=lambda config: next(answers)), \
                mock.patch("coderunner.sandbox.driver_for"), mock.patch.object(cli.time, "sleep"), \
                mock.patch("coderunner.server.service.status", return_value={"installed": True, "running": True}), \
                mock.patch("coderunner.server.service.restart") as restart, mock.patch("builtins.print"):
            self.assertEqual(cli.cmd_up(argparse.Namespace(), Config.load()), 0)
        restart.assert_not_called()

    def test_up_restarts_an_installed_service_that_is_not_running(self):
        answers = iter([False, True])
        with mock.patch.object(cli, "_daemon_up", side_effect=lambda config: next(answers)), \
                mock.patch("coderunner.sandbox.driver_for"), mock.patch.object(cli.time, "sleep"), \
                mock.patch("coderunner.server.service.status", return_value={"installed": True, "running": False}), \
                mock.patch("coderunner.server.service.restart") as restart, mock.patch("builtins.print"):
            self.assertEqual(cli.cmd_up(argparse.Namespace(), Config.load()), 0)
        restart.assert_called_once()

    def test_chat_and_status_say_plainly_that_no_model_is_set_up(self):
        config = Config.load()
        with mock.patch.object(cli, "_daemon_up", return_value=True) as up, \
                mock.patch("builtins.print") as said:
            self.assertEqual(cli.cmd_chat(argparse.Namespace(voice=False, message=["hi"], conversation="cli"),
                                          config), 1)
        up.assert_not_called()
        self.assertEqual(said.call_args.args[0], cli.NO_MODEL)
        self.assertIn("coderunner app", cli.NO_MODEL)
        with mock.patch.object(cli, "_daemon_up", return_value=False), mock.patch("coderunner.sandbox.driver_for"), \
                mock.patch("builtins.print") as said:
            cli.cmd_status(argparse.Namespace(), config)
        self.assertEqual(said.call_args.args[0], cli.NO_MODEL)
        config.set("assistant.mode", "search")                   # no chat model by design
        self.assertFalse(cli._no_model(config))
        config.set("assistant.mode", "")
        config.set("models.chat", "qwen3.6:27b")
        self.assertFalse(cli._no_model(config))

    def test_setup_without_models_points_to_the_app(self):
        args = argparse.Namespace(name=None, network="proxy", no_models=True)
        config = Config.load()
        with mock.patch("builtins.print") as said:
            self.assertEqual(cli.cmd_setup(args, config), 0)
        self.assertIn("coderunner app", said.call_args.args[0])
        self.assertEqual(Config.load().get("sandbox.network"), "proxy")
        self.assertTrue(paths.admin_token_path().is_file())

    def test_a_rerun_keeps_the_model_already_set_up(self):
        # The installer's reruns pass --keep-model: an update never puts a newer default in place of the owner's.
        args = argparse.Namespace(name=None, network=None, no_models=False, keep_model=True, search=False,
                                  model=None, runtime=None, accept_license=False, no_voice=True)
        config = Config.load()
        config.set("models.chat", "coderunner-bonsai-2.5-27b")
        with mock.patch("coderunner.models.manager.setup") as setup, mock.patch("builtins.print") as said:
            self.assertEqual(cli.cmd_setup(args, config), 0)
        setup.assert_not_called()
        self.assertIn("Bonsai 2.5 27B", said.call_args.args[0])
        # With nothing set up yet, the rerun sets one up as a first install does.
        config.set("models.chat", "")
        with mock.patch("coderunner.models.manager.setup", return_value={"ok": False}) as setup, \
                mock.patch("builtins.print"):
            cli.cmd_setup(args, config)
        setup.assert_called_once()


if __name__ == "__main__":
    unittest.main()
