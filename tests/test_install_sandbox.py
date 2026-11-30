"""What ./install.sh does with a sandbox that is already there: kept when it serves what was asked, else replaced
when the owner agrees (at a terminal, or with --replace-sandbox), and only after what it keeps on its own disk is
copied to the host. The installer is never run against a real VM: its
top level (options, token, functions) is taken from the file and the sandbox step runs in bash with fake
`container` / `docker` commands whose `exec` runs inside a folder standing in for the VM's filesystem."""

import os
import pathlib
import pty
import select
import subprocess
import tarfile
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
INSTALL = (ROOT / "install.sh").read_text()
# Everything before the dispatch at the end: options, checks, the token and every function.
TOP = INSTALL[:INSTALL.index('\nif [ "$SEARCH" = "1" ]; then\n    ASSISTANT=1')].replace(
    'SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)', f"SCRIPT_DIR={ROOT}")

CONTAINER = r"""#!/bin/sh
echo "$*" >> "$LOG"
case "$1" in
    --version) echo "container CLI version 1.5.0 (build: release)" ;;
    network) [ "$2" = inspect ] && echo '[{"status": {"ipv4Gateway": "192.168.64.1"}}]' ;;
    inspect)
        [ -f "$STATE/exists" ] || exit 1
        printf '[{"configuration": {"networks": [{"network": "%s"}]}}]\n' "$(cat "$STATE/network" 2>/dev/null || echo default)" ;;
    start) [ -f "$STATE/exists" ] && [ ! -f "$STATE/nostart" ] || exit 1 ;;
    exec)
        shift 3
        [ -f "$STATE/noexec" ] && exit 1
        exec sh -c "$(printf '%s' "$3" | sed "s|^cd / |cd $VMROOT |")" ;;
    delete) rm -f "$STATE/exists" ;;
    run) touch "$STATE/exists" ;;
esac
exit 0
"""

DOCKER = r"""#!/bin/sh
echo "$*" >> "$LOG"
case "$1" in
    info) case "$*" in *OperatingSystem*) echo "Ubuntu 24.04" ;; *Runtimes*) echo '{"runc": {}}' ;; esac ;;
    inspect)
        [ -f "$STATE/exists" ] || exit 1
        [ "$2" = --format ] && cat "$STATE/settings" ;;
    start) [ -f "$STATE/exists" ] || exit 1 ;;
    exec)
        shift 3
        [ -f "$STATE/noexec" ] && exit 1
        exec sh -c "$(printf '%s' "$3" | sed "s|^cd / |cd $VMROOT |")" ;;
    rm) rm -f "$STATE/exists" ;;
    run) touch "$STATE/exists" ;;
esac
exit 0
"""

CURL = r"""#!/bin/sh
for a; do [ "$a" = -H ] && { echo 200; exit 0; }; done
for a; do last="$a"; done
case "$last" in */health) echo 200 ;; *) echo 401 ;; esac
"""


class Sandbox:
    """A temp home, fake commands on PATH, and a folder for the VM's filesystem."""

    def __init__(self):
        self.root = pathlib.Path(tempfile.mkdtemp())
        self.home = self.root / "home"
        self.crhome = self.home / ".coderunner"
        self.crhome.mkdir(parents=True)
        self.vm = self.root / "vm"
        self.state = self.root / "state"
        self.state.mkdir()
        self.log = self.root / "calls"
        bin_ = self.root / "bin"
        bin_.mkdir()
        shims = {"container": CONTAINER, "docker": DOCKER, "curl": CURL, "sleep": "#!/bin/sh\nexit 0\n",
                 "sudo": '#!/bin/sh\nexec "$@"\n', "nproc": "#!/bin/sh\necho 8\n", "getent": "#!/bin/sh\nexit 2\n"}
        for name, text in shims.items():
            (bin_ / name).write_text(text)
            (bin_ / name).chmod(0o755)
        self.path = f"{bin_}:/usr/bin:/bin"

    def existing(self, config: str | None = None, **files: str):
        """A VM already there, its saved settings (None: no file) and files on its own disk."""
        (self.state / "exists").touch()
        if config is not None:
            (self.crhome / "container-config").write_text(config)
        for name, text in files.items():
            path = self.vm / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def run(self, function: str, *args: str) -> subprocess.CompletedProcess:
        env = {"HOME": str(self.home), "CODERUNNER_HOME": str(self.crhome), "PATH": self.path, "LOG": str(self.log),
               "STATE": str(self.state), "VMROOT": str(self.vm)}
        return subprocess.run(["bash", "-c", f"{TOP}\n{function}\necho \"exit $?\"", "install.sh", *args],
                              capture_output=True, text=True, env=env, cwd=ROOT)

    def run_at_terminal(self, function: str, *args: str, answer: str) -> tuple[int, str]:
        """The same with stdin and stdout on a pseudo-terminal, answering the installer's question."""
        env = {"HOME": str(self.home), "CODERUNNER_HOME": str(self.crhome), "PATH": self.path, "LOG": str(self.log),
               "STATE": str(self.state), "VMROOT": str(self.vm)}
        master, slave = pty.openpty()
        proc = subprocess.Popen(["bash", "-c", f"{TOP}\n{function}", "install.sh", *args], stdin=slave, stdout=slave,
                                stderr=slave, env=env, cwd=ROOT)
        os.close(slave)
        out, asked = b"", False
        while select.select([master], [], [], 20)[0]:
            try:
                chunk = os.read(master, 4096)
            except OSError:             # the other end closed: the installer is done
                break
            if not chunk:
                break
            out += chunk
            if not asked and b"[y/N]" in out:
                os.write(master, answer.encode() + b"\n")
                asked = True
        os.close(master)
        return proc.wait(timeout=30), out.decode(errors="replace")

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def touched(self) -> list[str]:
        """Calls that would start, copy from, stop or delete the sandbox, or create one."""
        return [c for c in self.calls() if c.split(" ")[0] in ("start", "exec", "stop", "delete", "rm", "run")
                and not c.startswith("system")]

    def index(self, prefix: str) -> int:
        return next(i for i, call in enumerate(self.calls()) if call.startswith(prefix))

    def copies(self) -> list[pathlib.Path]:
        return sorted(self.crhome.glob("sandbox-files-*.tar"))


# What a sandbox made by an installer without profiles kept: the Jupyter folder /app/uploads, where code ran and
# wrote its files, beside the host folders mounted into it (skills/user, outputs) and the image's own skills.
OLD_VM = {"app/uploads/report.csv": "a,b", "app/uploads/analysis/data.json": "{}",
          "app/uploads/python_kernel_id.txt": "kernel", "app/uploads/skills/public/pdf/SKILL.md": "image",
          "app/uploads/outputs/chart.png": "host", "workspace/notes.txt": "notes"}


class MacUpgradeTests(unittest.TestCase):
    def test_a_sandbox_saved_without_a_profile_and_the_same_settings_is_kept(self):
        box = Sandbox()
        box.existing("cpus=8\nmemory=4g", **OLD_VM)
        done = box.run("install_sandbox_macos", "--no-assistant", "--cpus", "8", "--memory", "4g")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("start coderunner", box.calls())
        self.assertFalse([c for c in box.calls() if c.startswith(("delete", "run"))], box.calls())
        self.assertEqual((box.crhome / "container-config").read_text(), "cpus=8\nmemory=4g\nprofile=full")
        self.assertEqual(box.copies(), [])

    def test_a_sandbox_from_before_saved_settings_is_kept_with_its_defaults(self):
        box = Sandbox()
        box.existing(None, **OLD_VM)
        done = box.run("install_sandbox_macos", "--no-assistant", "--cpus", "8", "--memory", "4g")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertFalse([c for c in box.calls() if c.startswith(("delete", "run"))], box.calls())
        self.assertEqual((box.crhome / "container-config").read_text(), "cpus=8\nmemory=4g\nprofile=full")

    def test_an_old_sandbox_is_replaced_for_the_assistant_after_its_files_are_copied_out(self):
        box = Sandbox()
        box.existing("cpus=8\nmemory=4g", **OLD_VM)
        done = box.run("install_sandbox_macos", "--replace-sandbox")
        out = done.stdout + done.stderr
        self.assertEqual(done.returncode, 0, out)
        self.assertNotIn("container delete coderunner &&", out)
        self.assertLess(box.index("exec"), box.index("delete"))
        self.assertLess(box.index("delete"), box.index("run"))
        [copy] = box.copies()
        self.assertIn(str(copy), out)
        with tarfile.open(copy) as kept:
            names = {name.rstrip("/") for name in kept.getnames()}
        self.assertTrue({"app/uploads/report.csv", "app/uploads/analysis/data.json", "workspace/notes.txt"} <= names,
                        names)
        # Host folders, the image's own skills and the kernel's id are not the sandbox's own files.
        self.assertFalse({n for n in names if "skills" in n or "outputs" in n or "kernel" in n}, names)
        self.assertEqual((box.crhome / "container-config").read_text(), "cpus=4\nmemory=2g\nprofile=lite")

    def test_other_settings_name_what_differs_and_keep_the_files(self):
        box = Sandbox()
        box.existing("cpus=4\nmemory=2g\nprofile=lite", **{"app/uploads/work/main/out.txt": "x"})
        done = box.run("install_sandbox_macos", "--cpus", "6", "--replace-sandbox")
        out = done.stdout + done.stderr
        self.assertEqual(done.returncode, 0, out)
        self.assertIn("cpus 4, asked 6", out)
        self.assertLess(box.index("exec"), box.index("delete"))
        self.assertEqual(len(box.copies()), 1)

    def test_the_same_settings_with_a_profile_resume_the_sandbox(self):
        box = Sandbox()
        box.existing("cpus=4\nmemory=2g\nprofile=lite")
        done = box.run("install_sandbox_macos")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertFalse([c for c in box.calls() if c.startswith(("exec", "delete", "run"))], box.calls())

    def test_nothing_is_deleted_when_the_files_cannot_be_copied(self):
        box = Sandbox()
        box.existing("cpus=8\nmemory=4g", **OLD_VM)
        (box.state / "noexec").touch()
        done = box.run("install_sandbox_macos", "--replace-sandbox")
        out = done.stdout + done.stderr
        self.assertEqual(done.returncode, 1, out)
        self.assertFalse([c for c in box.calls() if c.startswith(("delete", "run"))], box.calls())
        self.assertIn("nothing was deleted", out)
        self.assertEqual(box.copies(), [])


    def test_without_agreement_and_without_a_terminal_nothing_is_changed(self):
        box = Sandbox()
        box.existing("cpus=8\nmemory=4g", **OLD_VM)
        done = box.run("install_sandbox_macos")
        out = done.stdout + done.stderr
        self.assertEqual(done.returncode, 1, out)
        self.assertEqual(box.touched(), [])
        self.assertEqual(box.copies(), [])
        self.assertIn("is not kept", out)
        self.assertIn("Nothing was changed. To go ahead, run ./install.sh again with the same options and "
                      "--replace-sandbox.", out)
        self.assertEqual((box.crhome / "container-config").read_text(), "cpus=8\nmemory=4g")

    def test_a_rerun_without_options_keeps_an_old_sandbox_for_the_sandbox_only(self):
        # Its installer's defaults were 8 CPUs and 4 GB; this one's are lower, but they were not asked for.
        box = Sandbox()
        box.existing("cpus=8\nmemory=4g", **OLD_VM)
        done = box.run("install_sandbox_macos", "--no-assistant")
        out = done.stdout + done.stderr
        self.assertEqual(done.returncode, 0, out)
        self.assertNotIn("replaced", out)
        self.assertEqual([c for c in box.touched() if c != "stop coderunner"], ["start coderunner"])
        self.assertEqual((box.crhome / "container-config").read_text(), "cpus=8\nmemory=4g\nprofile=full")

    def test_settings_not_given_again_are_kept(self):
        box = Sandbox()
        source = os.path.realpath(tempfile.mkdtemp())
        saved = f"cpus=6\nmemory=2g\nprofile=lite\nmount={source}:/workspace/proj:rw"
        box.existing(saved, **{"app/uploads/work/main/out.txt": "x"})
        done = box.run("install_sandbox_macos")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual([c for c in box.touched() if c != "stop coderunner"], ["start coderunner"])
        self.assertEqual((box.crhome / "container-config").read_text(), saved)
        # Only what is asked changes; the rest goes into the new sandbox as it was.
        done = box.run("install_sandbox_macos", "--memory", "4g", "--replace-sandbox")
        out = done.stdout + done.stderr
        self.assertEqual(done.returncode, 0, out)
        self.assertIn("its settings differ (memory 2g, asked 4g)", out)
        [run] = [c for c in box.calls() if c.startswith("run ")]
        for part in ("--cpus 6", "--memory 4g", f"--volume {source}:/workspace/proj ", "CODERUNNER_PROFILE=lite"):
            self.assertIn(part, run)
        self.assertEqual((box.crhome / "container-config").read_text(), saved.replace("memory=2g", "memory=4g"))

    def test_at_a_terminal_it_asks_first(self):
        box = Sandbox()
        box.existing("cpus=8\nmemory=4g", **OLD_VM)
        code, out = box.run_at_terminal("install_sandbox_macos", answer="n")
        self.assertEqual(code, 1, out)
        self.assertIn("Replace it now? [y/N]", out)
        self.assertIn("Nothing was changed.", out)
        self.assertEqual(box.touched(), [])
        code, out = box.run_at_terminal("install_sandbox_macos", answer="y")
        self.assertEqual(code, 0, out)
        # A new sandbox for the assistant: this installer's defaults, not the old 8 CPUs, 4 GB and full profile.
        [run] = [c for c in box.calls() if c.startswith("run ")]
        for part in ("--cpus 4", "--memory 2g", "CODERUNNER_PROFILE=lite"):
            self.assertIn(part, run)
        self.assertLess(box.index("exec"), box.index("delete"))
        self.assertLess(box.index("delete"), box.index("run"))
        self.assertEqual(len(box.copies()), 1)


class LinuxSettingsTests(unittest.TestCase):
    def existing(self, box: Sandbox, mount: str, image: str = "instavm/coderunner:0.2.0", cpus: int = 4):
        box.existing(None, **{"app/uploads/work/main/out.txt": "x"})
        (box.state / "settings").write_text(
            f"nanocpus={cpus}000000000\nmemory=2147483648\nnetwork=bridge\n"
            f"image={image}\nenv=PATH=/usr/bin\nenv=CODERUNNER_PROFILE=lite\n"
            f"mount={box.crhome}/assets/skills/user:/app/uploads/skills/user:rw\n"
            "mount=/var/lib/docker/volumes/coderunner-data/_data:/data:rw\n"
            f"mount={mount}\n")

    def test_a_mount_asked_read_only_is_not_left_writable(self):
        box = Sandbox()
        source = os.path.realpath(tempfile.mkdtemp())
        self.existing(box, f"{source}:/workspace/proj:rw")
        (box.vm / "data/workspace").mkdir(parents=True)         # on the data volume, which outlives the container
        (box.vm / "data/workspace/kept.txt").write_text("kept")
        (box.vm / "workspace").symlink_to(box.vm / "data/workspace")
        done = box.run("install_sandbox_linux", "--mount", f"{source}:/workspace/proj:ro", "--replace-sandbox")
        out = done.stdout + done.stderr
        runs = [c for c in box.calls() if c.startswith("run ")]
        self.assertEqual(done.returncode, 0, out)
        self.assertEqual(len(runs), 1, box.calls())
        self.assertIn(f"--volume {source}:/workspace/proj:ro", runs[0])
        self.assertIn(f"mounts {source}:/workspace/proj:rw, asked {source}:/workspace/proj:ro", out)
        self.assertLess(box.index("exec"), box.index("rm"))
        [copy] = box.copies()
        with tarfile.open(copy) as kept:
            names = {name.rstrip("/") for name in kept.getnames()}
        self.assertIn("app/uploads/work/main/out.txt", names)
        self.assertFalse({n for n in names if n.startswith(("workspace", "data"))}, names)

    def test_without_agreement_a_read_only_mount_is_reported_as_not_applied(self):
        box = Sandbox()
        source = os.path.realpath(tempfile.mkdtemp())
        self.existing(box, f"{source}:/workspace/proj:rw")
        done = box.run("install_sandbox_linux", "--mount", f"{source}:/workspace/proj:ro")
        out = done.stdout + done.stderr
        self.assertEqual(done.returncode, 1, out)
        self.assertEqual(box.touched(), [])
        self.assertEqual(box.copies(), [])
        self.assertIn(f"mounts {source}:/workspace/proj:rw, asked {source}:/workspace/proj:ro", out)
        self.assertIn("Nothing was changed. To go ahead, run ./install.sh again with the same options and "
                      "--replace-sandbox.", out)
        self.assertNotIn("Sandbox ready", out)

    def test_settings_not_given_again_are_kept(self):
        box = Sandbox()
        source = os.path.realpath(tempfile.mkdtemp())
        self.existing(box, f"{source}:/workspace/proj:rw", cpus=6)
        done = box.run("install_sandbox_linux")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(box.touched(), ["start coderunner"])
        done = box.run("install_sandbox_linux", "--memory", "4g", "--replace-sandbox")
        out = done.stdout + done.stderr
        self.assertEqual(done.returncode, 0, out)
        self.assertIn("its settings differ (memory 2g, asked 4g)", out)
        [run] = [c for c in box.calls() if c.startswith("run ")]
        for part in ("--cpus 6", "--memory 4g", f"--volume {source}:/workspace/proj:rw", "CODERUNNER_PROFILE=lite"):
            self.assertIn(part, run)

    def test_the_same_settings_resume_the_container(self):
        box = Sandbox()
        source = os.path.realpath(tempfile.mkdtemp())
        self.existing(box, f"{source}:/workspace/proj:ro")
        done = box.run("install_sandbox_linux", "--mount", f"{source}:/workspace/proj")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("start coderunner", box.calls())
        self.assertFalse([c for c in box.calls() if c.startswith(("exec", "rm", "run"))], box.calls())

    def test_another_image_asked_by_name_replaces_it(self):
        box = Sandbox()
        source = os.path.realpath(tempfile.mkdtemp())
        self.existing(box, f"{source}:/workspace/proj:ro")
        done = box.run("install_sandbox_linux", "--mount", f"{source}:/workspace/proj", "--image", "mine:1", "--replace-sandbox")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("image instavm/coderunner:0.2.0, asked mine:1", done.stdout)
        self.assertTrue([c for c in box.calls() if c.startswith("run ") and c.endswith(" mine:1")], box.calls())


if __name__ == "__main__":
    unittest.main()
