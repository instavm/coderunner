import base64
import contextlib
import importlib.util
import io
import os
import pathlib
import shutil
import tempfile
import tracemalloc
import types
import unittest
from unittest import mock

import httpx
import shell_session

from coderunner.agent import RunContext, build_registry
from coderunner.agent.loop import _call_failed, _tool_preview
from coderunner.agent.tools import file_tools, sandbox_tools
from coderunner.browser.broker import BrowserBroker
from coderunner.browser.errors import BrowserError
from coderunner.sandbox import files as sandbox_files
from coderunner.server.gateway import admin_app
from fakes import Svc

ADMIN = "admin-token-0123456789abcdefghijklmnopq"


class Kernel:
    """The sandbox's code kernel, run here: the script the tools send is executed as the kernel would."""

    def __init__(self, shell_cwd="/workspace/game"):
        self.sessions, self.codes, self.shell_cwd = [], [], shell_cwd

    async def start_session(self, session):
        self.sessions.append(session)

    async def execute(self, code, session_id=None):
        self.codes.append((session_id, code))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(code, {})
        return {"stdout": out.getvalue(), "stderr": ""}

    async def shell(self, command, session, timeout, background):
        return {"output": "built", "exit_code": 0, "cwd": self.shell_cwd}


def tools(svc) -> dict:
    return {tool.name: tool for tool in sandbox_tools(svc)}


def context():
    ctx = RunContext(conversation="app:code")
    ctx.seen = []
    ctx.events = ctx.seen.append
    return ctx


class EditToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_shell_outcomes_use_the_real_status_and_keep_the_end_of_long_runs(self):
        registry = build_registry(self.svc)
        for code, timed_out, failed in [(0, False, False), (7, False, True), (0, True, True)]:
            self.svc.sandbox.shell = mock.AsyncMock(return_value={
                "output": "Error: printed example\n" + "x" * 800 + "\nFinal assertion", "exit_code": code,
                "cwd": "/tmp", "timed_out": timed_out})
            result = await registry.invoke("run_shell", {"command": "make test"}, context())
            self.assertEqual(_call_failed("run_shell", result), failed, result)
            preview = _tool_preview("run_shell", result)
            self.assertLessEqual(len(preview), 300)
            self.assertIn("Final assertion", preview)
            self.assertIn(f"exit code {code}", preview)
        self.assertTrue(_call_failed("shell_job", 'Job j1 (finished, exit code 7): build'))
        self.assertFalse(_call_failed("shell_job", 'Job j1 (running): build'))

    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.dir)
        self.svc = Svc()
        self.svc.sandbox = Kernel()
        self.svc.policy.check = mock.AsyncMock(return_value=True)
        self.tools = tools(self.svc)

    async def test_a_written_file_is_made_with_its_folders_and_shown_to_the_app(self):
        ctx = context()
        path = self.dir / "doom" / "index.html"
        said = await self.tools["write_file"].handler({"path": str(path), "content": "<canvas></canvas>\n<p>hi</p>\n"}, ctx)
        self.assertEqual(path.read_text(), "<canvas></canvas>\n<p>hi</p>\n")
        self.assertEqual(said, f"Created {path} (2 lines).")
        self.assertEqual(ctx.seen, [{"type": "file", "path": str(path), "body": "<canvas></canvas>\n<p>hi</p>\n",
                                     "lines": 2, "cut": False, "op": "created"}])
        self.assertEqual(self.svc.sandbox.sessions, [sandbox_files.SESSION])
        said = await self.tools["write_file"].handler({"path": str(path), "content": "x"}, ctx)
        self.assertEqual(said, f"Wrote {path} (1 lines).")
        self.assertEqual(ctx.seen[-1]["op"], "written")

    async def test_an_edit_replaces_text_found_once_and_shows_the_lines_around_it(self):
        ctx = context()
        path = self.dir / "game.js"
        path.write_text("const speed = 1;\nconst fov = 60;\nloop();\n")
        said = await self.tools["edit_file"].handler(
            {"path": str(path), "old": "const fov = 60;", "new": "const fov = 75;\nconst depth = 16;"}, ctx)
        self.assertEqual(path.read_text(), "const speed = 1;\nconst fov = 75;\nconst depth = 16;\nloop();\n")
        self.assertIn(f"Edited {path} at line 2; it has 4 lines now:", said)
        self.assertIn("    3  const depth = 16;", said)
        self.assertEqual({k: ctx.seen[-1][k] for k in ("type", "op", "line", "until")},
                         {"type": "file", "op": "edited", "line": 2, "until": 3})

    async def test_an_edit_that_is_not_there_or_not_unique_changes_nothing_and_says_how_to_fix_it(self):
        ctx = context()
        path = self.dir / "a.py"
        path.write_text("x = 1\nx = 1\n")
        missing = await self.tools["edit_file"].handler({"path": str(path), "old": "y = 2", "new": "y = 3"}, ctx)
        self.assertIn("is not in", missing)
        twice = await self.tools["edit_file"].handler({"path": str(path), "old": "x = 1", "new": "x = 2"}, ctx)
        self.assertIn("2 times", twice)
        self.assertEqual(path.read_text(), "x = 1\nx = 1\n")
        every = await self.tools["edit_file"].handler({"path": str(path), "old": "x = 1", "new": "x = 2", "all": True}, ctx)
        self.assertIn("(2 places)", every)
        self.assertEqual(path.read_text(), "x = 2\nx = 2\n")
        self.assertIn("does not exist", await self.tools["edit_file"].handler(
            {"path": str(self.dir / "gone.py"), "old": "a", "new": "b"}, ctx))
        self.assertEqual([e["op"] for e in ctx.seen], ["edited"])

    async def test_a_relative_path_starts_in_the_shell_s_directory(self):
        self.assertEqual(sandbox_files.resolve("src/app.js", "/workspace/game"), "/workspace/game/src/app.js")
        self.assertEqual(sandbox_files.resolve("../x", "/workspace/game"), "/workspace/x")
        self.assertEqual(sandbox_files.resolve("x.txt"), "/workspace/x.txt")
        self.assertEqual(sandbox_files.resolve("/app/uploads/outputs/a.pdf", "/workspace"), "/app/uploads/outputs/a.pdf")

    async def test_a_first_relative_write_lands_where_a_new_shell_runs(self):
        # No command has said where the shell is yet: write_file("app.py") and a new shell's "cat app.py" agree.
        self.assertEqual(sandbox_files.WORKSPACE, shell_session.WORKSPACE)
        env = {k: v for k, v in os.environ.items() if k != "CODERUNNER_SHELL_HOME"}
        with mock.patch.object(sandbox_files, "WORKSPACE", str(self.dir)), \
                mock.patch.object(shell_session, "WORKSPACE", str(self.dir)), \
                mock.patch.dict(os.environ, env, clear=True):
            said = await self.tools["write_file"].handler({"path": "app.py", "content": "print('ran')\n"}, context())
            shells = shell_session.Shells(jobs=str(self.dir / "jobs"))
            self.addAsyncCleanup(shells.reset, "s")
            result = await shells.run("s", "cat app.py")
        self.assertEqual(said, f"Created {self.dir / 'app.py'} (1 lines).")
        self.assertEqual((result.output.strip(), result.cwd), ("print('ran')", str(self.dir)))

    async def test_files_are_not_written_without_approval(self):
        self.svc.policy.check = mock.AsyncMock(return_value=False)
        path = self.dir / "no.txt"
        said = await self.tools["write_file"].handler({"path": str(path), "content": "x"}, context())
        self.assertIn("did not approve", said)
        self.assertFalse(path.exists())
        self.assertEqual(self.svc.sandbox.codes, [])

    async def test_text_with_quotes_and_non_latin_characters_arrives_as_written(self):
        path = self.dir / "q.txt"
        text = 'He said "hi" \\n \'\'\' """ \x00 नमस्ते 😀\n'
        said = await self.tools["write_file"].handler({"path": str(path), "content": text}, context())
        self.assertEqual(said, f"Created {path} (1 lines).")
        self.assertEqual(path.read_text(encoding="utf-8"), text)

    async def test_a_large_file_is_shown_cut_and_says_so(self):
        ctx = context()
        path = self.dir / "big.txt"
        await self.tools["write_file"].handler({"path": str(path), "content": "a" * (sandbox_files.SHOWN + 10)}, ctx)
        self.assertEqual(len(ctx.seen[-1]["body"]), sandbox_files.SHOWN)
        self.assertTrue(ctx.seen[-1]["cut"])

    async def test_a_large_file_is_read_in_pieces_and_only_its_preview_is_kept(self):
        path = self.dir / "huge.log"
        line = "a" + "é" * 99 + "\n"                   # an odd number of bytes, so pieces split a character
        with path.open("w", encoding="utf-8") as f:
            for _ in range(200):
                f.write(line * 1000)                   # 200,000 lines, 20,200,000 characters, about 40 MB
        tracemalloc.start()
        try:
            found = await sandbox_files.run(Kernel(), "read", path=str(path), shown=sandbox_files.READ_MOST)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 16_000_000)               # the whole file would take 40 MB, its text more
        self.assertEqual((found["lines"], found["size"], found["cut"]), (200_000, 20_200_000, True))
        self.assertEqual(found["body"], (line * 4000)[:sandbox_files.READ_MOST])
        self.assertNotIn("\ufffd", found["body"])

    async def test_a_binary_file_is_found_from_its_start_without_reading_it_all(self):
        path = self.dir / "blob.bin"
        path.write_bytes(b"\x7fELF\x00\x01" + b"x" * 5_000_000)
        with mock.patch.object(pathlib.Path, "read_bytes", side_effect=AssertionError("read whole")):
            found = await sandbox_files.run(Kernel(), "read", path=str(path), shown=sandbox_files.READ_MOST)
        self.assertEqual(found, {"error": "binary", "size": 5_000_006})
        empty = self.dir / "empty.txt"
        empty.write_bytes(b"")
        self.assertEqual(await sandbox_files.run(Kernel(), "read", path=str(empty), shown=10),
                         {"lines": 0, "size": 0, "body": "", "cut": False})

    async def test_files_a_command_made_in_the_workspace_are_named_to_the_app_and_not_to_the_model(self):
        workspace = self.dir / "workspace"
        (workspace / "node_modules" / "x").mkdir(parents=True)
        (workspace / "node_modules" / "x" / "index.js").write_text("")
        (workspace / "dist").mkdir()
        (workspace / "dist" / "bundle.js").write_text("ok")
        old = workspace / "old.txt"
        old.write_text("")
        os.utime(old, (1, 1))
        self.svc.sandbox.shell_cwd = "/workspace/game"
        ctx = context()
        with mock.patch.object(sandbox_files, "WORKSPACE", str(workspace)):
            said = await self.tools["run_shell"].handler({"command": "npm run build"}, ctx)
        self.assertNotIn("bundle.js", said)
        self.assertEqual(ctx.seen, [{"type": "files_changed", "paths": [str(workspace / "dist" / "bundle.js")],
                                     "more": 0}])

    async def test_a_command_outside_the_workspace_is_not_followed_by_a_look_for_files(self):
        self.svc.sandbox.shell_cwd = "/root"
        ctx = context()
        await self.tools["run_shell"].handler({"command": "date"}, ctx)
        self.assertEqual(self.svc.sandbox.codes, [])
        self.assertEqual(ctx.seen, [])

    async def test_a_file_a_heredoc_wrote_is_shown_whole_and_one_it_only_made_is_named(self):
        # Small models write code with cat > file <<'EOF' whatever the prompt says: the owner sees it as with write_file.
        workspace = self.dir / "workspace"
        workspace.mkdir()
        (workspace / "app.py").write_text("print('hi')\n")
        (workspace / "out.csv").write_text("a,b\n")
        self.svc.sandbox.shell_cwd = "/data/workspace"          # where a new shell says it is
        ctx = context()
        command = f"cat > {workspace}/app.py <<'EOF'\nprint('hi')\nEOF\npython3 app.py > out.csv"
        with mock.patch.object(sandbox_files, "WORKSPACE", str(workspace)):
            said = await self.tools["run_shell"].handler({"command": command}, ctx)
        self.assertNotIn("print('hi')", said)
        self.assertEqual(ctx.seen[0], {"type": "files_changed", "more": 0,
                                       "paths": [str(workspace / "app.py"), str(workspace / "out.csv")]})
        shown = [e for e in ctx.seen if e["type"] == "file"]
        self.assertEqual([(e["path"], e["body"], e["op"]) for e in shown], [(str(workspace / "app.py"), "print('hi')\n", "written")])

    async def test_a_command_that_writes_nothing_of_its_own_only_names_its_files(self):
        workspace = self.dir / "workspace"
        workspace.mkdir()
        (workspace / "bundle.js").write_text("ok")
        self.svc.sandbox.shell_cwd = "/data/workspace/app"
        ctx = context()
        with mock.patch.object(sandbox_files, "WORKSPACE", str(workspace)):
            await self.tools["run_shell"].handler({"command": "npm run build > build.log 2>&1"}, ctx)
        self.assertEqual([e["type"] for e in ctx.seen], ["files_changed"])

    async def test_a_command_writing_into_the_workspace_from_elsewhere_is_looked_at(self):
        workspace = self.dir / "workspace"
        workspace.mkdir()
        (workspace / "index.html").write_text("<p>hi</p>\n")
        self.svc.sandbox.shell_cwd = "/root"
        ctx = context()
        with mock.patch.object(sandbox_files, "WORKSPACE", str(workspace)):
            await self.tools["run_shell"].handler({"command": f"echo '<p>hi</p>' > {workspace}/index.html"}, ctx)
        self.assertEqual([e["type"] for e in ctx.seen], ["files_changed", "file"])

    async def test_a_page_written_into_the_outputs_folder_is_shown_whole(self):
        # The prompt sends files the owner opens to the outputs folder, so a page is often written there.
        workspace, outputs = self.dir / "workspace", self.dir / "outputs"
        workspace.mkdir()
        outputs.mkdir()
        (outputs / "tip.html").write_text("<p>tip</p>\n")
        self.svc.sandbox.shell_cwd = "/data/workspace"
        ctx = context()
        with mock.patch.object(sandbox_files, "WORKSPACE", str(workspace)), \
                mock.patch.object(sandbox_files, "OUTPUTS", str(outputs)):
            command = f"cat > {sandbox_files.OUTPUTS}/tip.html << 'EOF'\n<p>tip</p>\nEOF"
            await self.tools["run_shell"].handler({"command": command}, ctx)
        shown = [e for e in ctx.seen if e["type"] == "file"]
        self.assertEqual([(e["path"], e["op"]) for e in shown], [(str(outputs / "tip.html"), "written")])

    async def test_the_outputs_folder_is_not_looked_at_for_a_command_that_does_not_name_it(self):
        workspace, outputs = self.dir / "workspace", self.dir / "outputs"
        workspace.mkdir()
        outputs.mkdir()
        (outputs / "old.png").write_text("x")
        self.svc.sandbox.shell_cwd = "/data/workspace"
        ctx = context()
        with mock.patch.object(sandbox_files, "WORKSPACE", str(workspace)), \
                mock.patch.object(sandbox_files, "OUTPUTS", str(outputs)):
            await self.tools["run_shell"].handler({"command": "ls"}, ctx)
        self.assertEqual([e for e in ctx.seen if e["type"] == "files_changed"], [])

    def test_the_files_a_command_writes_text_of_its_own_into(self):
        # Paths from the directory the command is in as it writes them; None where that cannot be told.
        cases = {
            "mkdir -p site && cat > site/a.html << 'EOF'\n<p>\nEOF": ["/data/workspace/site/a.html"],
            "cat <<'EOF' > /workspace/b.py\nx = 1\nEOF\ncat > c.js <<EOF\nlet y\nEOF":
                ["/workspace/b.py", "/data/workspace/c.js"],
            "tee d.py <<EOF\nx\nEOF": ["/data/workspace/d.py"],
            "echo hi > f.txt && printf 'x\\n' >> notes.md": ["/data/workspace/f.txt", "/data/workspace/notes.md"],
            "sed -i 's/a/b/' /workspace/g.py": ["/workspace/g.py"],
            "python3 - <<'EOF'\np = '/data/workspace/stats.py'\nopen(p, 'w').write(src)\nEOF": ["/data/workspace/stats.py"],
            "echo ok > 'main.py'": ["/data/workspace/main.py"],
            'echo ok > "two words.py"': ["/data/workspace/two words.py"],
            "cd src && echo ok > my\\ app.py": ["/data/workspace/src/my app.py"],
            "cd /tmp/x && cat > ../y.js <<'EOF'\nx\nEOF\ncd /workspace && echo 1 > z.py": ["/tmp/y.js", "/workspace/z.py"],
            "printf 'a\nb' > two_lines.txt": ["/data/workspace/two_lines.txt"],
            # Python that reads one file and writes another: only the one it opens to write.
            "python3 - <<'EOF'\nsrc = open('in.txt').read()\nopen('out.py', 'w').write(src)\nEOF": ["/data/workspace/out.py"],
            "python3 - <<'EOF'\nsrc = open('in.txt').read()\nf = 'out.py'\nopen(f, 'w').write(src)\nEOF": [],
            "python3 app.py > out.csv": [],
            "nohup python3 -m http.server 8765 > /tmp/log 2>&1 &": [],
            "cat f.txt | grep x; echo $? > /dev/null": [],
            "python3 - <<'EOF'\nprint(open('a.txt').read())\nEOF": [],
            "curl -s localhost:5000/todos": [],
            "echo x > $OUT/a.py": [],
            "cd ~ && echo x > a.py": [],
            "(cd src && echo x > a.py)": None,
            "echo 'open > x": None,
        }
        for command, paths in cases.items():
            self.assertEqual(sandbox_files.written_paths(command, "/data/workspace"), paths, command)
        self.assertEqual(sandbox_files.written_paths("echo ok > a.py"), [sandbox_files.WORKSPACE + "/a.py"])

    def test_a_path_is_kept_as_written_and_only_made_absolute(self):
        # /data/workspace is another folder than /workspace when the host's is mounted there: only the sandbox can say
        # they are one, so a path is not renamed here.
        self.assertEqual(sandbox_files.resolve("app.py", "/data/workspace"), "/data/workspace/app.py")
        self.assertEqual(sandbox_files.resolve("/data/workspace/game/../x.js"), "/data/workspace/x.js")
        self.assertTrue(sandbox_files.in_workspace("/data/workspace"))
        self.assertFalse(sandbox_files.in_workspace("/data/workspaces"))

    async def test_the_tools_are_offered_with_the_sandbox(self):
        registry = build_registry(self.svc)
        self.assertTrue(registry.tools["write_file"].sandbox_output)
        self.assertTrue(registry.tools["edit_file"].sandbox_output)


class Events(list):
    """A task's event sink: slot is which of the tasks running side by side it is (its own shell session)."""

    def __init__(self, slot=0):
        super().__init__()
        self.slot = slot

    def __call__(self, event):
        self.append(event)


def slotted(slot):
    ctx = RunContext(conversation="app:code")
    ctx.seen = ctx.events = Events(slot)
    return ctx


class FileIdentityTests(unittest.IsolatedAsyncioTestCase):
    """/workspace and /data/workspace: one folder by two names when /workspace links there, two folders when the
    host's is mounted at or under /workspace (entrypoint.sh). A file is written, edited and read back where its path
    says; tabs share a name only for one folder."""

    def setUp(self):
        base = pathlib.Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, base, True)
        self.base, self.data = base, base / "data" / "workspace"
        self.data.mkdir(parents=True)
        self.svc = Svc()
        self.svc.sandbox = Kernel()
        self.svc.policy.check = mock.AsyncMock(return_value=True)
        self.tools = tools(self.svc)

    async def shell(self, cwd, ctx, command="true"):
        self.svc.sandbox.shell_cwd = str(cwd)
        await self.tools["run_shell"].handler({"command": command}, ctx)

    async def reopened(self, path):
        svc = self.svc
        svc.registry = build_registry(svc)
        app = admin_app(svc, types.SimpleNamespace(svc=svc))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8224") as c:
            got = await c.get("/api/sandbox/file", params={"path": str(path)},
                              headers={"Authorization": "Bearer " + ADMIN})
        return got.json()

    async def test_with_a_host_folder_at_the_workspace_a_write_lands_in_the_folder_its_path_names(self):
        workspace = self.base / "workspace"           # the host's folder, mounted: not a link to the data volume
        workspace.mkdir()
        (workspace / "app.py").write_text("host\n")
        (self.data / "app.py").write_text("existing\n")
        ctx = context()
        with _patched(workspace, self.data):
            await self.shell(self.data, ctx)
            said = await self.tools["write_file"].handler({"path": "app.py", "content": "new\n"}, ctx)
            await self.tools["edit_file"].handler({"path": str(self.data / "app.py"), "old": "new", "new": "newer"}, ctx)
            got = await self.reopened(self.data / "app.py")
        self.assertEqual(said, f"Wrote {self.data / 'app.py'} (1 lines).")
        self.assertEqual(((workspace / "app.py").read_text(), (self.data / "app.py").read_text()), ("host\n", "newer\n"))
        files = [e for e in ctx.seen if e["type"] == "file"]
        self.assertEqual([(e["path"], "name" in e) for e in files], [(str(self.data / "app.py"), False)] * 2)
        self.assertEqual(got["body"], "newer\n")

    async def test_with_a_host_folder_under_the_workspace_each_copy_stays_apart(self):
        workspace = self.base / "workspace"
        (workspace / "project").mkdir(parents=True)  # the host's folder, mounted at /workspace/project
        (self.data / "project").mkdir()
        (workspace / "project" / "app.py").write_text("host = 1\n")
        (self.data / "project" / "app.py").write_text("left = 1\n")
        ctx = context()
        with _patched(workspace, self.data):
            await self.shell(workspace / "project", ctx)
            await self.tools["edit_file"].handler({"path": "app.py", "old": "host = 1", "new": "host = 2"}, ctx)
            await self.tools["write_file"].handler({"path": str(self.data / "project" / "app.py"), "content": "x\n"}, ctx)
            host, left = (await self.reopened(workspace / "project" / "app.py"),
                          await self.reopened(self.data / "project" / "app.py"))
        self.assertEqual(((workspace / "project" / "app.py").read_text(), (self.data / "project" / "app.py").read_text()),
                         ("host = 2\n", "x\n"))
        self.assertEqual((host["body"], left["body"]), ("host = 2\n", "x\n"))
        files = [e for e in ctx.seen if e["type"] == "file"]
        self.assertEqual([e.get("name", e["path"]) for e in files],
                         [str(workspace / "project" / "app.py"), str(self.data / "project" / "app.py")])

    async def test_where_the_workspace_links_to_the_data_volume_a_file_has_one_tab(self):
        workspace = self.base / "workspace"
        workspace.symlink_to(self.data, target_is_directory=True)
        ctx = context()
        with _patched(workspace, self.data):
            await self.shell(self.data, ctx)          # a new shell says it is in /data/workspace
            await self.tools["write_file"].handler({"path": "app.py", "content": "a = 1\n"}, ctx)
            await self.tools["edit_file"].handler({"path": "app.py", "old": "a = 1", "new": "a = 2"}, ctx)
            await self.shell(self.data, ctx, f"echo 'b = 1' >> {self.data}/app.py")
            got = await self.reopened(self.data / "app.py")
        files = [e for e in ctx.seen if e["type"] == "file"]
        changed = [e for e in ctx.seen if e["type"] == "files_changed"]
        tab = str(workspace / "app.py")
        self.assertEqual({e["path"] for e in files}, {str(self.data / "app.py")})     # read and written where it is
        self.assertEqual({e["name"] for e in files}, {tab})                           # shown by the workspace's name
        self.assertEqual([dict(zip(e["paths"], e.get("names", e["paths"]), strict=True)) for e in changed],
                         [{str(self.data / "app.py"): tab}])
        self.assertEqual(got["body"], "a = 2\n")

    async def test_a_relative_path_follows_the_directory_of_the_task_s_own_shell(self):
        workspace = self.base / "workspace"
        workspace.mkdir()
        one, two = slotted(0), slotted(1)
        with _patched(workspace, self.data):
            await self.shell(workspace, one)
            await self.shell(self.data, two)
            await self.tools["write_file"].handler({"path": "app.py", "content": "one\n"}, one)
            await self.tools["write_file"].handler({"path": "app.py", "content": "two\n"}, two)
        self.assertEqual(((workspace / "app.py").read_text(), (self.data / "app.py").read_text()), ("one\n", "two\n"))
        self.assertEqual([e["path"] for e in one.seen if e["type"] == "file"], [str(workspace / "app.py")])
        self.assertEqual([e["path"] for e in two.seen if e["type"] == "file"], [str(self.data / "app.py")])


@contextlib.contextmanager
def _patched(workspace, data):
    with mock.patch.object(sandbox_files, "WORKSPACE", str(workspace)), \
            mock.patch.object(sandbox_files, "WORKSPACE_REAL", (str(data),)):
        yield


def bounded(test, run, fifo, seconds=5):
    """Run a coroutine function on a thread and fail if it is still waiting after a few seconds; a reader stuck on
    the pipe is let go (a writer opens and closes it) so the test run ends."""
    import threading
    out = {}

    def go():
        import asyncio
        try:
            out["value"] = asyncio.run(run())
        except BaseException as exc:      # handed to the test
            out["error"] = exc

    thread = threading.Thread(target=go, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        for _ in range(50):
            with contextlib.suppress(OSError):
                os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
            with contextlib.suppress(OSError):
                os.close(os.open(fifo, os.O_RDONLY | os.O_NONBLOCK))
            thread.join(0.1)
            if not thread.is_alive():
                break
        test.fail("waited on a named pipe")
    if "error" in out:
        raise out["error"]
    return out.get("value")


class ShellPreviewTests(unittest.IsolatedAsyncioTestCase):
    """Which files a command wrote are sent whole to the Code tab, and which are only named."""

    def setUp(self):
        self.workspace = pathlib.Path(tempfile.mkdtemp()).resolve() / "workspace"
        self.workspace.mkdir()
        self.addCleanup(shutil.rmtree, self.workspace.parent, True)
        self.svc = Svc()
        self.svc.sandbox = Kernel(shell_cwd=str(self.workspace))
        self.svc.policy.check = mock.AsyncMock(return_value=True)
        self.tools = tools(self.svc)

    async def run_shell(self, command):
        # The command starts where a new shell does (WORKSPACE, here a stand-in); the shell then says it is in the
        # workspace, so the files it changed are looked for.
        ctx = context()
        self.svc.sandbox.shell_cwd = "/workspace"
        with mock.patch.object(sandbox_files, "WORKSPACE", str(self.workspace)):
            await self.tools["run_shell"].handler({"command": command}, ctx)
        changed = [e for e in ctx.seen if e["type"] == "files_changed"]
        return (changed[0]["paths"] if changed else []), [e["path"] for e in ctx.seen if e["type"] == "file"]

    def test_a_named_pipe_is_never_listed_or_opened_and_a_file_beside_it_is(self):
        fifo, plain = self.workspace / "pipe.txt", self.workspace / "plain.txt"
        os.mkfifo(fifo, 0o600)
        plain.write_text("ok\n")

        async def everything():
            ctx = context()
            command = f"echo hi > {fifo}; echo ok > {plain}"
            with mock.patch.object(sandbox_files, "WORKSPACE", str(self.workspace)):
                await self.tools["run_shell"].handler({"command": command}, ctx)
                read = await sandbox_files.run(Kernel(), "read", path=str(fifo), shown=10)
                edit = await self.tools["edit_file"].handler({"path": str(fifo), "old": "a", "new": "b"}, ctx)
                write = await self.tools["write_file"].handler({"path": str(fifo), "content": "x"}, ctx)
            return ctx.seen, read, edit, write

        seen, read, edit, write = bounded(self, everything, fifo)
        self.assertEqual(seen[0], {"type": "files_changed", "paths": [str(plain)], "more": 0})
        self.assertEqual([(e["type"], e.get("path")) for e in seen[1:]], [("file", str(plain))])
        self.assertEqual(read, {"error": "special"})
        self.assertIn("not a regular file", edit)
        self.assertIn("not a regular file", write)

    async def test_a_quoted_destination_is_shown(self):
        (self.workspace / "main.py").write_text("ok\n")
        self.assertEqual(await self.run_shell("echo ok > 'main.py'"),
                         ([str(self.workspace / "main.py")], [str(self.workspace / "main.py")]))

    async def test_the_file_written_is_shown_and_not_copies_with_its_name(self):
        for folder in ("a", "b", "c", "src"):
            (self.workspace / folder).mkdir()
            (self.workspace / folder / "index.js").write_text(f"// {folder}\n")
        (self.workspace / "my app.py").write_text("x\n")
        paths, shown = await self.run_shell("cp index.js a/ && cp index.js b/ && cp index.js c/\n"
                                            "cd src && cat > index.js <<'EOF'\n// src\nEOF\ncd .. && echo x > my\\ app.py")
        self.assertEqual(shown, [str(self.workspace / "src" / "index.js"), str(self.workspace / "my app.py")])
        self.assertEqual(len(paths), 5)

    async def test_a_written_file_comes_before_many_other_outputs(self):
        (self.workspace / "out").mkdir()
        for n in range(sandbox_files.CHANGED_MOST):
            (self.workspace / "out" / f"{n:02}.txt").write_text("x")
        (self.workspace / "z.py").write_text("print('z')\n")
        paths, shown = await self.run_shell("python3 make.py\ncat > z.py <<'EOF'\nprint('z')\nEOF")
        self.assertEqual(shown, [str(self.workspace / "z.py")])
        self.assertEqual(paths[0], str(self.workspace / "z.py"))
        self.assertEqual(len(paths), sandbox_files.CHANGED_MOST)

    async def test_where_the_file_written_cannot_be_told_the_changed_files_are_only_named(self):
        (self.workspace / "src").mkdir()
        (self.workspace / "src" / "a.py").write_text("x\n")
        (self.workspace / "a.py").write_text("old\n")
        paths, shown = await self.run_shell("(cd src && cat > a.py <<'EOF'\nx\nEOF\n)")
        self.assertEqual((sorted(paths), shown), (sorted([str(self.workspace / "a.py"), str(self.workspace / "src" / "a.py")]), []))


# The sandbox's image script uses Pillow; the sandbox image has it, the host test environment may not.
@unittest.skipUnless(importlib.util.find_spec("PIL"), "needs Pillow, as the sandbox has")
class OwnPictureTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from PIL import Image
        self.dir = pathlib.Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.dir)
        Image.new("RGB", (3200, 1600), (200, 30, 30)).save(self.dir / "shot.png")
        self.svc = Svc()
        self.svc.vision = True
        self.svc.sandbox = Kernel()
        self.svc.files = types.SimpleNamespace(folders=types.SimpleNamespace(inside=lambda path: False), sources=None)
        self.view = {tool.name: tool for tool in file_tools(self.svc)}["file_view"]

    async def test_a_screenshot_the_assistant_took_in_its_workspace_is_looked_at_in_the_sandbox(self):
        from PIL import Image
        ctx = context()
        ctx.images = []
        with mock.patch("coderunner.agent.tools.SANDBOX_ROOTS", ("/workspace/", str(self.dir) + "/")):
            said = await self.view.handler({"path": str(self.dir / "shot.png")}, ctx)
        self.assertEqual(said, "shot.png is attached to the next message.")
        kind, data = ctx.images[0]
        self.assertEqual(kind, "image/jpeg")
        self.assertEqual(Image.open(io.BytesIO(base64.b64decode(data))).size, (1600, 800))

    async def test_a_missing_picture_says_so(self):
        ctx = context()
        ctx.images = []
        said = await self.view.handler({"path": "/workspace/none/shot.png"}, ctx)
        self.assertEqual(said, "Error: /workspace/none/shot.png does not exist.")
        self.assertEqual(ctx.images, [])


class OwnServerTests(unittest.IsolatedAsyncioTestCase):
    def broker(self, mode):
        svc = Svc({"browser": {"mode": mode}})
        return BrowserBroker(svc.config, svc.policy, svc.audit)

    async def test_on_the_sandbox_s_desktop_the_assistant_may_open_a_server_it_runs_there(self):
        broker = self.broker("computer")
        self.assertEqual(await broker._vet("http://127.0.0.1:8765/doom.html", chosen=True),
                         ("http://127.0.0.1:8765/doom.html", "127.0.0.1"))
        await broker._vet("http://localhost:5173/", chosen=True)
        # Only once the owner's rules allowed it may that tab's pages lead to other pages of that same origin.
        with self.assertRaises(BrowserError):
            await broker._vet("http://127.0.0.1:8765/level2.html", target="T1")
        broker._grant("T1", "http://127.0.0.1:8765/doom.html", "127.0.0.1")
        await broker._vet("http://127.0.0.1:8765/level2.html", target="T1")
        for url, tab in (("http://127.0.0.1:9000/", "T1"), ("https://127.0.0.1:8765/", "T1"),
                         ("http://localhost:8765/", "T1"), ("http://127.0.0.1:8765/level2.html", "T2"),
                         ("http://127.0.0.1:8765/level2.html", None)):
            with self.assertRaises(BrowserError, msg=(url, tab)):
                await broker._vet(url, target=tab)
        broker._forget_target("T1")
        with self.assertRaises(BrowserError):
            await broker._vet("http://127.0.0.1:8765/level2.html", target="T1")

    async def test_the_sandbox_s_own_services_and_other_networks_stay_closed(self):
        broker = self.broker("computer")
        for url in ("http://127.0.0.1:8222/", "http://127.0.0.1:8888/api", "http://localhost:3000/",
                    "http://127.0.0.1:8224/", "http://192.168.1.1/", "http://10.0.0.5:8765/"):
            with self.assertRaises(BrowserError, msg=url):
                await broker._vet(url, chosen=True)

    async def test_a_browser_on_the_owner_s_mac_never_opens_loopback(self):
        for mode in ("dedicated", "chrome"):
            broker = self.broker(mode)
            with self.assertRaises(BrowserError, msg=mode):
                await broker._vet("http://127.0.0.1:8765/", chosen=True)


class SandboxFileRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_code_tab_reads_a_file_from_the_sandbox_as_text(self):
        folder = pathlib.Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, folder)
        (folder / "main.py").write_text("print('hi')\n")
        (folder / "blob.bin").write_bytes(b"\x00\x01")
        svc = Svc()
        svc.registry = build_registry(svc)
        app = admin_app(svc, types.SimpleNamespace(svc=svc))
        admin = {"Authorization": "Bearer " + ADMIN}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8224") as c:
            get = lambda path, **kw: c.get("/api/sandbox/file", params={"path": str(path)}, **kw)  # noqa: E731
            self.assertEqual((await get(folder / "main.py", headers=admin)).status_code, 503)
            svc.sandbox = Kernel()
            self.assertEqual((await get(folder / "main.py", headers=admin)).json(),
                             {"path": str(folder / "main.py"), "body": "print('hi')\n", "lines": 1, "cut": False})
            self.assertEqual((await get(folder / "blob.bin", headers=admin)).json()["kind"], "binary")
            self.assertEqual((await get(folder / "none.py", headers=admin)).status_code, 404)
            self.assertEqual((await get("relative.py", headers=admin)).status_code, 400)
            self.assertEqual((await get(folder / "main.py")).status_code, 401)


if __name__ == "__main__":
    unittest.main()
