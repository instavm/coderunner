"""Files on the assistant's own computer (the sandbox VM), written, edited and read through its code kernel.

The assistant writes code with write_file and edit_file rather than shell heredocs, which small models break on
quoting; each change is also an event the app's Code tab shows as it happens. The app reads a file back the same way
to show one a command made. Everything runs in the sandbox: nothing here touches the owner's Mac.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import inspect
import json
import os
import posixpath
import re
import shlex

from .describe import describe

SESSION = "files"               # one kernel for file work, apart from the tasks' own (their variables stay theirs)
WORKSPACE = "/workspace"        # where a new shell starts (shell_session.WORKSPACE), so a relative path means one place
WORKSPACE_REAL = ("/data/workspace",)   # where /workspace leads, unless a host folder is mounted at or under it
OUTPUTS = "/app/uploads/outputs"  # where the prompt says to save what the owner opens: code is often written there
WRITTEN_SHOWN = 3               # files a command wrote text into that the Code tab gets whole, as for write_file
SHOWN = 64_000                  # characters of a file the app gets with a change (the event is kept with the thread)
READ_MOST = 400_000             # characters the Code tab reads of a file a command made
CHANGED_MOST = 40               # files a command made or changed that are named to the app
SKIP_DIRS = ("node_modules", ".git", "__pycache__", ".venv", "venv", ".cache", ".next")
IMAGE_SIDE = 1600
# Copies of the owner's files for code to work on (agent.tools files_copy), a folder per conversation, removed when
# the task that made them ends (server.daemon): every conversation's code runs in the same VM, so a copy left there
# could be read by a later task that never asked for the owner's files. A folder that could not be removed (the
# sandbox was down) stays listed in PENDING and is removed on a later try. Never in the outputs folder, which the
# owner opens and the Mac shares with the VM: an unlocked statement must not be left there.
COPIES = "/tmp/owner-files"
PENDING = "sandbox-copies.json"     # in the assistant folder: copy folders in the sandbox not yet removed
PUT_CHUNK = 4 << 20             # bytes of a file sent to the sandbox in one call

# Run in the kernel as one function, so nothing it names is left behind there.
# A file is opened without waiting and checked to be a regular file before it is read or written: a named pipe with
# no writer would hold the kernel, and the task's tool with it, for good.
# Each answer names the file as the Code tab shows it ("name"): /data/workspace/x is /workspace/x only where the two
# are one folder in this VM; with a host folder mounted at or under /workspace they are different files.
SCRIPT = r"""
def _coderunner_file(a):
    import base64, codecs, errno, io, json, os, pathlib, stat, time
    out = {}
    p = pathlib.Path(a.get("path") or "/")

    class NotRegular(Exception):
        pass

    def regular(path, flags):
        try:
            fd = os.open(path, flags | os.O_NONBLOCK, 0o600)
        except OSError as exc:
            if exc.errno == errno.ENXIO:        # a named pipe no one reads
                raise NotRegular() from None
            raise
        try:
            mode = os.fstat(fd).st_mode
            if stat.S_ISDIR(mode):
                raise IsADirectoryError()
            if not stat.S_ISREG(mode):
                raise NotRegular()
            os.set_blocking(fd, True)
        except BaseException:
            os.close(fd)
            raise
        return fd

    def read_text(path):
        with os.fdopen(regular(path, os.O_RDONLY), "rb") as f:
            return f.read().decode("utf-8")

    def write_text(path, text):
        fd = regular(path, os.O_WRONLY | os.O_CREAT)
        os.ftruncate(fd, 0)
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("utf-8"))

    def same(one, other):
        try:
            return os.path.samefile(one, other)
        except OSError:
            return False

    def named(path):
        for shown, other in a.get("aliases") or ():
            if (path == other or path.startswith(other + "/")) and same(shown, other):
                return shown + path[len(other):]
        return path

    try:
        if a["op"] == "write":
            out["created"] = not p.exists()
            p.parent.mkdir(parents=True, exist_ok=True)
            write_text(p, a["content"])
        elif a["op"] == "edit":
            text = read_text(p)
            count = text.count(a["old"])
            if count == 0:
                return {"error": "not_found"}
            if count > 1 and not a.get("all"):
                return {"error": "many", "count": count}
            out["line"] = text[:text.index(a["old"])].count("\n") + 1
            out["count"] = count if a.get("all") else 1
            text = text.replace(a["old"], a["new"]) if a.get("all") else text.replace(a["old"], a["new"], 1)
            write_text(p, text)
        elif a["op"] == "changed":
            # Files changed since the command began: regular files only. The files the command wrote text into
            # (first) are looked at by name before the walk, so many other outputs cannot push them past the limits.
            now, found, seen, tops, real = time.time(), [], 0, [], set()

            def changed(path):
                try:
                    st = os.stat(path)
                except OSError:
                    return False
                return stat.S_ISREG(st.st_mode) and st.st_mtime > a["since"]

            for top in a["roots"]:
                key = os.path.realpath(top)
                if key not in real and os.path.isdir(top):
                    real.add(key)
                    tops.append((top, key))
            inside = lambda path: any(path == key or path.startswith(key.rstrip("/") + "/") for _, key in tops)
            first, taken = [], set()
            for path in a.get("first") or ():
                key = os.path.realpath(path)
                if key not in taken and inside(key) and changed(path):
                    taken.add(key)
                    first.append(path)
            for top, _ in tops:
                for root, dirs, files in os.walk(top):
                    dirs[:] = [d for d in dirs if d not in a["skip"]]
                    for name in files:
                        seen += 1
                        path = os.path.join(root, name)
                        if changed(path) and os.path.realpath(path) not in taken:
                            found.append(path)
                    if seen > 20000:
                        break
                if seen > 20000:
                    break
            paths = (first + sorted(found))[:a["most"]]
            return {"now": now, "paths": paths, "names": [named(path) for path in paths], "written": first,
                    "more": max(0, len(first) + len(found) - a["most"])}
        elif a["op"] == "put":
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "ab" if a.get("append") else "wb") as f:
                f.write(base64.b64decode(a["data"]))
            result = {"size": p.stat().st_size}
            if a.get("describe"):
                try:
                    result["details"] = describe(p)
                except Exception:
                    pass  # Optional metadata must never break a copy.
            return result
        elif a["op"] == "forget":
            import shutil
            shutil.rmtree(p, ignore_errors=True)
            return {"gone": not p.exists()}
        elif a["op"] == "image":
            from PIL import Image, ImageOps
            with Image.open(p) as image:
                # Upright first, then full colour: shrinking a picture with few colours drops its letters.
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((a["side"], a["side"]))
                buffer = io.BytesIO()
                image.save(buffer, "JPEG", quality=85)
            return {"jpeg": base64.b64encode(buffer.getvalue()).decode()}
        # Read in pieces, keeping only what is shown: a large file must not fill the sandbox's memory.
        with os.fdopen(regular(p, os.O_RDONLY), "rb") as f:
            chunk = f.read(8192)
            if a["op"] == "read" and b"\0" in chunk:
                return {"error": "binary", "size": os.fstat(f.fileno()).st_size}
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            kept, size, lines, last = [], 0, 0, ""
            while True:
                text = decoder.decode(chunk, final=not chunk)
                if text:
                    room = a["shown"] - sum(map(len, kept))
                    if room > 0:
                        kept.append(text[:room])
                    size, lines, last = size + len(text), lines + text.count("\n"), text[-1]
                if not chunk:
                    break
                chunk = f.read(1 << 20)
        out.update(lines=lines + (1 if size and last != "\n" else 0), size=size, body="".join(kept),
                   cut=size > a["shown"])
        if named(str(p)) != str(p):
            out["name"] = named(str(p))
        return out
    except FileNotFoundError:
        return {"error": "missing"}
    except IsADirectoryError:
        return {"error": "directory"}
    except NotRegular:
        return {"error": "special"}
    except UnicodeDecodeError:
        return {"error": "binary"}
    except Exception as exc:
        return {"error": "other", "detail": f"{type(exc).__name__}: {exc}"[:300]}
print("\x1eCODERUNNER_FILE" + json.dumps(_coderunner_file(json.loads(ARGS))))
del _coderunner_file
"""
MARK = "\x1eCODERUNNER_FILE"


def resolve(path: str, cwd: str | None = None) -> str:
    """An absolute path in the sandbox: a relative one is taken from the shell's directory, as the model meant it.
    The path is kept as it is: /data/workspace and /workspace are one folder only when nothing from the host is
    mounted at or under /workspace (entrypoint.sh), which only the sandbox can tell; its answers name the file as the
    Code tab shows it."""
    path = str(path or "").strip()
    return posixpath.normpath(path if path.startswith("/") else posixpath.join(cwd or WORKSPACE, path))


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def in_workspace(path: str) -> bool:
    """Whether a shell directory is in the workspace, by either of its names."""
    return any(_under(path, root) for root in ("/workspace", WORKSPACE, *WORKSPACE_REAL))


def in_outputs(path: str) -> bool:
    """Whether a shell directory is in the outputs folder."""
    return _under(path, OUTPUTS)


# Files a command writes text of its own into: cat or tee from a heredoc, echo or printf into a file, sed -i, or a Python
# heredoc that writes one. The model wrote that text, so the Code tab shows those files whole, as for write_file; a
# file a program it ran wrote (python3 app.py > out.csv) is only named.
_WRITERS = {"cat", "echo", "printf"}
_CONTROL = {";", "&&", "||", "|", "&", "|&", ";;"}
_UNSURE = set("$`~*?[{")          # a path that names a variable, a home or a pattern is not known here
_PY_OPEN = re.compile(r"open\(\s*(['\"])([^'\"\n]+)\1\s*,\s*(?:mode\s*=\s*)?(['\"])([^'\"]*)\3")
_PY_WRITE_TEXT = re.compile(r"Path\(\s*(['\"])([^'\"\n]+)\1\s*\)\s*\.\s*write_(?:text|bytes)\(")
_QUOTED_FILE = re.compile(r"['\"]([^'\"\s]+\.\w{1,6})['\"]")


class _Unsure(Exception):
    """The command is too involved to say which file it wrote: a subshell, a command run in one."""


def _words(line: str) -> list[str]:
    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    return list(lexer)


def _python_writes(body: str) -> list[str]:
    """The files a Python heredoc writes: those it opens to write, or the one file it names when it writes one."""
    direct = [m.group(2) for m in _PY_OPEN.finditer(body) if set(m.group(4)) & set("wax")]
    direct += [m.group(2) for m in _PY_WRITE_TEXT.finditer(body)]
    if direct:
        return direct
    named = list(dict.fromkeys(_QUOTED_FILE.findall(body)))
    # It may read one file and write another: with more than one named, which it wrote is not known.
    return named if len(named) == 1 and re.search(r"\.write(?:_text)?\(", body) else []


def _segment_writes(words: list[str], body: str) -> tuple[list[str], str | None]:
    """The files one simple command writes text into, and where a cd in it goes ("" when it is not a cd)."""
    targets, args, at = [], [], 0
    while at < len(words):
        word = words[at]
        if word and set(word) <= set("<>&|;()"):
            if ">" in word:
                target = words[at + 1] if at + 1 < len(words) else ""
                if not (word == ">&" and target.isdigit()):
                    targets.append(target)
                at += 2
                continue
            if "<" in word:
                at += 2
                continue
        args.append(word)
        at += 1
    while args and re.match(r"^\w+=", args[0]):
        args.pop(0)
    if not args:
        return [], None
    name, rest = args[0].rsplit("/", 1)[-1], args[1:]
    if name == "cd":
        return [], (rest[0] if rest else "~")
    if name in _WRITERS:
        return targets, None
    if name == "tee":
        return [arg for arg in rest if not arg.startswith("-")], None
    if name == "sed" and any(arg.startswith("-i") or arg == "--in-place" for arg in rest):
        files, script, skip = [], any(arg in ("-e", "-f", "--expression") for arg in rest), False
        for arg in rest:
            if skip:
                skip = False
            elif arg in ("-e", "-f", "--expression", "--file"):
                skip = True
            elif arg.startswith("-"):
                continue
            elif not script:
                script = True
            else:
                files.append(arg)
        return files, None
    if re.fullmatch(r"python[\d.]*", name) and body:
        return _python_writes(body), None
    return [], None


def written_paths(command: str, cwd: str | None = None) -> list[str] | None:
    """The files a command writes text of its own into, as absolute paths in the sandbox, in the order written. A
    relative path is taken from the directory the command is in when it writes it (cd moves it). None when that is
    not known for the command (a subshell, unbalanced quotes): the Code tab then only names the files it changed."""
    lines, here, found, at = str(command).split("\n"), cwd or WORKSPACE, [], 0
    try:
        while at < len(lines):
            line = lines[at]
            at += 1
            while True:
                if line.endswith("\\") and not line.endswith("\\\\") and at < len(lines):
                    line, at = line[:-1] + lines[at], at + 1
                    continue
                try:
                    words = _words(line)
                    break
                except ValueError:              # a quote that goes on over the next line
                    if at >= len(lines):
                        return None
                    line, at = line + "\n" + lines[at], at + 1
            # Heredoc bodies follow the line, one for each << in it, in order.
            bodies: list[str] = []
            for i, word in enumerate(words):
                if word in ("<<", "<<-") and i + 1 < len(words):
                    end = words[i + 2] if words[i + 1] == "-" and i + 2 < len(words) else words[i + 1].lstrip("-")
                    body = []
                    while at < len(lines) and lines[at].strip() != end:
                        body.append(lines[at])
                        at += 1
                    at += 1
                    bodies.append("\n".join(body))
            segment: list[str] = []
            for word in [*words, ";"]:
                if word and set(word) <= set("<>&|;()") and ("(" in word or ")" in word):
                    raise _Unsure()
                if word not in _CONTROL:
                    segment.append(word)
                    continue
                heredoc = sum(w in ("<<", "<<-") for w in segment)
                body = bodies[0] if heredoc and bodies else ""
                del bodies[:heredoc]
                paths, cd = _segment_writes(segment, body)
                segment = []
                if cd is not None:
                    here = None if (set(cd) & _UNSURE or cd == "-" or (here is None and not cd.startswith("/"))) \
                        else resolve(cd, here)
                for path in paths:
                    if not path or set(path) & _UNSURE or (here is None and not path.startswith("/")):
                        continue
                    path = resolve(path, here)
                    if not path.startswith("/dev/") and path not in found:
                        found.append(path)
    except _Unsure:
        return None
    return found


async def run(sandbox, op: str, *, inventory: bool = False, **args) -> dict:
    """One file operation in the sandbox's kernel. Raises what the sandbox client raises when it is down."""
    aliases = [[WORKSPACE, real] for real in WORKSPACE_REAL]
    payload = json.dumps({"op": op, "shown": SHOWN, "aliases": aliases, **args})
    prelude = ""
    if args.get("describe"):
        with contextlib.suppress(OSError, TypeError):
            prelude = inspect.getsource(describe) + "\n"
    code = prelude + f"import json\nARGS = {json.dumps(payload)}\n" + SCRIPT + "del ARGS\n"
    if prelude:
        code += "del describe\n"
    await sandbox.start_session(SESSION)
    from .client import SandboxClient
    options = {"inventory": True} if inventory and isinstance(sandbox, SandboxClient) else {}
    result = await sandbox.execute(code, session_id=SESSION, **options)
    stdout = str(result.get("stdout") or "")
    if MARK not in stdout:
        detail = (str(result.get("stderr") or "") or stdout).strip()[-300:]
        return {"error": "other", "detail": detail or "the sandbox gave no answer"}
    try:
        found = json.loads(stdout.rsplit(MARK, 1)[1].strip().splitlines()[0])
        if options and isinstance(found, dict) and isinstance(result.get("inventory"), str):
            found["inventory"] = result["inventory"][:800]
        return found
    except (ValueError, IndexError):
        return {"error": "other", "detail": "the sandbox's answer could not be read"}


def copies_dir(conversation: str) -> str:
    """Where a conversation's copies of the owner's files are in the sandbox."""
    return f"{COPIES}/{hashlib.sha256(str(conversation).encode()).hexdigest()[:12]}"


async def put(sandbox, path: str, data: bytes, *, inventory: bool = False) -> dict:
    """Write bytes to a file in the sandbox, in pieces of PUT_CHUNK. Raises what the sandbox client raises."""
    found: dict = {}
    for start in range(0, max(len(data), 1), PUT_CHUNK):
        last = start + PUT_CHUNK >= len(data)
        found = await run(sandbox, "put", path=path, data=base64.b64encode(data[start:start + PUT_CHUNK]).decode(),
                          append=start > 0, describe=last, inventory=last and inventory)
        if found.get("error"):
            break
    return found


def _pending_file():
    from ..core import paths
    return paths.assistant_dir() / PENDING


def pending() -> set[str]:
    """Copy folders in the sandbox that are not known to be removed: made by a task still running, or left when the
    sandbox could not be reached."""
    with contextlib.suppress(OSError, ValueError, TypeError):
        return {str(folder) for folder in json.loads(_pending_file().read_text())}
    return set()


def _save_pending(folders: set[str]) -> None:
    path = _pending_file()
    with contextlib.suppress(OSError):
        if not folders:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
            json.dump(sorted(folders), out)


def note_copies(conversation: str) -> None:
    """A conversation's copy folder is in use: listed before anything is written there."""
    folder = copies_dir(conversation)
    folders = pending()
    if folder not in folders:
        _save_pending(folders | {folder})


async def _forget(sandbox, folder: str) -> dict:
    found = await run(sandbox, "forget", path=folder)
    if found.get("gone"):
        _save_pending(pending() - {folder})
    return found


async def forget_copies(sandbox, conversation: str) -> dict:
    """Remove a conversation's copies of the owner's files from the sandbox. Raises what the sandbox client raises
    when it is down; the folder then stays listed for forget_pending."""
    return await _forget(sandbox, copies_dir(conversation))


async def forget_pending(sandbox, keep: set[str] | frozenset = frozenset()) -> int:
    """Remove every listed copy folder but those of tasks still running (keep, conversations); how many went."""
    kept = {copies_dir(conversation) for conversation in keep}
    gone = 0
    for folder in sorted(pending() - kept):
        with contextlib.suppress(Exception):
            gone += bool((await _forget(sandbox, folder)).get("gone"))
    return gone


def problem(path: str, found: dict) -> str:
    """What a failed operation tells the model, in words it can act on."""
    error = found.get("error")
    if error == "missing":
        return f"Error: {path} does not exist."
    if error == "directory":
        return f"Error: {path} is a folder, not a file."
    if error == "binary":
        return f"Error: {path} is not a text file."
    if error == "special":
        return f"Error: {path} is not a regular file (a pipe or a device); it was not opened."
    if error == "not_found":
        return (f"Error: the old text is not in {path}. Read the file (run_shell: cat -n) and copy the text exactly, "
                "spaces and line breaks included.")
    if error == "many":
        return (f"Error: the old text is in {path} {found.get('count')} times. Include more of the lines around it so "
                "it is found once, or set all=true to change every one.")
    return f"Error: {found.get('detail') or 'the file could not be used'}."


def excerpt(body: str, line: int, new: str, around: int = 3) -> str:
    """The changed lines and a few on each side, numbered, so the model sees the edit landed as meant."""
    lines = body.split("\n")
    first = max(1, line - around)
    last = min(len(lines), line + new.count("\n") + around)
    return "\n".join(f"{n:>5}  {lines[n - 1]}" for n in range(first, last + 1))
