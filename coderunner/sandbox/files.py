"""Files on the assistant's own computer (the sandbox VM), written, edited and read through its code kernel.

The assistant writes code with write_file and edit_file rather than shell heredocs, which small models break on
quoting; each change is also an event the app's Code tab shows as it happens. The app reads a file back the same way
to show one a command made. Everything runs in the sandbox: nothing here touches the owner's Mac.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re

SESSION = "files"               # one kernel for file work, apart from the tasks' own (their variables stay theirs)
WORKSPACE = "/workspace"        # where a new shell starts (shell_session.WORKSPACE), so a relative path means one place
WORKSPACE_REAL = ("/data/workspace",)   # where /workspace leads: a new shell's $PWD names it so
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
SCRIPT = r'''
def _coderunner_file(a):
    import base64, codecs, io, json, os, pathlib, time
    out = {}
    p = pathlib.Path(a.get("path") or "/")
    try:
        if a["op"] == "write":
            out["created"] = not p.exists()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(a["content"], encoding="utf-8")
        elif a["op"] == "edit":
            text = p.read_text(encoding="utf-8")
            count = text.count(a["old"])
            if count == 0:
                return {"error": "not_found"}
            if count > 1 and not a.get("all"):
                return {"error": "many", "count": count}
            out["line"] = text[:text.index(a["old"])].count("\n") + 1
            out["count"] = count if a.get("all") else 1
            text = text.replace(a["old"], a["new"]) if a.get("all") else text.replace(a["old"], a["new"], 1)
            p.write_text(text, encoding="utf-8")
        elif a["op"] == "changed":
            now, found, seen = time.time(), [], 0
            for root, dirs, files in (step for top in a["roots"] for step in os.walk(top)):
                dirs[:] = [d for d in dirs if d not in a["skip"]]
                for name in files:
                    seen += 1
                    path = os.path.join(root, name)
                    try:
                        if os.stat(path).st_mtime > a["since"]:
                            found.append(path)
                    except OSError:
                        pass
                if seen > 20000:
                    break
            return {"now": now, "paths": sorted(found)[:a["most"]], "more": max(0, len(found) - a["most"])}
        elif a["op"] == "put":
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "ab" if a.get("append") else "wb") as f:
                f.write(base64.b64decode(a["data"]))
            return {"size": p.stat().st_size}
        elif a["op"] == "forget":
            import shutil
            shutil.rmtree(p, ignore_errors=True)
            return {"gone": not p.exists()}
        elif a["op"] == "image":
            from PIL import Image
            with Image.open(p) as image:
                image = image.convert("RGB")
                image.thumbnail((a["side"], a["side"]))
                buffer = io.BytesIO()
                image.save(buffer, "JPEG", quality=85)
            return {"jpeg": base64.b64encode(buffer.getvalue()).decode()}
        # Read in pieces, keeping only what is shown: a large file must not fill the sandbox's memory.
        with open(p, "rb") as f:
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
        return out
    except FileNotFoundError:
        return {"error": "missing"}
    except IsADirectoryError:
        return {"error": "directory"}
    except UnicodeDecodeError:
        return {"error": "binary"}
    except Exception as exc:
        return {"error": "other", "detail": f"{type(exc).__name__}: {exc}"[:300]}
print("\x1eCODERUNNER_FILE" + json.dumps(_coderunner_file(json.loads(ARGS))))
del _coderunner_file
'''
MARK = "\x1eCODERUNNER_FILE"


def resolve(path: str, cwd: str | None = None) -> str:
    """An absolute path in the sandbox: a relative one is taken from the shell's directory, as the model meant it.
    A file under /data/workspace is named by /workspace, as a command's changed files are, so the Code tab has it once."""
    import posixpath
    path = str(path or "").strip()
    path = posixpath.normpath(path if path.startswith("/") else posixpath.join(cwd or WORKSPACE, path))
    for real in WORKSPACE_REAL:
        if path == real or path.startswith(real + "/"):
            return WORKSPACE + path[len(real):]
    return path


def in_workspace(path: str) -> bool:
    """Whether a shell directory is in the workspace, by either of its names."""
    return any(path == root or path.startswith(root + "/") for root in ("/workspace", *WORKSPACE_REAL))


def in_outputs(path: str) -> bool:
    """Whether a shell directory is in the outputs folder."""
    return path == OUTPUTS or path.startswith(OUTPUTS + "/")


# Files a command writes text of its own into: cat or tee from a heredoc, echo or printf into a file, sed -i, or a Python
# heredoc that writes one. The model wrote that text, so the Code tab shows those files whole, as for write_file; a
# file a program it ran wrote (python3 app.py > out.csv) is only named.
_PATH = r"([^\s<>;&|'\"()]+)"
_INTO = re.compile(r"\b(?:cat|echo|printf)\b(?:'[^'\n]*'|\"[^\"\n]*\"|[^\n|;&'\"])*?>{1,2}\s*" + _PATH
                   + r"|\btee(?:\s+-a)?\s+" + _PATH)
_SED = re.compile(r"\bsed\s+-i\S*\s+(?:-e\s+)?(?:'[^']*'|\"[^\"]*\"|\S+)\s+" + _PATH)
_HEREDOC = re.compile(r"<<-?\s*['\"]?\w+")
_QUOTED_FILE = re.compile(r"['\"]([^'\"\s]+\.\w{1,6})['\"]")


def written_names(command: str) -> set[str]:
    """The names (last part of the path) of the files a command writes text of its own into."""
    paths = [path for match in _INTO.finditer(command) for path in match.groups() if path]
    paths += _SED.findall(command)
    if _HEREDOC.search(command) and re.search(r"\bpython3?\b", command) and re.search(r"\.write(?:_text)?\(", command):
        paths += _QUOTED_FILE.findall(command)
    return {path.rsplit("/", 1)[-1] for path in paths if not path.startswith("/dev/")} - {""}


async def run(sandbox, op: str, **args) -> dict:
    """One file operation in the sandbox's kernel. Raises what the sandbox client raises when it is down."""
    payload = json.dumps({"op": op, "shown": SHOWN, **args})
    code = f"import json\nARGS = {json.dumps(payload)}\n" + SCRIPT + "del ARGS\n"
    await sandbox.start_session(SESSION)
    result = await sandbox.execute(code, session_id=SESSION)
    stdout = str(result.get("stdout") or "")
    if MARK not in stdout:
        detail = (str(result.get("stderr") or "") or stdout).strip()[-300:]
        return {"error": "other", "detail": detail or "the sandbox gave no answer"}
    try:
        return json.loads(stdout.rsplit(MARK, 1)[1].strip().splitlines()[0])
    except (ValueError, IndexError):
        return {"error": "other", "detail": "the sandbox's answer could not be read"}


def copies_dir(conversation: str) -> str:
    """Where a conversation's copies of the owner's files are in the sandbox."""
    return f"{COPIES}/{hashlib.sha256(str(conversation).encode()).hexdigest()[:12]}"


async def put(sandbox, path: str, data: bytes) -> dict:
    """Write bytes to a file in the sandbox, in pieces of PUT_CHUNK. Raises what the sandbox client raises."""
    found: dict = {}
    for start in range(0, max(len(data), 1), PUT_CHUNK):
        found = await run(sandbox, "put", path=path, data=base64.b64encode(data[start:start + PUT_CHUNK]).decode(),
                          append=start > 0)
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
