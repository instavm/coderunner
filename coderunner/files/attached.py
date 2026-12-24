"""Files the owner attaches to a task in the app: pictures, videos, recordings, documents.

Each is kept under its own id in a folder the sandbox also mounts (assets/outputs, /app/uploads/outputs inside
it), so the assistant can read it with the file tools and code in the sandbox can work on it. The owner gave the
file on purpose, so it is readable without being in a shared folder; nothing else under CodeRunner's home is.

Code in the sandbox can write to that folder too. What is served back or read is therefore always a regular
file directly inside its id's folder: a link planted there leads nowhere.
"""

from __future__ import annotations

import contextlib
import mimetypes
import os
import pathlib
import re
import secrets
import shutil
import stat
import tempfile
import time
import unicodedata
import urllib.parse
from dataclasses import dataclass

from ..core import paths
from .kinds import kind_of

SANDBOX_DIR = "/app/uploads/outputs/attached"
ID = re.compile(r"[0-9a-f]{12}")
MAX_PER_TASK = 8
SHOWN = 4                       # pictures put in front of the model with the message itself; the rest by file_view
# What the app may show in place, by its own type. Anything else (HTML and SVG above all, which would run as
# the daemon's own page) is only ever handed over as a download.
INLINE = re.compile(r"(image/(jpeg|png|gif|webp|heic|heif|avif|bmp|tiff)|video/[\w.+-]+|audio/[\w.+-]+|application/pdf)")
KINDS = {"text": "text", "doc": "document", "image": "image", "audio": "audio", "video": "video"}


class TooLarge(Exception):
    pass


def attached_dir() -> pathlib.Path:
    return paths.home() / "assets" / "outputs" / "attached"


def safe_name(name: str) -> str:
    """The file's own name, as one harmless path part."""
    name = unicodedata.normalize("NFC", str(name or "")).replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(c for c in name if c.isprintable() and c not in '<>:"|?*').strip().lstrip(".")
    stem, dot, suffix = name.rpartition(".")
    if dot and stem:
        name = stem[:100] + "." + suffix[:12]
    return name[:120] or "file"


def limit_bytes(config) -> int:
    mb = config.get("files.max_file_mb") if config is not None else None
    return int(float(mb or 200) * 1024 * 1024)


async def save(chunks, name: str, limit: int) -> dict:
    """Write an upload as it arrives; TooLarge once it passes the limit, ValueError for an empty one."""
    upload_id = secrets.token_hex(6)
    folder = attached_dir() / upload_id
    folder.mkdir(parents=True, exist_ok=True)
    path, part, size = folder / safe_name(name), folder / ".part", 0
    try:
        with open(part, "wb") as handle:
            async for chunk in chunks:
                size += len(chunk)
                if size > limit:
                    raise TooLarge(f"larger than {limit // (1024 * 1024)} MB")
                handle.write(chunk)
        if not size:
            raise ValueError("the file is empty")
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        if not any(folder.iterdir()):
            folder.rmdir()
        raise
    return describe(upload_id)


def path_of(upload_id: str) -> pathlib.Path | None:
    """The one file kept under this id, or None: no such id, or what is there is not a plain file of ours."""
    if not ID.fullmatch(str(upload_id or "")):
        return None
    folder = attached_dir() / upload_id
    try:
        found = [p for p in folder.iterdir() if not p.name.startswith(".")]
    except OSError:
        return None
    if len(found) != 1 or found[0].is_symlink() or not found[0].is_file():
        return None
    return found[0] if found[0].resolve().parent == folder.resolve() else None


def describe(upload_id: str) -> dict | None:
    path = path_of(upload_id)
    if path is None:
        return None
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    kind = KINDS.get(kind_of(path) or "", "file")
    return {"id": upload_id, "name": path.name, "mime": mime, "size": path.stat().st_size, "kind": kind,
            "inline": bool(INLINE.fullmatch(mime)), "url": f"/api/uploads/{upload_id}"}


def on_host(path: str) -> str:
    """A path as code in the sandbox sees an attached file, as the host's own path for it; anything else as it
    is. The model is told both and names either to the file tools."""
    text = str(path)
    if text.startswith(SANDBOX_DIR + "/"):
        upload_id, _, name = text[len(SANDBOX_DIR) + 1:].partition("/")
        if ID.fullmatch(upload_id) and name and "/" not in name:
            return str(attached_dir() / upload_id / name)
    return text


# ---- what a task made: files code in the sandbox left in its outputs folder --------------------------------

PRODUCED_MAX = 8


def outputs_dir() -> pathlib.Path:
    return paths.home() / "assets" / "outputs"


def output_path(name: str) -> pathlib.Path | None:
    """A plain file directly in the outputs folder by its name, or None (a link, a folder, a name with a path)."""
    if not name or name != pathlib.PurePath(name).name or name.startswith("."):
        return None
    path = outputs_dir() / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != outputs_dir().resolve():
        return None
    return path


SNAPSHOT_MAX = 2 << 30          # a file larger than this is not copied out to be opened
SNAPSHOTS_KEPT_S = 86400


def _open_output(relative: str):
    """Walk by descriptor. A sandbox writer can swap a checked path for a link before we open it."""
    parts = [part for part in pathlib.PurePosixPath(relative).parts if part not in ("", ".")]
    if not parts or any(part in ("..", "/") or part.startswith("/") for part in parts):
        return None
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    fds = []
    try:
        fds.append(os.open(outputs_dir(), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)))
        for part in parts[:-1]:
            fds.append(os.open(part, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | nofollow, dir_fd=fds[-1]))
        fd = os.open(parts[-1], os.O_RDONLY | nofollow | getattr(os, "O_NONBLOCK", 0), dir_fd=fds[-1])
    except OSError:
        return None
    finally:
        for opened in fds:
            os.close(opened)
    return os.fdopen(fd, "rb")


def preview_bytes(path: pathlib.Path, limit: int = 32 << 20) -> bytes:
    source = _open_output(str(path.relative_to(outputs_dir())))
    if not source:
        raise ValueError("No file")
    with source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError("No preview")
        return source.read(limit)


def snapshot_output(relative: str) -> pathlib.Path | None:
    """Copy a regular output to a private folder before opening it on this computer."""
    source = _open_output(relative)
    if not source:
        return None
    with source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > SNAPSHOT_MAX:
            return None
        base = paths.home() / "run" / "opened"
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        now = time.time()
        for old in base.iterdir():                  # yesterday's copies
            with contextlib.suppress(OSError):
                if now - old.stat().st_mtime > SNAPSHOTS_KEPT_S:
                    shutil.rmtree(old)
        target = pathlib.Path(tempfile.mkdtemp(dir=base)) / pathlib.PurePosixPath(relative).name
        with open(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as copy:
            shutil.copyfileobj(source, copy)
    return target


def outputs_now() -> dict[str, float]:
    """The files in the outputs folder with when each last changed (taken before a task, compared after)."""
    try:
        return {p.name: p.stat().st_mtime for p in outputs_dir().iterdir()
                if not p.name.startswith(".") and not p.is_symlink() and p.is_file()}
    except OSError:
        return {}


def _pdf_envelope(stream, size):
    """Reject obvious non-PDFs and interrupted writes without parsing untrusted documents on the host."""
    if not re.search(rb"%PDF-\d\.\d\b", stream.read(1024)):
        return False
    stream.seek(max(0, size - 4096))
    trailer = re.search(rb"startxref\s+(\d{1,19})\s+%%EOF[\x00\s]*\Z", stream.read(4096))
    if not trailer or not 0 < (offset := int(trailer[1])) < size:
        return False
    stream.seek(offset)
    # A traditional cross-reference table or an indirect cross-reference stream.
    return bool(re.match(rb"\s*(?:xref\b|\d+\s+\d+\s+obj\b)", stream.read(80)))


def _png_envelope(stream, header, start, length):
    if length < 57 or not header.startswith(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"):
        return False
    stream.seek(start + length - 12)
    return stream.read(12) == b"\0\0\0\0IEND\xaeB\x60\x82"


def _icon_envelope(stream, size, header):
    """Validate the chunk boundaries and pixel sizes without decoding any image."""
    if header[:4] != b"icns" or int.from_bytes(header[4:8], "big") != size:
        return False
    # Retina representations use twice their nominal width and height.
    pixels = {b"icp4": 16, b"icp5": 32, b"icp6": 64, b"ic07": 128, b"ic08": 256,
              b"ic09": 512, b"ic10": 1024, b"ic11": 32, b"ic12": 64, b"ic13": 256, b"ic14": 512}
    offset = 8
    for _ in range(128):
        stream.seek(offset)
        entry = stream.read(8)
        length = int.from_bytes(entry[4:8], "big")
        if len(entry) != 8 or length < 8 or offset + length > size:
            return False
        offset += length
        expected = pixels.get(entry[:4])
        if expected:
            # Legacy and JPEG 2000 data can also appear in an icon.
            if length <= 8:
                return False
            image = stream.read(min(24, length - 8))
            if image.startswith(b"\x89PNG"):
                if (image[16:24] != expected.to_bytes(4, "big") * 2
                        or not _png_envelope(stream, image, offset - length + 8, length - 8)):
                    return False
        if offset == size:
            return offset > 16
    return False


def _image_envelope(stream, size, suffix):
    """Check image boundaries without decoding pixels on the host."""
    header = stream.read(32)
    if suffix == ".png":
        return _png_envelope(stream, header, 0, size)
    if suffix in (".jpg", ".jpeg"):
        if size < 16 or not header.startswith(b"\xff\xd8\xff"):
            return False
        stream.seek(max(0, size - 64))
        return stream.read(64).rstrip(b"\0\r\n \t").endswith(b"\xff\xd9")
    if suffix == ".gif":
        if size < 26 or not header.startswith((b"GIF87a", b"GIF89a")):
            return False
        stream.seek(size - 1)
        return stream.read(1) == b";"
    if suffix == ".webp":
        return (size > 20 and header[:4] == b"RIFF" and header[8:12] == b"WEBP"
                and int.from_bytes(header[4:8], "little") + 8 == size
                and header[12:16] in (b"VP8 ", b"VP8L", b"VP8X"))
    if suffix == ".icns":
        return _icon_envelope(stream, size, header)
    return False


def _complete_envelope(stream, size, suffix):
    """Check file boundaries and small reports. Unpacking and media decoding belong in the VM."""
    if suffix in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".icns"}:
        return _image_envelope(stream, size, suffix)
    if suffix == ".pdf":
        return _pdf_envelope(stream, size)
    if suffix == ".json" and size <= 1024 * 1024:
        import json

        def invalid_constant(value):
            raise ValueError(value)

        try:
            json.loads(stream.read(size), parse_constant=invalid_constant)
        except (ValueError, RecursionError):
            return False
        return True
    if suffix in {".mp4", ".m4a"}:
        # Walk top-level box boundaries, never decode media on the host.
        # Either order is valid, including movies optimized for streaming.
        offset = 0
        movie = media = False
        for _ in range(4096):
            stream.seek(offset)
            header = stream.read(8)
            if len(header) != 8:
                return False
            length = int.from_bytes(header[:4], "big")
            prefix = 8
            if length == 1:
                length = int.from_bytes(stream.read(8), "big")
                prefix = 16
            elif length == 0:
                length = size - offset
            if length < prefix or length > size - offset:
                return False
            movie |= header[4:] == b"moov" and length >= prefix + 8
            media |= header[4:] == b"mdat" and length > prefix
            offset += length
            if offset == size:
                return movie and media
        # Large fragmented streams need a decoder to check beyond the limit.
        return movie and media
    if suffix in (".zip", ".docx", ".xlsx", ".pptx"):
        import zipfile

        # Password-protected Office documents can use a compound container.
        if suffix != ".zip" and size >= 512 and stream.read(8) == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
            return True
        return zipfile.is_zipfile(stream)
    return True


def _unexpected_header(stream, suffix):
    """Describe a conflicting signature only after the file fails its normal checks."""
    stream.seek(0)
    header = stream.read(12)
    for magic, label, extensions in (
        (b"\x89PNG\r\n\x1a\n", "PNG", (".png",)),
        (b"\xff\xd8\xff", "JPEG", (".jpg", ".jpeg")),
        ((b"GIF87a", b"GIF89a"), "GIF", (".gif",)),
        (b"icns", "ICNS", (".icns",)),
        (b"%PDF-", "PDF", (".pdf",)),
        (b"PK\x03\x04", "ZIP", (".zip", ".docx", ".xlsx", ".pptx")),
    ):
        if header.startswith(magic):
            return "" if suffix in extensions else label
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP" and suffix != ".webp":
        return "WebP"
    return ""


@dataclass(frozen=True)
class IncompleteOutput:
    stamp: tuple[int, int, int]
    unexpected_header: str = ""

    @property
    def problem(self):
        if self.unexpected_header:
            return f"unexpected {self.unexpected_header} header for this file type"
        return "empty file" if self.stamp[2] == 0 else "file structure could not be verified"


def output_revision(name: str) -> tuple[int, int, int] | IncompleteOutput | None:
    """Distinguish absent files from unverified writes without reading a path twice."""
    try:
        path = output_path(name)
        if path is None:
            return None
        stream = _open_output(name)
        if stream is None:
            return None
        with stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                return None
            stamp = info.st_ino, info.st_mtime_ns, info.st_size
            if not info.st_size:
                return IncompleteOutput(stamp)
            suffix = path.suffix.lower()
            if not _complete_envelope(stream, info.st_size, suffix):
                return IncompleteOutput(stamp, _unexpected_header(stream, suffix))
            return stamp
    except (OSError, RuntimeError):
        pass
    return None


def output_stamp(name: str) -> tuple[int, int, int] | None:
    """Only complete files can be offered as outputs."""
    revision = output_revision(name)
    return revision if isinstance(revision, tuple) else None


def produced(before: dict[str, float]) -> list[dict]:
    """What appeared or changed in the outputs folder since `before`, as the app shows it."""
    found = []
    for name, changed in sorted(outputs_now().items()):
        if before.get(name) == changed or not (stamp := output_stamp(name)):
            continue
        path = outputs_dir() / name
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        found.append({"name": name, "mime": mime, "size": stamp[2], "kind": KINDS.get(kind_of(path) or "", "file"),
                      "inline": bool(INLINE.fullmatch(mime)), "url": f"/api/outputs/{urllib.parse.quote(name)}"})
        if len(found) == PRODUCED_MAX:
            break
    return found


def is_attached(real: pathlib.Path) -> bool:
    """Whether this resolved path is a file the owner attached (the file tools' gate asks)."""
    base = attached_dir().resolve()
    if real.parent.parent != base:
        return False
    kept = path_of(real.parent.name)
    return kept is not None and kept.resolve() == real


def _size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{max(n // 1000, 1)} KB"


async def for_the_model(ids: list[str], media, vision: bool, sandbox: bool, *, ocr: bool = True) -> tuple[str, list, list[dict]]:
    """What a task's attachments add to the owner's message: a note naming each file, where it is and how to
    use it, the pictures the model is shown straight away (as (mime, base64) JPEGs), and what the app shows of
    them. Each file's line says what to do with that file: a small model that was only told "use the file
    tools" read a video's frame and never listened to it."""
    import base64
    shown, lines, images = [], [], []
    for upload_id in ids[:MAX_PER_TASK]:
        info, path = describe(upload_id), path_of(upload_id)
        if info is None:
            continue
        shown.append(info)
        kind, seen, length = info["kind"], False, ""
        if vision and kind in ("image", "video") and len(images) < SHOWN and media is not None:
            try:
                data = await media.image(path, at=1.0 if kind == "video" else None)
                images.append(("image/jpeg", base64.b64encode(data).decode()))
                seen = True
            except Exception:           # a picture that cannot be converted is still there for file_view
                pass
        if kind == "video" and media is not None:
            try:
                seconds = await media.duration(path)
                length = f", {seconds:.0f} s long" if seconds else ""
            except Exception:
                pass
        picture = "You are shown it with this message." if seen else (
            "file_view shows it to you." if vision else "This model cannot see pictures.")
        if kind == "image" and ocr and callable(getattr(media, "read_text_in", None)):
            if not vision:
                picture = "file_read extracts printed text on this computer."
            elif not seen:
                picture += " file_read extracts printed text."
        how = {"image": picture,
               "video": ("You are shown one frame of it (at 1 s) with this message; file_view shows other moments. "
                         if seen else "file_view shows a frame of it at a time. " if vision else "") +
                        "Its sound is not in the frame: file_listen gives what is said in it.",
               "audio": "file_listen gives what is said in it.",
               "document": "file_read reads it.", "text": "file_read reads it."}.get(kind, "")
        lines.append(f"- {info['name']} ({kind}, {_size(info['size'])}{length}) at {path}. {how}".rstrip())
    if not lines:
        return "", [], []
    note = "Files the owner attached to this message:\n" + "\n".join(lines)
    if sandbox:
        note += f"\nCode in the sandbox finds each one under {SANDBOX_DIR}/<its id>/<its name>."
    return note, images, shown


def to_downloads(copy: pathlib.Path, folder: pathlib.Path | None = None) -> pathlib.Path:
    """A file a task made, saved where a browser saves a download: the owner's Downloads folder, under its own
    name, or "name (2).ext" beside a different file of that name. Clicking the same file again finds the one saved
    before rather than making another. Never executable, whatever the sandbox made it, and never half-written:
    the name is taken only once the whole file is there."""
    folder = folder or pathlib.Path.home() / "Downloads"
    folder.mkdir(parents=True, exist_ok=True)
    stem, suffix = copy.stem, copy.suffix
    tmp = None
    try:
        for n in range(1, 1000):
            target = folder / (copy.name if n == 1 else f"{stem} ({n}){suffix}")
            if target.is_symlink() or target.exists():
                if _saved_before(copy, target):
                    return target
                continue
            if tmp is None:
                tmp = _hidden_copy(copy, folder)
            try:
                os.link(tmp, target)        # the name, given only to the whole file and never over another
            except FileExistsError:
                if _saved_before(copy, target):     # a click at the same moment saved the same file
                    return target
                continue
            return target
    finally:
        if tmp is not None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
    raise OSError("no free name in Downloads")


def _hidden_copy(copy: pathlib.Path, folder: pathlib.Path) -> pathlib.Path:
    """The whole file, copied under a hidden name in the folder it is saved to: owner read-write only."""
    fd, name = tempfile.mkstemp(dir=folder, prefix=".coderunner-", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, open(copy, "rb") as src:
            shutil.copyfileobj(src, out)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name)
        raise
    return pathlib.Path(name)


def _saved_before(copy: pathlib.Path, target: pathlib.Path) -> bool:
    """target is this same file saved before: a plain file, not executable, with the same bytes. One that cannot
    be read is someone else's."""
    import filecmp
    try:
        return not target.is_symlink() and target.is_file() and not target.stat().st_mode & 0o111 and \
            filecmp.cmp(copy, target, shallow=False)
    except OSError:
        return False
