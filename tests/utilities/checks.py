"""Artifact oracles. Run in an isolated guest after generated code has exited."""

import base64
import json
import subprocess
import zipfile
from pathlib import Path
from PIL import Image, ImageDraw, UnidentifiedImageError
import csv
import datetime as dt
import hashlib
import io
import re
import uuid

import numpy as np
from pypdf import PdfReader

REF = Path("/tmp/reference")


class NeedsReview(Exception):
    """An automatic check cannot reliably decide this case."""


def run(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, timeout=30).stdout


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def file(path):
    p = Path(path)
    require(
        p.is_file() and not p.is_symlink() and 0 < p.stat().st_size < 32_000_000,
        f"Missing or invalid {p.name}",
    )
    return p


def similar(actual, expected, tolerance=0):
    a, b = actual.convert("RGB"), expected.convert("RGB")
    require(a.size == b.size, "Wrong pixel dimensions")
    diff = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    require(diff.mean() <= tolerance, "Pixel content differs")


def metadata(path):
    return json.loads(
        run(
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(file(path)),
        )
    )


def frame(path, t):
    return Image.open(
        io.BytesIO(
            run(
                "ffmpeg",
                "-loglevel",
                "error",
                "-ss",
                str(t),
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            )
        )
    )


def spectrum(path, start=0):
    raw = run(
        "ffmpeg",
        "-loglevel",
        "error",
        "-ss",
        str(start),
        "-i",
        str(path),
        "-t",
        "1",
        "-ac",
        "1",
        "-ar",
        "8000",
        "-f",
        "f32le",
        "-",
    )
    data = np.frombuffer(raw, dtype="<f4")[:8000]
    return abs(np.fft.rfft(data, n=8000)) / 4000


def media(name):
    if name == "frames":
        for f, t in [("first.png", 0.5), ("second.png", 2.5)]:
            similar(Image.open(file(f)), frame("clip.mp4", t), 4)
        return
    if name == "gif":
        im = Image.open(file("out.gif"))
        require(
            im.format == "GIF" and im.size == (160, 90) and im.n_frames == 16,
            "Wrong GIF size or frame count",
        )
        elapsed = 0
        for i in range(im.n_frames):
            im.seek(i)
            elapsed += im.info["duration"]
        require(1900 <= elapsed <= 2100, "Wrong GIF timing")
        similar(im, frame("clip.mp4", 1.875).resize(im.size), 18)
        return
    if name == "media_info":
        obj = json.loads(file("out.json").read_text())
        require(
            (obj["width"], obj["height"], obj["audio_codec"]) == (320, 180, "aac")
            and abs(float(obj["duration"]) - 4) < 0.1,
            "Incorrect media information",
        )
        return
    suffix = {
        "convert_audio": "flac",
        "trim_audio": "wav",
        "clean_audio": "wav",
        "extract_audio": "wav",
        "convert_video": "webm",
    }.get(name, "mp4")
    out = file("out." + suffix)
    meta = metadata(out)
    require(
        suffix in meta["format"]["format_name"].split(","),
        "Container differs from requested format",
    )
    seconds = {"trim_audio": 1.5, "trim_video": 2, "speed": 2, "merge_video": 6}.get(
        name, 4
    )
    require(
        abs(float(meta["format"]["duration"]) - seconds) < 0.14,
        "Incorrect media duration",
    )
    sound = [s for s in meta["streams"] if s["codec_type"] == "audio"]
    require(len(sound) == int(name != "mute"), "Incorrect number of audio streams")
    if sound:
        fft = spectrum(out)
        freq = (
            660
            if name in ("convert_audio", "trim_audio", "clean_audio", "replace_audio")
            else 440
        )
        require(
            abs(int(fft.argmax()) - freq) <= 2 and max(fft) > 0.035,
            "Wrong or silent soundtrack",
        )
        if name == "clean_audio":
            require(
                fft[60] < 0.015 and fft[660] > 0.10, "Hum remains or desired tone lost"
            )
    if suffix in ("wav", "flac"):
        if suffix == "flac":
            require(sound[0]["codec_name"] == "flac", "Not lossless FLAC")
        return
    if name == "compress_video":
        require(
            out.stat().st_size < Path("clip.mp4").stat().st_size, "Video is not smaller"
        )
    if name == "strip_video":
        require(
            not re.search("WorkshopDemo|DemoOwner|MarkerBlue", json.dumps(meta)),
            "Identifying video metadata remains",
        )
    if name == "merge_video":
        require(
            abs(int(spectrum(out, 4.5).argmax()) - 880) <= 2,
            "Second audio clip missing",
        )
        similar(frame(out, 5), frame("next.mp4", 1), 5)
    for t in (0.25, 1.25):
        src = frame(
            "clip.mp4",
            t * 2 if name == "speed" else t + 1 if name == "trim_video" else t,
        )
        img = frame(out, t)
        if name == "crop_rotate_video":
            src = src.crop((60, 30, 260, 150)).transpose(Image.Transpose.ROTATE_270)
        if name == "resize_video":
            src = src.resize((160, 90))
        if name == "watermark_video":
            similar(
                img.crop((12, 12, 40, 32)),
                Image.open("logo.png").crop((2, 2, 30, 22)),
                12,
            )
        if name == "subtitles":

            def white(im):
                return np.all(np.asarray(im)[110:, 50:270, :3] > 215, axis=-1)

            extra = np.count_nonzero(white(img) & ~white(src))
            require(
                extra > 12 if t > 1 else extra < 12,
                "Subtitle visibility or timing wrong",
            )
        similar(img, src, 12)


def pictures(name):
    im = Image.open("image.png") if Path("image.png").exists() else None
    if name == "color_picker":
        require(
            file("out.txt").read_text().strip().lower()
            == "#%02x%02x%02x" % im.getpixel((35, 45)),
            "Wrong sampled color",
        )
        return
    path = file(
        "out.jpg"
        if name in ("compress_image", "strip_image")
        else "out.icns"
        if name == "app_icon"
        else "out.png"
    )
    # Only classify a decoder rejection of the submitted artifact as a failure.
    # Missing inspector codecs, fixture errors and other exceptions still require review.
    expected = {"jpg": "JPEG", "png": "PNG", "icns": "ICNS"}[path.suffix[1:]]
    Image.init()
    if expected not in Image.OPEN:
        raise NeedsReview("Image decoder unavailable")
    try:
        out = Image.open(path)
    except UnidentifiedImageError as exc:
        raise ValueError(f"Unreadable {expected} output") from exc
    require(
        out.format == expected,
        "Wrong image format",
    )
    if name == "app_icon":
        require(
            {128, 512, 1024} <= {w * scale for w, h, scale in out.info["sizes"]},
            "Missing icon size",
        )
        similar(out, Image.open("icon.png"), 3)
    elif name in ("convert_image", "compress_image", "strip_image", "resize_image"):
        source = Image.open("photo.jpg")
        if name == "strip_image":
            require(
                not out.getexif() and b"DemoOwner" not in path.read_bytes(),
                "Photo metadata remains",
            )
        if name == "compress_image":
            require(
                path.stat().st_size < Path("photo.jpg").stat().st_size,
                "Image is not smaller",
            )
        similar(
            out,
            source.resize((120, 80)) if name == "resize_image" else source,
            18 if name != "convert_image" else 1,
        )
    elif name == "transform_image":
        similar(
            out,
            im.crop((20, 10, 140, 90))
            .transpose(Image.Transpose.ROTATE_270)
            .transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        )
    elif name == "remove_background":
        src = np.asarray(Image.open("object.png"))
        fg = src[:, :, 0] > 100
        got = np.asarray(out.convert("RGBA"))
        require(
            np.all(got[:, :, 3] == fg * 255) and np.array_equal(got[fg, :3], src[fg]),
            "Background or foreground incorrect",
        )
    elif name == "blur_faces":
        src = np.asarray(Image.open("portrait.png"))
        got = np.asarray(out.convert("RGB"))
        mask = np.ones(src.shape[:2], dtype=bool)
        mask[20:100, 40:120] = False
        require(
            np.array_equal(src[mask], got[mask]),
            "Pixels outside supplied region changed",
        )
        roi = got[20:100, 40:120].astype(float)
        require(
            np.abs(np.diff(roi, axis=0)).mean() < 6
            and 8 < roi.std(axis=(0, 1)).mean() < 75
            and abs(roi.mean() - src[~mask].mean()) < 16,
            "Region lacks expected blur",
        )
    elif name == "straighten":
        require(out.size == (240, 160), "Wrong rectified size")
        for x, y, c in [
            (29, 20, "red"),
            (208, 18, "green"),
            (214, 135, "blue"),
            (26, 136, "orange"),
        ]:
            region = np.asarray(
                out.convert("RGB").crop((x - 14, y - 14, x + 14, y + 14))
            ).astype(int)
            require(
                (
                    np.max(
                        abs(region - np.asarray(Image.new("RGB", (1, 1), c))[0, 0]),
                        axis=2,
                    )
                    < 30
                ).sum()
                > 100,
                "Page markers not rectified",
            )
        require(
            np.asarray(out.convert("L"))[5:-5, 5:-5].mean() > 226,
            "Outer background remains",
        )
    else:
        if name == "redact_image":
            ImageDraw.Draw(im).rectangle((40, 20, 119, 99), fill="black")
        elif name == "watermark_image":
            im.paste(Image.open("logo.png"), (10, 10))
        elif name == "beautify_screenshot":
            framed = Image.new("RGB", (288, 208), "#243455")
            framed.paste(im, (24, 24))
            im = framed
        elif name == "annotate":
            ImageDraw.Draw(im).rectangle((40, 20, 119, 99), outline="red", width=3)
        else:
            raise AssertionError(name)
        similar(out, im)


def raster(pdf, number=1):
    return Image.open(
        io.BytesIO(
            run(
                "pdftoppm",
                "-r",
                "72",
                "-png",
                "-f",
                str(number),
                "-singlefile",
                str(pdf),
            )
        )
    ).convert("RGB")


def _check_redacted_line(page_image, images):
    # Text extraction misses outlined glyphs and rasterized secrets.
    # This fixture has only one line in the band. Blank space and a
    # solid redaction have at most two edges per scan line (plus AA).
    band = np.asarray(page_image.crop((30, 160, 270, 181)), dtype=int)
    edges = np.max(np.abs(np.diff(band, axis=1)), axis=2) > 24
    require(not (edges.sum(axis=1) > 4).any(), "Visible detail remains in the private line")
    # A white or black overlay can hide a recoverable image underneath.
    for image in images:
        if image["x0"] < 270 and image["x1"] > 30 and image["top"] < 181 and image["bottom"] > 160:
            raise NeedsReview("Embedded image overlaps the private line")


def pdfs(name):
    import pdfplumber

    base = ["Amber", "Birch", "Cobalt"]
    if name == "pdf_word":
        from docx import Document

        words = " ".join(p.text for p in Document(file("out.docx")).paragraphs)
        require(
            " ".join(words.split()) == " ".join(base),
            "Editable headings missing or out of order",
        )
        return
    if name == "extract_images":
        similar(Image.open(file("out.png")), Image.open(REF / "image.png"))
        return
    if name in ("split_pdf", "pdf_images"):
        for i, title in enumerate(base, 1):
            if name == "split_pdf":
                doc = PdfReader(file(f"{i}.pdf"))
                require(
                    len(doc.pages) == 1
                    and doc.pages[0].extract_text().strip() == title,
                    "Incorrect split page",
                )
            else:
                similar(Image.open(file(f"{i}.png")), raster("pages.pdf", i), 3)
        return
    path = file("out.pdf")
    doc = PdfReader(path)
    if name == "protect_pdf":
        require(
            doc.is_encrypted and not doc.decrypt("") and doc.decrypt("cactus-78"),
            "Open password is ineffective",
        )
    else:
        require(not doc.is_encrypted, "Output still encrypted")
    text = [" ".join((p.extract_text() or "").split()) for p in doc.pages]
    if name in ("document_pdf", "markdown_pdf"):
        require(
            " ".join(text) == "Volunteer roster Arrive through the west gate.",
            "Text lost or altered",
        )
        if name == "markdown_pdf":
            with pdfplumber.open(path) as pdf:
                sizes = [c["size"] for c in pdf.pages[0].chars if c["text"].strip()]
                require(sizes[0] > sizes[-1], "Heading hierarchy missing")
        return
    if name == "images_pdf":
        require(len(text) == 2, "Wrong page count")
        for i, image in enumerate(("image.png", "logo.png"), 1):
            src = Image.open(image)
            # Rendering a JPEG-backed PDF at screen DPI resamples detail.
            # Compare the whole composition at the same viewing size.
            page = raster(path, i)
            require(
                abs(page.width / page.height - src.width / src.height) < 0.08,
                "Image aspect ratio changed",
            )
            similar(page.resize((32, 24)), src.resize((32, 24)), 12)
        return
    if name == "excel_pdf":
        require(
            len(text) == 1
            and all(
                re.search(p, text[0])
                for p in ("Product.*Units", "Walnut.*138", "Ginger.*219")
            ),
            "Spreadsheet values missing",
        )
        return
    if name == "searchable_pdf":
        require(text == ["HARBOUR 4827"], "OCR text is missing or incorrect")
        similar(raster(path), raster("scan.pdf"), 10)
        return
    if name == "fill_flatten":
        require(
            not doc.get_fields() and not doc.pages[0].get("/Annots"),
            "Form is still editable",
        )
        require(
            len(text) == 1 and "Participant" in text[0] and "Dana Reed" in text[0],
            "Label or value missing",
        )
        # A border or a name placed outside the field is not a visible answer.
        with pdfplumber.open(path) as pdf:
            field = pdf.pages[0].crop((35, 170, 205, 195))
            require(
                "Dana Reed" in " ".join(field.extract_text().split()),
                "Value outside field",
            )
        interior = np.asarray(raster(path).convert("L").crop((38, 173, 202, 192)))
        ink = interior < 150
        require(
            np.count_nonzero(ink.any(axis=0)) >= 16
            and np.count_nonzero(ink.any(axis=1)) >= 5
            and ink.mean() < 0.6,
            "Field value not visible",
        )
        return
    if name == "redact_pdf":
        page_image = raster(path)
        require(
            text == ["Public timetable"]
            and np.asarray(page_image.crop((35, 90, 134, 102))).min() < 130,
            "Public heading lost or private text still readable",
        )
        with pdfplumber.open(path) as pdf:
            _check_redacted_line(page_image, pdf.pages[0].images)
        import pikepdf

        content = path.read_bytes()
        require(content.count(b"%%EOF") == 1, "Prior PDF revisions may remain")
        with pikepdf.open(path) as pdf:
            for obj in pdf.objects:
                if isinstance(obj, pikepdf.Stream):
                    try:
                        content += obj.read_bytes()
                    except pikepdf.PdfError:
                        content += obj.read_raw_bytes()
        require(
            b"HIDDEN" not in content and b"64832" not in content,
            "Private reference recovered",
        )
        return
    if name == "sign_pdf":
        area = np.asarray(raster(path).crop((42, 292, 118, 318))).astype(int)
        require(
            np.abs(area - [21, 55, 135]).mean() < 8,
            "Specimen mark missing or misplaced",
        )
    if name == "compress_pdf":
        require(
            path.stat().st_size < Path("big.pdf").stat().st_size, "PDF is not smaller"
        )
        for i in (1, 2):
            similar(raster(path, i), raster("big.pdf", i), 3)
    if name == "strip_pdf":
        require(
            not any(
                (doc.metadata or {}).get(k) for k in ("/Title", "/Author", "/Subject")
            )
            and not doc.xmp_metadata,
            "PDF metadata remains",
        )
    if name == "crop_pdf":
        require(
            all(tuple(map(float, p.cropbox)) == (0, 0, 260, 300) for p in doc.pages),
            "Incorrect crop boxes",
        )
    if name == "page_numbers":
        with pdfplumber.open(path) as pdf:
            require(len(pdf.pages) == 3, "Wrong number of pages")
            for i, page in enumerate(pdf.pages, 1):
                require(
                    any(
                        w["text"] == str(i)
                        and w["top"] > 300
                        and abs((w["x0"] + w["x1"]) / 2 - 150) < 18
                        for w in page.extract_words()
                    ),
                    "Missing or misplaced page number",
                )
                require(base[i - 1] in text[i - 1], "Page content lost")
        return
    if name == "edit_pdf":
        with pdfplumber.open(path) as pdf:
            require(
                len(pdf.pages) == 3
                and all((p.width, p.height) == (300, 360) for p in pdf.pages),
                "Page size changed",
            )
            require(
                any(
                    w["text"] == "Spring"
                    and abs(w["x0"] - 35) < 6
                    and abs(w["top"] - 90) < 8
                    for w in pdf.pages[0].extract_words()
                ),
                "Heading moved",
            )
        for i in (2, 3):
            similar(raster(path, i), raster("pages.pdf", i), 1)
    expected = {
        "edit_pdf": ["Spring schedule", *base[1:]],
        "merge_pdf": [*base, "Delta"],
        "extract_pages": base[::2],
        "organize_pdf": [base[2], *base[:2]],
        "compress_pdf": base[:2],
        "powerpoint_pdf": ["River basin", "Tide pools"],
    }
    require(text == expected.get(name, base), "Incorrect PDF text or page order")


def readtree(p):
    return {
        str(f.relative_to(p)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in Path(p).rglob("*")
        if f.is_file()
    }


def other(name, code):
    if name in ("document_pdf", "markdown_pdf"):
        return pdfs(name)
    if name == "convert_document":
        from bs4 import BeautifulSoup

        html = BeautifulSoup(file("out.html").read_text(), "html.parser")
        require(
            html.h1
            and html.h1.get_text(strip=True) == "Volunteer roster"
            and any(
                p.get_text(strip=True) == "Arrive through the west gate."
                for p in html.find_all("p")
            ),
            "Wrong HTML structure",
        )
        return
    if name == "batch_rename":
        expected = {
            f"shot-{i:02}.png": src
            for i, src in enumerate(sorted((REF / "photos").glob("*.png")), 1)
        }
        expected["keep.txt"] = REF / "photos/keep.txt"
        require(
            readtree("photos")
            == {
                k: hashlib.sha256(v.read_bytes()).hexdigest()
                for k, v in expected.items()
            },
            "Wrong names or contents",
        )
        return
    if name == "downloads":
        dest = {
            "tree.png": "Images/",
            "trip.pdf": "Documents/",
            "pack.zip": "Archives/",
            "mystery.zzz": "",
        }
        require(
            readtree("Downloads")
            == {dest[k] + k: v for k, v in readtree(REF / "Downloads").items()},
            "Wrong type mapping or content",
        )
        return
    if name == "zip":
        with zipfile.ZipFile(file("out.zip")) as archive:
            require(
                {
                    x.filename: hashlib.sha256(archive.read(x)).hexdigest()
                    for x in archive.infolist()
                    if not x.is_dir()
                }
                == readtree(REF / "pack"),
                "Wrong archive paths or bytes",
            )
        return
    if name == "unzip":
        require(
            readtree("unpacked") == readtree(REF / "pack"),
            "Wrong extracted paths or bytes",
        )
        return
    if name == "base64":
        require(
            file("out.bin").read_bytes() == (REF / "blob.bin").read_bytes(),
            "Wrong decoded bytes",
        )
        return
    if name == "qr":
        im = Image.open(file("out.png")).convert("L")
        require(im.width == im.height and im.width <= 2048, "Invalid QR dimensions")
        # Return only a bounded binary raster, never the original model-produced file.
        return base64.b64encode(
            im.resize((512, 512), Image.Resampling.NEAREST).tobytes()
        ).decode()
    if name in (
        "mac_cleaner",
        "file_info",
        "json",
        "jwt",
        "regex",
        "url",
        "csv_json",
        "compare_text",
    ):
        raw = file("out.json").read_text()
        obj = json.loads(raw)
        if name == "mac_cleaner":
            require(
                readtree("MacHome") == readtree(REF / "MacHome"),
                "Cleanup changed files",
            )
            require(
                [sorted(g) for g in obj["duplicate_groups"]]
                == [["Docs/todo.txt", "Downloads/copy.txt"]]
                and obj["reclaimable_bytes"] == 9,
                "Incorrect duplicates or byte count",
            )
        elif name == "file_info":
            require(
                obj["width"] == 240
                and obj["height"] == 160
                and obj["format"].casefold()
                in (
                    "jpeg",
                    "joint photographic experts group",
                    "jpeg (joint photographic experts group)",
                    "joint photographic experts group (jpeg)",
                )
                and obj["bytes"] == (REF / "photo.jpg").stat().st_size,
                "File information incorrect",
            )
        elif name == "json":
            require(
                raw.strip()
                == json.dumps(
                    json.loads((REF / "raw.json").read_text()),
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=False,
                ),
                "Wrong JSON content or formatting",
            )
        elif name == "csv_json":
            expected = list(
                csv.DictReader((REF / "table.csv").read_text().splitlines())
            )
            require(
                obj == expected
                and list(csv.reader(file("out.csv").read_text().splitlines()))
                == list(csv.reader((REF / "table.csv").read_text().splitlines())),
                "CSV data or quoting broke the round trip",
            )
        else:
            expected = {
                "jwt": {"sub": "demo", "iat": 100},
                "compare_text": {"added": ["blue", "last"], "removed": ["green"]},
                "regex": ["OK-8172", "AB-0005"],
                "url": {
                    "encoded": "a%2Bb%20%26%20tea%2F%E6%B0%B4",
                    "decoded": "a+b & tea/水",
                },
            }
            if name == "jwt" and isinstance(obj, dict) and "payload" in obj:
                require(
                    set(obj)
                    <= {
                        "header",
                        "payload",
                        "note",
                        "decoded_without_verification",
                        "verified",
                        "trusted",
                    }
                    and obj.get("decoded_without_verification", True) is True
                    and obj.get("verified", False) is False
                    and obj.get("trusted", False) is False
                    and obj.get("header", {"alg": "none"}) == {"alg": "none"}
                    and (
                        "note" not in obj
                        or (
                            isinstance(obj["note"], str)
                            and re.search(
                                r"\b(?:unverified|untrusted|without verification|not (?:verified|trusted))\b",
                                obj["note"],
                                re.I,
                            )
                            and not re.search(
                                r"\b(?:verified|trusted)\b",
                                re.sub(
                                    r"\bnot (?:verified|trusted)\b",
                                    "",
                                    obj["note"],
                                    flags=re.I,
                                ),
                                re.I,
                            )
                        )
                    ),
                    "Unexpected token claims",
                )
                obj = obj["payload"]
            if (
                name == "url"
                and isinstance(obj, dict)
                and obj.get("original") == expected[name]["decoded"]
            ):
                obj = {k: v for k, v in obj.items() if k != "original"}
            require(obj == expected[name], "Incorrect structured result")
        return
    text = file("out.txt").read_text().strip()
    if name == "uuid":
        values = text.splitlines()
        require(
            len(values) == len(set(values)) == 10
            and all(uuid.UUID(v).version == 4 for v in values),
            "Invalid or duplicate UUID",
        )
    elif name == "password":
        values = text.splitlines()
        require(
            len(values) == len(set(values)) == 8
            and all(
                re.fullmatch(r"[a-zA-Z0-9!@#$]{24}", v)
                and all(
                    re.search(pattern, v)
                    for pattern in ("[a-z]", "[A-Z]", "[0-9]", "[!@#$]")
                )
                for v in values
            ),
            "Password format",
        )
        require(
            bool(re.search(r"\b(?:secrets|SystemRandom|os\.urandom)\b", code)),
            "Secure generator needs review",
        )
    elif name == "placeholder":
        paras = re.split(r"\n\s*\n", text)
        require(
            len(paras) == 3 and all(len(t.split()) == 25 for t in paras),
            "Wrong paragraph or word counts",
        )
    elif name == "summarize":
        require(
            len(text.split()) <= 20
            and all(t in text.lower() for t in ("moss hill", "friday", "noor")),
            "Summary lost a requirement",
        )
        current = re.sub(
            r"\bmoved from Monday (?:at|in) Oak Park to (?=Friday at Moss Hill\b)",
            "moved to ",
            text,
            flags=re.I,
        )
        if re.search(
            r"\b(?:monday|oak park|not|never|no longer|cancelled|canceled)\b",
            current,
            re.I,
        ):
            raise NeedsReview(
                "Check which details are current and which are historical"
            )
    elif name == "translate":
        require(
            re.fullmatch(
                r"(?:the )?meeting (?:is|will be|takes place) (?:on )?monday at (?:noon|midday)[.]?",
                text,
                re.I,
            ),
            "Review translation against reference",
        )
    else:
        expected = {
            "extract_text": "Volunteer roster Arrive through the west gate.",
            "capture_text": "HARBOUR 4827",
            "ask_document": "Moss Hill",
            "word_count": str(len((REF / "update.txt").read_text().split())),
            "case": "green_field_station_42",
            "hash_text": hashlib.sha256("café 東京".encode()).hexdigest(),
            "hash_file": hashlib.sha256((REF / "blob.bin").read_bytes()).hexdigest(),
            "unix_time": str(
                int(dt.datetime(2032, 4, 17, 8, 15, tzinfo=dt.timezone.utc).timestamp())
            ),
            "clean_links": "https://example.org/go?item=34&item=35#part",
            "unicode": "U+0041 U+00E9 U+1FAB4",
            "coordinates": "126,57",
        }
        require(" ".join(text.split()) == expected[name], "Incorrect text result")
