"""Bounded input facts. Run only in the VM, after the owner has shared the selected inputs."""


def describe(path, output=False):
    import json
    import subprocess
    from pathlib import Path

    path = Path(path)
    ext = path.suffix.lower()
    facts = {}
    if path.is_dir():
        from itertools import islice

        facts["entries"] = sorted(p.name[:100] for p in islice(path.iterdir(), 20))
    elif ext in {".png", ".webp", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".ico", ".icns"}:
        from PIL import Image

        with Image.open(path) as image:
            facts.update(format=image.format, size=image.size, mode=image.mode)
            # A camera may store the pixels sideways. Keep the original dimensions
            # for pixel operations and describe how the viewer presents the photo.
            # Do not read pixel data or include camera identifiers or coordinates.
            if image.info.get("exif") and image.format in {"JPEG", "PNG", "WEBP"}:
                try:
                    tags = image.getexif()
                    orientation = tags.get(274)
                    if type(orientation) is int and 2 <= orientation <= 8:
                        facts["exif_orientation"] = orientation
                        facts["display_size"] = image.size[::-1] if orientation >= 5 else image.size
                    fields = []
                    if 271 in tags or 272 in tags:
                        fields.append("camera")
                    if 34853 in tags:
                        fields.append("GPS")
                    if fields:
                        facts["exif_fields"] = fields
                except (OSError, ValueError, TypeError, SyntaxError):
                    facts["warning"] = "Could not read the photo metadata."
            if image.format in {"ICO", "ICNS"}:
                # ICNS represents a retina image in points plus scale. Report
                # physical pixels so variants can be compared across formats.
                sizes = image.info.get("sizes", ())
                facts["pixel_sizes"] = sorted({
                    (w * scale, h * scale) for w, h, scale in
                    (s if len(s) == 3 else (*s, 1) for s in sizes)
                })[:32]
            if output:
                expected = {".jpg": "JPEG", ".jpeg": "JPEG"}.get(ext, ext[1:].upper())
                if image.format != expected:
                    facts["warning"] = f"File extension {ext} contains {image.format} data."
                image.verify()
    elif ext in {".mp4", ".mov", ".webm", ".mkv", ".wav", ".mp3", ".m4a", ".flac"}:
        fields = "codec_name,width,height,r_frame_rate,sample_rate"
        if output:
            fields += ",duration,nb_frames"
        info = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-of",
                "json",
                "-show_entries",
                "format=duration:stream=" + fields,
                "-i",
                str(path),
            ],
            capture_output=True,
            timeout=4,
            check=True,
        )
        data = json.loads(info.stdout)
        facts.update(
            duration=data["format"].get("duration"), streams=data["streams"][:4]
        )
        if output:
            from fractions import Fraction

            durations = [
                float(v["duration"]) for v in facts["streams"] if "duration" in v
            ]
            video = next((v for v in facts["streams"] if "width" in v), None)
            if (
                video
                and durations
                and video.get("r_frame_rate") not in (None, "0/0", "0/1")
            ):
                fps = float(Fraction(video["r_frame_rate"]))
                if (max(durations) - min(durations)) * fps > 1:
                    facts["warning"] = (
                        "Stream lengths differ by more than a frame. Check frame rate, timestamps and sync."
                    )
                if video["width"] * video["height"] <= 2_100_000:
                    # Measure the brightest neutral pixel in samples. A luma-only maximum
                    # can mistake a vivid color for white.
                    import numpy as np

                    sample = subprocess.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-protocol_whitelist",
                            "file,pipe",
                            "-i",
                            str(path),
                            "-vf",
                            "fps=2",
                            "-frames:v",
                            "6",
                            "-pix_fmt",
                            "rgb24",
                            "-f",
                            "rawvideo",
                            "-",
                        ],
                        capture_output=True,
                        check=True,
                        timeout=8,
                    )
                    frames = np.frombuffer(sample.stdout, np.uint8).reshape(
                        -1, video["height"], video["width"], 3
                    )
                    facts["peak_min_rgb_per_half_second"] = (
                        frames.min(axis=3).max(axis=(1, 2)).tolist()
                    )
    elif ext in {".zip", ".docx", ".xlsx", ".pptx"}:
        import zipfile
        from xml.etree import ElementTree

        # Properties only. Never extract members or include document contents in the inventory.
        facts["bytes"] = path.stat().st_size
        if facts["bytes"] > 128 * 1024**2:
            if output:
                facts["warning"] = "Archive exceeds the automatic inspection limit."
            return facts
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) > 4096 or sum(item.file_size for item in entries) > 128 * 1024**2:
                if output:
                    facts["warning"] = "Archive exceeds the automatic inspection limit."
                return facts
            names = {item.filename for item in entries}
            if len(names) != len(entries):
                return {**facts, "warning": "Duplicate archive entries."}
            if any(item.flag_bits & 1 for item in entries):
                facts["encrypted"] = True
                if output:
                    facts["warning"] = "Encrypted contents could not be checked."
                return facts
            if output and archive.testzip() is not None:
                return {**facts, "warning": "An archive entry failed its integrity check."}
            if ext == ".zip":
                facts["files"] = sum(not item.is_dir() for item in entries)
                return facts
            member, root, elements = {
                ".docx": ("word/document.xml", "document", {"p": "paragraphs", "tbl": "tables"}),
                ".xlsx": ("xl/workbook.xml", "workbook", {"sheet": "sheets"}),
                ".pptx": ("ppt/presentation.xml", "presentation", {"sldId": "slides"}),
            }[ext]
            if member not in names or "[Content_Types].xml" not in names:
                return {**facts, "warning": "Missing Office document structure."}
            if archive.getinfo(member).file_size > 4 * 1024**2:
                if output:
                    facts["warning"] = "Document XML exceeds the automatic inspection limit."
                return facts
            doc = ElementTree.fromstring(archive.read(member))
            if doc.tag.rsplit("}", 1)[-1] != root:
                return {**facts, "warning": "Unexpected Office document structure."}
            for tag, label in elements.items():
                facts[label] = sum(1 for _ in doc.iterfind(".//{*}" + tag))
    elif ext == ".pdf":
        from pypdf import PdfReader

        doc = PdfReader(path)
        if doc.is_encrypted:
            return {"encrypted": True}
        facts["pages"] = len(doc.pages)
        if doc.pages:
            first = doc.pages[0]
            facts["first_page_points"] = [
                float(first.mediabox.width),
                float(first.mediabox.height),
            ]
            fields = doc.get_fields() or {}
            facts["form"] = bool(fields)
            if fields:
                facts["field_names"] = [str(key)[:80] for key in list(fields)[:20]]
            if output:
                facts["annotations_first_20_pages"] = sum(
                    len(page["/Annots"]) if "/Annots" in page else 0
                    for page in doc.pages[:20]
                )
                facts["text_sample"] = (first.extract_text() or "")[:220]
                # Text drawn on top of another line can look correct but leave the old layer intact.
                import pdfplumber

                with pdfplumber.open(path) as pdf:
                    chars = [
                        c
                        for c in pdf.pages[0].chars[:500]
                        if c["text"].strip() and c["width"] > 0
                    ]
                    overlaps = 0
                    for i, a in enumerate(chars):
                        for b in chars[max(0, i - 80) : i]:
                            width = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
                            if abs(a["top"] - b["top"]) < 1 and width > 0.6 * min(
                                a["width"], b["width"]
                            ):
                                overlaps += 1
                                break
                    if overlaps >= 2:
                        facts["warning"] = (
                            "Overlapping text detected. Check for old content beneath new text."
                        )
    elif (
        output
        and ext in {".txt", ".md", ".csv", ".json"}
        and path.stat().st_size <= 1_000_000
    ):
        import re

        text = path.read_text(encoding="utf-8")
        facts.update(
            words=len(text.split()),
            paragraph_words=[
                len(v.split()) for v in re.split(r"\n\s*\n", text.strip())[:12]
            ],
        )
        if ext == ".json":
            value = json.loads(text)
            facts["json_type"] = type(value).__name__
            if isinstance(value, dict):
                facts["keys"] = list(value)[:20]
    else:
        facts["bytes"] = path.stat().st_size
    return facts
