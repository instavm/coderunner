"""PDF operations for the offline Python workspace."""

import os
import tempfile
from pathlib import Path

from pypdf import PdfReader, PdfWriter


def _open(source, *, inspect_only=False):
    doc = PdfReader(source)
    if doc.is_encrypted:
        raise ValueError("Unlock the PDF first")
    form = doc.root_object.get("/AcroForm")
    if inspect_only and form is None and "/Perms" not in doc.root_object:
        return doc, {}
    if not form or "/XFA" in form.get_object() or "/Perms" in doc.root_object:
        raise ValueError("Expected an unsigned, standard PDF text form")
    items = doc.get_fields()
    if not items or any(item.get("/FT") != "/Tx" for item in items.values()):
        raise ValueError(
            "Only text fields are supported. Check for buttons or signatures."
        )
    if any(int(item.get("/Ff", 0)) & (1 << 13) for item in items.values()):
        raise ValueError("Password fields are unsupported")
    return doc, items


def fields(source):
    """List text field names without stored answers. Plain pages have none."""
    return list(_open(source, inspect_only=True)[1])


def fill_form(source, destination, values, *, flatten=False):
    """Fill named text fields, optionally rendering the entire form into the page content."""
    target = Path(destination)
    if target.exists():
        raise FileExistsError(target)
    doc, items = _open(source)
    if (
        not isinstance(values, dict)
        or not values
        or not all(isinstance(v, str) for v in values.values())
    ):
        raise ValueError("Supply a nonempty dictionary of field names and text values")
    for name, value in values.items():
        if name not in items:
            raise ValueError(
                f"Unknown field {name!r}. Available fields: {list(items)[:30]}"
            )
        if int(items[name].get("/Ff", 0)) & 1:
            raise ValueError(f"Read-only field: {name}")
        if len(value) > int(items[name].get("/MaxLen", len(value))):
            raise ValueError(f"Value exceeds field length: {name}")

    expected = {name: str(item.get("/V", "")) for name, item in items.items()}
    expected.update(values)
    writer = PdfWriter(clone_from=doc)
    writer.update_page_form_field_values(
        None, expected if flatten else values, auto_regenerate=False, flatten=flatten
    )
    if flatten:
        writer.remove_annotations(subtypes="/Widget")
        del writer.root_object["/AcroForm"]
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        saved = Path(folder) / "result.pdf"
        writer.write(saved)
        check = PdfReader(saved)
        if len(check.pages) != len(doc.pages):
            raise ValueError("Page count changed")
        if flatten:
            if check.get_fields() or any(
                a.get_object().get("/Subtype") == "/Widget"
                for page in check.pages
                for a in page.get("/Annots", [])
            ):
                raise ValueError("Editable fields remain")
            _check_positions(doc, saved, expected)
        else:
            actual = check.get_fields() or {}
            if set(actual) != set(expected) or any(
                str(actual[k].get("/V", "")) != v for k, v in expected.items()
            ):
                raise ValueError("Saved field values differ")
        # Publish only a verified file. A concurrent writer must never be overwritten.
        os.link(saved, target)


def _check_positions(doc, saved, expected):
    """A value appearing in a label or on the wrong page must not count."""
    import pdfplumber

    verified = set()
    with pdfplumber.open(saved) as rendered:
        for original, page in zip(doc.pages, rendered.pages, strict=True):
            for annotation in original.get("/Annots", []):
                widget = annotation.get_object()
                if widget.get("/Subtype") != "/Widget":
                    continue
                field = widget
                names = []
                for _ in range(32):
                    if "/T" in field:
                        names.append(str(field["/T"]))
                    if "/Parent" not in field:
                        break
                    field = field["/Parent"]
                name = ".".join(reversed(names))
                if (
                    name not in expected
                    or page.rotation
                    or int(widget.get("/F", 0)) & 35
                ):
                    raise ValueError(f"Unsupported, rotated or hidden field: {name}")
                left, bottom, right, top = map(float, widget["/Rect"])
                area = (left, page.height - top, right, page.height - bottom)
                text = page.crop(area).extract_text() or ""
                if "".join(expected[name].split()) not in "".join(text.split()):
                    raise ValueError(f"Could not verify flattened text for {name}")
                verified.add(name)
    if verified != set(expected):
        raise ValueError("Could not locate every field on the saved pages")


def lines(source):
    """Return the extracted text lines of a plain PDF, in page order."""
    import pdfplumber

    with pdfplumber.open(source) as doc:
        return [
            line["text"] for page in doc.pages for line in page.extract_text_lines()
        ]


def edit_lines(source, destination, replacements):
    """Rebuild plain text pages from retained lines. An empty replacement omits that line.

    This intentionally refuses complex layouts. Only explicit, unique, whole lines
    are accepted, never a pattern, guess, or region that could miss hidden content.
    """
    import pdfplumber
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.pdfbase.pdfmetrics import stringWidth, standardFonts

    target = Path(destination)
    if target.exists():
        raise FileExistsError(target)
    if (
        not isinstance(replacements, dict)
        or not replacements
        or any(
            not isinstance(k, str)
            or not k
            or not isinstance(v, str)
            or (v and (not v.isprintable() or not v.strip()))
            for k, v in replacements.items()
        )
    ):
        raise ValueError(
            "Provide a mapping of complete lines to single-line replacements"
        )
    original = PdfReader(source)
    if original.is_encrypted or any(
        k in original.root_object for k in ("/AcroForm", "/Perms", "/OCProperties")
    ):
        raise ValueError("Only unlocked, unsigned text pages are supported")
    with (
        pdfplumber.open(source) as doc,
        tempfile.TemporaryDirectory(dir=target.parent) as folder,
    ):
        saved = Path(folder) / "result.pdf"
        canvas = Canvas(str(saved), invariant=True)
        expected = []
        found = set()
        for page, raw in zip(doc.pages, original.pages, strict=True):
            if (
                page.rotation
                or page.images
                or page.lines
                or page.rects
                or page.curves
                or raw.get("/Annots")
                or raw.cropbox != raw.mediabox
                or list(raw.mediabox.lower_left) != [0, 0]
            ):
                raise ValueError("Page contains unsupported layout or non-text content")
            contents = raw.get_contents()
            if contents is not None and any(
                op
                not in {
                    b"BT",
                    b"ET",
                    b"Tf",
                    b"TL",
                    b"Tm",
                    b"Td",
                    b"T*",
                    b"Tj",
                    b"TJ",
                    b"cm",
                    b"q",
                    b"Q",
                }
                for _, op in contents.operations
            ):
                raise ValueError("Unsupported PDF drawing or hidden text")
            canvas.setPageSize((page.width, page.height))
            page_text = []
            for line in page.extract_text_lines():
                text = line["text"]
                if text in replacements:
                    if text in found:
                        raise ValueError(
                            "Ambiguous line. The same text appears more than once"
                        )
                    found.add(text)
                    text = replacements[text]
                    if not text:
                        continue
                char = line["chars"][0]
                font, size = char["fontname"], char["size"]
                x, baseline = char["x0"], char["matrix"][5]
                if (
                    font not in standardFonts
                    or font in ("Symbol", "ZapfDingbats")
                    or any(
                        c["fontname"] != font
                        or abs(c["size"] - size) > 0.05
                        or tuple(c["matrix"][:4]) != (1, 0, 0, 1)
                        or abs(c["matrix"][5] - baseline) > 0.05
                        or c["non_stroking_color"] not in (None, 0, (0,), (0, 0, 0))
                        for c in line["chars"]
                    )
                ):
                    raise ValueError("Only simple, horizontal black text is supported")
                if (
                    x < 0
                    or x + stringWidth(text, font, size) > page.width
                    or not 0 < baseline < page.height
                ):
                    raise ValueError("Text does not fit on the page")
                canvas.setFont(font, size)
                canvas.drawString(x, baseline, text)
                page_text.append(text)
            expected.append(page_text)
            canvas.showPage()
        if found != replacements.keys():
            raise ValueError(
                "No exact match for every requested line. Check lines(source)"
            )
        canvas.save()
        with pdfplumber.open(saved) as result:
            actual = [
                [line["text"] for line in p.extract_text_lines()] for p in result.pages
            ]
            if actual != expected:
                raise ValueError("Saved text did not match the requested edits")
            for old, new in replacements.items():
                if not new and any(old in text for page in actual for text in page):
                    raise ValueError("Removed text still occurs in the output")
        os.link(saved, target)


def _plain_document(source):
    doc = PdfReader(source)
    if doc.is_encrypted:
        raise ValueError("Unlock the PDF first")
    if "/Perms" in doc.root_object or "/AcroForm" in doc.root_object:
        raise ValueError("Use an unsigned document without interactive forms")
    if not doc.pages:
        raise ValueError("Empty PDF")
    return doc


def _render(page, scale):
    width, height = page.get_size()
    if not (0 < width * scale <= 12000 and 0 < height * scale <= 12000
            and width * height * scale**2 <= 20000000):
        raise ValueError("Page too large to render safely at this resolution")
    bitmap = page.render(scale=scale)
    try:
        return bitmap.to_pil().convert("RGB")
    finally:
        bitmap.close()


def _verify_copy(source, saved, original, added):
    """Check each page in the VM before publishing. OCR confidence is separate."""
    import pypdfium2 as pdfium
    from PIL import ImageChops

    copy = PdfReader(saved)
    if len(copy.pages) != len(original.pages):
        raise ValueError("Saved page count changed")
    with pdfium.PdfDocument(source) as before, pdfium.PdfDocument(saved) as after:
        for n, page in enumerate(copy.pages):
            text = (page.extract_text() or "").strip()
            if n in added:
                if not text:
                    raise ValueError(f"No searchable text on page {n + 1}")
            elif text != (original.pages[n].extract_text() or "").strip():
                raise ValueError(f"Text changed on page {n + 1}")
            left, right = before[n], after[n]
            try:
                a, b = _render(left, 1), _render(right, 1)
                if a.size != b.size or ImageChops.difference(a, b).getbbox():
                    raise ValueError(f"Appearance changed on page {n + 1}")
            finally:
                left.close()
                right.close()


def compress(source, destination):
    """Losslessly repack PDF streams. Refuse to publish a larger or changed result."""
    import pikepdf

    source, target = Path(source), Path(destination)
    original = _plain_document(source)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        saved = Path(folder) / "result.pdf"
        with pikepdf.Pdf.open(source) as doc:
            doc.save(saved, compress_streams=True, recompress_flate=True,
                     object_stream_mode=pikepdf.ObjectStreamMode.generate)
        size = saved.stat().st_size
        if size >= source.stat().st_size:
            raise ValueError("Lossless compression did not make this file smaller")
        _verify_copy(source, saved, original, set())
        os.link(saved, target)
        return {"pages": len(original.pages), "bytes": size, "saved_bytes": source.stat().st_size - size}


def ocr(source, destination, *, language="eng"):
    """Add invisible text to scanned pages locally. Retain existing text and page images."""
    import io
    import re
    import shutil
    import subprocess
    import pypdfium2 as pdfium
    from pypdf import Transformation

    if not isinstance(language, str) or not re.fullmatch(r"[A-Za-z0-9_+]{1,48}", language):
        raise ValueError("Expected installed Tesseract language codes")
    if not shutil.which("tesseract"):
        raise FileNotFoundError("Tesseract is unavailable in this workspace. No OCR copy was created.")
    source, target = Path(source), Path(destination)
    doc = _plain_document(source)
    writer = PdfWriter(clone_from=doc)
    added = set()
    with pdfium.PdfDocument(source) as pdf:
        for n, page in enumerate(writer.pages):
            if (page.extract_text() or "").strip():
                continue
            if (page.rotation or page.cropbox != page.mediabox or tuple(page.mediabox.lower_left) != (0, 0)
                    or page.user_unit != 1):
                raise ValueError(f"Normalize the orientation and bounds of page {n + 1} first")
            original = pdf[n]
            try:
                image = _render(original, 250 / 72)
            finally:
                original.close()
            data = io.BytesIO()
            image.save(data, "PNG")
            result = subprocess.run(
                ["tesseract", "stdin", "stdout", "-l", language, "--dpi", "250", "-c", "textonly_pdf=1", "pdf"],
                input=data.getvalue(), capture_output=True, timeout=45,
            )
            if result.returncode:
                raise ValueError(f"OCR failed on page {n + 1}. Check the installed languages")
            layer = PdfReader(io.BytesIO(result.stdout)).pages[0]
            if not (layer.extract_text() or "").strip():
                raise ValueError(f"No text recognized on page {n + 1}")
            scale = Transformation().scale(float(page.mediabox.width) / float(layer.mediabox.width),
                                           float(page.mediabox.height) / float(layer.mediabox.height))
            page.merge_transformed_page(layer, scale)
            added.add(n)
    if not added:
        raise ValueError("All pages already have text")
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        saved = Path(folder) / "result.pdf"
        writer.write(saved)
        _verify_copy(source, saved, doc, added)
        os.link(saved, target)
    return {"pages": len(doc.pages), "pages_with_added_text": len(added)}
