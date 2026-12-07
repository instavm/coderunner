"""Draw the files set's PDFs (coderunner/server/filedata.py) and check them: run where ReportLab, pikepdf and
pdftotext are installed (the sandbox VM has all three), then copy the folder it writes over
coderunner/models/fixtures/files.

    python3 make_file_fixtures.py OUT        (with filedata.py beside it, or the checkout on PYTHONPATH)

Each statement is drawn with ReportLab and saved by pikepdf with real PDF encryption (AES-256, revision 6): a
user password that the request gives (OTHER_PASSWORD for one Copperfield statement) and an owner password no
task is given. The invoices and the card terms are not encrypted. Every file is then read back: an encrypted one
must refuse a wrong password and open with its own, and pdftotext must find every printed line of it, so what
the set grades against is what the pages say. manifest.json records each file's hash and which password opens
it; tests/test_filesuite.py checks the committed files against it and against filedata.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile

try:
    from coderunner.server import filedata
except ImportError:                     # run in the sandbox with filedata.py copied beside this script
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import filedata

import pikepdf
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

MARGIN, ROW = 54, 13
WIDTH, HEIGHT = letter


def _columns(columns: tuple) -> list[float]:
    """Where each column starts (the last, the amounts, is aligned on its right edge there)."""
    usable = WIDTH - 2 * MARGIN
    if len(columns) == 4:
        return [0, 58, 270, usable]
    return [0, 330, usable] if columns[0] == "Item" else [0, 80, usable]


def draw(blocks: list[tuple], path: pathlib.Path, title: str) -> None:
    page = canvas.Canvas(str(path), pagesize=letter, invariant=1)
    page.setTitle(title)
    page.setAuthor("coderunner test fixtures")
    y = HEIGHT - MARGIN

    def room(needed: float) -> None:
        nonlocal y
        if y - needed < MARGIN:
            page.showPage()
            y = HEIGHT - MARGIN

    for block in blocks:
        kind = block[0]
        if kind == "title":
            room(24)
            page.setFont("Helvetica-Bold", 16)
            page.drawString(MARGIN, y - 16, block[1])
            y -= 28
        elif kind == "heading":
            room(22)
            y -= 6
            page.setFont("Helvetica-Bold", 11)
            page.drawString(MARGIN, y - 11, block[1])
            y -= 17
        elif kind in ("text", "small"):
            room(ROW)
            page.setFont("Helvetica-Oblique" if kind == "small" else "Helvetica", 7 if kind == "small" else 9.5)
            page.drawString(MARGIN, y - 10, block[1])
            y -= ROW + (4 if kind == "small" else 0)
        elif kind == "table":
            _, columns, rows, right = block
            xs = _columns(columns)
            for number, row in enumerate([columns, *rows]):
                room(ROW)
                page.setFont("Helvetica-Bold" if number == 0 else "Helvetica", 9)
                for index, (x, cell) in enumerate(zip(xs, row, strict=False)):
                    if index == right:
                        page.drawRightString(MARGIN + x, y - 10, cell)
                    else:
                        page.drawString(MARGIN + x, y - 10, cell)
                y -= ROW
            y -= 4
    page.showPage()
    page.save()


def printed_lines(blocks: list[tuple]) -> list[list[str]]:
    """What a reader must find on the pages: each line of text, and each table row as its cells in order."""
    found = []
    for block in blocks:
        if block[0] in ("title", "heading", "text", "small"):
            found.append([block[1]])
        elif block[0] == "table":
            found += [[cell for cell in row if cell] for row in [block[1], *block[2]]]
    return found


def _squeeze(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def verify(path: pathlib.Path, blocks: list[tuple], password: str) -> None:
    if password:
        for wrong in ("", "password", filedata.PASSWORD if password != filedata.PASSWORD else filedata.OTHER_PASSWORD):
            try:
                pikepdf.open(path, password=wrong).close()
            except pikepdf.PasswordError:
                continue
            raise SystemExit(f"{path.name} opens with the wrong password {wrong!r}")
    with pikepdf.open(path, password=password) as pdf:
        if bool(password) != pdf.is_encrypted:
            raise SystemExit(f"{path.name}: encrypted is {pdf.is_encrypted}, expected {bool(password)}")
        if password and pdf.encryption.R != 6:
            raise SystemExit(f"{path.name}: encryption revision {pdf.encryption.R}, expected 6 (AES-256)")
        with tempfile.TemporaryDirectory() as tmp:
            plain = pathlib.Path(tmp) / "plain.pdf"
            pdf.save(plain)
            text = subprocess.run(["pdftotext", "-layout", str(plain), "-"], capture_output=True, text=True,
                                  check=True).stdout
    lines = [_squeeze(line) for line in text.splitlines()]
    for cells in printed_lines(blocks):
        pattern = re.compile(".*?".join(re.escape(_squeeze(cell)) for cell in cells))
        if not any(pattern.search(line) for line in lines):
            raise SystemExit(f"{path.name}: pdftotext does not find the line {cells}")


def main(out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": filedata.SEED, "files": {}}
    names = {filedata.PASSWORD: "PASSWORD", filedata.OTHER_PASSWORD: "OTHER_PASSWORD", "": ""}
    for name, (blocks, password) in sorted(filedata.pdf_fixtures().items()):
        target = out / name
        with tempfile.TemporaryDirectory() as tmp:
            drawn = pathlib.Path(tmp) / "drawn.pdf"
            draw(blocks, drawn, pathlib.Path(name).stem)
            with pikepdf.open(drawn) as pdf:
                if password:
                    # Encrypted output has a random ID and salt each time: the committed bytes are what counts.
                    pdf.save(target, encryption=pikepdf.Encryption(user=password, owner=filedata.OWNER_PASSWORD, R=6))
                else:
                    pdf.save(target, deterministic_id=True)
        verify(target, blocks, password)
        data = target.read_bytes()
        manifest["files"][name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                                   "encrypted": bool(password), "opens_with": names[password]}
        print(f"{name}: {len(data)} bytes, {'opens with ' + names[password] if password else 'not encrypted'}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(pathlib.Path(sys.argv[1]))
