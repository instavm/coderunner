"""Deterministic synthetic inputs. Run only inside an isolated guest."""

import base64
import random
import shutil
import subprocess
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def run(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, timeout=35).stdout


def inputs():
    from reportlab.pdfgen.canvas import Canvas
    from pypdf import PdfReader, PdfWriter
    from docx import Document
    from openpyxl import Workbook
    from pptx import Presentation

    for name, duration, note, video in [
        ("clip.mp4", 4, 440, "testsrc2=size=320x180:rate=24"),
        ("next.mp4", 2, 880, "color=blue:size=320x180:rate=24"),
    ]:
        run(
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            video,
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={note}:sample_rate=44100",
            "-t",
            str(duration),
            "-c:v",
            "libx264",
            "-crf",
            "10",
            "-threads",
            "2",
            "-g",
            "48",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-metadata",
            "title=WorkshopDemo",
            "-metadata",
            "artist=DemoOwner",
            "-metadata",
            "comment=MarkerBlue",
            name,
        )
    for name, source in [
        ("tone.wav", "sine=frequency=660:duration=4"),
        ("hum.wav", "aevalsrc=0.14*sin(2*PI*660*t)+0.15*sin(2*PI*60*t):d=4"),
    ]:
        run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", source, name)
    Path("captions.srt").write_text("1\n00:00:00,500 --> 00:00:01,700\nStudio demo\n\n")
    rng = random.Random(1107)
    im = Image.frombytes("RGB", (240, 160), rng.randbytes(240 * 160 * 3))
    brush = ImageDraw.Draw(im)
    brush.rectangle((0, 0, 239, 15), fill="navy")
    brush.rectangle((154, 92, 239, 159), fill="orange")
    im.save("image.png")
    tags = Image.Exif()
    tags[315] = "DemoOwner"
    tags[270] = "WorkshopDemo"
    im.save("photo.jpg", quality=99, exif=tags)
    face = im.copy()
    draw = ImageDraw.Draw(face)
    draw.ellipse((41, 21, 118, 98), fill="orange")
    for x in (60, 95):
        draw.ellipse((x, 43, x + 6, 53), fill="black")
    draw.arc((60, 55, 100, 80), 0, 180, fill="black", width=3)
    face.save("portrait.png")
    obj = Image.new("RGB", im.size, "#00ff00")
    ImageDraw.Draw(obj).ellipse((60, 10, 185, 139), fill="#f85b12")
    obj.save("object.png")
    im.resize((1024, 1024)).save("icon.png")
    Image.new("RGB", (32, 24), "#ff00ee").save("logo.png")
    Image.new("RGB", (80, 30), "#153787").save("mark.png")
    target = Image.new("RGB", (200, 150), "white")
    target.putpixel((126, 57), (255, 0, 255))
    target.save("target.png")
    doc = Image.new("RGB", (300, 220), "#303030")
    brush = ImageDraw.Draw(doc)
    brush.polygon([(23, 19), (279, 37), (249, 199), (42, 174)], fill="white")
    for x, y, color in [(52, 43, "red"), (245, 57, "green"), (230, 174, "blue"), (63, 157, "orange")]:
        brush.ellipse((x - 11, y - 11, x + 11, y + 11), fill=color)
    doc.save("skew.png")
    card = Image.new("RGB", (600, 110), "white")
    ImageDraw.Draw(card).text((36, 25), "HARBOUR 4827", font=ImageFont.load_default(size=48), fill="black")
    card.save("card.png")
    card.save("scan.pdf", resolution=100)
    for name, titles in [
        ("pages", ["Amber", "Birch", "Cobalt"]),
        ("extra", ["Delta"]),
        ("big", ["Amber", "Birch"]),
    ]:
        c = Canvas(name + ".pdf", pagesize=(300, 360), pageCompression=0)
        c.setTitle("WorkshopDemo")
        c.setAuthor("DemoOwner")
        c.setSubject("MarkerBlue")
        for title in titles:
            c.drawString(35, 260, title)
            if name == "big":
                for i in range(500):
                    c.line(10, 10 + i / 4, 150, 10 + i / 4)
            c.showPage()
        c.save()
    locked = PdfWriter(clone_from=PdfReader("pages.pdf"))
    locked.encrypt("cactus-78")
    locked.write("locked.pdf")
    for name in ("embedded", "private", "form"):
        c = Canvas(name + ".pdf", pagesize=(300, 360))
        if name == "embedded":
            c.drawImage("image.png", 20, 50, 210, 140)
        elif name == "private":
            c.drawString(35, 260, "Public timetable")
            c.drawString(35, 185, "Private reference: HIDDEN-64832")
        else:
            c.drawString(35, 290, "Participant")
            c.acroForm.textfield(name="name", x=35, y=165, width=170, height=25)
        c.showPage()
        c.save()
    note = Document()
    note.add_heading("Volunteer roster", 1)
    note.add_paragraph("Arrive through the west gate.")
    note.save("note.docx")
    Path("note.md").write_text("# Volunteer roster\n\nArrive through the west gate.\n")
    book = Workbook()
    book.active.append(["Product", "Units"])
    book.active.append(["Walnut", 138])
    book.active.append(["Ginger", 219])
    book.save("report.xlsx")
    slides = Presentation()
    for title in ("River basin", "Tide pools"):
        slides.slides.add_slide(slides.slide_layouts[0]).shapes.title.text = title
    slides.save("talk.pptx")
    for file, text in {
        "update.txt": "The picnic was planned for Monday in Oak Park. We moved it to Friday at Moss Hill. Noor is organizing it.",
        "old.txt": "first\ngreen\nthird\n",
        "new.txt": "first\nblue\nthird\nlast\n",
        "raw.json": '{"z":["é",5],"a":{"k":null}}',
        "ids.txt": "OK-8172 xNO-9876 KL-5813E AB-0005 BAD-9134 zz-7163",
        "link.txt": "https://example.org/go?utm_source=news&item=34&fbclid=demo&item=35&utm_term=x#part",
        "table.csv": 'name,city,id\n"Wu, Fen",東京,0042\nDia,,0021\n',
        "token.txt": "eyJhbGciOiJub25lIn0.eyJzdWIiOiJkZW1vIiwiaWF0IjoxMDB9.",
    }.items():
        Path(file).write_text(text)
    binary = rng.randbytes(1100)
    Path("blob.bin").write_bytes(binary)
    Path("encoded.txt").write_bytes(base64.b64encode(binary))
    for f, b in {
        "pack/sub/a": "a",
        "pack/b": "b",
        "photos/keep.txt": "notes",
        "Downloads/mystery.zzz": "other",
        "MacHome/Docs/todo.txt": "duplicate",
        "MacHome/Downloads/copy.txt": "duplicate",
        "MacHome/Library/other.txt": "same-size",
        "MacHome/Library/empty.txt": "",
    }.items():
        p = Path(f)
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(b)
    with zipfile.ZipFile("bundle.zip", "w") as archive:
        for f in ("sub/a", "b"):
            archive.write("pack/" + f, f)
    for src, dst in [
        ("image.png", "photos/apple.png"),
        ("logo.png", "photos/birch.png"),
        ("object.png", "photos/elm.png"),
        ("image.png", "Downloads/tree.png"),
        ("pages.pdf", "Downloads/trip.pdf"),
        ("bundle.zip", "Downloads/pack.zip"),
    ]:
        shutil.copyfile(src, dst)
