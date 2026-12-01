"""Research the way a careful person does it: split a big question into parts, keep every finding with where it came
from and how it was checked, and look at the finished file before handing it over.

split_work runs each part as a task of its own, in a fresh context, beside the others as far as the computer runs
tasks at once (server.tasks.limit), and gives back each part's answer and findings. A local model holds a few
dozen pages before it has to summarise and starts dropping sources; a part of its own reads only what its part
needs.

record_finding keeps a finding (a claim, its link, date and status) in the run and, for the task the owner asked
for, in a sources file in the outputs folder, so a table or a new cut can be made from it later. A finding marked
verified must come from a page this run opened; otherwise it is kept as reported. "Not found" needs the places
looked.

check_file opens a file the task made, in the sandbox: PDF pages rendered and looked at for blank pages, and the
text for placeholder data, dashes and stock phrases. Where the model sees images, the pages go to it too.
"""

from __future__ import annotations

import asyncio
import contextlib
import csv
import json
import secrets
from typing import Any

from .digest import normal_url

SLICES = "slice:"           # the conversations parts run in: kept out of the app's list, never resumed alone
MAX_SLICES = 6
SLICE_REPLY_CHARS = 3000
STATUSES = ("verified", "reported", "excluded", "not_found")
LEDGER_COLUMNS = ("part", "claim", "value", "status", "url", "date", "how", "looked")
SANDBOX_OUTPUTS = "/app/uploads/outputs"

SLICE_PROMPT = """This is one part of a larger research request. The whole request, for context only:
{request}

Your part: {brief}

Work only on your part. Keep every candidate finding with record_finding as you go: its source link, its date and
its status (verified once you have opened the page that says it, reported when only another site says so,
excluded with the reason, not_found with where you looked). Read and record only: no forms, purchases, sign-ins or
messages. End with a short summary of what you found and what you could not find."""


def is_slice(ctx) -> bool:
    return str(getattr(ctx, "conversation", "")).startswith(SLICES)


def _opened(ctx) -> set[str]:
    return {normal_url(str(step.get("url"))) for step in getattr(ctx, "trail", []) or [] if step.get("url")}


def _sources_name(ctx) -> str:
    task = getattr(getattr(ctx, "events", None), "task", "") or ""
    return f"sources-{task}.csv" if task else ""


def write_ledger(ctx) -> str:
    """The run's findings as a CSV in the outputs folder (the task the owner asked for only). Returns its name."""
    name = _sources_name(ctx)
    if not name or is_slice(ctx) or not ctx.ledger:
        return ""
    from ..files import attached
    folder = attached.outputs_dir()
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / name, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=LEDGER_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in ctx.ledger:
            writer.writerow({**row, "looked": "; ".join(row.get("looked") or [])})
    return name


def counts(rows: list[dict]) -> str:
    tally = {status: sum(1 for row in rows if row.get("status") == status) for status in STATUSES}
    return ", ".join(f"{n} {status.replace('_', ' ')}" for status, n in tally.items() if n) or "none"


# ---- the checks run on a finished file, in the sandbox --------------------------------------------------------

CHECK_SCRIPT = r'''
import base64, io, json, os, re, sys
path = PATH          # the kernel's sys.argv is its own
out = {"name": os.path.basename(path), "pages": 0, "blank": [], "images": [], "problems": []}
text = ""
low = path.lower()
def blank(img):
    from PIL import ImageStat
    return max(ImageStat.Stat(img.convert("L")).stddev) < 2.0
if low.endswith(".pdf"):
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(path)
    out["pages"] = len(doc)
    for i in range(len(doc)):
        page = doc[i]
        text += page.get_textpage().get_text_range() + "\n"
        img = page.render(scale=1.0).to_pil()
        if blank(img):
            out["blank"].append(i + 1)
        if len(out["images"]) < 4:
            img.thumbnail((1000, 1000))
            buf = io.BytesIO(); img.convert("RGB").save(buf, "JPEG", quality=70)
            out["images"].append(base64.b64encode(buf.getvalue()).decode())
elif low.endswith((".png", ".jpg", ".jpeg", ".webp", ".gif")):
    from PIL import Image
    img = Image.open(path)
    out["pages"] = 1
    if blank(img):
        out["blank"].append(1)
    img.thumbnail((1000, 1000))
    buf = io.BytesIO(); img.convert("RGB").save(buf, "JPEG", quality=70)
    out["images"].append(base64.b64encode(buf.getvalue()).decode())
elif low.endswith(".docx"):
    import zipfile
    with zipfile.ZipFile(path) as z:
        text = re.sub(r"<[^>]+>", " ", z.read("word/document.xml").decode("utf-8", "replace"))
else:
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
if out["pages"] and len(text.strip()) < 20 and low.endswith(".pdf"):
    out["problems"].append("the PDF has almost no text (scanned or drawn as pictures)")
PLACEHOLDERS = r"lorem ipsum|\bTODO\b|\bTBD\b|\bXXX\b|example\.(com|org)|john doe|jane doe|\[insert|\{\{|placeholder|sample data|dummy|foo bar|acme corp"
found = sorted({m.group(0).lower() for m in re.finditer(PLACEHOLDERS, text, re.I)})
if found:
    out["problems"].append("placeholder or test data: " + ", ".join(found[:8]))
dashes = text.count("—")
if dashes:
    out["problems"].append(f"{dashes} em dash(es)")
STOCK = r"\bdelve\b|in today's fast-paced|it'?s worth noting|tapestry|as an ai\b|i hope this helps|game[- ]changer|seamless(ly)?|unlock the|navigat(e|ing) the (complex|ever)|in conclusion,|testament to"
stock = sorted({m.group(0).lower() for m in re.finditer(STOCK, text, re.I)})
if stock:
    out["problems"].append("stock phrases: " + ", ".join(stock[:8]))
if out["blank"]:
    out["problems"].append("blank page(s): " + ", ".join(map(str, out["blank"][:10])))
out["chars"] = len(text)
print(json.dumps(out))
'''


def research_tools(svc) -> list:
    from .tools import STR, Tool, _params

    async def record(args, ctx):
        status = str(args.get("status") or "").strip().lower().replace(" ", "_").replace("-", "_")
        status = {"reported_only": "reported", "none": "not_found", "notfound": "not_found"}.get(status, status)
        if status not in STATUSES:
            return f"Error: status is one of {', '.join(STATUSES)}."
        claim = str(args.get("claim") or "").strip()[:400]
        if not claim:
            return "Error: say what the finding is in claim."
        url = str(args.get("url") or "").strip()[:2000]
        looked = [str(place).strip()[:300] for place in (args.get("looked") or []) if str(place).strip()][:12]
        how = str(args.get("how") or "").strip()[:300]
        note = ""
        if status == "not_found" and not looked:
            return "Error: a not_found finding needs looked: the sites or searches where you looked."
        if status == "excluded" and not how:
            return "Error: an excluded finding needs how: why it was left out."
        if status == "verified":
            if not url:
                return "Error: a verified finding needs the url of the page that says it."
            if normal_url(url) not in _opened(ctx):
                status, note = "reported", " Kept as reported: that page was not opened in this task. Open it to verify."
        ctx.ledger.append({"part": "", "claim": claim,
                           "value": str(args.get("value") or "").strip()[:200], "status": status, "url": url,
                           "date": str(args.get("date") or "").strip()[:40], "how": how, "looked": looked})
        del ctx.ledger[:-500]
        with contextlib.suppress(OSError):
            write_ledger(ctx)
        return f"Recorded ({counts(ctx.ledger)} so far).{note}"

    async def split(args, ctx):
        tasks = getattr(svc, "tasks", None)
        if tasks is None:
            return "Error: work cannot be split here; do the parts yourself, one after another."
        if is_slice(ctx):
            return "Error: a part cannot be split again; do it yourself."
        parts = [p for p in (args.get("parts") or []) if isinstance(p, dict) and str(p.get("brief") or "").strip()]
        if len(parts) < 2:
            return "Error: give at least two parts, each with a brief."
        parts = parts[:MAX_SLICES]
        free = tasks.limit() - len(tasks.running)
        if free < 1:
            return (f"No room to run parts beside this task now ({len(tasks.running)} tasks are running). Do the parts "
                    "yourself, one after another.")
        parent = getattr(getattr(ctx, "events", None), "task", "") or secrets.token_hex(4)
        request = (getattr(ctx, "request", "") or "")[:1500]
        started = []
        for n, part in enumerate(parts, 1):
            name = str(part.get("name") or f"part {n}").strip()[:60]
            prompt = SLICE_PROMPT.format(request=request or "(not given)", brief=str(part["brief"]).strip()[:1500])
            row = tasks.start(f"{SLICES}{parent}-{n}", prompt, ctx.origin, tainted=bool(ctx.tainted))
            started.append((name, row["id"], tasks._emits.get(row["id"])))
        ctx.emit({"type": "note", "text": f"Working on {len(started)} parts" +
                  (f", {min(free, len(started))} at a time" if free < len(started) else " at once")})
        try:
            rows = await asyncio.gather(*(tasks.wait(task_id) for _, task_id, _ in started))
        except asyncio.CancelledError:
            for _, task_id, _ in started:
                with contextlib.suppress(Exception):
                    tasks.cancel(task_id)
            raise
        answers = []
        for (name, _, emit), row in zip(started, rows, strict=True):
            run = getattr(emit, "run", None)
            found = [{**item, "part": name} for item in (getattr(run, "ledger", None) or [])]
            ctx.ledger.extend(found)
            for step in getattr(run, "trail", None) or []:      # their pages count as opened by this run
                if step.get("url") and step.get("ok"):
                    ctx.trail.append({"action": "part", "url": step["url"], "ok": True})
            del ctx.trail[:-400]
            status = (row or {}).get("status", "failed")
            reply = str((row or {}).get("reply") or "").strip()
            if len(reply) > SLICE_REPLY_CHARS:
                reply = reply[:SLICE_REPLY_CHARS] + " …"
            answers.append(f"## {name} ({status}; findings: {counts(found)})\n{reply or '(no answer)'}")
        with contextlib.suppress(OSError):
            kept = write_ledger(ctx)
        tail = (f"\n\nAll findings are in {kept} in the outputs folder ({SANDBOX_OUTPUTS}/{kept} in the sandbox): "
                "recompute totals from it with run_python rather than adding up the summaries, and look for the same "
                "item counted in two parts." if ctx.ledger and kept else "")
        return "\n\n".join(answers) + tail

    async def check(args, ctx):
        from ..files import attached
        name = str(args.get("name") or "").strip().rsplit("/", 1)[-1]
        if attached.output_path(name) is None:
            return f"Error: {name or 'that'} is not a file in the outputs folder. Give the file's name, as saved there."
        if svc.sandbox is None:
            return "Error: the sandbox is not running, so the file cannot be checked now."
        code = f"PATH = {json.dumps(f'{SANDBOX_OUTPUTS}/{name}')}\n" + CHECK_SCRIPT
        session = "check"
        try:
            await svc.sandbox.start_session(session)
            result = await svc.sandbox.execute(code, session_id=session)
            found: dict[str, Any] = json.loads((result.get("stdout") or "").strip().splitlines()[-1])
        except Exception as exc:
            return f"Error: the file could not be opened for checking ({type(exc).__name__})."
        pictures = found.pop("images", [])
        if svc.vision and pictures:
            ctx.images.extend(("image/jpeg", data) for data in pictures)
        lines = [f"{name}: " + (f"{found['pages']} page(s), " if found.get("pages") else "") + f"{found['chars']} characters of text."]
        lines.append(("Problems: " + "; ".join(found["problems"]) + ".") if found["problems"] else "No problems found.")
        if svc.vision and pictures:
            lines.append(f"The first {len(pictures)} page(s) are attached to the next message: look at them as the "
                         "owner will (cut-off tables, unreadable charts, missing labels).")
        lines.append("Fix what is wrong and check again before you answer.")
        return "\n".join(lines)

    async def site(args, ctx):
        from ..browser import sitecheck
        brand = str(args.get("brand") or "").strip()[:80]
        return sitecheck.report(await sitecheck.check(str(args.get("url") or ""), brand), brand)

    part = {"type": "object", "properties": {"name": STR, "brief": STR}, "required": ["brief"]}
    tools = [
        Tool("record_finding", "Keep one research finding with its proof. status: verified (from a page you "
             "opened), reported (only another site says it), excluded (say why in how), not_found (list where in "
             "looked).",
             _params({"claim": STR, "value": STR, "url": STR, "date": STR, "status": {"type": "string", "enum": list(STATUSES)},
                      "how": STR, "looked": {"type": "array", "items": STR}}, ["claim", "status"]), record),
        Tool("site_check", "Domain age, registrar, brand look-alike and redirects of an unfamiliar shop or deal "
             "site. Never for well-known sites.",
             _params({"url": STR, "brand": STR}, ["url"]), site),
    ]
    if getattr(svc, "tasks", None) is not None:
        tools.append(Tool(
            "split_work", "Run 2-6 independent parts of a big research task (by source, region, period) as "
            "tasks of their own, each with a brief of what to find and where. Returns their answers and findings.",
            _params({"parts": {"type": "array", "items": part}}, ["parts"]), split))
    if svc.sandbox is not None:
        tools.append(Tool(
            "check_file", "Check a file you made in the outputs folder before delivering it: blank pages, "
            "placeholder data, em dashes, stock phrases; PDF pages are shown to you.",
            _params({"name": STR}, ["name"]), check))
    return tools
