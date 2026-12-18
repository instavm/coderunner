"""Search quality on a generated folder, with the real embedding model: python tests/files_eval.py

Builds notes, data, PDFs, screenshots, a picture and a spoken memo among distractor notes, indexes them
through a local Ollama-compatible embedding API, and asks natural-language questions whose answer is known. Prints the share answered
first (R@1) and in the top three (R@3), the mean reciprocal rank, and warm search latency, so a change
to ranking can be measured before it lands. Needs the local embedding model, ffmpeg, and on macOS
`say` and the Swift compiler for the spoken memo and the screenshots.
"""

from __future__ import annotations

import asyncio
import os
import pathlib
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

NOTES = {
    "dentist.md": "Dentist appointment moved to Monday 9am with Dr. Rao. Bring the X-ray from last year.",
    "groceries.txt": "Shopping list: milk, eggs, sourdough bread, tomatoes, coffee beans, washing powder.",
    "trip-plan.md": "Goa holiday: flights on 12 December, beach hotel booked in Candolim, scooter rental.",
    "meeting-notes.md": "Q3 budget review. Marketing spend cut by 10 percent; hiring frozen until January.",
    "recipe.md": "Paneer butter masala: tomatoes, butter, cream, cashews, garam masala, kasuri methi.",
    "car-service.txt": "Car service is due at 40,000 km: oil change, brake pads and tyre rotation.",
}
PDFS = {
    "offer-letter.pdf": ["Offer of employment at Northwind", "Base salary 120000 USD per year plus bonus",
                         "Start date 1 November"],
    "lease.pdf": ["Residential lease agreement", "Monthly rent 1500 USD due on the first of the month",
                  "Pets are allowed with a deposit"],
    "insurance.pdf": ["Health insurance policy", "Policy number HX-55821", "Covers dental and vision care"],
    "boarding pass BLR-DEL.pdf": ["Gate 14 Seat 22A", "Departure 06:10"],
}
SCREENSHOTS = {"error.png": "Error: the disk is almost full. Free up space.",
               "wifi.png": "Home WiFi network sunflower, password tulip-garden-42"}
QUERIES = [
    ("when is my dentist appointment", "dentist.md"),
    ("what do I need to buy at the shop", "groceries.txt"),
    ("beach holiday plans", "trip-plan.md"),
    ("how much is the rent", "lease.pdf"),
    ("my salary in the job offer", "offer-letter.pdf"),
    ("HX-55821", "insurance.pdf"),
    ("screenshot of the disk space error", "error.png"),
    ("wifi password", "wifi.png"),
    ("voice memo about the plumber", "voice-memo.aiff"),
    ("a red square", "red.png"),
    ("boarding pass", "boarding pass BLR-DEL.pdf"),
    ("paneer recipe", "recipe.md"),
    ("budget meeting notes", "meeting-notes.md"),
    ("when is the car service due", "car-service.txt"),
    ("does my insurance cover dental", "insurance.pdf"),
    ("are pets allowed in the apartment", "lease.pdf"),
]
TOPICS = ["project Alpha", "the garden", "tax filing", "a podcast idea", "the school run", "a new laptop",
          "yoga classes", "the book club", "home repairs", "a birthday party", "running shoes", "the quarterly plan",
          "a conference talk", "a photography course", "learning Spanish", "the electricity bill"]
VERBS = ["Thoughts on", "Reminder about", "Draft notes for", "Questions about", "Ideas for", "Follow up on"]


def build(folder: pathlib.Path) -> None:
    from test_files import make_pdf
    missing = [name for name in ("sips", "ffmpeg", "say") if not shutil.which(name)]
    if missing:
        raise RuntimeError("Missing fixture tools: " + ", ".join(missing))
    for name, text in NOTES.items():
        (folder / name).write_text(text)
    rng = random.Random(3)
    for n in range(70):
        sentence = f"{rng.choice(VERBS)} {rng.choice(TOPICS)}. " + " ".join(
            rng.choice(TOPICS).split()[-1] for _ in range(8))
        (folder / f"note-{n:02d}.md").write_text(sentence)
    (folder / "expenses.csv").write_text("\n".join(f"2026-01-{d:02d},{rng.random() * 900:.2f},{rng.random() * 90:.2f}"
                                                   for d in range(1, 29)))
    for name, pages in PDFS.items():
        (folder / name).write_bytes(make_pdf(pages))
    for name, text in SCREENSHOTS.items():
        source = folder / f".{name}.pdf"
        source.write_bytes(make_pdf([text]))
        subprocess.run(["sips", "-s", "format", "png", str(source), "--out", str(folder / name)],
                       capture_output=True, check=True, timeout=30)
        source.unlink()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=red:s=256x256", "-frames:v",
                    "1", str(folder / "red.png")], check=True, timeout=30)
    subprocess.run(["say", "-o", str(folder / "voice-memo.aiff"),
                    "Remember to call the plumber about the kitchen sink leak tomorrow morning."], check=True, timeout=60)
    if any(not (folder / name).is_file() or not (folder / name).stat().st_size for _, name in QUERIES):
        raise RuntimeError("Missing or empty search fixtures")


async def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        return await evaluate(pathlib.Path(tmp))


async def evaluate(tmp: pathlib.Path) -> int:
    os.environ["CODERUNNER_HOME"] = str(tmp / "crhome")
    from coderunner.core.audit import AuditLog
    from coderunner.core.config import Config
    from coderunner.files import Embedder, FileIndex
    from coderunner.core.store import Store
    folder = tmp / "Eval"
    folder.mkdir()
    try:
        build(folder)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Fixture setup failed. {exc}. No retrieval score.", file=sys.stderr)
        return 2
    # This finite, explicitly invoked test owns its synthetic files. Background
    # indexing in the app must still respect the owner's power preferences.
    config = Config({"files": {"roots": [str(folder)], "media_on_battery": True}},
                    path=tmp / "config.json")
    embedder = Embedder(os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"),
                        os.environ.get("EMBEDDING_MODEL", "embeddinggemma-2"))
    store = Store(":memory:")
    index = FileIndex(config, store, AuditLog(tmp / "audit.jsonl"), embedder)
    try:
        return await measure(index, expected_files=len(list(folder.iterdir())))
    finally:
        await index.media.close()
        await embedder.aclose()
        store.close()


def missing_media(store):
    """A filename hit must not hide a missing OCR, image or audio extraction."""
    rows = store.query("SELECT path, modality, text FROM file_chunks WHERE modality IN ('text', 'audio', 'image')")
    present = {(pathlib.Path(row["path"]).name, row["modality"]) for row in rows
               if row["modality"] != "text" or row["text"].strip()}
    required = {(name, "text") for name in SCREENSHOTS}
    required.update((name, "image") for name in [*SCREENSHOTS, "red.png"])
    required.add(("voice-memo.aiff", "audio"))
    return sorted(required - present)


async def measure(index, *, expected_files=None) -> int:
    start = time.monotonic()
    failed = 0
    while True:
        batch = await index.index_once(500)
        failed += batch.get("failed", 0)
        if not batch["more"]:
            break
    indexed = time.monotonic() - start
    status = index.status()
    if failed or status.get("waiting_for_power") or status.get("queued"):
        print(f"Incomplete index. {failed} failed, {status.get('waiting_for_power', 0)} waiting for power, "
              f"{status.get('queued', 0)} queued. No retrieval score.", file=sys.stderr)
        return 2
    if not status["chunks"]:
        print("No documents were indexed. Check the embedding service and model before scoring.", file=sys.stderr)
        return 2
    if expected_files is not None:
        count = sum(group["files"] for group in status["by_kind"].values())
        if count != expected_files:
            print(f"Indexed {count} of {expected_files} fixtures. No retrieval score.", file=sys.stderr)
            return 2
        if missing := missing_media(index.store):
            print(f"Missing indexed media {missing}. No retrieval score.", file=sys.stderr)
            return 2
    ranks, latency = [], []
    initial = index.searcher.semantic_fallbacks
    for query, expected in QUERIES:
        await index.search(query)                       # the query vector is computed once, then cached
        index.searcher.embedder._queries.clear()
        began = time.monotonic()
        found = await index.search(query)
        latency.append(time.monotonic() - began)
        if index.searcher.semantic_fallbacks != initial:
            print("Semantic search fell back to keywords. No retrieval score.", file=sys.stderr)
            return 2
        names = [pathlib.Path(r["path"]).name for r in found]
        rank = names.index(expected) + 1 if expected in names else None
        ranks.append(rank)
        print(f"{'ok ' if rank == 1 else 'MISS' if rank is None else f'#{rank} '} {query!r:42} -> "
              f"{names[:3]}{' (weak)' if found and found[0].get('weak') else ''}")
    hits1 = sum(r == 1 for r in ranks) / len(ranks)
    hits3 = sum(r is not None and r <= 3 for r in ranks) / len(ranks)
    mrr = statistics.fmean(1 / r if r else 0 for r in ranks)
    latency.sort()
    print(f"R@1 {hits1:.2f}  R@3 {hits3:.2f}  MRR {mrr:.2f}  | {len(QUERIES)} queries, "
          f"{index.status()['chunks']} pieces indexed in {indexed:.1f}s | search p50 "
          f"{statistics.median(latency) * 1000:.0f} ms, max {latency[-1] * 1000:.0f} ms")
    return int(any(rank != 1 for rank in ranks))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
