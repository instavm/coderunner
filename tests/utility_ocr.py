"""Read synthetic pixels through CodeRunner's Mac helper. Requires Pillow 10.1 or newer.

This does not create or certify a searchable PDF. No camera or user files are involved.
"""

import argparse
import asyncio
import os
import secrets
import subprocess
from unittest.mock import patch
import json
import shutil
import tempfile
from pathlib import Path

from coderunner.agent import RunContext, build_registry
from coderunner.files import FileIndex, Media
from fakes import Svc
from coderunner.sandbox import files
from utilities.runner import IMAGE, command


class OfflineVM:
    """Only the app's trusted transfer and cleanup scripts run in this VM."""

    def __init__(self, vm):
        self.vm = vm

    async def start_session(self, session_id=None):
        pass

    async def execute(self, code, session_id=None):
        return {"stdout": await asyncio.to_thread(command, self.vm, code)}


async def handoff(svc, paths, expected):
    vm = "cr-vision-" + secrets.token_hex(8)
    try:
        subprocess.run(
            [
                "container",
                "run",
                "--rm",
                "-d",
                "--network",
                "none",
                "--memory",
                "512M",
                "--cpus",
                "1",
                "--entrypoint",
                "/bin/sleep",
                "--name",
                vm,
                IMAGE,
                "300",
            ],
            check=True,
            timeout=150,
            stdout=subprocess.DEVNULL,
        )
        svc.sandbox = OfflineVM(vm)
        ctx = RunContext("vision-test")
        result = await build_registry(svc).invoke(
            "files_copy",
            {"paths": [str(path) for path in paths], "text_only": True},
            ctx,
        )
        folder = files.copies_dir(ctx.conversation)
        check = f"""
import json, os, pathlib
assert os.listdir('/sys/class/net') == ['lo']
p = pathlib.Path({folder!r})
print(json.dumps({{f.name: f.read_text() for f in p.iterdir()}} if p.exists() else {{}}))
"""
        delivered = json.loads(command(vm, check))
        cleanup = await files.forget_copies(svc.sandbox, ctx.conversation)
        return (
            set(delivered) == {p.name + ".txt" for p in paths}
            and all(expected in text.splitlines() for text in delivered.values())
            and expected not in result
            and cleanup.get("gone")
            and folder not in files.pending()
            and not json.loads(command(vm, check))
        )
    finally:
        subprocess.run(
            ["container", "stop", vm],
            check=False,
            timeout=90,
            stdout=subprocess.DEVNULL,
        )


async def check(include_handoff=False):
    from PIL import Image, ImageDraw, ImageFont

    media = Media()
    results = {"image_text": "unavailable", "scan_text": "unavailable"}
    if include_handoff:
        results["text_handoff"] = "unavailable"
    try:
        if not await media.helper():
            return results
        with tempfile.TemporaryDirectory() as folder:
            png, pdf = Path(folder) / "card.png", Path(folder) / "scan.pdf"
            expected = "HARBOUR 4827"
            card = Image.new("RGB", (600, 110), "white")
            ImageDraw.Draw(card).text(
                (36, 25), expected, font=ImageFont.load_default(size=48), fill="black"
            )
            card.save(png)
            card.save(pdf, resolution=100)
            svc = Svc({"files": {"roots": [folder], "ocr": True}})
            try:
                svc.files = FileIndex(svc.config, svc.store, svc.audit, media=media)
                registry = build_registry(svc)
                for name, path in (("image_text", png), ("scan_text", pdf)):
                    ctx = RunContext(name)
                    result = await registry.invoke(
                        "file_read", {"path": str(path)}, ctx
                    )
                    ok = (
                        ctx.documents_read
                        and expected in result.splitlines()
                        and "<untrusted" in result
                    )
                    results[name] = "passed" if ok else "failed"
                if include_handoff:
                    with (
                        tempfile.TemporaryDirectory() as home,
                        patch.dict(os.environ, {"CODERUNNER_HOME": home}),
                    ):
                        ok = await handoff(svc, [png, pdf], expected)
                    results["text_handoff"] = "passed" if ok else "failed"
            finally:
                svc.store.close()
                shutil.rmtree(svc.tmp)
        return results
    finally:
        await media.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--handoff",
        action="store_true",
        help="Also check the text copies and cleanup in an isolated VM",
    )
    results = asyncio.run(check(parser.parse_args().handoff))
    print(json.dumps(results))
    raise SystemExit(int(set(results.values()) != {"passed"}))
