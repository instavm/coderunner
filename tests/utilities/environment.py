"""Check the offline utility contract without running a proposal or changing the VM."""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess


def offline_packages():
    """Optional trusted development bundle for older images, pinned independently of model outputs."""
    name = os.environ.get("CODERUNNER_UTILITY_DEBS")
    expected = os.environ.get("CODERUNNER_UTILITY_DEBS_SHA256")
    if not name and not expected:
        return b""
    if not name or not re.fullmatch("[0-9a-f]{64}", expected or ""):
        raise ValueError("Set both the offline Debian archive and its trusted SHA-256")
    path = Path(name)
    if not path.is_file() or not 0 < path.stat().st_size <= 128 * 1024**2:
        raise ValueError("Invalid offline Debian archive")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Offline dependency archive did not match its trusted SHA-256")
    return data


def prepare_guest(vm, command):
    """Only for an empty, disposable offline VM, before any inputs or proposals are present."""
    if packages := offline_packages():
        subprocess.run(
            ["container", "exec", "-i", vm, "/bin/sh", "-ec",
             'test "$(ls /sys/class/net)" = lo; dir=$(mktemp -d); cd "$dir"; tar xf -; '
             'DEBIAN_FRONTEND=noninteractive dpkg -i ./*.deb >/dev/null'],
            input=packages, timeout=100, check=True,
        )
    check_guest(vm, command)


def guest_dependencies():
    """Sent to an isolated interpreter. Report only fixed dependency names."""
    import importlib
    import shutil
    import subprocess

    missing = []
    for module in ("PIL.Image", "numpy", "scipy", "pypdf", "pikepdf", "pdfplumber", "pypdfium2",
                   "reportlab", "docx", "pptx", "openpyxl"):
        try:
            importlib.import_module(module)
        except Exception:
            missing.append(module)
    for program in ("ffmpeg", "ffprobe", "convert", "pdftotext", "pdftoppm", "pdfinfo", "qrencode", "tesseract"):
        if not shutil.which(program):
            missing.append(program)
        elif program == "tesseract":
            try:
                languages = subprocess.run([program, "--list-langs"], text=True, capture_output=True,
                                           check=True, timeout=10).stdout.splitlines()
            except (OSError, subprocess.SubprocessError):
                languages = []
            if "eng" not in languages:
                missing.append("tesseract-ocr-eng")
    return missing


def probe_source():
    return inspect.getsource(guest_dependencies) + "\nimport json\nprint(json.dumps(guest_dependencies()))\n"


def check_guest(vm, command):
    missing = json.loads(command(vm, probe_source()))
    if not isinstance(missing, list) or any(not isinstance(k, str) or not k.isprintable() for k in missing):
        raise ValueError("Invalid sandbox dependency report")
    if missing:
        raise ValueError("The sandbox image lacks required tools or libraries. Rebuild it before scoring. "
                         "Unavailable dependencies include " + ", ".join(missing))


def check_host():
    for module in ("numpy", "zxingcpp"):
        try:
            importlib.import_module(module)
        except Exception as exc:
            raise ValueError(f"Cannot load {module} for local QR verification. No utility tasks were sent.") from exc
