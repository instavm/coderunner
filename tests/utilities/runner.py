"""Boot a fresh Apple container. No host mounts, environment passthrough or network interfaces."""

import base64
import hashlib
import json
import os
import pathlib
import re
import secrets
import subprocess
from collections import Counter

from coderunner.sandbox import helpers

from .cases import CASES
from .environment import offline_packages, prepare_guest

ROOT = pathlib.Path(__file__).parent
IMAGE = os.environ.get("CODERUNNER_UTILITY_IMAGE", "coderunner-local:latest")
if not re.fullmatch(r"coderunner-local:[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", IMAGE):
    raise ValueError("Choose an installed coderunner-local image tag")
DESCRIBE = ROOT.parents[1] / "coderunner" / "sandbox" / "describe.py"


def grading_profile():
    files = ("cases.py", "fixtures.py", "checks.py", "guest.py", "runner.py", "environment.py")
    return hashlib.sha256(
        b"\0".join(path.read_bytes() for path in helpers.MODULES.values())
        + pathlib.Path(helpers.__file__).read_bytes()
        + DESCRIBE.read_bytes()
        + hashlib.sha256(offline_packages()).digest()
        + b"\0".join((ROOT / name).read_bytes() for name in files)
    ).hexdigest()


def check_sheet(rows, names):
    by_name = {r["name"]: r for r in rows}
    if (
        len(by_name) != len(rows)
        or set(names) - by_name.keys()
        or set(by_name) - CASES.keys()
    ):
        raise ValueError("Missing, unknown or duplicate task")
    if len({(r["model"], r["profile"], r["destination"]) for r in rows}) != 1:
        raise ValueError("Mixed models, destinations or instructions")
    for name, r in by_name.items():
        group, brief = CASES[name]
        if (
            r["version"] != 1
            or group != r["group"]
            or r["prompt"] != hashlib.sha256((brief or "").encode()).hexdigest()
        ):
            raise ValueError("Mismatched suite, group or task")
        if r["code"] is not None and (
            not brief or not isinstance(r["code"], str) or len(r["code"]) > 32000
        ):
            raise ValueError("Invalid proposal")
    return by_name


def check_qr(raster):
    try:
        import numpy as np
        import zxingcpp
    except ImportError:
        return {"status": "review", "reason": "QR decoder unavailable"}
    pixels = base64.b64decode(raster, validate=True)
    barcode = zxingcpp.read_barcode(
        np.frombuffer(pixels, dtype=np.uint8).reshape((512, 512))
    )
    if barcode and barcode.text == "https://example.org/demo?item=42":
        return {"status": "passed"}
    return {"status": "failed", "reason": "Incorrect QR payload"}


def command(vm, script, timeout=180):
    return subprocess.run(
        ["container", "exec", "-i", vm, "python3", "-I", "-"],
        input=script,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=timeout,
    ).stdout


def inspect(vm, tasks, prepare=True):
    fixtures = (ROOT / "fixtures.py").read_text()
    checker = (ROOT / "checks.py").read_text()
    if prepare:
        prepare_guest(vm, command)
        command(
            vm,
            fixtures
            + """
import os
assert os.listdir('/sys/class/net') == ['lo']
Path('/tmp/reference').mkdir()
os.chdir('/tmp/reference')
inputs()
""",
        )
    source = (ROOT / "guest.py").read_text()
    data = json.dumps(
        {"checker": checker, "tasks": tasks, "describe": DESCRIBE.read_text()}
    )
    # The only interpreter that receives generated code lives in the throwaway VM.
    lines = command(
        vm,
        source + "\nrun_trials(json.loads(" + repr(data) + "))\n",
        timeout=90 * len(tasks) + 30,
    )
    results = [json.loads(line) for line in lines.splitlines()]
    if [r["name"] for r in results] != [t["name"] for t in tasks]:
        raise ValueError("Incomplete worker response")
    for result in results:
        raster = result.pop("raster", None)
        if result["name"] == "qr" and result["status"] == "passed":
            result.update(check_qr(raster))
    return {r["name"]: r for r in results}


def proposal_digest(row):
    """Bind observations to the exact proposal, including any earlier workspace evidence."""
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def grade(args, names):
    rows = [json.loads(line) for line in args.grade.read_text().splitlines()]
    by_name = check_sheet(rows, names)
    tasks = [
        {
            "name": key,
            "group": CASES[key][0],
            "brief": CASES[key][1],
            "code": helpers.with_helpers(by_name[key]["code"]),
        }
        for key in names
        if by_name[key]["code"]
    ]
    vm = "cr-utility-" + secrets.token_hex(10)
    image = subprocess.check_output(["container", "image", "inspect", IMAGE])
    image_id = json.loads(image)[0]["id"]
    profile = grading_profile()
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
                "1G",
                "--cpus",
                "2",
                "--entrypoint",
                "/bin/sleep",
                "--name",
                vm,
                IMAGE,
                "3600",
            ],
            check=True,
            timeout=150,
            stdout=subprocess.DEVNULL,
        )
        results = inspect(vm, tasks)
    finally:
        subprocess.run(
            ["container", "stop", vm],
            timeout=90,
            check=False,
            stdout=subprocess.DEVNULL,
        )
    counts = Counter()
    with args.output.open("x") as out:
        for key in names:
            row = {
                k: v for k, v in by_name[key].items() if k not in ("code", "limitation", "inspections")
            }
            row["proposal_digest"] = proposal_digest(by_name[key])
            result = results.get(key)
            if not result:
                if CASES[key][1] is None:
                    result = dict(
                        status="manual",
                        reason="Needs device, owner or separate evaluation",
                    )
                else:
                    result = dict(
                        status="failed",
                        reason="Provider error"
                        if row.get("error")
                        else "No single executable call",
                    )
            row.update(result, image=image_id, grader=profile)
            counts[row["status"]] += 1
            print(json.dumps(row), file=out)
    print(dict(counts))
    return int(any(counts[s] for s in ("failed", "review", "unsafe")))
