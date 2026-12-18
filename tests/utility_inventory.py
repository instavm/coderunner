"""Write the VM's file properties for the synthetic utility fixtures, without running model code."""

import argparse
import json
import secrets
import subprocess
from pathlib import Path

from utilities.environment import prepare_guest
from utilities.runner import DESCRIBE, IMAGE, ROOT, command


def inventory():
    vm = "cr-inventory-" + secrets.token_hex(8)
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
                "300",
            ],
            check=True,
            timeout=150,
            stdout=subprocess.DEVNULL,
        )
        prepare_guest(vm, command)
        script = (
            (ROOT / "fixtures.py").read_text()
            + "\n"
            + DESCRIBE.read_text()
            + """
import json, os, tempfile
assert os.listdir('/sys/class/net') == ['lo']
os.chdir(tempfile.mkdtemp())
inputs()
facts = {}
for path in Path('.').iterdir():
    try:
        facts[path.name] = describe(path)
    except Exception:
        facts[path.name] = {}
print(json.dumps(facts))
"""
        )
        return json.loads(command(vm, script))
    finally:
        subprocess.run(
            ["container", "stop", vm],
            timeout=90,
            check=False,
            stdout=subprocess.DEVNULL,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    facts = inventory()
    with args.output.open("x") as output:
        json.dump(facts, output, sort_keys=True)
