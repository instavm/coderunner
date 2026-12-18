"""Check Gaia2-mini membership against Gaia2 CLI by ID. Never load scenario bodies or answers."""

import csv
import hashlib
import io
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

MINI = "78ea3bdbdeec2bdcd6afa5420915d8a22f23ed99"
CLI = "240ac47bfc62b24c934f95d014ffa5a3cab8b04c"
BASE = "https://huggingface.co/datasets/meta-agents-research-environments/gaia2"
CATEGORIES = ("adaptability", "ambiguity", "execution", "search", "time")


def membership():
    mini = f"{BASE}/resolve/{MINI}/mini/validation-00000-of-00001.parquet"
    cli = f"{BASE}-cli/resolve/{CLI}/data"
    queries = [
        f"SELECT 'mini' dataset, category, scenario_id FROM read_parquet('{mini}')"
    ]
    for category in CATEGORIES:
        path = f"{cli}/{category}-test-00000-of-00001.parquet"
        queries.append(
            f"SELECT 'cli', '{category}', scenario_id FROM read_parquet('{path}')"
        )
    query = "SET threads=1; SET memory_limit='220MB'; " + " UNION ALL ".join(queries)
    result = subprocess.run(
        ["duckdb", "-batch", "-csv", ":memory:", query],
        text=True,
        capture_output=True,
        timeout=180,
        check=True,
    )
    return csv.DictReader(io.StringIO(result.stdout))


def select(rows):
    seen = {"mini": set(), "cli": set()}
    universes = {}
    for row in rows:
        group, name = row["category"], row["scenario_id"]
        pool = seen[row["dataset"]]
        match = re.fullmatch(r"scenario_universe_(\d+)_[a-zA-Z0-9]+", name)
        if not match or (group, name) in pool:
            raise ValueError("Invalid or duplicate scenario ID")
        pool.add((group, name))
        universes[name] = match[1]
    for kind, count in (("mini", 32), ("cli", 160)):
        if len({name for _, name in seen[kind]}) != len(seen[kind]):
            raise ValueError(f"Repeated {kind} scenario across categories")
        if Counter(group for group, _ in seen[kind]) != {g: count for g in CATEGORIES}:
            raise ValueError(f"Unexpected {kind} split counts")
    if not seen["mini"] <= seen["cli"]:
        raise ValueError("Missing scenario or category mismatch in CLI")
    # Pick four different simulated users per category. Prefer users least represented so far.
    counts = Counter()
    pilot = {}
    for group in CATEGORIES:
        choices = [name for category, name in seen["mini"] if category == group]
        selected = []
        for _ in range(4):

            def key(name):
                return (counts[universes[name]], hashlib.sha256(name.encode()).digest())

            pick = min(choices, key=key)
            selected.append(pick)
            counts[universes[pick]] += 1
            choices = [name for name in choices if universes[name] != universes[pick]]
        pilot[group] = selected
    return dict(
        mini_revision=MINI,
        cli_revision=CLI,
        matched=len(seen["mini"]),
        pilot_universes=len(counts),
        pilot=pilot,
    )


if __name__ == "__main__":
    result = select(membership())
    saved = Path(__file__).with_name("gaia2_pilot.json")
    if saved.exists() and result != json.loads(saved.read_text()):
        raise SystemExit("Pilot changed. Check the pinned datasets and selector.")
    print(json.dumps(result, indent=2))
