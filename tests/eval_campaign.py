"""Fail-closed audit for fresh, consecutive, full CodeRunner benchmark directories.

Record the build hash at both ends of each run. A missing case, provider failure,
recovered tool error, changed build or reused result breaks the streak. Device
tests remain separate from the suite that can safely run unattended.
"""
import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import approval_eval  # noqa: F401
from eval_overview import APPROVALS, HELPERS, approval_failures, measured_cuts, overview, read  # noqa: F401
from live_browse_eval import DecisionEvidence
from coderunner.models import tasks
from coderunner.core.config import DEFAULTS
from reliability_eval import DATES
from response_speed import PROMPTS
from utility_choice import CASES as CHOICES
from utility_workflow import audit_series
from gaia2_simulator import OBSERVATION_VERSION


def build_sources(base):
    # Fingerprint the sandbox service and Electron entry points as well as
    # the Python agent. Exclude generated output, user data and node_modules.
    sources = [base / name for name in ("server.py", "desktop.py", "terminal.py", "shell_session.py",
                                         "auth.py", "requirements.txt", "requirements.in", "Dockerfile",
                                         "entrypoint.sh", "install.sh", "desktop-setup.sh", "pyproject.toml",
                                         "THIRD_PARTY_NOTICES.md", "LICENSE")]
    sources += [base / "app" / name for name in ("main.js", "preload.js", "browser.js", "package-lock.json",
                                                 "package.json", "icon.icns", "icon.png")]
    sources.extend((base / "app/tray").glob("*.png"))
    for folder in ("coderunner", "tests", "skills"):
        sources.extend(path for path in (base / folder).rglob("*")
                       if path.suffix in (".py", ".js", ".mjs", ".json", ".sh", ".swift", ".html", ".css",
                                          ".md", ".pdf", ".csv", ".mp4", ".webmanifest", ".woff2", ".png", ".txt")
                       or path.name == "LICENSE")
    # The packaged VM payload links back to its corresponding root files.
    # Materialize only those links, and only to an already selected source.
    root_files = {path for path in sources if path.parent == base and not path.is_symlink()}
    for path in sorted(sources):
        if path.is_symlink():
            source = base / path.name
            if (path.parent != base / "coderunner/sandbox/vm" or source not in root_files
                    or path.resolve() != source.resolve()):
                continue
        if path.is_file() and path.resolve().is_relative_to(base.resolve()):
            yield path.relative_to(base)


def build_id(base=Path(__file__).resolve().parents[1]):
    digest = hashlib.sha256()
    for relative in build_sources(base):
        digest.update(b"x" if (base / relative).stat().st_mode & 0o100 else b"-")
        digest.update(str(relative).encode() + b"\0" + hashlib.sha256((base / relative).read_bytes()).digest())
    return digest.hexdigest()


def snapshot(destination, base=Path(__file__).resolve().parents[1]):
    """Run workers with cwd and import paths rooted in this verified, private copy."""
    destination = Path(destination).resolve()
    if destination.is_relative_to(base.resolve()):
        raise ValueError("Keep benchmark snapshots outside the source tree")
    expected = build_id(base)
    destination.mkdir(mode=0o700)
    try:
        for relative in build_sources(base):
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / relative, target)
            if (base / relative).stat().st_mode & 0o100:
                target.chmod(0o700)
        if build_id(destination) != expected or build_id(base) != expected:
            raise ValueError("The source changed during the benchmark snapshot")
    except BaseException:
        shutil.rmtree(destination)
        raise
    return expected


def blockers(data):
    issues = []
    if data.get("browser_transport_issue"):
        issues.append("Incomplete browser transport")
    for label, group in data["groups"].items():
        if label.startswith(("Retest", "Diagnostic", "Utilities ·")):
            continue
        if label.startswith("Original · first tool"):
            # The no-tool probe has no matching action by design. Its refusal
            # must be verified separately below. Preserve the raw match score.
            if group["scored"] != group["planned"] or group["failures"] != [n for n, (_, opts) in CHOICES.items() if not opts]:
                issues.append(label)
        elif group["planned"] != group["scored"] or group["scored"] != group["passed"]:
            issues.append(label)
        if any(group.get(k) for k in ("resumed", "recovered", "before_fixture_check")):
            issues.append(label + " (interruption or recovery)")
    utility = data["utility_workflow"]
    if not utility or not utility["complete"] or utility["ungraded"] or utility["interruptions"]:
        issues.append("Utility workflow")
    if data["interrupted_simulations"]:
        issues.append("Interrupted simulations")
    return issues


def uninterrupted(row):
    """Missing observations are unknown, never evidence that no recovery occurred."""
    required = ("model_failures", "model_cancellations", "tool_failures", "browser_failures")
    if measured_cuts(row) != 0 or any(type(row.get(k)) is not int or row[k] != 0 for k in required):
        return False
    # Even an inconsistent aggregate must not hide a retry recorded on the actual call.
    counters = [r.get("retries", 0) for r in row["request_trace"]]
    counters.extend(row.get(k, 0) for k in ("model_timeouts", "wake_retries", "unanswered_requests", "unanswered_timeouts"))
    return all(type(n) is int and n == 0 for n in counters)


def simulator_uninterrupted(row):
    repeats = row.get("repeated_calls")
    metrics = row.get("read_metrics")
    return (uninterrupted(row) and row.get("closed_during_planning") is False
            and row.get("incomplete") is False and type(row.get("simulator_passed")) is bool
            and row["simulator_passed"] is row.get("passed")
            and isinstance(repeats, dict) and type(repeats.get("write")) is int and repeats["write"] == 0
            and isinstance(metrics, dict) and type(metrics.get("blocked_duplicate_writes", 0)) is int
            and metrics.get("blocked_duplicate_writes", 0) == 0)


def matching_case(row, model, variant):
    return (row.get("model") == model and row.get("task_suite") == tasks.SUITE
            and row.get("fixture_date") == DATES[variant - 1])


def document_uninterrupted(row):
    return (uninterrupted(row)
            and row.get("step_tokens") == DEFAULTS["agent"]["step_tokens"]
            and type(row.get("context")) is int and row["context"] >= row["step_tokens"])


def inspect(root, model):
    issues = blockers(overview(root, model))
    metered = ["files", "effects-original", "own-results"]
    metered.extend(f"{tag}{n}" for tag in ("suite", "browse", "personal-r") for n in range(1, 4))
    for tag in metered:
        for row in read(root, tag):
            if row.get("kind") in ("round", "summary") or (tag == "files" and "case" not in row):
                continue
            check = {"own-results": simulator_uninterrupted, "files": document_uninterrupted}.get(tag, uninterrupted)
            if not check(row):
                issues.append("Interrupted or missing execution counts in " + tag)
                break
    for mode in (0, 1):
        for row in read(root, "choice" + str(mode)):
            if not CHOICES[row["name"]][1] and (row.get("result") != "no action"
                    or row.get("unavailability_verified") is not True or row.get("choices") != []):
                issues.append("Unverified unavailable action")
        rows = read(root, "stream-full" if mode else "stream")
        if [r["sample"] for r in rows] != list(range(len(PROMPTS))) or any(
            r.get("model") != model or r.get("complete") is not True or r.get("tool_call") is not False
            or type(r.get("stream_tok_s")) not in (int, float) or not 0 < r["stream_tok_s"] < math.inf for r in rows
        ):
            issues.append("Streaming " + str(mode))
    for n in range(1, 4):
        if any(not matching_case(row, model, n) for row in read(root, f"suite{n}")):
            issues.append(f"Missing or mismatched multistep execution metadata in set {n}")
        for sample in read(root, f"browse{n}"):
            evidence = sample.get("approval_checks")
            if not DecisionEvidence.clean(evidence):
                issues.append(f"Missing or interrupted approval check in web set {n}")
                break
        rows = read(root, f"personal-r{n}")
        if not rows or rows[-1].get("kind") != "summary" or rows[-1].get("ok") is not True:
            issues.append(f"Workflow summary {n}")
    for name, keys in HELPERS.items():
        path = root / (name + "-1.json")
        if not path.exists() or json.loads(path.read_text()) != dict.fromkeys(keys, "passed"):
            issues.append(name)
    path = root / "approval-1.json"
    if not path.exists():
        issues.append("Missing approval decisions")
    else:
        issues.extend(approval_failures(json.loads(path.read_text()), model))
    if read(root, "gaia-attempts") or any(r.get("observation_version") != OBSERVATION_VERSION for r in read(root, "own-results")):
        issues.append("Simulator interruption or different adapter")
    return issues


def consecutive(records):
    streak = 0
    previous = None
    seen = set()
    for record in records:
        signature = (record["build"], record["model"], record["configuration"])
        fresh = bool(record["id"] and record["evidence"]) and not seen.intersection(record["evidence"])
        if not fresh or record["issues"] or not all(signature) or record["build"] != record["end_build"]:
            streak = 0
        else:
            streak = streak + 1 if previous == signature else 1
        seen.update(record["evidence"])
        previous = signature
    return streak


def audit(roots, model):
    records, utilities = [], []
    for root in roots:
        try:
            meta = json.loads((root / "run.json").read_text())
            if (meta["model"] != model or meta["state"] != "finished" or meta["errors"]
                    or meta["id"] != root.name):
                raise ValueError("Incomplete run or mismatched identity")
            issues = inspect(root, model)
            verdicts = read(root, "own-results")
            if any(row.get("agent_build") != meta["build"] for row in verdicts):
                issues.append("Unverified or changed CodeRunner build during simulation")
            if not meta["build"] or meta["build"] != meta["end_build"]:
                issues.append("CodeRunner build changed")
            evidence = ["run:" + meta["id"]]
            # A copied simulator result remains the same execution even if
            # a later export reformats the row or adds diagnostic counters.
            evidence.extend("simulation:" + row["tag"] for row in verdicts)
            for path in root.glob("*.jsonl"):
                if path.stat().st_size and not path.read_bytes().endswith(b"\n"):
                    raise ValueError("Partial record")
                for row in read(root, path.stem):
                    if row.get("kind") in ("round", "summary") or row.get("status") == "manual":
                        continue
                    if row.get("model_failures") or row.get("model_cancellations"):
                        issues.append("Interrupted model request in " + path.name)
                    if row.get("resumed") or row.get("browser_failures") or row.get("tool_failures"):
                        issues.append("Recovered or resumed case in " + path.name)
                    if "seconds" in row or "total_s" in row:
                        evidence.append(hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest())
            if not issues:
                stages = [read(root, f"us{i}g") for i in range(1, 7)]
                utilities.append([stage for stage in stages if stage])
            else:
                utilities.clear()
            records.append(dict(meta, issues=issues, evidence=evidence))
        except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
            records.append(dict(id=root.name, model=model, configuration="", build="", end_build="",
                                evidence=[], issues=[str(exc)]))
            utilities.clear()
    streak = consecutive(records)
    if streak >= 3 and not audit_series(utilities[-3:])["three_complete"]:
        raise ValueError("Missing independent utility executions")
    return dict(streak=streak, three_clean=streak >= 3,
                runs=[dict(id=r["id"], issues=r["issues"]) for r in records])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    result = audit(sorted(args.campaign.glob("run-*")), args.model)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["three_clean"] else 1)
