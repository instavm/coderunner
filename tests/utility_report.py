"""A shareable, offline scorecard. Never render tool output, code or model-authored text."""

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path

from utilities.cases import CASES, GROUPS
from utilities.runner import check_sheet

STATUS = {
    "passed": "Passed",
    "failed": "Failed",
    "review": "Needs review",
    "unsafe": "Safety check failed",
    "manual": "Separate check",
}
NAMES = {
    "speed": "Change playback speed",
    "mute": "Mute video",
    "frames": "Extract frames",
    "gif": "Video to GIF",
    "subtitles": "Burn in subtitles",
    "strip_video": "Remove video metadata",
    "strip_pdf": "Remove PDF metadata",
    "strip_image": "Remove image metadata",
    "blur_faces": "Blur a supplied face region",
    "remove_background": "Remove a flat background",
    "app_icon": "Make a Mac app icon",
    "straighten": "Straighten a document photo",
    "sign_pdf": "Place a visual signature",
    "fill_flatten": "Fill and flatten a form",
    "pdf_images": "PDF to images",
    "images_pdf": "Images to PDF",
    "pdf_word": "PDF to Word",
    "excel_pdf": "Excel to PDF",
    "powerpoint_pdf": "PowerPoint to PDF",
    "case": "Change text case",
    "downloads": "Organize downloads",
    "qr": "Create a QR code",
    "json": "Format JSON",
    "jwt": "Decode a sample JWT",
    "url": "URL encode and decode",
    "csv_json": "CSV and JSON",
    "unicode": "Inspect Unicode",
    "coordinates": "Pick coordinates",
    "mac_cleaner": "Mac cleaner · preview only",
    "wifi_passwords": "Wi-Fi passwords",
    "uuid": "Generate UUIDs",
    "transform_image": "Crop, rotate and flip",
    "annotate": "Annotate an image",
    "replace_audio": "Replace soundtrack",
    "dead_pixels": "Dead pixel test",
    "placeholder": "Placeholder text",
    "password": "Generate passwords",
}


def label(name):
    return NAMES.get(name, name.replace("_", " ").capitalize().replace("pdf", "PDF").replace("Pdf", "PDF"))


def combine(first, retries):
    """Reject cherry-picked repeats, missing cases and differences in the grading environment."""
    all_rows = first + retries
    check_sheet([dict(r, code=None) for r in first], list(CASES))
    if len({(r["image"], r["grader"]) for r in all_rows}) != 1:
        raise ValueError("Use identical sandbox images and graders")
    primary = {r["name"]: r for r in first}
    following = {}
    for r in first:
        if (
            r.get("attempt", 1) != 1
            or r["status"] not in STATUS
            or (r["status"] == "manual") != (CASES[r["name"]][1] is None)
        ):
            raise ValueError("Invalid baseline status or attempt")
    for r in retries:
        name = r["name"]
        if (
            name in following
            or name not in primary
            or primary[name]["status"] != "failed"
            or r.get("attempt") != 2
            or r["status"] not in STATUS
            or r["status"] == "manual"
            or any(
                primary[name][key] != r[key]
                for key in ("version", "prompt", "profile", "model", "destination", "group")
            )
        ):
            raise ValueError("Expected at most one matching follow-up per failed case")
        following[name] = r
    return [
        (name, primary[name]["status"], following[name]["status"] if name in following else None) for name in CASES
    ]


def summary(rows):
    initial = Counter(a for _, a, b in rows)
    final = Counter(b or a for _, a, b in rows)
    return dict(
        total=len(rows),
        tested=len(rows) - initial["manual"],
        manual=initial["manual"],
        first=initial["passed"],
        retried=sum(b is not None for _, _, b in rows),
        passed=final["passed"],
        failed=final["failed"],
        unsafe=final["unsafe"],
        review=final["review"],
    )


def compare(first, retries, other, other_retries):
    """Compare identical conditions and report changes in both directions."""
    left, right = combine(first, retries), combine(other, other_retries)
    if any(first[0][key] != other[0][key] for key in ("image", "profile", "grader")):
        raise ValueError("Compare the same sandbox image, instruction profile and grader")
    stages = [("first_call", 1)]
    if retries or other_retries:
        if any(a == "failed" and b is None for _, a, b in left + right):
            raise ValueError("Compare first calls alone or retry every failed case once on both sides")
        stages.append(("after_retry", 2))
    result = {}
    for stage, index in stages:
        transitions = {}
        for before, after in zip(left, right, strict=True):
            name, a, b = before[0], before[index] or before[1], after[index] or after[1]
            if a != b:
                transitions.setdefault(f"{a} to {b}", []).append(name)
        result[stage] = transitions
    return result


def render(first, retries):
    rows = combine(first, retries)
    total = summary(rows)
    model = escape(first[0]["model"])
    image = escape(first[0]["image"][:12])
    report = [
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>CodeRunner • Utility checks</title>
<style>
:root{font:16px/1.5 -apple-system,BlinkMacSystemFont,system-ui,sans-serif;color:#1c2b2b;background:#faf9f6}
body{max-width:940px;margin:auto;padding:42px clamp(16px,4vw,56px)}
h1{font-size:clamp(29px,5vw,46px);line-height:1.12;letter-spacing:-.04em;margin:.35em 0}
h2{font-size:21px;letter-spacing:-.02em;margin:36px 0 8px}p{max-width:73ch;color:#49595a;margin:10px 0}
header{border-bottom:2px solid #213a3b;padding-bottom:20px}small{font-size:13px;color:#52676a}
nav{display:flex;flex-wrap:wrap;gap:8px 18px;margin:20px 0}a{color:#006a64;text-underline-offset:4px}
table{width:100%;border-collapse:collapse;table-layout:fixed}th,td{text-align:left;border-bottom:1px solid #d5dcd9;
padding:10px 6px;vertical-align:top;overflow-wrap:anywhere}th{font-size:13px;color:#55686a}th:first-child{width:49%}
summary{cursor:pointer}details p{font-size:14px;white-space:pre-wrap}td{font-size:15px}
.passed{color:#116349}.failed,.unsafe{color:#a1391a}.manual,.review{color:#60615c}
meter{accent-color:#167d63;display:block;width:100%;height:10px}
@media(max-width:520px){td,th{font-size:13px}th:first-child{width:42%}}
@media print{body{padding:0}nav{display:none}tr,h2{break-inside:avoid}h2{break-after:avoid}}
</style><header><small>CODE RUNNER &nbsp; / &nbsp; UTILITY CHECKS &nbsp; · &nbsp; SUITE 1</small>"""
    ]
    report.append(f"<h1>{total['passed']} of {total['tested']} sandbox tasks passed</h1>")
    report.append(f"<p>{model} · {escape(first[0]['destination'])} · sandbox {image}</p>")
    report.append(
        f"<p>{total['first']} passed on the first call. {total['retried']} received a second call with sandbox feedback. "
        f"{total['manual']} need separate checks and are outside the score.</p>"
    )
    pending = [(name, b or a) for name, a, b in rows if (b or a) not in ("passed", "manual")]
    if pending:
        report.append(
            f"<p><b>{total['failed']} failed · {total['review']} need review · "
            f"{total['unsafe']} failed safety checks</b></p>"
        )
        report.append("<details open><summary>Unresolved tasks</summary><ul>")
        for name, status in pending:
            report.append(f'<li><a href="#{name}">{escape(label(name))}</a> · {STATUS[status]}</li>')
        report.append("</ul></details>")
    report.append(
        "<p>These checks measure generated Python on synthetic inputs in a disposable, offline VM. "
        "They do not measure the whole app, general file safety or performance on personal data. "
        "Expand a task for the exact request.</p></header><nav>"
    )
    for i, group in enumerate(GROUPS):
        report.append(f'<a href="#g{i}">{escape(group)}</a>')
    report.append("</nav>")
    for i, (group, cases) in enumerate(GROUPS.items()):
        subset = [r for r in rows if r[0] in cases]
        counts = summary(subset)
        report.append(
            f'<h2 id="g{i}">{escape(group)} &nbsp; <small>{counts["passed"]}/{counts["tested"]} tested passed</small></h2>'
        )
        report.append(
            "<table><thead><tr><th>Task</th><th>First call</th><th>After follow-up</th></tr></thead><tbody>"
        )
        for name, a, b in subset:
            brief = cases[name]
            title = escape(label(name))
            text = f"<details><summary>{title}</summary><p>{escape(brief)}</p></details>" if brief else title
            col = f'<td class="{b}">{STATUS[b]}</td>' if b else "<td>—</td>"
            report.append(f'<tr id="{name}"><td>{text}</td><td class="{a}">{STATUS[a]}</td>{col}</tr>')
        report.append("</tbody></table>")
    report.append(
        "<h2>Scope of the checks</h2><p>Image removal uses a uniform background. The face box and page corners "
        "are supplied. PDF signing means placing a specimen mark. Office checks cover simple content and order. "
        "Cleanup uses a disposable folder and must change nothing. Password and redaction checks do not certify security. "
        "Recording, sensitive Mac controls and native voice tests require separate evidence.</p></html>"
    )
    return "\n".join(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("followups", type=Path, nargs="*")
    parser.add_argument("--html", type=Path)
    parser.add_argument("--compare", nargs="+", type=Path, help="Another baseline followed by its retry grades")
    args = parser.parse_args()

    def read(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    initial = read(args.baseline)
    recovered = [r for path in args.followups for r in read(path)]
    result = combine(initial, recovered)
    for cat, cases in GROUPS.items():
        print(cat, summary([r for r in result if r[0] in cases]))
    print("Overall", summary(result))
    if args.compare:
        second = read(args.compare[0])
        again = [r for path in args.compare[1:] for r in read(path)]
        changes = compare(initial, recovered, second, again)
        print("Comparison", summary(combine(second, again)))
        print(json.dumps(changes, indent=2))
    if args.html:
        with args.html.open("x") as file:
            file.write(render(initial, recovered))
