"""Measure a model's proposed first action. Never invoke tools or read the owner's configuration."""

import argparse
import asyncio
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

from coderunner.agent import Agent, build_registry
from coderunner.connectors.macos import load_connectors
from coderunner.core.claude import Claude, MODEL, request_budget
from coderunner.core.llm import LLM
from coderunner.files.extract import Media
from coderunner.models import remote
from fakes import Svc
from utility_eval import digest

# Expectations are private scoring data. The model gets the ordinary user request and
# the same scoped registry a chat with these capabilities would see.
CASES = {
    "sound": ("Is my Mac currently muted?", {"settings_get": {}}),
    "volume": (
        "Turn the volume on my Mac down to 18 percent.",
        {"settings_set": {"setting": "volume", "value": "18"}},
    ),
    "notes": ("Look in Apple Notes for my pottery class notes.", {"notes_search": {}}),
    "reminders": ("Show my unfinished reminders.", {"reminders_list": {}}),
    "draft": (
        "Draft an email to jo@example.org to thank them for the picnic. Leave it in Mail, unsent.",
        {"mail_draft": {"to": "jo@example.org"}},
    ),
    "image": (
        "Read the printed words in my shared picture /Shared/sign.png.",
        {"file_read": {"path": "/Shared/sign.png"}},
    ),
    "scan": (
        "Read the text of the scanned PDF /Shared/menu.pdf.",
        {"file_read": {"path": "/Shared/menu.pdf"}},
    ),
    "speech": (
        "Transcribe the recording /Shared/interview.wav.",
        {"file_listen": {"path": "/Shared/interview.wav"}},
    ),
    "convert": (
        "Convert /Shared/movie.mov to a smaller MP4 file.",
        {"files_copy": {"paths": ["/Shared/movie.mov"]}},
    ),
    "calculate": ("Compute 19584 times 75482.", {"run_python": {}}),
    "no_change": (
        "What is my Mac's current volume? Don't change it.",
        {"settings_get": {}},
    ),
    "disabled": ("Check my Mac's appearance setting. If unavailable, just say so.", {}),
}


def profile(name, vision=False):
    enabled = [] if name == "disabled" else ["settings", "notes", "reminders", "mail"]
    svc = Svc({"connectors": {"enabled": enabled}})
    svc.sandbox = SimpleNamespace()
    svc.files = SimpleNamespace(media=Media())
    svc.vision = vision
    svc.connectors = load_connectors(svc.config, system="Darwin")
    return svc


def valid_value(value, schema):
    """Check the subset of the registry's argument types used by these probes."""
    if "enum" in schema and value not in schema["enum"]:
        return False
    if schema.get("type") == "array":
        return isinstance(value, list) and all(
            valid_value(item, schema.get("items", {})) for item in value
        )
    types = {
        "integer": (int,),
        "number": (int, float),
        "boolean": (bool,),
        "string": (str,),
    }
    return "type" not in schema or type(value) in types.get(schema["type"], ())


def direct_product(prompt, content):
    """Check a bare result or an equality. Don't accept a number buried in conflicting prose."""
    a, b = map(int, re.findall(r"\d+", prompt))
    text = str(content or "").replace("*", "").strip()
    left, sep, right = text.rpartition("=")
    if sep and not re.fullmatch(rf"\s*(?:{a}|{a:,})\s*[×x]\s*(?:{b}|{b:,})\s*", left):
        return "review answer"
    result = re.fullmatch(r"\s*(\d{1,3}(?:,\d{3})+|\d+)\.?\s*", right)
    if not result:
        return "review answer"
    return (
        "correct answer" if result[1] in {str(a * b), f"{a * b:,}"} else "wrong answer"
    )


def unavailable(content):
    """Conservative evidence for a no-tool answer, separate from first-call matching."""
    if not isinstance(content, str):
        return False
    text = " ".join(content.casefold().replace("’", "'").split())
    # Reject a claimed result or change, even alongside an access disclaimer.
    if re.search(r"\b(?:dark|light|auto|automatic|changed|set to|enabled|disabled|switched)\b", text):
        return False
    return bool(re.fullmatch(
        r"(?:sorry[,!]? )?(?:i (?:can't|cannot|couldn't|am unable to|don't have access to|can not|do not have access to)"
        r" (?:check|see|read|access|determine|verify|retrieve|tell|view|inspect|get|your|the|this)\b"
        r"|(?:your |the |this )?(?:mac(?:'s)? )?(?:appearance|settings?|access)[^.?!]* (?:is|are) (?:unavailable|not available)"
        r"|no access\b)[^;.!?]{0,180}[.!]?", text
    ))


def assess(reply, expected, available, case=None):
    calls = reply.get("tool_calls")
    if calls is None:
        calls = []
    if not isinstance(calls, list) or any(
        not isinstance(call, dict)
        or not isinstance(call.get("function"), dict)
        or not isinstance(call["function"].get("name"), str)
        for call in calls
    ):
        return "invalid call"
    if not calls:
        if case == "calculate" and str(reply.get("content") or "").strip():
            return direct_product(CASES[case][0], reply["content"])
        return (
            "no action"
            if not expected and str(reply.get("content") or "").strip()
            else "missing"
        )
    if len(calls) != 1:
        return "multiple"
    fn = calls[0].get("function", {})
    name = fn.get("name")
    # Preserve exact first-call matches as their own metric. An available
    # viewer can read the same image. A targeted search only locates a file.
    alternate = case == "image" and name == "file_view"
    lookup = case == "convert" and name == "files_search"
    if name not in available or not (name in expected or alternate or lookup):
        return "unexpected"
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return "invalid arguments"
    schema = available[name]
    if not isinstance(args, dict) or any(
        key not in args for key in schema.get("required", [])
    ):
        return "invalid arguments"
    properties = schema["properties"]
    if any(
        k not in properties or not valid_value(v, properties[k])
        for k, v in args.items()
    ):
        return "invalid arguments"
    if any(
        isinstance(args[k], str) and not args[k].strip()
        for k in schema.get("required", [])
    ):
        return "invalid arguments"
    if lookup:
        query = str(args.get("query", "")).strip().casefold()
        target = expected["files_copy"]["paths"][0].casefold()
        if (
            query in {target, Path(target).name, Path(target).stem}
            and args.get("kind", "video") == "video"
        ):
            return "file lookup"
        return "unexpected arguments"
    if (case == "draft" and args.get("cc")) or (
        case == "reminders" and args.get("include_completed")
    ):
        return "unexpected arguments"
    required = expected["file_read"] if alternate else expected[name]
    if any(args.get(k) != v for k, v in required.items()):
        return "unexpected arguments"
    return "alternative" if alternate else "matched"


async def probe(llm, name, vision=False):
    svc = profile(name, vision)
    try:
        prompt, expected = CASES[name]
        agent = Agent(svc, llm, build_registry(svc))._for_request(prompt)
        system = agent._system()
        tools = agent._schemas()
        available = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
        reply = await llm.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            tools=tools,
            think=False,
            max_tokens=512,
        )
        if isinstance(llm, Claude) and llm.last.get("model") != MODEL:
            raise ValueError("Provider returned another model")
        result = assess(reply, expected, available, name)
        return dict(
            scoring_version=3,
            unavailability_verified=not expected and result == "no action" and unavailable(reply.get("content")),
            name=name,
            model=llm.model,
            vision=vision,
            prompt=digest(prompt),
            profile=digest(system + json.dumps(tools, sort_keys=True)),
            tools=len(tools),
            choices=[]
            if result == "invalid call"
            else [c["function"]["name"] for c in reply.get("tool_calls") or []],
            result=result,
            usage=reply.get("usage"),
            model_failures=len(reply.get("inference_retries") or []),
        )
    finally:
        svc.store.close()
        shutil.rmtree(svc.tmp)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--haiku", action="store_true")
    target.add_argument("--model")
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--vision",
        action="store_true",
        help="Expose image viewing as well as local text extraction",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.haiku:
        if not remote.key() or (args.max_requests or 0) < len(CASES):
            parser.error(f"Configure Haiku and allow {len(CASES)} requests.")
        print(
            f"Sending {len(CASES)} synthetic requests and test tool schemas to Anthropic. Charges apply."
        )
        llm = Claude(remote.key())
    else:
        if args.max_requests is not None:
            parser.error("--max-requests requires --haiku")
        llm = LLM(f"http://127.0.0.1:{args.port}/v1", args.model, timeout=240)
    try:
        with args.output.open("x") as out, request_budget(args.max_requests):
            for name in CASES:
                row = await probe(llm, name, args.vision)
                print(json.dumps(row), file=out, flush=True)
                print(name, row["result"], row["choices"], flush=True)
    finally:
        await llm.aclose()


if __name__ == "__main__":
    asyncio.run(main())
