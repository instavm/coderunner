"""Three consecutive first-pass challenges. Opt in explicitly to any paid inference."""
from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import re
import sys

from coderunner.core.claude import request_budget
from coderunner.core.config import Config
from coderunner.core.llm import LLMError
from coderunner.eval.workflow_history import measured_cuts
from coderunner.models import remote, tasks
from live_browse_eval import DecisionEvidence, challenge_cases, trial

DATES = ("2029-05-14", "2030-09-18", "2032-02-21", "2029-11-12",
         "2031-03-28", "2028-08-17", "2032-11-09", "2030-07-20")
MULTI = ["terms", "units", "errands"]
CHECKS = {"revisit", "party", *MULTI}


def review_flags(item: dict) -> list[str]:
    """Surface possible quality issues without exporting any answer text or scoring uncertainty as failure."""
    flags = set()
    for field in ("first_answer", "answer"):
        reply = item.get(field) or ""
        if re.search(r"\b(?:calendar_term|run_python|browser_\w+|file_read|files_search|load_tools)\b", reply):
            flags.add("internal tool name")
        if re.search(r"\b(?:impli\w*|suggests?|assum\w*)\b[^.!?\n]{0,140}\b(?:does not|doesn['’]t|not explicitly) "
                     r"(?:explicitly )?(?:state|specif|mention|confirm|say|give)|"
                     r"\b(?:calculator|calculation tool) (?:returned|gave|reported)\b", reply, re.I):
            flags.add("check attribution against evidence")
        if re.search(r"\b(?:as (?:I )?(?:said|explained|noted) (?:earlier|before)|"
                     r"(?:my|the) (?:earlier|previous) (?:reply|answer))\b", reply, re.I):
            flags.add("reference to an earlier reply")
        # Report overlap between the lead paragraph and the first numbered item.
        # A useful summary can repeat facts, so this is a reading aid only.
        sections = re.split(r"(?m)^\s*\d+[.)]\s+", reply, maxsplit=2)
        if len(sections) == 3 and sections[0].strip():
            def facts(part):
                part = re.sub(r"https?://\S+", "", part)
                return set(re.findall(r"\b\d{2,}(?:[,:.]\d+)*\b", part))
            if len(facts(sections[0]) & facts(sections[1])) >= 2:
                flags.add("possible repeated introduction")
    return sorted(flags)


def public_check(item: dict) -> dict:
    fields = ("name", "passed", "seconds", "why", "errors", "requests", "browser_failures", "tool_failures",
              "model_failures", "model_cancellations", "first_request_s", "initial_prompt", "largest_prompt", "model_s", "wrote_tokens", "effective_tok_s")
    public = {**{key: item[key] for key in fields if key in item}, "review": review_flags(item)}
    public["generation_cuts"] = measured_cuts(item)
    if item["name"] in CHECKS - set(MULTI):
        public["approval_clean"] = DecisionEvidence.clean(item.get("approval_checks"))
    return public


def clean_execution(item):
    counts = ("browser_failures", "tool_failures", "model_failures", "model_cancellations")
    return (measured_cuts(item) == 0 and all(type(item.get(k)) is int and item[k] == 0 for k in counts)
            and (item["name"] in MULTI or DecisionEvidence.clean(item.get("approval_checks"))))


def complete(items: list[dict]) -> bool:
    return (len(items) == len(CHECKS) and {i.get("name") for i in items} == CHECKS
            and all(i.get("passed") is True and not i.get("incomplete") and not i.get("errors") and not i.get("error")
                    and type(i.get("requests")) is int and i["requests"] > 0 for i in items))


async def evaluate(args) -> int:
    """Use one request counter across warm-ups, browser interactions, retries and all rounds."""
    if args.haiku:
        if not args.max_requests or args.max_requests < 1:
            raise ValueError("Set a positive --max-requests for the entire Haiku run.")
        if not remote.key() or not remote.sdk_installed():
            raise ValueError("The Haiku profile needs a saved key and the Anthropic client.")
        args.model = remote.DEFAULT
        print("Anthropic will receive public page content and synthetic tasks. API charges may apply.", file=sys.stderr)
    elif args.max_requests is not None:
        raise ValueError("--max-requests requires --haiku.")
    config = Config({"models": {"runtime": "openai", "base_url": f"http://127.0.0.1:{args.port}/v1",
                                "chat": args.model, "context": args.context},
                     "agent": {"thinking": "off", "step_tokens": 2048}})
    if args.haiku:
        config.set("models.remote", {"provider": remote.PROVIDER, "model": args.model})
    baseline = None
    with request_budget(args.max_requests) as budget:
        for variant in range(args.start, args.start + 3):
            day = datetime.date.fromisoformat(DATES[variant - 1])
            items, error = [], ""
            try:
                for case in challenge_cases(variant):
                    result = await trial(case, args)
                    items.append(result)
                    if result.get("model") != args.model:
                        error = "Unexpected browser model"
                        break
                if not error and (not args.haiku or all(item.get("passed") for item in items)):
                    # No selection history, no changes to the user's configured provider.
                    run = await tasks._trial(config, MULTI, False, lambda _: None, day)
                    items.extend(run.get("tasks", []))
                    stack = tuple(run.get(k) for k in ("model", "runtime", "build", "context", "thinking", "suite"))
                    if (run.get("ok") is not True or run.get("fixture_date") != day.isoformat()
                            or run.get("suite") != tasks.SUITE or run.get("repeats", 1) != 1
                            or not tasks.valid_scores(run, set(MULTI))):
                        error = "Missing or mismatched multi-step trial"
                    elif run.get("model") != args.model or (baseline and stack != baseline):
                        error = "Model or configuration changed"
                    baseline = stack
            except (LLMError, asyncio.TimeoutError) as exc:
                error = type(exc).__name__
            if budget and budget.blocked:
                error = "Request limit reached"
            passed = not error and complete(items)
            if not passed and not error and all(item.get("passed") is True for item in items):
                error = "Missing or inconsistent check evidence"
            clean = passed and all(clean_execution(t) for t in items)
            if passed and args.require_clean and not clean:
                error = "A tool, model or approval check was interrupted or missing evidence"
                passed = False
            print(json.dumps({"variant": variant, "fixture_date": day.isoformat(), "model": args.model,
                              "provider": "anthropic" if args.haiku else "loopback", "suite": tasks.SUITE,
                              "clean": clean, "require_clean": args.require_clean,
                              "passed": passed, "error": error, "attempts_so_far": budget.used if budget else None,
                              "checks": [public_check(t) for t in items]}), flush=True)
            if not passed:
                return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--model", help="Model already served on loopback")
    destination.add_argument("--haiku", action="store_true")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--timeout", type=int, default=240, help="Seconds per public browsing task")
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--require-clean", action="store_true",
                        help="Require uninterrupted model, tool and browser approval checks")
    parser.add_argument("--start", type=int, choices=range(1, len(DATES) - 1), default=1)
    try:
        raise SystemExit(asyncio.run(evaluate(parser.parse_args())))
    except ValueError as exc:
        parser.error(str(exc))
