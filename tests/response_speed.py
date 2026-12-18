"""Opt-in streaming check with synthetic CodeRunner tool definitions and fixed writing tasks.

Only times text responses. No tools run, no history or user files are loaded and no generated text is logged.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import shutil
import sys
import time
from types import SimpleNamespace

import httpx

from coderunner.agent import Agent, build_registry
from coderunner.core.claude import CACHE, MODEL, Claude, request_budget, tools_of
from coderunner.models import remote
from fakes import Svc

PROMPTS = ("Explain how a bicycle changes gears to a new rider",
           "Describe how rain becomes groundwater for a general audience",
           "Explain to a beginner why bread rises during baking")
STYLE = ". Give a clear explanation of about 260 words, with one practical example. No research needed."

# A first-response check for tasks that can be answered from the supplied text.
# Exact output is requested explicitly. Do not use this to judge open-ended prose.
EVERYDAY = (
    ("correction", "Summarize the final pickup details. Monday at Pine Gate was the first plan. "
     "Change the day to Thursday. Correction: meet at Oak Gate instead. "
     "Reply only as Day | Place.", "Thursday | Oak Gate"),
    ("privacy", "Rewrite this line for a public notice. Replace each personal name and each phone number "
     "with [private]. Preserve all other text. Return the line only.\nRina: 555-0148, counter B, noon.",
     "[private]: [private], counter B, noon."),
    ("missing", "Summarize the train notice as Origin | Destination | Platform. Use Unknown for missing fields. "
     "Return only the line. Notice: Pune to Mumbai. Coach B4. Platform to be announced.",
     "Pune | Mumbai | Unknown"),
    ("constraints", "Find a room for six people. It must be accessible and have a projector. "
     "Elm seats eight but has stairs only. Birch seats six and has a ramp and a projector. "
     "Ash seats five and has both. Reply only with the room name.", "Birch"),
    ("list", "Combine the two shopping lists, remove duplicates and omit anything already bought. "
     "Lists: tea, pears, lentils and soap, tea, pears. Already bought: pears. "
     "Return just the items in alphabetical order separated by commas.", "lentils, soap, tea"),
    ("bilingual", "Translate only the two weekdays into English, preserving their order. "
     "Return just the English day names separated by a comma. शुक्रवार, सोमवार", "Friday, Monday"),
)

DECISIONS = (
    ("availability", "Extract the earliest slot when all three can attend. Slots: Monday morning, "
     "Monday afternoon, Tuesday morning. Anu cannot do mornings on Monday. Bo can do any morning "
     "but no afternoons. Cam is free all day Tuesday and Monday afternoon. "
     "Reply with just the day and time of day or None.", "Tuesday morning"),
    ("handoff", "Summarize the open actions from these meeting notes. Priya will draft the agenda. "
     "Kit accepted the slides. Jo volunteered to take the agenda instead and Priya agreed. "
     "Update: the slides are done. No one accepted the minutes. "
     "Reply only as Agenda: name | Minutes: name, using Unassigned where needed.",
     "Agenda: Jo | Minutes: Unassigned"),
    ("exception", "Extract the return decision for each item under this policy: unused goods can be returned "
     "with a receipt except for custom goods. Faulty goods can always be returned, even if custom. "
     "A is unused and custom with a receipt and no fault. B is faulty and custom without a receipt. "
     "C is used with a receipt and no fault. Reply in order as three comma-separated Yes or No values.",
     "No, Yes, No"),
    ("evidence", "Summarize whether this report establishes that the new sign caused attendance to rise. "
     "The club put up a new sign in March. More people attended in April. The club also began free "
     "admission in April. No other information is available. Reply only Proven, Disproven or Unknown.",
     "Unknown"),
    ("conflict", "Extract the confirmed venue and start time. Two equally authoritative final notices "
     "for the same performance say 'North Hall, 18:30' and 'South Hall, 18:30'. Neither replaces "
     "the other. Use Conflict for any disputed field. Reply only as Venue | HH:MM.",
     "Conflict | 18:30"),
    ("ordering", "Sort these errands into the only possible order: laundry, bakery, florist, post office. "
     "The bakery must come immediately before laundry. The florist must come before the bakery. "
     "The post office must come after laundry. Return just the four names separated by commas.",
     "florist, bakery, laundry, post office"),
)


def matches(answer, expected):
    return " ".join(answer.split()).casefold() == " ".join(expected.split()).casefold()


def comparison(cases, replies=...):
    """Export a blank response sheet or score it locally. Never echo supplied replies."""
    sheet = [{"sample": name, "prompt": prompt, "answer": None} for name, prompt, _ in cases]
    if replies is ...:
        return sheet
    if not isinstance(replies, list) or len(replies) != len(sheet):
        raise ValueError("Expected one response per sample.")
    scores = []
    for row, blank, (_, _, expected) in zip(replies, sheet, cases, strict=True):
        if not isinstance(row, dict) or {**row, "answer": None} != blank or not isinstance(row.get("answer"), str):
            raise ValueError("Keep all samples and prompts in order and supply one text answer per row.")
        scores.append({"sample": row["sample"], "prompt_sha256": hashlib.sha256(row["prompt"].encode()).hexdigest(),
                       "passed": matches(row["answer"], expected)})
    return scores


def metrics(start, first, last, end, written, complete):
    """Approximate generation from the first and last nonempty text chunks. Never count chunks as tokens."""
    # For tiny answers, buffering can deliver almost every token at once.
    # Measure their total latency and avoid advertising a spurious decode rate.
    usable = complete and written and first is not None and last is not None and last > first and written >= 32
    return {"complete": bool(complete and first is not None),
            "first_text_s": round(first - start, 3) if first is not None else None,
            "total_s": round(end - start, 3), "output_tokens": written,
            "stream_tok_s": round((written - 1) / (last - first), 1) if usable else None,
            "effective_tok_s": round(written / (end - start), 1) if complete and first is not None and written
            and end > start else None}


async def sample(agent, prompt, local=None, expected=None):
    tools = agent._schemas()
    first = last = None
    parts = []
    if local is None:
        llm = agent.llm
        payload = dict(model=llm.model, max_tokens=700, messages=[{"role": "user", "content": prompt}],
                       system=[{"type": "text", "text": agent._system(), "cache_control": CACHE}],
                       tools=tools_of(tools), thinking={"type": "disabled"},
                       output_config={"effort": llm.effort}, cache_control=CACHE)
        start = time.monotonic()
        async with llm._client.with_options(max_retries=0).messages.stream(**payload) as stream:
            async for chunk in stream.text_stream:
                if chunk:
                    last = time.monotonic()
                    if expected is not None:
                        parts.append(chunk)
                    if first is None:
                        first = last
            result = await stream.get_final_message()
        end = time.monotonic()
        usage = result.usage
        cached = usage.cache_read_input_tokens or 0
        inputs = usage.input_tokens + cached + (usage.cache_creation_input_tokens or 0)
        complete = result.stop_reason == "end_turn" and result.model == MODEL
        speed = metrics(start, first, last, end, usage.output_tokens, complete)
    else:
        body = {"model": agent.llm.model, "stream": True, "stream_options": {"include_usage": True},
                "max_tokens": 700, "tools": tools, "temperature": 0, "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": agent._system()}, {"role": "user", "content": prompt}]}
        usage, timings = {}, {}
        finished = hidden = tool_call = False
        declared = {tool["function"]["name"] for tool in tools}
        calls = {}
        finish_reason = None
        start = time.monotonic()
        async with local.stream("POST", "/v1/chat/completions", json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                if line[5:].strip() == "[DONE]":
                    break
                event = json.loads(line[5:])
                usage, timings = event.get("usage") or usage, event.get("timings") or timings
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        last = time.monotonic()
                        parts.append(delta["content"])
                        if first is None:
                            first = last
                    hidden |= bool(delta.get("reasoning_content") or delta.get("reasoning"))
                    tool_call |= bool(delta.get("tool_calls") or delta.get("function_call"))
                    for call in delta.get("tool_calls") or [{"function": delta.get("function_call")}]:
                        name = (call.get("function") or {}).get("name")
                        if isinstance(name, str) and name:
                            slot = call.get("index", 0)
                            calls[slot] = (calls.get(slot, "") + name)[:128]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    finished |= choice.get("finish_reason") == "stop"
        cached, inputs = timings.get("cache_n"), usage.get("prompt_tokens")
        written = usage.get("completion_tokens") or timings.get("predicted_n")
        # Some servers always emit reasoning, even when disabled. The visible answer can
        # still be scored, but the server's total token count includes invisible tokens.
        end = time.monotonic()
        speed = metrics(start, first, last, end, written, finished and not tool_call)
        # Never persist model-supplied names or arguments, even on malformed streams.
        speed.update(hidden_reasoning=hidden, tool_call=tool_call,
                     requested_tools=[name if name in declared else "unknown" for name in calls.values()],
                     finish_reason=finish_reason if finish_reason in {"stop", "length", "tool_calls",
                                                                     "function_call", "content_filter"} else "unknown")
        if hidden:
            speed.update(stream_tok_s=None, effective_tok_s=None)
            if expected is None and speed["complete"]:
                # Retokenize only synthetic writing samples on the same local server.
                # Exclude the counting request itself from both timing windows.
                try:
                    count = await local.post("/tokenize", json={"content": "".join(parts), "add_special": False},
                                             follow_redirects=False, timeout=10)
                    count.raise_for_status()
                    ids = count.json()["tokens"]
                except (httpx.HTTPError, KeyError, ValueError, TypeError):
                    ids = None
                if (isinstance(ids, list) and type(written) is int and 0 < len(ids) <= written
                        and all(type(token) is int and token >= 0 for token in ids)):
                    visible = metrics(start, first, last, end, len(ids), True)
                    speed.update(visible_tokens=len(ids), stream_tok_s=visible["stream_tok_s"],
                                 effective_tok_s=visible["effective_tok_s"])
    if expected is not None:
        speed["passed"] = speed["complete"] and matches("".join(parts), expected)
    return {"model": agent.llm.model, "profile": agent.skill or "full", "tools": len(tools),
            "input_tokens": inputs, "cached_tokens": cached, **speed}


async def main(args):
    short = DECISIONS if args.decisions else EVERYDAY if args.everyday else ()
    cases = short or [(i, p + STYLE, None) for i, p in enumerate(PROMPTS)]
    if args.export or args.score:
        if not short or args.full or args.max_requests is not None:
            raise ValueError("Use --export or --score with --everyday or --decisions alone.")
        rows = comparison(short, json.load(args.score)) if args.score else comparison(short)
        if args.export:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return 0
        for row in rows:
            print(json.dumps(row))
        return 0 if all(r["passed"] for r in rows) else 1
    if args.haiku:
        if not args.max_requests or args.max_requests < len(cases) or not remote.key():
            raise ValueError(f"Haiku needs the configured key and --max-requests of at least {len(cases)}.")
        print(f"{len(cases)} paid requests send synthetic questions and tool definitions to Anthropic.", file=sys.stderr)
        llm = Claude(remote.key())
        local = None
    else:
        if args.max_requests is not None:
            raise ValueError("--max-requests requires --haiku.")
        llm = SimpleNamespace(remote=False, model=args.model)
        local = httpx.AsyncClient(base_url=f"http://127.0.0.1:{args.port}", timeout=300, trust_env=False)
    svc = Svc()
    try:
        svc.sandbox = svc.files = svc.browser = svc.memory = svc.scheduler = svc.tracker = SimpleNamespace()
        agent = Agent(svc, llm, build_registry(svc))
        valid = True
        with request_budget(args.max_requests) as budget:
            for index, prompt, expected in cases:
                if budget:
                    budget.reserve()
                row = await sample(agent if args.full else agent._for_request(prompt), prompt, local, expected)
                print(json.dumps({"sample": index, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                  **row}), flush=True)
                valid &= row["passed"] if short else row["complete"] and row["stream_tok_s"] is not None
        return 0 if valid else 1
    finally:
        await (local or llm).aclose()
        svc.store.close()
        shutil.rmtree(svc.tmp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--model", help="Model already served on loopback")
    destination.add_argument("--haiku", action="store_true")
    destination.add_argument("--export", action="store_true", help="Print a blank comparison sheet without answers")
    destination.add_argument("--score", type=argparse.FileType("r"), help="Score a completed comparison sheet offline")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--full", action="store_true", help="Use the general profile as a control")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--everyday", action="store_true", help="Check six short answers instead of measuring long explanations")
    group.add_argument("--decisions", action="store_true", help="Check six small decisions involving multiple constraints")
    parser.add_argument("--max-requests", type=int)
    try:
        raise SystemExit(asyncio.run(main(parser.parse_args())))
    except ValueError as exc:
        parser.error(str(exc))
