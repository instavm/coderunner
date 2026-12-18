"""Expose a simulator's declared actions to the ordinary agent without any host tools."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

from coderunner.agent.tools import Tool, ToolRegistry


class ObservationHistory:
    """Compare only returned records of identical queries. Never infer creation or deletion."""

    def __init__(self):
        self.previous = {}

    def observe(self, key, value, *, visible_count=None):
        field = None
        if isinstance(value, dict):
            lists = [k for k, v in value.items() if isinstance(v, list)]
            if len(lists) != 1 or "error" in value:
                self.previous.pop(key, None)
                return None
            field = lists[0]
            value = value[field]
        if not isinstance(value, list) or len(value) > 512:
            self.previous.pop(key, None)
            return None
        # A changed row is not necessarily a newly created item. Compare
        # multisets so reordering and duplicate entries do not cause alerts.
        rows = [hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).digest()
                for row in value]
        old = self.previous.pop(key, None)
        if len(self.previous) >= 32:
            self.previous.pop(next(iter(self.previous)))
        group = hashlib.sha256(json.dumps(field).encode()).digest()
        self.previous[key] = group, Counter(rows)
        if old is None or old[0] != group:
            return {"baseline": True, "existing_rows": len(rows), "earlier_state": "unknown"}
        remaining = old[1]
        changed = []
        for position, digest in enumerate(rows, 1):
            if remaining[digest]:
                remaining[digest] -= 1
            else:
                changed.append(position)
        if visible_count is not None and changed and changed[-1] > visible_count:
            # Row numbers beyond the displayed page cannot be used to locate a result.
            return {"changes_beyond_visible_rows": True}
        return {"new_or_changed_row_numbers": changed[:32], "new_or_changed_count": len(changed),
                "previous_rows_not_returned": sum(remaining.values())}


def _page_bounds(meta):
    """Normalize one unambiguous, half-open range and collection size."""
    if "range" in meta or "total" in meta:
        bounds, total = meta.get("range"), meta.get("total")
    else:
        spans = [v for k, v in meta.items() if k.endswith("_range")]
        lengths = [v for k, v in meta.items() if k.endswith(("_length", "_total"))]
        if len(spans) != 1 or len(lengths) != 1:
            return None
        bounds, total = spans[0], lengths[0]
    if (isinstance(bounds, list) and len(bounds) == 2
            and all(type(n) is int for n in (*bounds, total))
            and 0 <= bounds[0] < bounds[1] <= total):
        return bounds, total
    return None


def _visible_page(record, limit):
    """End an oversized page at a whole row. Continue from the first unseen row."""
    value = record["result"]
    meta = value["metadata"]
    page = _page_bounds(meta)
    lists = [k for k, v in value.items() if isinstance(v, list)]
    if not page or len(lists) != 1:
        return None
    # Keep the declared range key. Mixing scoped and plain ranges would
    # leave two conflicting cursors in the public result.
    ranges = [k for k in meta if k == "range" or k.endswith("_range")]
    if len(ranges) != 1:
        return None
    (start, end), total = page
    field, = lists
    rows = value[field]
    if len(rows) != end - start:
        return None
    # Reserve room for page history and change markers added by observation().
    def size(obj):
        return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))

    room = limit - 512 - size({**record, "result": {**value, field: []}})
    for i, row in enumerate(rows):
        room -= size(row) + 1
        if room < 0:
            if not i:
                return None
            cursor = start + i
            shown = dict(meta, remaining=total - cursor, next_offset=cursor, page_shortened=True)
            shown[ranges[0]] = [start, cursor]
            return {**record, "result": {**value, "metadata": shown, field: rows[:i]}}
    return record


def _compact_read(text: str, messages: list[dict]) -> str:
    """Reference identical app data only while the entire earlier result is still in context."""
    prefix, suffix = '<untrusted source="use_app">\n', '\n</untrusted>'

    def unpack(body):
        if not isinstance(body, str) or not body.startswith(prefix + "{") or not body.endswith(suffix):
            return None
        try:
            record = json.loads(body[len(prefix):-len(suffix)])
        except (ValueError, RecursionError):
            return None
        if not isinstance(record, dict) or "result" not in record or "clock" not in record:
            return None
        value = record["result"]
        if isinstance(value, dict) and "notifications" in value:
            return None
        if isinstance(value, dict) and isinstance(value.get("metadata"), dict):
            value["metadata"].pop("unchanged_repeats", None)
        return record

    if not (current := unpack(text)) or current.get("unchanged_since_previous_read") is not True:
        return text
    repeats = current.get("repeat_count")
    if type(repeats) is not int or repeats < 1 or (len(text) < 1500 and repeats < 2):
        return text
    # JSON equality in Python conflates true and 1. Compare canonical serializations.
    def canonical(record):
        return json.dumps(record["result"], sort_keys=True, ensure_ascii=False)

    value = canonical(current)
    for msg in reversed(messages):
        if msg.get("role") == "user":
            break
        if msg.get("role") != "tool":
            continue
        target = msg.get("tool_call_id")
        if not isinstance(target, str) or not re.fullmatch(r"[\w.-]{1,128}", target):
            continue
        previous = unpack(msg.get("content"))
        if previous and canonical(previous) == value:
            summary = dict(clock=current["clock"], unchanged_since_previous_read=True,
                           repeat_count=current.get("repeat_count"), same_result_as_tool_call=target)
            if "pagination" in current:
                summary["pagination"] = current["pagination"]
            # Retain the current cursor even when the page contents are
            # redundant. A reference alone loses the next available offset.
            result = current["result"]
            meta = result.get("metadata") if isinstance(result, dict) else None
            if isinstance(meta, dict):
                paging = {key: meta[key] for key in ("range", "total", "remaining", "next_offset")
                          if key in meta}
                if "pagination" in current and (span := _page_bounds(meta)):
                    paging.update(range=span[0], total=span[1])
                if paging and len(json.dumps(paging)) <= 200:
                    summary["metadata"] = paging
            brief = prefix + json.dumps(summary, ensure_ascii=False) + suffix
            return brief if len(brief) < len(text) else text
    return text


class PageHistory:
    """Remember offsets returned for the same query, never the underlying records."""

    def __init__(self):
        self.pages = {}

    def observe(self, name, arguments, meta, signature, *, changed=False):
        page = _page_bounds(meta)
        if not page or page[0][0] != arguments.get("offset", 0):
            return None
        bounds, total = page
        filters = {k: v for k, v in arguments.items() if k not in ("offset", "limit")}
        key = hashlib.sha256(json.dumps([name, filters], sort_keys=True).encode()).digest()
        old_total, spans = self.pages.get(key, (total, {}))
        span = tuple(bounds)
        # A changed row can move the visible cut point even at the same
        # requested offset. Invalidate that query's old coverage as well.
        if changed or old_total != total or (span in spans and spans[span] != signature):
            spans = {}
        revisit = span in spans
        # An offset can change without revealing anything new. Count the
        # union of overlapping intervals, including changes in page size.
        overlap, covered = 0, span[0]
        for start, end in sorted(spans):
            overlap += max(0, min(end, span[1]) - max(start, covered))
            covered = max(covered, end)
        spans[span] = signature
        self.pages[key] = total, spans
        cursor = 0
        for start, end in sorted(spans):
            if start > cursor:
                break
            cursor = max(cursor, end)
        # Returned offsets do not prove the model read every item, or that
        # the app still has the same data. Always permit a fresh lookup.
        info = dict(distinct_pages=len(spans), revisited_page=revisit)
        if overlap:
            info["previously_returned_positions"] = overlap
        if cursor == total:
            info["all_offsets_returned"] = True
        else:
            info["first_unseen_offset"] = cursor
        return info


def _signatures(entries):
    """Keep declared fields and descriptions, grouping arguments by whether they are required."""
    actions = {}
    for entry in entries:
        item = {k: v for k, v in entry.items() if k not in ("name", "arguments")}
        for name, fields in entry["arguments"].items():
            group = "required" if fields.get("required") else "optional"
            item.setdefault(group, {})[name] = {
                k: v for k, v in fields.items() if k != "required" and not (k == "description" and v == "")
            }
        actions[entry["name"]] = item
    return json.dumps(actions, ensure_ascii=False, separators=(",", ":"))


def _compact_listing(text: str, messages: list[dict]) -> str:
    """A repeat is redundant only while the exact, complete listing is still visible."""
    if len(text) < 600 or not text.startswith("{"):
        return text
    try:
        entries = json.loads(text)
    except ValueError:
        return text
    if not isinstance(entries, dict) or not entries or not all(isinstance(v, dict) and "app" in v
                                                               for v in entries.values()):
        return text
    for item in reversed(messages):
        if item.get("role") == "user":
            break
        if item.get("role") == "tool" and item.get("content") == text:
            ref = item.get("tool_call_id")
            if isinstance(ref, str) and re.fullmatch(r"[\w.-]{1,128}", ref):
                link = json.dumps({"same_actions_as_tool_call": ref, "actions": list(entries)}, ensure_ascii=False)
                return link if len(link) < len(text) else text
    return text


def registry(svc, catalogue, dispatch, *, metrics=None):
    """Load one app's signatures on demand. The model can only call the supplied actions."""
    apps = {}
    known = {}
    for entry in catalogue:
        name, app = entry["name"], entry["app"]
        if not name or name in known or not app:
            raise ValueError("Invalid simulator catalogue")
        known[name] = entry
        apps.setdefault(app, []).append(name)
    if not known:
        raise ValueError("No simulated applications")
    loaded = set()
    reads = {}
    history = PageHistory()
    observations = ObservationHistory()
    previous_context = None

    def record_metric(key, count=1):
        if metrics is not None:
            metrics[key] = metrics.get(key, 0) + count

    def compact_page(text, messages):
        brief = _compact_read(text, messages)
        if brief != text:
            record_metric("referenced_reads")
            record_metric("characters_saved", len(text) - len(brief))
        # Only the bridge writes this outer envelope. Never copy a field
        # from an application's untrusted payload into a control message.
        prefix = '<untrusted source="use_app">\n{"unchanged_since_previous_read":'
        if text.startswith(prefix) and text.endswith("\n</untrusted>"):
            count = re.match(r'\s*true,\s*"repeat_count":\s*([1-9]\d{0,5}),', text[len(prefix):])
            if count and int(count[1]) in (2, 5, 10, 20, 40):
                record_metric("polling_notices")
                brief += ("\nNote: repeated checks returned the same data. If waiting for a change, "
                          "use a notification or wait action when available. Otherwise move to the "
                          "remaining work or report what is still missing.")
        return brief

    def observation(ctx, name, arguments, text, *, fresh=True):
        """Compare fresh public reads before truncation, independent of the polling clock."""
        nonlocal previous_context
        previous_reads, ctx.unchanged_reads = ctx.unchanged_reads, 0
        rescanned, ctx.rescanned_pages = ctx.rescanned_pages, 0
        # User corrections, writes and notifications can change the meaning of an identical read.
        boundary = (id(ctx), len(ctx.heard), len(ctx.inbox))
        if previous_context != boundary or known[name].get("read_only") is not True:
            reads.clear()
            history.pages.clear()
            observations.previous.clear()
            previous_context = boundary
        if known[name].get("read_only") is not True:
            return text
        try:
            record = json.loads(text)
        except (TypeError, ValueError):
            reads.clear()
            history.pages.clear()
            observations.previous.clear()
            return text
        if not isinstance(record, dict) or record.keys() != {"clock", "result"}:
            observations.previous.clear()
            return text
        value = record["result"]
        if isinstance(value, dict) and "notifications" in value:
            reads.clear()
            history.pages.clear()
            observations.previous.clear()
            return text
        # Compare the entire response before fitting it to the model's budget.
        # An identical visible prefix says nothing about the rest of the page.
        original = value
        if isinstance(value, dict) and isinstance(value.get("metadata"), dict):
            meta = {k: v for k, v in value["metadata"].items() if k != "unchanged_repeats"}
            original = {**value, "metadata": meta}
        visible_count = None
        if ("offset" in known[name]["arguments"] and isinstance(value, dict)
                and isinstance(value.get("metadata"), dict)):
            limit = int(getattr(svc.llm, "tool_output_chars", 0) or svc.config.get("agent.tool_output_chars", 12000))
            if len(text) > limit - 512:
                fitted = _visible_page(record, limit)
                if fitted is None:
                    # Leave the registry's explicit truncation notice intact.
                    # A partial record cannot establish complete coverage.
                    record_metric("unbounded_pages")
                    return text
                if fitted is not record:
                    record_metric("shortened_pages")
                    record = fitted
                    value = record["result"]
                    visible_count = next(len(v) for v in value.values() if isinstance(v, list))
                    text = json.dumps(record, ensure_ascii=False, separators=(",", ":"))

        def digest(obj):
            return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).digest()
        key = digest([name, arguments])
        signature = digest(original)
        old, count = reads.get(key, (None, 0))
        monitoring = re.search(r"\b(?:watch|monitor|poll|every (?:\d+ )?(?:second|minute|hour|day)s?|"
                               r"keep checking|notify me when|wait (?:for|until)|when (?:it|they) changes?)\b",
                               ctx.request, re.I)
        if monitoring:
            comparison = observations.observe(key, original, visible_count=visible_count)
            if comparison and comparison.get("changes_beyond_visible_rows"):
                record = {**comparison, **record}
            elif comparison is not None:
                record = {"compared_with_previous_read": comparison, **record}
        paging = None
        if "offset" in known[name]["arguments"] and isinstance(value, dict) and isinstance(value.get("metadata"), dict):
            paging = history.observe(name, arguments, value["metadata"], signature,
                                     changed=old is not None and old != signature)
            if paging:
                record = {"pagination": paging, **record}
                record_metric("pages_returned")
                if paging["distinct_pages"] == 1 and not paging["revisited_page"]:
                    record_metric("page_sequences")
                bounds, _ = _page_bounds(value["metadata"])
                record_metric("positions_returned", bounds[1] - bounds[0])
                record_metric("positions_overlapping", paging.get("previously_returned_positions", 0))
                if paging["revisited_page"]:
                    record_metric("pages_revisited")
        count = count + 1 if old == signature else 0
        reads[key] = (signature, count)
        if not count:
            if paging or "compared_with_previous_read" in record:
                return json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            return text
        # A repeated query can return a plain list or scalar. Count it only
        # after executing it again and comparing the full response for the
        # same action and arguments, including during alternating searches.
        ctx.unchanged_reads = previous_reads + 1
        # Only count fresh comparisons against an already covered result set.
        # A gap, update, other operation or monitoring request breaks the streak.
        # An entire small result can also be exhausted without any cursor.
        # Require repeated identical inputs as well as matching bodies. Never
        # infer completion from an error, clipped output or an unknown cursor.
        full_read = (not paging and "offset" not in known[name]["arguments"]
                     and isinstance(value, (str, list, dict))
                     and not (isinstance(value, dict) and
                              {"error", "metadata", "next", "has_more", "cursor", "next_cursor",
                               "next_offset", "next_page_token"} & value.keys())
                     and not (isinstance(value, str) and value.lower().startswith("error"))
                     and len(text) + 128 <= int(getattr(svc.llm, "tool_output_chars", 0)
                                                or svc.config.get("agent.tool_output_chars", 12000)))
        complete_page = paging and paging["revisited_page"] and paging.get("all_offsets_returned")
        if not monitoring and (complete_page or full_read):
            ctx.rescanned_pages = rescanned + int(fresh)
            if fresh:
                record_metric("unchanged_rescans")
        record_metric("unchanged_reads")
        return json.dumps({"unchanged_since_previous_read": True, "repeat_count": count, **record},
                          ensure_ascii=False, separators=(",", ":"))


    async def inspect(args, ctx):
        if not isinstance(args.get("query"), str) or not args["query"].strip():
            return "Choose an app by name from " + ", ".join(apps)
        query = args["query"].strip().casefold()
        candidates = next((v for k, v in apps.items() if k.casefold() == query), None)
        if not candidates:
            candidates = [k for k in known if query and query in k.casefold()]
        if not candidates:
            terms = set(re.findall(r"\w+", query))
            candidates = [k for k, entry in known.items()
                          if terms & set(re.findall(r"\w+", entry["description"].casefold()))]
        if not candidates:
            return "Choose an app by name from " + ", ".join(apps)
        loaded.update(candidates)
        return _signatures(known[k] for k in candidates)

    async def call(args, ctx):
        name, arguments = args.get("action"), args.get("arguments", {})
        if not isinstance(name, str) or name not in loaded:
            return "Error: inspect the app first and use an exact action name."
        if not isinstance(arguments, dict):
            return "Error: arguments must be an object."
        valid = known[name]["arguments"]
        if arguments.keys() - valid.keys():
            return "Error: unexpected argument. Available parameters: " + ", ".join(valid)
        missing = [k for k, value in valid.items() if value.get("required") and k not in arguments]
        if missing:
            return "Error: missing required inputs: " + ", ".join(missing)
        # Calls emitted together cannot have been requested in response to
        # one another. Coalesce only exact reads from this single model turn.
        # A later turn, a write or any incoming event invalidates the result.
        batch = ctx.batch_reads
        if batch is not None:
            if known[name].get("read_only") is not True or ctx.inbox or ctx.batch_superseded:
                batch.clear()
                batch = None
            else:
                key = hashlib.sha256(json.dumps([name, arguments], sort_keys=True).encode()).digest()
                if key in batch:
                    record_metric("coalesced_reads")
                    return observation(ctx, name, arguments, batch[key], fresh=False)
        text = await dispatch(name, arguments)
        if batch is not None:
            try:
                envelope = json.loads(text)
            except (ValueError, TypeError):
                envelope = None
            value = envelope.get("result") if isinstance(envelope, dict) else None
            if (value is None or "clock" not in envelope or ctx.inbox or ctx.batch_superseded
                    or (isinstance(value, dict) and {"error", "notifications"} & value.keys())):
                batch.clear()
            elif len(batch) < 16 and len(text) <= 64_000:
                batch[key] = text
        return observation(ctx, name, arguments, text)

    def schema(fields):
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}

    return ToolRegistry(svc, [
        Tool("inspect_app", "List actions and inputs by app name or keyword. Apps available: " + ", ".join(apps),
             schema({"query": {"type": "string"}}), inspect, replay_safe=True, compact_read=_compact_listing),
        Tool("use_app", "Call an action from inspect_app. Supply the exact action name and a JSON object of inputs.",
             schema({"action": {"type": "string"}, "arguments": {"type": "object", "additionalProperties": True}}),
             call, untrusted=True, compact_read=compact_page),
    ])
