"""Browser operator for a separately served LFM3-VL model with JSON-schema decoding."""

import copy
import hashlib
import json
import re
from dataclasses import replace

from ..core.llm import LLMError
from .driver import Driver
from .fara import CRITICAL_POINTS

GRID = {"type": "integer", "minimum": 0, "maximum": 1000}
ACTIONS = ("click", "type_focused", "scroll_up", "scroll_down", "enter", "tab", "finish", "ask")
# The same action on a screen it left unchanged, this many times in a row, ends the run. Scrolling, Tab or Next
# through new content changes the screen and does not count; the step limit bounds the rest.
UNCHANGED_REPEATS = 4
UNCHANGED_SCREENS = 8           # any actions at all that changed nothing on the screen, in a row
URL = r"(https?://[^\s<>\"'`]+)"
# A goal opens an address only when it asks to go there ("open https://…", "on https://…, find …"); an address
# to paste or type into a field stays text for the field.
NAVIGATE = re.compile(r"(?:^|[\s(\"'])(?:open|visit|go to|navigate to|browse to|head to|load|"
                      r"(?:start|begin) (?:at|on|from))\s+(?:the\s+)?(?:(?:web\s*)?(?:page|site|url|link|address)"
                      r"\s+)?(?:at\s+)?" + URL, re.I)
LEADING = re.compile(r"^\s*(?:on|at|from)\s+" + URL, re.I)


def failure(text: str) -> str:
    """What the agent loop takes as a failed step, so the calls planned after it in the same reply are dropped."""
    text = re.sub(r"^ERROR:\s*", "", str(text or "")).strip() or "The visual operator stopped."
    return text if text.startswith("Error:") else "Error: " + text


def start_url(goal: str) -> str:
    """The address a goal asks the operator to go to first, or ''."""
    found = NAVIGATE.search(goal) or LEADING.search(goal)
    if not found:
        return ""
    url = found[1].rstrip(".,;:!?")
    return url[:-1] if url.endswith(")") and "(" not in url else url


class LFMDriver(Driver):
    async def _predict(self, image, prompt, fields, limit):
        schema = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
        reply = await self.llm.chat(
            [{"role": "user", "content": [image, {"type": "text", "text": prompt}]}],
            temperature=0, seed=412, max_tokens=limit, chat_template_kwargs={"enable_thinking": False},
            response_format={"type": "json_schema", "json_schema": {"name": "action", "strict": True, "schema": schema}},
        )
        if reply["finish_reason"] == "length":
            raise ValueError("Visual response exceeded the output limit")
        obj = json.loads(reply["content"])
        if not isinstance(obj, dict) or set(obj) != set(fields):
            raise ValueError("Unexpected visual response")
        return obj

    async def point(self, image, target, viewport):
        if len(viewport) != 2 or min(viewport) < 1:
            raise ValueError("Screenshot is missing its viewport")
        prompt = target + '\nReturn only JSON {"x":integer,"y":integer} with the click point normalized from 0 to 1000 on each axis.'
        point = await self._predict(image, prompt, {"x": GRID, "y": GRID}, 64)
        if any(type(v) is not int or not 0 <= v <= 1000 for v in point.values()):
            raise ValueError("Invalid screenshot coordinates")
        return tuple(min(size - 1, round(point[key] * size / 1000)) for key, size in zip(("x", "y"), viewport, strict=True))

    async def run(self, goal, ctx, start: str = ""):
        # The broker scopes tabs per conversation. Keep each delegated loop's pointer private too.
        driver = copy.copy(self)
        driver.start = str(start or "").strip() or start_url(goal)
        return await Driver.run(driver, goal, ctx)

    async def _run(self, goal, ctx):
        self.tab = self.pointer = None
        start = getattr(self, "start", "")
        if start:
            opened = await self.svc.browser.navigate(start, tainted=ctx.tainted)
            if not opened.get("ok"):
                return failure("The start page could not be opened: " + self._said(opened))
        history, seen, done, repeated, same, idle = [], None, None, None, 0, 0
        for _ in range(self.steps):
            shot = await self._screenshot(ctx)
            if isinstance(shot, str):
                return failure(shot)
            view = hashlib.sha256(shot["image"]["image_url"]["url"].encode()).digest()
            if done is not None:
                unchanged = view == seen
                idle = idle + 1 if unchanged else 0
                same = (same + 1 if done == repeated else 1) if unchanged else 0
                repeated = done if unchanged else None
                if same >= UNCHANGED_REPEATS:
                    return failure(f"The same visual action changed nothing {same} times in a row. "
                                   + history[-1][2]).strip()
                if idle >= UNCHANGED_SCREENS:
                    return failure(f"The screen stayed the same for {idle} visual actions in a row.")
            seen = view
            prompt = (f"{CRITICAL_POINTS}\nTask: {goal}\nRecent steps: {history[-5:]}\n"
                      "Use the screenshot to choose one next browser action. For click put the visible control label "
                      "and role in value. For type_focused give text, for finish give the observed answer, for ask give the question.")
            try:
                step = await self._predict(shot["image"], prompt, {
                    "action": {"type": "string", "enum": list(ACTIONS)}, "value": {"type": "string"}}, 256)
                action, value = step["action"], step["value"]
                if action not in ACTIONS or not isinstance(value, str):
                    raise ValueError("Unexpected browser action")
                if action in ("finish", "ask"):
                    return value
                if action == "click":
                    self.pointer = await self.point(shot["image"], "Click " + value, shot["viewport"])
                    note = self._said(await self.svc.browser.click_at(*self.pointer, tab=self.tab, tainted=ctx.tainted))
                else:
                    args = {"type_focused": {"action": "type", "text": value},
                            "enter": {"action": "key", "keys": ["Enter"]}, "tab": {"action": "key", "keys": ["Tab"]},
                            "scroll_up": {"action": "scroll", "pixels": 650},
                            "scroll_down": {"action": "scroll", "pixels": -650}}[action]
                    note, _ = await self._act(args, shot, ctx, [])
            except (ValueError, LLMError) as exc:
                return failure(f"Visual operator error: {exc}")
            history.append((action, value[:150], note[:150]))
            done = (action, value)
        return failure("The visual operator used all its steps without finishing.")

    def browser_tools(self, tools):
        return [self._grounded(tool) if tool.name in ("browser_click", "browser_type", "browser_select")
                else self._task(tool) if tool.name == "browser_task" else tool
                for tool in tools if tool.name != "browser_batch"]

    def _task(self, tool):
        """browser_task with an optional start address: the goal's own address is opened only when it asks to go
        there, so an address meant for a form field is typed, not visited."""
        props = {**tool.parameters["properties"], "start_url": {
            "type": "string", "description": "Optional: an address to open before the task starts"}}

        async def task(args, ctx):
            return await self.run(str(args["goal"]), ctx, start=str(args.get("start_url") or ""))

        return replace(tool, parameters={**tool.parameters, "properties": props}, handler=task)

    def _grounded(self, tool):
        props = dict(tool.parameters["properties"])
        del props["ref"]
        props["target"] = {"type": "string", "description": "Visible label and role of the control in the viewport"}
        schema = {**tool.parameters, "properties": props,
                  "required": ["target" if key == "ref" else key for key in tool.parameters["required"]]}
        operation = tool.name.removeprefix("browser_")

        async def act(args, ctx):
            target = re.sub(r'\[\d+\]', '', str(args.get("target") or "")).strip()
            if not target:
                return failure("Describe the target by its visible label and role.")
            # Screenshot and lookup both go to the browser the task is on (svc.browser routes them to its lane);
            # the lookup checks that tab and address are still the screenshot's.
            browser = self.svc.browser
            shot = await browser.screenshot(format="png", tainted=ctx.tainted)
            if not shot.get("ok") or not shot.get("data_b64"):
                return failure(str(shot.get("error") or shot.get("note") or "Screenshot unavailable"))
            ctx.taint()
            image = {"type": "image_url", "image_url": {"url": f"data:{shot['mime']};base64,{shot['data_b64']}"}}
            try:
                x, y = await self.point(image, f"Locate the {operation} target: {target}.", shot["viewport"])
            except (ValueError, LLMError) as exc:
                return failure(f"Visual operator error: {exc}")
            hit = await browser.ref_at(x, y, shot.get("tab"), shot.get("url"), tainted=ctx.tainted)
            if not hit.get("ok") or "ref" not in hit:
                return failure(str(hit.get("error") or hit.get("note") or "No visible control"))
            payload = {key: val for key, val in args.items() if key != "target"}
            return await tool.handler({**payload, "ref": hit["ref"]}, ctx)

        return replace(tool, parameters=schema, handler=act,
                       description=tool.description.replace("[ref]", "by its visible label and role in target"))
