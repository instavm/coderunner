"""Browser operator for a separately served LFM3-VL model with JSON-schema decoding."""

import copy
import json
import re
from dataclasses import replace

from ..core.llm import LLMError
from .driver import Driver
from .fara import CRITICAL_POINTS

GRID = {"type": "integer", "minimum": 0, "maximum": 1000}
ACTIONS = ("click", "type_focused", "scroll_up", "scroll_down", "enter", "tab", "finish", "ask")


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
        return tuple(min(size - 1, round(point[key] * size / 1000)) for key, size in zip(("x", "y"), viewport))

    async def run(self, goal, ctx):
        # The broker scopes tabs per conversation. Keep each delegated loop's pointer private too.
        return await Driver.run(copy.copy(self), goal, ctx)

    async def _run(self, goal, ctx):
        self.tab = self.pointer = None
        url = re.search(r'https?://[^\s)<>]+', goal)
        if url:
            opened = await self.svc.browser.navigate(url[0].rstrip(".,;"), tainted=ctx.tainted)
            if not opened.get("ok"):
                return self._said(opened)
        history = []
        for _ in range(self.steps):
            shot = await self._screenshot(ctx)
            if isinstance(shot, str):
                return shot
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
                history.append((action, value[:150], note[:150]))
                if len(history) >= 4 and history[-4:] == [history[-1]] * 4:
                    return "The same visual action repeated four times. " + note
            except (ValueError, LLMError) as exc:
                return f"Visual operator error: {exc}"
        return "Visual operator reached its step limit."

    def browser_tools(self, tools):
        return [self._grounded(tool) if tool.name in ("browser_click", "browser_type", "browser_select") else tool
                for tool in tools if tool.name != "browser_batch"]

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
                return "Describe the target by its visible label and role."
            browser = self.svc.browser
            shot = await browser.screenshot(format="png", tainted=ctx.tainted)
            if not shot.get("ok") or not shot.get("data_b64"):
                return "Error: " + str(shot.get("error") or shot.get("note") or "Screenshot unavailable")
            ctx.taint()
            image = {"type": "image_url", "image_url": {"url": f"data:{shot['mime']};base64,{shot['data_b64']}"}}
            try:
                x, y = await self.point(image, f"Locate the {operation} target: {target}.", shot["viewport"])
            except (ValueError, LLMError) as exc:
                return f"Visual operator error: {exc}"
            hit = await browser.ref_at(x, y, shot["tab"], shot["url"], tainted=ctx.tainted)
            if not hit.get("ok") or "ref" not in hit:
                return "Error: " + str(hit.get("error") or hit.get("note") or "No visible control")
            payload = {key: val for key, val in args.items() if key != "target"}
            return await tool.handler({**payload, "ref": hit["ref"]}, ctx)

        return replace(tool, parameters=schema, handler=act,
                       description=tool.description.replace("[ref]", "by its visible label and role in target"))
