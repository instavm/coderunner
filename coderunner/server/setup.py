"""Setup from the app: the briefing for this machine and setup itself, as a background job whose progress the app
shows. It runs the same manager.plan and manager.setup as `coderunner setup`, so the app and the terminal cannot
differ. (The sandbox's computer needs no setup from the app: sandbox/keeper.py does it by itself.)"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import sys
import threading
from typing import Callable

KEEP = 400          # progress lines kept; the app shows the latest
SHOWN = 80

# Setup's progress lines, put for the app into what an owner follows: each stage says what is being fetched or
# done in a few plain words (the planning model, the vision part), never "the model" and never a file's name,
# and in the words the first screen uses for the assistant's jobs. A line belongs to the first rule that matches it; a rule may be tied to the stage setup is already in,
# so that a download during voice setup is the voice model's.
#   (stage, pattern, the stage a line must already be in or None, what is happening)
RULES = (
    ("engine", r"^(no model runtime|downloading (Ollama|llama-|cudart-llama-))", None, "Downloading the model engine"),
    ("voice", r"^(setting up speech to text|voice setup failed)", None, "Setting up voice"),
    ("voice", r"^(downloading FluidAudio|building the Parakeet helper)", None, "Preparing voice"),
    ("voice", r"^preparing Parakeet", None, "Preparing voice"),
    ("voice", r"^timing Parakeet", None, "Testing voice"),
    ("voice", r"^downloading ", "voice", "Downloading the voice model"),
    ("search", r"^installing Core ML packages", None, "Installing file search"),
    ("search", r"^preparing the embedding model", None, "Preparing file search"),
    ("search", r"^timing embeddings", None, "Testing file search"),
    ("search", r"^(embeddings:|embedding model|removed the Core ML|Core ML embeddings)", None, "Setting up file search"),
    ("search", r"^(downloading |pulling |ollama pull)", "search", "Downloading the file search model"),
    ("checker", r"^(decision model|no decision model)", None, "Setting up the safety check"),
    ("planner", r"^downloading .*mmproj", None, "Downloading the vision part"),
    ("planner", r"^(downloading |pulling |ollama pull|\S+: [\d.]+ GB to download)", None, "Downloading the planning model"),
    ("planner", r"^skipping ", None, "Choosing a model that fits the disk"),
    ("planner", r"^\S+ via \S+:", None, "Choosing the planning model"),
    ("check", r"^loading ", None, "Loading the planning model"),
    ("check", r"^(smoke testing|\s+(pass|FAIL) )", None, "Testing tools and vision"),
    ("speed", r"^(timing \S+ on this machine|measured |could not time)", None, "Measuring speed"),
)
RULES = tuple((stage, re.compile(pattern), within, doing) for stage, pattern, within, doing in RULES)
ORDER = ("engine", "planner", "check", "speed", "search", "checker", "voice")
DONE = {"engine": "Model engine ready", "planner": "Planning model ready", "check": "Tools and vision work",
        "speed": "Speed measured", "search": "File search ready", "checker": "Safety check ready", "voice": "Voice ready"}
# A stage that has not started yet, as the list of what is still to come names it.
TO_COME = {"engine": "Model engine", "planner": "Planning model", "check": "Tools and vision", "speed": "Speed",
           "search": "File search", "checker": "Safety check", "voice": "Voice"}
PERCENT = re.compile(r"(\d+)% of ([\d.]+) GB")
MEASURED = re.compile(r"measured ([\d.]+) tok/s reading, ([\d.]+) tok/s writing: ([\d.]+) s per agent step")
PARAKEET_GB = 0.63          # what FluidAudio loads for Parakeet Ultra (voice/parakeet.py)


# A download in the briefing's words: what it is for. Its name is in the list of jobs above it.
DOWNLOADS = (("assistant model", "Planning model"), ("low-memory model", "Model for low memory"),
             ("embedding model", "File search model"),
             ("decision model", "Safety check model"), ("voice model", "Voice model"),
             ("core ml packages", "File search runtime"), ("ollama", "Model engine (Ollama)"),
             ("llama.cpp", "Model engine"), ("prism", "Model engine"))


def _short_path(path: pathlib.Path) -> str:
    """A folder as the setup screen shows it: ~ for the home folder, and only its end when it is long (the
    whole path is the row's tooltip)."""
    text = str(path)
    home = str(pathlib.Path.home())
    if text == home or text.startswith(home + os.sep):
        text = "~" + text[len(home):]
    if len(text) > 44:
        text = "…" + os.sep + os.sep.join(path.parts[-2:])
    return text


def _disk_gb(path: pathlib.Path) -> float:
    """Decimal GB of the whole disk this folder is (or will be) on; 0 when it cannot be read."""
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        return shutil.disk_usage(path).total / 1e9
    except OSError:
        return 0.0


def _download_label(what: str) -> str:
    low = what.lower()
    return next((label for start, label in DOWNLOADS if low.startswith(start)), what[:1].upper() + what[1:])


class Job:
    """One run at a time in the background; what it says is kept for the app to show."""

    def __init__(self):
        self._lock = threading.Lock()
        self.state = "idle"             # idle | running | done | failed
        self.lines: list[str] = []
        self.result: dict | None = None

    def _begin(self, target, *args) -> bool:
        with self._lock:
            if self.state == "running":
                return False
            self.state, self.lines, self.result = "running", [], None
        threading.Thread(target=target, args=args, daemon=True, name=type(self).__name__).start()
        return True

    def _say(self, message: str) -> None:
        with self._lock:
            self.lines.append(str(message))
            del self.lines[:-KEEP]
            self._follow(str(message))

    def _follow(self, line: str) -> None:
        """Where a line puts the job among its stages (a job without stages keeps none)."""

    def _finish(self, result: dict) -> None:
        with self._lock:
            self.result = result
            self.state = "done" if result.get("ok") else "failed"

    def progress(self) -> dict:
        with self._lock:
            return {"state": self.state, "lines": self.lines[-SHOWN:], "line_count": len(self.lines),
                    "result": self.result}


CHOICES = 5          # how many fitting models the first screen lets the owner choose between


def merge_presets(presets: list[dict], here: str) -> list[dict]:
    """One card per model: where the best that fits is both the balanced and the smartest choice (an 18 GB Mac),
    the owner sees it once, as the best for `here` (this Mac, this computer), rather than the same model twice."""
    from ..models import manager
    out: list[dict] = []
    for preset in presets:
        same = next((kept for kept in out if kept["model"] == preset["model"]), None)
        if same is None:
            out.append({**preset, "name": manager.pretty(preset["model"])})
        else:
            same.update(label=f"Best for {here}", summary="The most capable model that runs well here")
    return out


class SetupJob(Job):
    def __init__(self, config, audit=None, on_done: Callable[[dict], None] | None = None, plan=None, setup=None,
                 voice: bool = True):
        from ..models import manager
        super().__init__()
        self.config, self.audit, self.on_done, self.voice = config, audit, on_done, voice
        self._plan, self._setup = plan or manager.plan, setup or manager.setup
        self.planned: dict | None = None
        self._stage = ""                        # the stage the latest line belongs to
        self._seen: dict[str, dict] = {}        # stage -> what it is doing, how far, and how it ended

    # ---- progress as stages --------------------------------------------------

    def _follow(self, line: str) -> None:
        for stage, pattern, within, doing in RULES:
            if pattern.search(line) and within in (None, self._stage):
                # A later stage does not hand a line back to an earlier one: a file fetched after the planning
                # model was checked belongs to what is being set up now.
                if self._stage and ORDER.index(stage) < ORDER.index(self._stage):
                    stage, doing = self._stage, self._seen[self._stage]["label"]
                self._stage = stage
                seen = self._seen.setdefault(stage, {"label": doing, "detail": "", "percent": None, "of_gb": None})
                seen["label"] = doing
                if stage == "planner" and doing.startswith("Downloading"):
                    seen["done"] = "Planning model downloaded"         # one that was already here is "ready"
                break
        if not self._stage:
            return
        seen = self._seen[self._stage]
        found = PERCENT.search(line)
        seen["percent"], seen["of_gb"] = (int(found.group(1)), float(found.group(2))) if found else (None, None)
        seen["detail"] = line.strip()[:160]
        measured = MEASURED.search(line)
        if measured:
            seen["done"] = f"Speed measured: {float(measured.group(3)):.0f} s per step"
        if "vision check failed" in line and "check" in self._seen:
            self._seen["check"]["done"] = "Tools work (text only on this computer)"

    def _expected(self) -> set[str]:
        """The stages this setup will have, from the plan the owner was shown: which of them a setup has depends
        on the machine (an engine to fetch, a model of its own for the safety check, voice). None when no plan
        was made here."""
        plan = self.planned or {}
        roles = {role["key"]: role for role in plan.get("roles") or [] if role}
        if not roles:
            return set()
        expected = {"planner", "check", "speed"}
        if any(str(item.get("label") or "").startswith("Model engine") for item in plan.get("downloads") or []):
            expected.add("engine")
        if "search" in roles:
            expected.add("search")
        if "checker" in roles and not roles["checker"].get("shared"):
            expected.add("checker")
        if "voice" in roles:
            expected.add("voice")
        return expected

    def stages(self) -> list[dict]:
        """The stages in order: each one reached says what it is doing while it runs (with a percentage while
        something downloads) and what came of it once it is done. While setup runs, the stages the plan says are
        still to come follow as "pending", so the owner sees how far along it is; a setup started without a plan
        lists only what it has reached."""
        out = []
        expected = self._expected() if self.state == "running" else set()
        reached = ORDER.index(self._stage) if self._stage else -1
        for place, key in enumerate(ORDER):
            seen = self._seen.get(key)
            if seen is None:
                if key in expected and place > reached:
                    out.append({"key": key, "label": TO_COME[key], "state": "pending", "percent": None,
                                "of_gb": None, "detail": ""})
                continue
            current = key == self._stage
            state = "done" if not current or self.state == "done" else "failed" if self.state == "failed" else "running"
            if seen.get("failed") and state == "done":      # an optional stage that did not work (voice)
                state = "failed"
            label = seen.get("failed") or seen["label"] if state == "failed" else \
                seen.get("done") or DONE[key] if state == "done" else seen["label"]
            out.append({"key": key, "label": label, "state": state, "percent": seen["percent"],
                        "of_gb": seen["of_gb"], "detail": seen["detail"]})
        return out

    def public(self) -> dict:
        with self._lock:
            stages = self.stages()
        from ..models import remote
        return {"configured": remote.ready(self.config), "model": self.config.get("models.chat") or "",
                **self.progress(), "stages": stages, "plan": self.planned}

    # ---- the briefing before anything is fetched -------------------------------

    def plan(self, model: str | None = None) -> dict:
        """What the app shows before setup starts: this computer, how fast it will be, the model for each job,
        what will be downloaded, where to, and what that leaves on the disk. Slow the first time in a day (model
        discovery). `model` is the owner's choice among the models that fit; anything else is the plan's own.
        With no `model` and a best model the disk has no room for, the best one that fits is shown instead and
        `disk_pick` says what freeing space would allow; naming the bigger one shows it as it is."""
        from ..models import manager
        from ..models.runtimes import models_dir
        planned = self._plan(self.config)
        viable = [c for c in (planned.get("model"), *planned.get("alternatives", [])) if c]
        ranked = viable[:CHOICES]
        recommended = ranked[0]["id"] if ranked else ""
        chosen = next((c for c in ranked if c["id"] == model), None)
        if chosen is not None and chosen["id"] != recommended:
            # The owner's own choice is set up alone: the low-memory model comes with the plan's own pick only.
            planned = {**planned, "model": chosen, "low_memory": None,
                       "alternatives": [c for c in ranked if c is not chosen]}
        items = manager.downloads(self.config, planned)
        roles = self._roles(planned, items)
        room, free, floor = manager._room_gb(self.config)
        disk_pick = None
        if not model and viable and self._total(items) > room:
            # The best model does not fit the disk and the owner has not chosen one: offer the best that does.
            # Setup from the app stops at a download the disk has no room for (an 18 GB Mac with 12.9 GB free was
            # shown Bonsai 2.5 27B, a disabled button and a note that setup would pick a smaller model).
            voice_gb = sum(item["gb"] or 0 for item in items if item["what"].startswith("voice model"))
            for cand in viable[1:]:
                trial = {**planned, "model": cand, "low_memory": None,
                         "alternatives": [c for c in viable if c is not cand]}
                if self._total(manager.downloads(self.config, trial)) + voice_gb <= room:
                    disk_pick = {"wanted": viable[0]["id"], "wanted_name": manager.pretty(viable[0]["id"]),
                                 "free_more_gb": round(self._total(items) - room, 1)}
                    planned, recommended = trial, cand["id"]
                    if cand not in ranked:
                        ranked = ranked[:CHOICES - 1] + [cand]
                    items = manager.downloads(self.config, planned)
                    roles = self._roles(planned, items)
                    break
        for item in items:
            item["label"] = _download_label(item["what"])
        model, hw = planned.get("model"), planned["hardware"]
        # What is free at this moment, beside what fits the machine: said before anything is started. On a discrete
        # GPU that is the card's memory (and system memory for experts kept there), not the system's alone.
        free_mem = manager.free_now(hw) if model and model.get("runtime") in manager.LOCAL else None
        part = free_mem and (manager.short_now(model, hw, free_mem) or manager.memory_for(model, hw, free_mem)[0])
        now, need = (part["free_gb"], part["need_gb"]) if part else (None, 0.0)
        swap = manager.hardware.swap_used_gb() if sys.platform == "darwin" else None
        total = self._total(items)
        # The machine the plan was made for, as the owner reads it: "this Mac" on a Mac, "this computer" elsewhere.
        mac = (hw.get("os") or sys.platform) == "darwin"
        presets = merge_presets(planned.get("presets") or [], "this Mac" if mac else "this computer")
        summary = {
            "hardware": {"chip": hw.get("chip") or "unknown chip", "ram_gb": round(hw.get("ram_gb") or 0),
                         "gpu": hw.get("gpu"), "budget_gb": round(hw.get("budget_gb") or 0, 1),
                         "unified": bool(hw.get("unified")), "vram_gb": round(hw.get("vram_gb") or 0),
                         "measured": hw.get("measured") or "", "os": "mac" if mac else "linux"},
            "ane": {"cores": int(hw.get("ane_cores") or 0), "tops": hw.get("ane_tops") or 0,
                    "verified": hw.get("ane_verified"), "gpu_cores": int(hw.get("gpu_cores") or 0)},
            "tier": planned.get("tier"),
            "presets": presets,
            "wired_limit_hint": planned.get("wired_limit_hint"),
            "speed": model and {"measured": bool(hw.get("measured") or model.get("tasks")),
                                "read_tok_s": model.get("read_tok_s"), "tok_s": model.get("tok_s"),
                                "step_s": model.get("step_s"), "bandwidth_gbs": hw.get("bandwidth_gbs"),
                                "when": hw.get("measured") or "", "tasks": model.get("tasks")},
            "model": model and {"id": model["id"], "name": manager.pretty(model["id"]), "runtime": model.get("runtime"),
                                "ctx": model.get("ctx"), "step_s": model.get("step_s"), "vision": model.get("vision"),
                                "need_gb": model.get("need_gb"), "tok_s": model.get("tok_s"),
                                "reasons": model.get("reasons", [])[:4]},
            "roles": roles,
            # Set up with the planning model and used in its place when memory is short at a start.
            "low_memory": planned.get("low_memory") and {key: planned["low_memory"][key] for key in
                                                         ("id", "name", "ctx", "need_gb", "runtime")},
            "memory": None if now is None or not need else {
                "need_gb": round(need, 1), "free_gb": round(now, 1), "short": need + manager.MEMORY_MARGIN_GB > now,
                "graphics": part["graphics"]},
            "swap_used_gb": swap,
            "alternatives": [{"id": c["id"], "name": manager.pretty(c["id"]), "runtime": c.get("runtime"),
                              "step_s": c.get("step_s")} for c in planned.get("alternatives", [])[:4]],
            # The models the owner can choose between, best first, each with what it would still download.
            "recommended": recommended,
            "choices": [{"id": c["id"], "name": manager.pretty(c["id"]), "step_s": c.get("step_s"),
                         "vision": c.get("vision"), "need_gb": c.get("need_gb"),
                         "download_gb": self._model_download(c)} for c in ranked] if len(ranked) > 1 else [],
            # The plan's "setup uses the best model that fits the disk" is true of `coderunner setup`, not of the app,
            # which says what to do about the disk itself.
            "notes": [n for n in planned.get("notes", []) if "sudo sysctl" not in n
                      and not ((disk_pick or total > room) and manager.DISK_NOTE in n)],
            "disk_pick": disk_pick,
            # No local model on this machine (hardware.no_local): why, for the first screen to lead with the rest.
            "declined": planned.get("declined") or "",
            "declined_reason": manager.hardware.NO_LOCAL.get(planned.get("declined") or "", ""),
            "downloads": items, "download_gb": total,
            "free_gb": round(free, 1), "room_gb": round(max(room, 0), 1), "floor_gb": floor,
            "after_gb": round(free - total, 1), "disk_gb": round(_disk_gb(models_dir(self.config)), 1),
            "models_dir": str(models_dir(self.config)), "models_dir_short": _short_path(models_dir(self.config)),
            "models_dir_default": not self.config.get("models.dir"),
        }
        with self._lock:
            self.planned = summary
        return summary

    @staticmethod
    def _total(items: list[dict]) -> float:
        return round(sum(item["gb"] or 0 for item in items), 2)

    def _model_download(self, cand: dict) -> float | None:
        """GB still to fetch for this model alone (0: it is here; None: the catalog has no size for it)."""
        from ..models import manager
        mine = [item["gb"] for item in manager.downloads(self.config, {"model": cand})
                if item["what"].startswith("assistant model")]
        return mine[0] if mine else 0

    def _roles(self, planned: dict, items: list[dict]) -> list[dict]:
        """A model for each job the assistant has, as the plan has them for this machine. `items` gains what
        the plan itself does not list (the voice model)."""
        from ..models import coreml, manager
        sizes = {item["what"].split(": ", 1)[-1]: item["gb"] for item in items if ": " in item["what"]}
        roles: list[dict] = []
        model = planned.get("model")
        from ..models.runtimes import GPU_NAMES
        build = GPU_NAMES.get((planned.get("runtime") or {}).get("build") or "")
        where = {"llama.cpp": f"llama.cpp{' with ' + build if build else ''}, on the GPU",
                 "prism": "Prism's llama.cpp, on the GPU", "ollama": "Ollama", "mlx": "MLX", "openai": "a server you run"}
        on_cpu = {key: value.replace(", on the GPU", ", on the processor").replace(f" with {build}", "")
                  for key, value in where.items()}
        if planned["hardware"].get("gpu") == "none" or (model or {}).get("cpu"):
            # No GPU, or llama.cpp's build for the processor where its GPU build cannot run (fit.where).
            where = on_cpu
        if model:
            roles.append({"key": "planner", "short": "Planning", "job": "Plans each task and carries it out",
                          "model": manager.pretty(model["id"]), "on": where.get(model.get("runtime") or "", "this computer"),
                          "memory_gb": model.get("need_gb"), "download_gb": sizes.get(model["id"], 0)})
            sees = bool(model.get("vision"))
            roles.append({"key": "eyes", "short": "Vision", "job": "Reads pictures, screenshots and the screen",
                          "model": "The planning model" if sees else "Not on this computer",
                          "on": "" if sees else "the model that fits here reads text only",
                          "download_gb": 0, "shared": sees, "missing": not sees})
        if coreml.supported() and (self.config.get("models.embedding_runtime") or "auto") != "gpu":
            entry = next((e for e in manager.catalog.by_role("embedding") if coreml.CoreMLRuntime.artifact(e)), None)
            if entry:
                roles.append({"key": "search", "short": "File search", "job": "Finds things in your files, by what they are about",
                              "model": manager.pretty(entry["id"]), "on": "Core ML, on the Neural Engine",
                              "download_gb": round(sum(i["gb"] or 0 for i in items if "Core ML" in i["what"]), 2)})
        elif planned.get("embedding"):
            pick = planned["embedding"]
            on = "Ollama" if (pick.get("runtime") or "ollama") == "ollama" else \
                (on_cpu if pick.get("cpu") else where)["llama.cpp"]
            roles.append({"key": "search", "short": "File search", "job": "Finds things in your files, by what they are about",
                          "model": manager.pretty(pick["id"]), "on": on, "download_gb": sizes.get(pick["id"], 0)})
        if self.voice:
            roles.append(self._voice(items))
        pick = planned.get("decision")
        roles.append({"key": "checker", "short": "Safety check", "job": "Checks each step before it pays, books, sends or deletes",
                      "model": manager.pretty(pick["id"]) if pick else "The planning model",
                      "on": where.get(pick.get("runtime") or "ollama", "this computer") if pick else "",
                      "download_gb": sizes.get(pick["id"], 0) if pick else 0, "shared": not pick})
        return [role for role in roles if role]

    def _voice(self, items: list[dict]) -> dict | None:
        try:
            from ..voice import Voice
            voice = Voice(self.config)
            parakeet = voice.parakeet
            if parakeet.possible() and parakeet.serves():
                need = 0 if parakeet.ready() else PARAKEET_GB
                if need:
                    items.append({"what": "voice model: Parakeet Ultra", "gb": need})
                return {"key": "voice", "short": "Voice", "job": "Hears you when you talk to it", "model": "Parakeet Ultra",
                        "on": "Core ML, on the Neural Engine", "download_gb": need}
            if voice.apple.possible():
                return {"key": "voice", "short": "Voice", "job": "Hears you when you talk to it", "model": "Apple's on-device speech",
                        "on": "built into macOS", "download_gb": 0}
            # Neither: voice setup downloads Qwen3-ASR (Linux, an Intel Mac), into the models folder like the rest.
            qwen = voice.qwen
            need = qwen.download_gb()
            if need:
                items.append({"what": f"voice model: {qwen.model}", "gb": need})
            return {"key": "voice", "short": "Voice", "job": "Hears you when you talk to it",
                    "model": "Qwen3-ASR " + qwen.model.rsplit("-", 1)[-1].upper(), "on": "llama.cpp, on the processor",
                    "download_gb": need}
        except Exception:               # the briefing goes on without a voice row
            return None

    def set_location(self, path: str, model: str | None = None) -> dict:
        """Keep model files in another folder (an empty path: back to the default), then plan again, since the
        free space is that folder's disk's."""
        with self._lock:
            if self.state == "running":
                raise ValueError("Setup is running; the folder can be changed once it has finished.")
        path = (path or "").strip()
        if path:
            folder = pathlib.Path(path).expanduser()
            if not folder.is_absolute():
                raise ValueError("Give the folder's full path, such as /Volumes/Disk/CodeRunner.")
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise ValueError(f"That folder cannot be made: {exc.strerror or exc}") from exc
            if not os.access(folder, os.W_OK):
                raise ValueError("That folder cannot be written to.")
            path = str(folder)
        self.config.set("models.dir", path)
        self.config.save()
        return self.plan(model)

    # ---- setup -----------------------------------------------------------------

    def start(self, model: str | None = None, accept_license: bool = False, local: bool = False) -> bool:
        """Run setup in the background; False when one is already running. local: the owner switched to this
        model on this computer, so remote mode goes off once it is set up (remote wins while it is on)."""
        with self._lock:
            if self.state != "running":
                self._stage, self._seen = "", {}
        return self._begin(self._run, model, accept_license, local)

    def _run(self, model: str | None, accept_license: bool, local: bool = False) -> None:
        try:
            # The first screen showed one model and its size: setup does not go on to fetch another by itself.
            result = self._setup(self.config, model_id=model or None, accept_license=accept_license,
                                 progress=self._say, other_downloads=False, insist=False)
        except Exception as exc:        # setup reports its failures; this is one it did not foresee
            self._say(f"Error: {type(exc).__name__}: {exc}")           # for whoever opens Details
            result = {"ok": False, "error": "Setup stopped on an error it did not expect. Details has the last lines."}
        if result.get("ok") and self.voice:
            self._say("setting up speech to text")
            heard = False
            try:
                import asyncio

                from ..voice import Voice
                heard = bool(asyncio.run(Voice(self.config).setup(progress=self._say)).get("ok"))
                if not heard:
                    self._say("voice setup failed (no speech-to-text engine is ready); retry later with "
                              "`coderunner voice setup`")
            except Exception as exc:    # voice is optional, as in `coderunner setup`
                self._say(f"voice setup failed ({exc}); retry later with `coderunner voice setup`")
            if not heard:               # setup goes on without it, but never says "Voice ready"
                with self._lock:
                    if "voice" in self._seen:
                        self._seen["voice"]["failed"] = "Voice not set up"
        keep = ("ok", "entry", "model", "runtime", "ctx", "vision", "error", "needs_license", "skipped_for_disk",
                "memory_short", "disk_short", "next")
        if isinstance(result.get("next"), dict):
            from ..models import manager
            result["next"] = {**result["next"], "name": manager.pretty(result["next"]["model"])}
        self._finish({key: result.get(key) for key in keep if key in result})
        if self.audit is not None:
            self.audit.write("setup.finished", ok=bool(result.get("ok")), model=result.get("entry") or "",
                             error=str(result.get("error") or "")[:300])
        if result.get("ok") and local:
            # The setup in use was saved as a profile when the switch began (models/profiles.py): turning remote
            # mode off loses nothing, and the model just set up is used.
            from ..models import profiles, remote
            remote.turn_off(self.config)
            profiles.ensure(self.config)
        if result.get("ok") and self.on_done is not None:
            self.on_done(result)
