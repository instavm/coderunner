"""Owner-only Settings, Models, Benchmark Lab, Connectors, Browser, Voice, Routines, and Privacy APIs.

Every route delegates directly to existing tested modules (`config`, `models/*`, `eval/*`,
`connectors/macos`, `browser/extension`, `agent/scheduler`, `voice`, `server/remote`,
`safety/selfcheck`, `server/service`) behind strict allow-lists—never raw arbitrary config writes.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import uuid
import pathlib
import shutil
import sys
import threading
from typing import Any

import math

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

# Strictly allow-listed settings editable from the UI (value -> requires_restart).
LIVE_SETTINGS = {
    "owner.name": str,
    "owner.timezone": str,
    "owner.desktop_notifications": bool,
    "owner.onboarded": bool,
    "files.media": bool,
    "files.media_on_battery": bool,
    "files.pause_in_low_power": bool,
    "files.ocr": bool,
    "files.transcribe": bool,
    "files.code_in_repos": bool,
    "files.cloud_files": bool,
    "files.cloud_file_mb": int,
    "files.yield_during_llm_turn": str,
    "agent.thinking": str,
    "models.discover": bool,
    "models.idle_unload_minutes": int,
    "voice.speak_tasks": bool,
    "voice.voice": str,
    "voice.language": str,
}

RESTART_SETTINGS = {
    "models.embedding_runtime": str,
    "sandbox.network": str,
    "sandbox.on_demand": str,
    "sandbox.disk_budget_gb": float,
    "browser.mode": str,
    "voice.stt": str,
    "voice.language": str,
}


def diagnostic_target(config) -> dict:
    """Describe exactly the model used by the isolated diagnostic child, without credentials."""
    from urllib.parse import urlsplit
    from ..models import remote

    chosen = config.get("models.remote") or {}
    provider = chosen.get("provider")
    if provider == remote.PROVIDER:
        return {"model": chosen.get("model") or remote.DEFAULT, "host": "api.anthropic.com"}
    url = chosen.get("base_url") if provider else config.get("models.base_url")
    host = urlsplit(url or "").hostname or ""
    if host in ("localhost", "127.0.0.1", "::1", "host.docker.internal") or host.endswith(".localhost"):
        host = ""
    return {"model": (chosen.get("model") if provider else config.get("models.chat")) or "", "host": host}


class BenchJob:
    """Single-at-a-time background benchmark runner for Tier 0 probe, Tier 1 gate, Tier 2 combo compare, and ANE."""

    def __init__(self, daemon):
        self.daemon = daemon
        self._lock = threading.Lock()
        self.state = "idle"     # idle | running | done | failed
        self.kind = ""
        self.lines: list[str] = []
        self.result: dict | None = None

    def _say(self, line: str) -> None:
        with self._lock:
            self.lines.append(str(line))
            del self.lines[:-120]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"state": self.state, "kind": self.kind, "lines": list(self.lines[-40:]), "result": self.result}

    def start(self, kind: str, payload: dict[str, Any]) -> bool:
        with self._lock:
            if self.state == "running":
                return False
            self.state, self.kind, self.lines, self.result = "running", kind, [], None
        threading.Thread(target=self._run, args=(kind, payload), daemon=True, name="BenchJob").start()
        return True

    def _run(self, kind: str, payload: dict[str, Any]) -> None:
        from .. import eval as eval_pkg
        from ..models import discover, manager

        cfg = self.daemon.config
        try:
            if kind == "probe":
                res = eval_pkg.run_tier0(cfg, force=bool(payload.get("force", True)),
                                         include_cdn=bool(payload.get("cdn", True)), progress=self._say)
            elif kind == "discover":
                hw = manager._hardware(cfg, None)
                found = discover.cached(progress=self._say, refresh=True)
                planned = manager.plan(cfg, hw=hw)
                res = {"ok": True, "found": len(found), "plan": planned}
            elif kind == "tier1":
                res = asyncio.run(eval_pkg.run_tier1(cfg, progress=self._say))
            elif kind == "ane":
                res = asyncio.run(eval_pkg.run_stack(cfg, eval_pkg.stack_from_config(cfg), suite="ane",
                                                     progress=self._say, setup_model=False))
            elif kind == "diagnostics":
                from ..core.config import Config
                from ..eval.suites import tier2_combo_tasks
                from ..models import tasks as samples

                # Snapshot the configuration. A model change during a confirmation must not redirect a run.
                work = Config(cfg.data, path=cfg.path)
                # The child receives JSON, so materialize temporary low-memory model overrides
                # in its private copy only. The saved setup on disk stays unchanged.
                for key, value in cfg.run.copy().items():
                    if key.startswith(("models.", "agent.")):
                        work.set(key, value)
                target = diagnostic_target(work)
                if payload.get("target") != target or not target["model"]:
                    raise ValueError("The benchmark model changed or is unavailable. Reopen Settings to check it.")
                if target["host"] and payload.get("confirm_remote") is not True:
                    raise ValueError("Confirm the remote destination before running diagnostics.")
                busy = getattr(self.daemon, "_tasks_busy", None)
                if callable(busy) and busy():
                    raise ValueError("Wait for running tasks to finish before testing the assistant.")
                signature = "diagnostics|" + target["model"] + "|" + target["host"]
                names = list(samples.DIAGNOSTICS)
                day = None
                retry = payload.get("retry_of")
                if "retry_of" in payload:
                    # Only the saved run can choose a subset or scenario. A stale
                    # retry must never fall back to starting all six paid tasks.
                    old = next((run for run in eval_pkg.load_history(suite="diagnostics")
                                if retry and run.get("run_id") == retry and run.get("signature") == signature
                                and run.get("task_suite") == samples.SUITE), None)
                    if not old or not old.get("fixture_date"):
                        raise ValueError("This run is unavailable or the checks have changed. Start a new run.")
                    day = datetime.date.fromisoformat(old["fixture_date"])
                    names = [t["name"] for t in old["tasks"] if t.get("passed") is False]
                    if not names or len(set(names)) != len(names) or not set(names) <= samples.DIAGNOSTICS.keys():
                        raise ValueError("This run has no valid failed checks to retry.")
                result = asyncio.run(tier2_combo_tasks(work, names=names, progress=self._say, fixture_date=day))
                if not result.get("ok"):
                    raise RuntimeError(result.get("error") or "Could not run diagnostics.")
                # This tests the configured assistant, without running the local stack comparison or ranking.
                record = {k: result.get(k) for k in ("machine", "model", "build", "runtime", "runtime_version",
                                                     "context", "thinking", "seconds", "passed", "total",
                                                     "fixture_date", "provider_usage")}
                record.update(ok=True, suite="diagnostics", task_suite=result["suite"], complete_suite=False,
                              signature=signature, run_id=uuid.uuid4().hex, retry_of=retry,
                              stack={"label": target["model"]}, task_names=[t["name"] for t in result["tasks"]],
                              tasks=[{k: t[k] for k in ("name", "passed", "why", "seconds", "browser_failures")
                                      if k in t} for t in result["tasks"]])
                res = {"ok": True, "runs": [eval_pkg.save_run(record)]}
            elif kind == "compare":
                busy_fn = getattr(self.daemon, "_tasks_busy", None)
                if callable(busy_fn) and busy_fn():
                    res = {"ok": False, "error": "Wait for running tasks to finish before comparing models."}
                else:
                    raw_specs = payload.get("stacks") or []
                    specs = [eval_pkg.StackSpec.from_dict(s) for s in raw_specs if isinstance(s, dict)] \
                        or eval_pkg.default_candidates(cfg)[:3]
                    suite = str(payload.get("suite") or "tier1")
                    if suite not in ("tier1", "tier2", "ane"):
                        suite = "tier1"
                    pref = str(payload.get("preference") or "balanced")
                    res = asyncio.run(eval_pkg.compare_stacks(
                        cfg, specs[:4], suite=suite, preference=pref, progress=self._say,
                        reuse_cached=bool(payload.get("reuse_cached", True)),
                    ))
            else:
                res = {"ok": False, "error": f"Unknown benchmark kind {kind!r}"}
        except Exception as exc:
            self._say(f"error: {type(exc).__name__}: {exc}")
            res = {"ok": False, "error": str(exc)[:300]}
        with self._lock:
            self.result = res
            self.state = "done" if res.get("ok") else "failed"



def json_safe(value: Any) -> Any:
    """The planner marks a model that cannot run here with an infinite step time; JSON has no infinity, and one such
    value made /api/models answer 500, so Models & Mac stayed on "Loading..." (2026-11-27). It is sent as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value

def _installed_weights(config) -> list[dict[str, Any]]:
    """List downloaded local model folders inside models_dir() with disk sizes for safe cleanup."""
    from ..models.runtimes import models_dir
    root = models_dir(config)
    if not root.exists():
        return []
    out: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name in ("cache",):
            continue
        size = 0
        files = 0
        for p in child.rglob("*"):
            if p.is_file() and not p.name.endswith(".part"):
                with contextlib.suppress(OSError):
                    size += p.stat().st_size
                    files += 1
        if size > 0:
            out.append({"id": child.name, "path": str(child), "gb": round(size / 1e9, 2), "files": files})
    return sorted(out, key=lambda r: -r["gb"])


def _suggested_folders(config) -> list[dict[str, Any]]:
    home = pathlib.Path.home()
    shared = {str(pathlib.Path(p).expanduser().resolve()) for p in (config.get("files.roots") or [])}
    out = []
    for name in ("Documents", "Desktop", "Downloads"):
        folder = home / name
        if folder.is_dir():
            out.append({"name": name, "path": str(folder), "added": str(folder.resolve()) in shared})
    return out


def settings_routes(svc, daemon) -> list[Route]:
    """Build owner-only settings, models, benchmark lab, connectors, browser, routines, and privacy routes."""
    bench_job = getattr(daemon, "bench_job", None)
    if bench_job is None:
        bench_job = daemon.bench_job = BenchJob(daemon)

    async def settings_view(request: Request):
        from ..safety import selfcheck
        from . import service as login_service

        cfg = svc.config
        if request.method == "PATCH":
            body = await request.json()
            updates = body.get("settings") if isinstance(body.get("settings"), dict) else body
            restart_needed = False
            applied: list[str] = []
            for key, value in (updates or {}).items():
                if key in LIVE_SETTINGS:
                    caster = LIVE_SETTINGS[key]
                    cfg.set(key, bool(value) if caster is bool else caster(value))
                    applied.append(key)
                elif key in RESTART_SETTINGS:
                    caster = RESTART_SETTINGS[key]
                    cfg.set(key, bool(value) if caster is bool else caster(value))
                    applied.append(key)
                    restart_needed = True
            if "policy.ask_new_site" in (updates or {}):
                rules = [r for r in (cfg.get("policy.rules") or [])
                         if not (r.get("kind") == "browser.navigate" and r.get("target") == "*")]
                if updates["policy.ask_new_site"]:
                    rules.append({"kind": "browser.navigate", "target": "*", "decision": "ask"})
                cfg.set("policy.rules", rules)
                applied.append("policy.ask_new_site")
            if "egress.allow" in (updates or {}) and isinstance(updates["egress.allow"], list):
                cfg.set("egress.allow", [str(h).strip() for h in updates["egress.allow"] if str(h).strip()])
                applied.append("egress.allow")
                restart_needed = True
            if applied:
                cfg.save()
                svc.audit.write("settings.updated", keys=applied, restart=restart_needed)
            return JSONResponse({"ok": True, "applied": applied, "restart_required": restart_needed})

        checks = []
        with contextlib.suppress(Exception):
            checks = [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in selfcheck.run(cfg)]
        svc_status = {"installed": False, "running": False, "supported": sys.platform in ("darwin", "linux")}
        with contextlib.suppress(Exception):
            st = login_service.status()
            if isinstance(st, dict):
                svc_status.update(st)
        ask_new_site = any(r.get("kind") == "browser.navigate" and r.get("target") == "*" and r.get("decision") == "ask"
                           for r in (cfg.get("policy.rules") or []))
        values = {k: cfg.get(k) for k in (*LIVE_SETTINGS, *RESTART_SETTINGS)}
        values["policy.ask_new_site"] = ask_new_site
        values["egress.allow"] = cfg.get("egress.allow") or []
        return JSONResponse({
            "settings": values,
            "security": checks,
            "service": svc_status,
            "suggestions": _suggested_folders(cfg),
            "platform": sys.platform,
        })

    async def restart_daemon(request: Request):
        if daemon is None or not hasattr(daemon, "restart_soon"):
            return JSONResponse({"error": "restart is not available"}, status_code=503)
        daemon.restart_soon()
        return JSONResponse({"ok": True, "restarting": True})

    async def model_start(request: Request):
        """The model did not start: once more, in the background (/api/status says how it goes). Not a restart
        of the daemon, which would take the app offline for a moment to no purpose."""
        if daemon is None or not hasattr(daemon, "start_model_again"):
            return JSONResponse({"error": "starting the model is not available"}, status_code=503)
        return JSONResponse({"ok": True, "starting": daemon.start_model_again()})

    async def login_service_toggle(request: Request):
        from . import service as login_service
        body = await request.json()
        enable = bool(body.get("enable"))
        try:
            res = await asyncio.to_thread(login_service.install if enable else login_service.uninstall)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        return JSONResponse({"ok": True, "enabled": enable, "detail": res})

    async def models_hub(request: Request):
        from .. import eval as eval_pkg
        from ..models import hardware, manager, probe, runtimes

        cfg = svc.config
        if request.method == "POST":
            body = await request.json()
            action = str(body.get("action") or "")
            if action == "driver":
                off = bool(body.get("off"))
                model_id = str(body.get("model") or "") or None
                try:
                    res = await asyncio.to_thread(manager.setup_driver, cfg, model_id=model_id, off=off)
                except Exception as exc:
                    return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
                if res.get("ok") and daemon is not None:
                    daemon.restart_soon()
                return JSONResponse(res, status_code=200 if res.get("ok") else 400)
            if action in ("switch", "automatic"):
                # Leave the model unpinned so the planner can select a compatible low-memory fallback.
                model_id = None if action == "automatic" else str(body.get("model") or "")
                if action == "switch" and not model_id:
                    return JSONResponse({"error": "model is required"}, status_code=400)
                from ..models import profiles
                profiles.ensure(cfg)            # the setup in use now is kept before this one replaces it
                started = daemon.setup.start(model=model_id, accept_license=bool(body.get("accept_license")),
                                             local=True)
                return JSONResponse({"ok": started, "started": started}, status_code=200 if started else 409)
            if action == "remove_weights":
                folder_id = str(body.get("id") or "")
                root = runtimes.models_dir(cfg).resolve()
                target = (root / folder_id).resolve()
                if not folder_id or "/" in folder_id or ".." in folder_id or root not in target.parents or not target.exists():
                    return JSONResponse({"error": "unknown model folder"}, status_code=400)
                shutil.rmtree(target, ignore_errors=True)
                svc.audit.write("models.removed_folder", folder=folder_id)
                return JSONResponse({"ok": True, "removed": folder_id, "weights": _installed_weights(cfg)})
            return JSONResponse({"error": f"unknown action {action!r}"}, status_code=400)

        hw = manager._hardware(cfg, None)
        mem = hardware.live_memory(hw.ram_gb)
        probed = probe.load(hw)
        planned = await asyncio.to_thread(manager.plan, cfg, hw=hw)
        candidates = [s.to_dict() for s in eval_pkg.default_candidates(cfg, hw=hw)]
        return JSONResponse(json_safe({
            "hardware": hw.to_dict(),
            "live_memory": mem,
            "probe": probed,
            "plan": planned,
            "active_stack": eval_pkg.stack_from_config(cfg, hw).to_dict(),
            "candidates": candidates,
            "weights": _installed_weights(cfg),
            # Every chat model this machine can run, for the model menu (smaller ones last, with a warning).
            "choices": await asyncio.to_thread(manager.choices, cfg, hw),
            "models_dir": str(runtimes.models_dir(cfg)),
            "models_dir_default": not cfg.get("models.dir"),
        }))

    async def bench_api(request: Request):
        from ..core import paths
        from ..eval.workflow_history import recent
        if request.method == "GET" and request.query_params.get("workflows") == "1":
            return JSONResponse({"workflows": await asyncio.to_thread(recent, paths.home())})
        from .. import eval as eval_pkg
        from ..models import manager, probe

        cfg = svc.config
        if request.method == "POST":
            body = await request.json()
            kind = str(body.get("action") or body.get("kind") or "probe")
            if not bench_job.start(kind, body):
                return JSONResponse({"error": "a benchmark is already running", **bench_job.snapshot()}, status_code=409)
            return JSONResponse(bench_job.snapshot())

        hw = manager._hardware(cfg, None)
        history = eval_pkg.load_history(hw=hw)
        from ..models import tasks as sample_tasks
        # Quick gates, subsets and older benchmark versions stay visible in history only.
        comparable = [r for r in history if r.get("ok") and r.get("suite") == "tier2"
                      and r.get("complete_suite") and r.get("task_suite") == sample_tasks.SUITE
                      and r.get("thinking") == str(cfg.get("agent.thinking", "auto"))]
        return JSONResponse({
            **bench_job.snapshot(),
            "workflows": await asyncio.to_thread(recent, paths.home()),
            "diagnostic_target": diagnostic_target(cfg),
            "diagnostic_suite": sample_tasks.SUITE,
            "diagnostic_tasks": list(sample_tasks.DIAGNOSTICS),
            "probe": probe.load(hw),
            "history": history,
            "summary": eval_pkg.plain_summary(comparable),
            "candidates": [s.to_dict() for s in eval_pkg.default_candidates(cfg, hw=hw)],
        })

    async def connectors_api(request: Request):
        from ..connectors import macos as mac_conn
        cfg = svc.config
        enabled = list(cfg.get("connectors.enabled") or [])
        send_enabled = list(cfg.get("connectors.send") or [])
        if request.method == "POST":
            body = await request.json()
            action = str(body.get("action") or "")
            name = str(body.get("name") or "")
            if name not in mac_conn.CONNECTORS:
                return JSONResponse({"error": f"unknown connector {name!r}"}, status_code=400)
            if action == "toggle":
                on = bool(body.get("enabled"))
                if on and name not in enabled:
                    enabled.append(name)
                elif not on and name in enabled:
                    enabled.remove(name)
                    if name in send_enabled:
                        send_enabled.remove(name)
                cfg.set("connectors.enabled", enabled)
                cfg.set("connectors.send", send_enabled)
                cfg.save()
                return JSONResponse({"ok": True, "enabled": enabled, "send": send_enabled, "restart_required": True})
            if action == "send":
                on = bool(body.get("enabled"))
                if on and name not in send_enabled:
                    if name not in enabled:
                        enabled.append(name)
                    send_enabled.append(name)
                elif not on and name in send_enabled:
                    send_enabled.remove(name)
                cfg.set("connectors.enabled", enabled)
                cfg.set("connectors.send", send_enabled)
                cfg.save()
                return JSONResponse({"ok": True, "enabled": enabled, "send": send_enabled, "restart_required": True})
            if action == "test":
                try:
                    detail = await mac_conn.check(name)
                    return JSONResponse({"ok": True, "name": name, "detail": detail})
                except Exception as exc:
                    return JSONResponse({"ok": False, "name": name, "error": str(exc)}, status_code=200)
            return JSONResponse({"error": f"unknown action {action!r}"}, status_code=400)

        rows = []
        descriptions = {
            "calendar": "Read upcoming events and create calendar entries (no invitations sent).",
            "reminders": "Read and create items in Apple Reminders.",
            "notes": "Search, read and create Apple Notes.",
            "mail": "Read recent messages and save drafts (sending stays off unless enabled below).",
            "contacts": "Look up phone numbers and email addresses.",
            "settings": "Read or change appearance (dark/light), volume and mute only.",
            "phone": "Hand a phone number to FaceTime for you to confirm and dial.",
        }
        for name in mac_conn.CONNECTORS:
            rows.append({
                "name": name,
                "label": "Mac settings" if name == "settings" else name.capitalize(),
                "description": descriptions.get(name, ""),
                "enabled": name in enabled,
                "supports_send": name in getattr(mac_conn, "SENDERS", ("mail",)),
                "send": name in send_enabled,
            })
        return JSONResponse({"connectors": rows, "supported": sys.platform == "darwin"})

    async def browser_api(request: Request):
        from ..browser import extension as ext
        cfg = svc.config
        if request.method == "POST":
            body = await request.json()
            action = str(body.get("action") or "")
            if action == "mode":
                mode = str(body.get("mode") or "")
                if mode not in ("computer", "chrome", "dedicated"):
                    return JSONResponse({"error": "mode must be computer, chrome, or dedicated"}, status_code=400)
                cfg.set("browser.mode", mode)
                cfg.save()
                return JSONResponse({"ok": True, "mode": mode, "restart_required": True})
            if action == "connect_chrome":
                try:
                    br = body.get("browser")
                    info = await asyncio.to_thread(ext.install, browsers=[br] if br else None)
                    cfg.set("browser.mode", "chrome")
                    cfg.save()
                    return JSONResponse({"ok": True, "installed": info, "extension_dir": str(ext.extension_dir()),
                                         "restart_required": True})
                except Exception as exc:
                    return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
            if action == "rules":
                for key in ("allow", "block", "sensitive_hosts"):
                    if key in body and isinstance(body[key], list):
                        cfg.set(f"browser.{key}", [str(h).strip() for h in body[key] if str(h).strip()])
                cfg.save()
                return JSONResponse({"ok": True, "restart_required": True})
            return JSONResponse({"error": f"unknown action {action!r}"}, status_code=400)

        ext_status = {}
        with contextlib.suppress(Exception):
            ext_status = {"extension_dir": str(ext.extension_dir()),
                          "browsers": ext.installed() if hasattr(ext, "installed") else []}
        return JSONResponse({
            "mode": cfg.get("browser.mode") or "dedicated",
            "allow": cfg.get("browser.allow") or [],
            "block": cfg.get("browser.block") or [],
            "sensitive_hosts": cfg.get("browser.sensitive_hosts") or [],
            "extension": ext_status,
        })

    async def update_schedule(request: Request):
        sid = int(request.path_params["id"])
        body = await request.json()
        if "enabled" in body and hasattr(svc.scheduler, "set_enabled"):
            ok = svc.scheduler.set_enabled(sid, bool(body["enabled"]))
            return JSONResponse({"ok": bool(ok)})
        if hasattr(svc.scheduler, "update"):
            ok = svc.scheduler.update(sid, name=body.get("name"), spec=body.get("spec"), prompt=body.get("prompt"))
            return JSONResponse({"ok": bool(ok)})
        return JSONResponse({"error": "schedule update not supported"}, status_code=400)

    async def run_schedule_now(request: Request):
        sid = int(request.path_params["id"])
        row = next((s for s in svc.scheduler.list() if int(s["id"]) == sid), None)
        if row is None:
            return JSONResponse({"error": "no such routine"}, status_code=404)
        if daemon is not None and hasattr(daemon, "tasks"):
            from .tasks import remote_review
            body = await request.json() if await request.body() else {}
            if review := remote_review(svc, body, ["routine", sid, row["prompt"]]):
                return JSONResponse(review, status_code=409)
            task = daemon.tasks.start(f"app:routine-{sid}", row["prompt"], origin="owner",
                                      routine={"id": sid, "name": row["name"], "spec": row["spec"]})
            return JSONResponse({"ok": True, "task": task})
        return JSONResponse({"error": "task runner unavailable"}, status_code=503)

    async def voice_api(request: Request):
        from ..models import manager as model_manager
        from ..voice import Voice
        cfg = svc.config
        voice = Voice(cfg)
        if request.method == "POST":
            body = await request.json()
            action = str(body.get("action") or "")
            if action == "config":
                if "stt" in body:
                    cfg.set("voice.stt", str(body["stt"]))
                if "language" in body:
                    cfg.set("voice.language", str(body["language"]))
                if "speak_tasks" in body:
                    cfg.set("voice.speak_tasks", bool(body["speak_tasks"]))
                if "voice" in body and str(body["voice"]) in ("female", "male"):
                    cfg.set("voice.voice", str(body["voice"]))
                cfg.save()
                return JSONResponse({"ok": True, "status": voice.status(), "omni": model_manager.voice_omni_status(cfg)})
            if action == "setup":
                try:
                    lines: list[str] = []
                    res = await voice.setup(progress=lines.append)
                    return JSONResponse({"ok": True, "result": res, "lines": lines[-20:], "status": voice.status(),
                                        "omni": model_manager.voice_omni_status(cfg)})
                except Exception as exc:
                    return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
            if action == "setup_omni":
                try:
                    lines: list[str] = []
                    res = await asyncio.to_thread(
                        model_manager.setup_voice_omni, cfg, lines.append, None,
                        accept_license=bool(body.get("accept_license")), off=False)
                    if not res.get("ok"):
                        return JSONResponse(res, status_code=400 if res.get("license") != "ask" else 409)
                    return JSONResponse({"ok": True, "result": res, "lines": lines[-20:],
                                        "omni": model_manager.voice_omni_status(cfg)})
                except Exception as exc:
                    return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
            if action == "remove_omni":
                try:
                    res = await asyncio.to_thread(model_manager.setup_voice_omni, cfg, lambda *_: None, None,
                                                  accept_license=False, off=True)
                    return JSONResponse({"ok": True, "result": res, "omni": model_manager.voice_omni_status(cfg)})
                except Exception as exc:
                    return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
            return JSONResponse({"error": f"unknown action {action!r}"}, status_code=400)
        return JSONResponse({
            "stt": cfg.get("voice.stt") or "auto",
            "language": cfg.get("voice.language") or "",
            "speak_tasks": bool(cfg.get("voice.speak_tasks")),
            "voice": cfg.get("voice.voice") or "female",
            "status": voice.status(),
            "omni": model_manager.voice_omni_status(cfg),
        })

    async def tailscale_api(request: Request):
        from . import remote as ts_remote
        cfg = svc.config
        port = int(cfg.get("gateway.admin_port") or 8224)
        if request.method == "POST":
            body = await request.json()
            action = str(body.get("action") or "")
            try:
                if action == "enable":
                    url = await asyncio.to_thread(ts_remote.enable, port)
                    cfg.set("remote.provider", "tailscale")
                    owner = str(body.get("owner") or "").strip()
                    if owner:
                        owners = list(cfg.get("remote.owners") or [])
                        if owner not in owners:
                            owners.append(owner)
                        cfg.set("remote.owners", owners)
                    cfg.save()
                    return JSONResponse({"ok": True, "url": url})
                if action == "disable":
                    detail = await asyncio.to_thread(ts_remote.disable, admin_port=port)
                    cfg.set("remote.provider", "")
                    cfg.save()
                    return JSONResponse({"ok": True, "detail": detail})
            except Exception as exc:
                return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
            return JSONResponse({"error": f"unknown action {action!r}"}, status_code=400)
        st = {}
        with contextlib.suppress(Exception):
            st = await asyncio.to_thread(ts_remote.status, port)
        return JSONResponse({"status": st, "owners": cfg.get("remote.owners") or []})

    async def channels_api(request: Request):
        from ..safety.secrets_store import SecretStore
        cfg = svc.config
        if request.method == "POST":
            body = await request.json()
            name = str(body.get("channel") or "")
            if name != "telegram":
                return JSONResponse({"error": "only Telegram can be configured from Settings right now"}, status_code=400)
            action = str(body.get("action") or "")
            if action == "configure":
                token_val = str(body.get("token") or "").strip()
                if token_val:
                    SecretStore().set("telegram_bot_token", token_val, hosts=["api.telegram.org"])
                ch = dict(cfg.get("channels.telegram") or {})
                ch["enabled"] = bool(body.get("enabled", True))
                ch["voice_replies"] = bool(body.get("voice_replies", False))
                cfg.set("channels.telegram", ch)
                cfg.save()
                return JSONResponse({"ok": True, "restart_required": True})
            return JSONResponse({"error": f"unknown action {action!r}"}, status_code=400)
        ch = cfg.get("channels") or {}
        tg = ch.get("telegram") or {}
        return JSONResponse({
            "telegram": {"enabled": bool(tg.get("enabled")), "voice_replies": bool(tg.get("voice_replies")),
                         "has_token": bool(SecretStore().get("telegram_bot_token"))},
            "imessage": {"enabled": bool((ch.get("imessage") or {}).get("enabled")), "binary": bool(shutil.which("imsg"))},
            "signal": {"enabled": bool((ch.get("signal") or {}).get("enabled"))},
            "whatsapp": {"enabled": bool((ch.get("whatsapp") or {}).get("enabled")), "binary": bool(shutil.which("wacli"))},
        })

    async def memories_api(request: Request):
        q = str(request.query_params.get("q") or "").strip().lower()
        rows = svc.store.query("SELECT id, text, tags, source, created FROM memories ORDER BY id DESC LIMIT 200")
        items = [{"id": r["id"], "content": r["text"], "text": r["text"], "tags": r["tags"],
                  "source": r["source"], "created": r["created"]}
                 for r in rows if not q or q in str(r["text"]).lower()]
        return JSONResponse({"memories": items})

    async def delete_memory(request: Request):
        mid = int(request.path_params["id"])
        svc.memory.forget(id=mid)
        return JSONResponse({"ok": True, "deleted": mid})

    async def wrap_task(request: Request):
        return JSONResponse({"wrapping": daemon.tasks.wrap(request.path_params["id"])})

    async def mutate_conversation(request: Request):
        name = request.path_params["conversation"]
        if request.method == "DELETE":
            ok = daemon.tasks.delete_conversation(name)
            return JSONResponse({"ok": ok}, status_code=200 if ok else 409)
        body = await request.json()
        ok = daemon.tasks.rename_conversation(name, str(body.get("title") or ""))
        return JSONResponse({"ok": ok}, status_code=200 if ok else 400)

    async def profile_api(request: Request):
        from ..agent import profile as owner_profile
        if request.method == "PATCH":
            body = await request.json()
            try:
                saved = owner_profile.save(svc.store, body if isinstance(body, dict) else {}, merge=True)
            except ValueError as exc:
                return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
            svc.audit.write("profile.updated", fields=sorted(saved))
            return JSONResponse({"ok": True, "profile": saved})
        return JSONResponse({
            "profile": owner_profile.load(svc.store),
            "fields": [{"key": k, "label": lbl, "desc": desc} for k, lbl, desc in owner_profile.FIELDS],
        })

    async def quick_action_api(request: Request):
        """One-click native Mac actions triggered directly by the owner under an assistant answer."""
        from ..connectors import macos as mac_conn
        body = await request.json()
        kind = str(body.get("kind") or "")
        title = str(body.get("title") or "CodeRunner note").strip()[:160]
        text = str(body.get("body") or "").strip()
        if not text:
            return JSONResponse({"ok": False, "error": "Nothing to save"}, status_code=400)
        try:
            if kind == "note":
                res = await mac_conn.notes_create(title, text)
                svc.audit.write("quick_action.note", title=title[:80])
                return JSONResponse({"ok": True, "detail": res})
            if kind == "mail_draft":
                to = str(body.get("to") or "").strip()
                res = await mac_conn.mail_draft(to, title, text)
                svc.audit.write("quick_action.mail_draft", subject=title[:80])
                return JSONResponse({"ok": True, "detail": res})
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)[:240]}, status_code=400)
        return JSONResponse({"ok": False, "error": f"Unknown quick action {kind!r}"}, status_code=400)

    async def ane_distiller_api(request: Request):
        from ..models import ane_llm
        info = await asyncio.to_thread(ane_llm.probe_foundation)
        return JSONResponse({"foundation": info, "candidates": list(ane_llm.ANE_DISTILLER_CANDIDATES)})

    return [
        Route("/api/settings", settings_view, methods=["GET", "PATCH"]),
        Route("/api/restart", restart_daemon, methods=["POST"]),
        Route("/api/model/start", model_start, methods=["POST"]),
        Route("/api/service", login_service_toggle, methods=["POST"]),
        Route("/api/models", models_hub, methods=["GET", "POST"]),
        Route("/api/bench", bench_api, methods=["GET", "POST"]),
        Route("/api/connectors", connectors_api, methods=["GET", "POST"]),
        Route("/api/browser", browser_api, methods=["GET", "POST"]),
        Route("/api/schedules/{id:int}/run", run_schedule_now, methods=["POST"]),
        Route("/api/voice/settings", voice_api, methods=["GET", "POST"]),
        Route("/api/tailscale", tailscale_api, methods=["GET", "POST"]),
        Route("/api/channels", channels_api, methods=["GET", "POST"]),
        Route("/api/memories", memories_api, methods=["GET"]),
        Route("/api/memories/{id:int}", delete_memory, methods=["DELETE"]),
        Route("/api/tasks/{id}/wrap", wrap_task, methods=["POST"]),
        Route("/api/profile", profile_api, methods=["GET", "PATCH"]),
        Route("/api/actions/quick", quick_action_api, methods=["POST"]),
        Route("/api/ane/distiller", ane_distiller_api, methods=["GET"]),
    ]
