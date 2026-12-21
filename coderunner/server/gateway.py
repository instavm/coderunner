"""HTTP surfaces of the daemon.

sandbox_app: what code inside the sandbox VM may call, bound only to the host
address the VM can reach and protected by the sandbox credential. It offers
the local model (OpenAI-compatible) and secret-injecting fetch. Nothing here
can approve actions, read memories, drive the browser or touch connectors.

admin_app: the owner's API and web UI, bound to loopback. Requests need the
admin token (CLI, MCP bridge) or a paired-device cookie (web UI, including
remote access through a private tailnet). Approvals are only decided here.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import mimetypes
import os
import pathlib
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from ..safety.egress import EgressDenied, fetch
from ..safety.policy import current_run

WEB_DIR = pathlib.Path(__file__).parent / "web"
DEVICE_COOKIE = "cr_device"
PAIR_TTL = 600
VOICE_LIMIT = 25 * 1024 * 1024      # a recorded message; about 100 minutes of Opus
HERE = "this Mac" if sys.platform == "darwin" else "this computer"      # the machine, as the owner reads it


def _bearer(request: Request) -> str:
    values = request.headers.getlist("authorization")
    if len(values) != 1:
        return ""
    scheme, _, token = values[0].partition(" ")
    return token if scheme.lower() == "bearer" else ""


def _equal(supplied: str, expected: str) -> bool:
    return bool(supplied) and bool(expected) and hmac.compare_digest(supplied.encode(), expected.encode())


class TokenAuth:
    """Bearer check for every route except GET /health."""

    def __init__(self, app, token_provider):
        self.app = app
        self.token_provider = token_provider

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if scope["path"] == "/health" and scope["method"] in ("GET", "HEAD"):
            return await self.app(scope, receive, send)
        request = Request(scope)
        if not _equal(_bearer(request), self.token_provider()):
            response = JSONResponse({"error": "Authentication required"}, status_code=401,
                                    headers={"WWW-Authenticate": "Bearer"})
            return await response(scope, receive, send)
        return await self.app(scope, receive, send)


# ---- sandbox-facing ------------------------------------------------------

def sandbox_app(svc) -> Starlette:
    upstream = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10), trust_env=False)

    def _target(path: str) -> str:
        if path == "/embeddings" and getattr(svc, "embedding_url", ""):
            return f"{svc.embedding_url}{path}"      # e.g. the Core ML server, beside a chat model on llama.cpp
        return f"{svc.llm.base_url}{path}"

    def _headers() -> dict:
        key = getattr(svc, "llm_api_key", "")
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def health(request: Request):
        return JSONResponse({"status": "ok"})

    async def models(request: Request):
        return JSONResponse({"object": "list", "data": [
            {"id": "coderunner", "object": "model", "owned_by": "local"},
            {"id": svc.llm.model, "object": "model", "owned_by": "local"},
        ]})

    async def proxy(request: Request, path: str):
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return JSONResponse({"error": "Body must be JSON"}, status_code=400)
        if body.get("model") in (None, "", "coderunner", "default"):
            body["model"] = svc.embedding_model if path == "/embeddings" and svc.embedding_model else svc.llm.model
        svc.audit.write("llm.proxy", path=path, model=body.get("model"), stream=bool(body.get("stream")),
                        messages=len(body.get("messages", []) or []), origin="sandbox")
        if body.get("stream"):
            req = upstream.build_request("POST", _target(path), json=body, headers=_headers())
            resp = await upstream.send(req, stream=True)

            async def relay():
                try:
                    async for chunk in resp.aiter_raw():
                        yield chunk
                finally:
                    await resp.aclose()

            return StreamingResponse(relay(), status_code=resp.status_code,
                                     media_type=resp.headers.get("content-type", "text/event-stream"))
        resp = await upstream.post(_target(path), json=body, headers=_headers())
        return Response(resp.content, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "application/json"))

    async def chat(request: Request):
        return await proxy(request, "/chat/completions")

    async def embeddings(request: Request):
        return await proxy(request, "/embeddings")

    async def egress_fetch(request: Request):
        if svc.config.get("sandbox.network") == "none":
            return JSONResponse({"error": "The sandbox has no network access in 'none' mode"}, status_code=403)
        try:
            payload = await request.json()
            return JSONResponse(await fetch(svc.egress, svc.secrets, svc.policy, payload))
        except EgressDenied as exc:
            return JSONResponse({"error": str(exc)}, status_code=403)
        except (json.JSONDecodeError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except httpx.HTTPError as exc:
            return JSONResponse({"error": f"Upstream error: {exc}"}, status_code=502)

    import contextlib

    @contextlib.asynccontextmanager
    async def lifespan(app):          # on_shutdown is gone from Starlette 1.x; a lifespan works on every version
        try:
            yield
        finally:
            await upstream.aclose()

    app = Starlette(lifespan=lifespan, routes=[
        Route("/health", health, methods=["GET", "HEAD"]),
        Route("/v1/models", models, methods=["GET"]),
        Route("/v1/chat/completions", chat, methods=["POST"]),
        Route("/v1/embeddings", embeddings, methods=["POST"]),
        Route("/v1/egress/fetch", egress_fetch, methods=["POST"]),
    ])
    return TokenAuth(app, svc.api_token)


# ---- owner-facing --------------------------------------------------------

def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


class OwnerAuth:
    """Admin token or paired-device cookie; CSRF header for cookie requests."""

    OPEN = {("GET", "/"), ("GET", "/pair"), ("POST", "/pair"), ("GET", "/health")}

    def __init__(self, app, svc):
        self.app = app
        self.svc = svc

    def _device(self, request: Request) -> str | None:
        cookie = request.cookies.get(DEVICE_COOKIE, "")
        if not cookie:
            return None
        row = self.svc.store.one("SELECT id FROM devices WHERE id = ?", (_hash(cookie),))
        if row is None:
            return None
        owners = self.svc.config.get("remote.owners", []) or []
        login = request.headers.get("tailscale-user-login")
        if owners and login is not None:
            from .remote import decode_identity
            if decode_identity(request.headers) not in owners:
                return None
        self.svc.store.execute("UPDATE devices SET last_seen = ? WHERE id = ?", (time.time(), row["id"]))
        return row["id"]

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket":
            return await self._websocket(scope, receive, send)
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        if (request.method, request.url.path) in self.OPEN or request.url.path.startswith("/app/"):
            return await self.app(scope, receive, send)
        if _equal(_bearer(request), self.svc.admin_token()):
            scope.setdefault("state", {})["principal"] = "admin-token"
            return await self.app(scope, receive, send)
        device = self._device(request)
        origin = request.headers.get("origin")
        same_origin = origin is None or origin.split("://", 1)[-1] == request.headers.get("host", "")
        if device and same_origin and (request.method in ("GET", "HEAD")
                                       or request.headers.get("x-coderunner") == "1"):
            scope.setdefault("state", {})["principal"] = f"device:{device[:8]}"
            return await self.app(scope, receive, send)
        response = JSONResponse({"error": "Authentication required"}, status_code=401)
        return await response(scope, receive, send)

    async def _websocket(self, scope, receive, send):
        """The same rule for websockets: the admin token, or a paired device's cookie from this origin."""
        request = Request({**scope, "type": "http", "method": "GET"})
        if _equal(_bearer(request), self.svc.admin_token()):
            scope.setdefault("state", {})["principal"] = "admin-token"
            return await self.app(scope, receive, send)
        origin = request.headers.get("origin")
        same_origin = origin is not None and origin.split("://", 1)[-1] == request.headers.get("host", "")
        device = self._device(request)
        if device and same_origin:
            scope.setdefault("state", {})["principal"] = f"device:{device[:8]}"
            return await self.app(scope, receive, send)
        await send({"type": "websocket.close", "code": 1008})


MCP_TAINT_SECONDS = 1800


class _AppFiles(StaticFiles):
    """The app's page, script and styles change together with the daemon, so the browser is told to ask each
    time whether its copy is current: an old page kept beside a new script left the Computer panel dead."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def admin_app(svc, daemon) -> Starlette:
    failures: dict[str, int] = {}
    mcp_taint: dict[str, tuple[float, float]] = {}
    # Per MCP client: (expiry, private data sources read, destinations the owner allowed sharing with).
    mcp_private: dict[str, tuple[float, set[str], set[str]]] = {}

    def principal(request: Request) -> str:
        return request.scope.get("state", {}).get("principal", "unknown")

    async def index(request: Request):
        return HTMLResponse((WEB_DIR / "index.html").read_text(),
                            headers={"Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
                                     "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                                     "frame-ancestors 'none'", "Cache-Control": "no-store"})

    async def health(request: Request):
        return JSONResponse({"status": "ok"})

    async def status(request: Request):
        return JSONResponse(await daemon.status())

    async def setup(request: Request):
        """What `coderunner setup` does, for the app: its state, the plan for this machine, and starting it."""
        job = getattr(daemon, "setup", None)
        if job is None:
            return JSONResponse({"error": "setup is not available here"}, status_code=503)
        if request.method == "GET":
            return JSONResponse(job.public())
        body = await request.json()
        if body.get("action") == "plan":
            try:
                return JSONResponse(await asyncio.to_thread(job.plan, str(body.get("model") or "") or None))
            except Exception as exc:
                return JSONResponse({"error": f"The plan could not be made: {exc}"}, status_code=500)
        if body.get("action") == "location":       # where model files are kept; the plan comes back for it
            try:
                return JSONResponse(await asyncio.to_thread(job.set_location, str(body.get("path") or ""),
                                                            str(body.get("model") or "") or None))
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            except Exception as exc:
                return JSONResponse({"error": f"The plan could not be made: {exc}"}, status_code=500)
        if body.get("action") == "start":
            started = job.start(model=str(body.get("model") or "") or None,
                                accept_license=bool(body.get("accept_license")))
            svc.audit.write("setup.started" if started else "setup.already_running", origin=principal(request))
            return JSONResponse({**job.public(), "started": started}, status_code=200 if started else 409)
        return JSONResponse({"error": "action must be plan, location or start"}, status_code=400)

    async def approvals(request: Request):
        return JSONResponse([a.public() for a in svc.policy.pending()])

    async def decide(request: Request):
        body = await request.json()
        # A file's password typed on the card goes to the waiting call (Policy.decide) and nowhere else: not
        # into the reply, the approval's row or the audit log.
        password = body.pop("password", None)
        try:
            approval = svc.policy.decide(request.path_params["id"], bool(body.get("allow")),
                                         body.get("scope", "once"), principal(request),
                                         secret=password if isinstance(password, str) else "",
                                         remember=bool(body.get("remember")))
        except (KeyError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        return JSONResponse(approval.public())

    async def grants(request: Request):
        return JSONResponse(svc.policy.grants())

    async def revoke(request: Request):
        svc.policy.revoke(int(request.path_params["id"]))
        return JSONResponse({"revoked": True})

    async def mac_browser(request: Request):
        """The browser on the Mac a blocked site continues in: whether it is there, the sites always let through
        (grants the owner clears with DELETE /api/grants/{id}), signed-in session domains, and host browsers."""
        bridge = getattr(svc, "app_browser", None)
        if bridge is None:
            return JSONResponse({"available": False, "sites": [], "sessions": [], "browsers": []})
        from ..browser import cookies
        sites = [{"id": g["id"], "site": g["target"]} for g in svc.policy.grants()
                 if g.get("kind") == "browser.mac" and g.get("id") is not None]
        import inspect
        list_fn = getattr(bridge, "cookie_domains", None)
        sessions = await list_fn() if bridge.connected() and inspect.iscoroutinefunction(list_fn) else []
        return JSONResponse({"available": True, "app": bridge.status(), "sites": sites, "sessions": sessions[:40],
                             "browsers": [{"id": name, "name": cookies.NAMES[name]} for name in cookies.installed()]})

    async def mac_browser_signout(request: Request):
        """Clear cookies for a single site inside CodeRunner's built-in Mac browser."""
        if principal(request) != "admin-token":
            return JSONResponse({"error": f"Only the app on {HERE} can do this"}, status_code=403)
        bridge = getattr(svc, "app_browser", None)
        if bridge is None or not bridge.connected():
            return JSONResponse({"error": "Open the CodeRunner app first"}, status_code=409)
        body = await request.json()
        domain = str(body.get("domain") or "").strip().lower()
        if not domain or "." not in domain:
            return JSONResponse({"error": "Valid domain is required"}, status_code=400)
        done = await bridge.clear_site_cookies(domain)
        svc.audit.write("browser.site_signed_out", domain=domain, removed=done["removed"], origin=principal(request))
        return JSONResponse({"ok": True, **done})

    async def mac_browser_import(request: Request):
        """The owner's sign-ins for the sites they ticked, from their own browser into the app's browser. Only the
        app on this Mac may ask (the admin token), never a paired device; macOS asks the owner for the Keychain."""
        if principal(request) != "admin-token":
            return JSONResponse({"error": f"Only the app on {HERE} can do this"}, status_code=403)
        bridge = getattr(svc, "app_browser", None)
        if bridge is None or not bridge.connected():
            return JSONResponse({"error": "Open the CodeRunner app first"}, status_code=409)
        from ..browser import cookies
        body = {}
        with contextlib.suppress(Exception):
            body = await request.json()
        browser = str(body.get("browser") or (cookies.installed() or ["chrome"])[0])
        domains = body.get("domains") if isinstance(body.get("domains"), list) else []
        try:
            found = await asyncio.to_thread(cookies.read, browser, domains)
            done = await bridge.set_cookies(found)
        except cookies.CookieError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:            # the app went away, or did not answer
            return JSONResponse({"error": f"The sign-ins could not be brought over: {exc}"}, status_code=502)
        # Which sites and how many, never a cookie's name or value.
        svc.audit.write("browser.cookies_imported", browser=browser, sites=cookies.clean_domains(domains),
                        count=done["set"], failed=done["failed"], origin=principal(request))
        return JSONResponse({"imported": done["set"], "failed": done["failed"], "browser": cookies.NAMES[browser]})

    async def audit(request: Request):
        return JSONResponse(svc.audit.tail(int(request.query_params.get("limit", 100))))

    async def chat(request: Request):
        from .tasks import remote_review
        body = await request.json()
        message = str(body.get("message", "")).strip()
        if not message:
            return JSONResponse({"error": "message is required"}, status_code=400)
        conversation = str(body.get("conversation") or "web")
        if review := remote_review(svc, body, ["chat", conversation, message]):
            return JSONResponse(review, status_code=409)
        reply = await daemon.handle_message("web", conversation, message, origin=principal(request))
        return JSONResponse({"reply": reply})

    async def voice_message(request: Request):
        """Transcribe a recording from the web page (the client then sends the text as a chat message)."""
        from ..voice import STT_HINT
        voice = getattr(svc, "voice", None)
        if voice is None or not voice.available():
            return JSONResponse({"error": STT_HINT}, status_code=503)
        work = pathlib.Path(tempfile.mkdtemp(prefix="coderunner-voice-"))
        try:
            note, size = work / "message", 0
            with open(note, "wb") as handle:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > VOICE_LIMIT:
                        return JSONResponse({"error": "The recording is too long."}, status_code=413)
                    handle.write(chunk)
            if not size:
                return JSONResponse({"error": "The recording is empty."}, status_code=400)
            try:
                text = await voice.transcribe(note)     # ffmpeg reads the format from the content
            except Exception as exc:
                svc.audit.write("voice.error", error=str(exc)[:300])
                return JSONResponse({"error": "I couldn't transcribe that recording."}, status_code=500)
            return JSONResponse({"text": text})
        finally:
            shutil.rmtree(work, ignore_errors=True)

    async def voice_speak(request: Request):
        """On-demand Listen: speak cleaned text through LFM3-Omni and return an ephemeral speech id."""
        from ..voice.omni import VoiceBusy
        speaker = getattr(daemon, "speaker", None) or getattr(svc, "speaker", None)
        if speaker is None or not (svc.config.get("voice.omni_model") and speaker.runtime.ready()):
            return JSONResponse({"error": "Spoken replies are not set up. Open Settings, Voice & Phone."},
                                status_code=503)
        body = await request.json()
        text = str(body.get("text") or "").strip()
        if not text:
            return JSONResponse({"error": "Nothing to speak."}, status_code=400)
        try:
            meta = await speaker.speak_text(text, conversation=str(body.get("conversation") or ""),
                                            kind=str(body.get("kind") or "listen"))
        except VoiceBusy as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        except Exception as exc:
            svc.audit.write("voice.speak_failed", error=f"{type(exc).__name__}: {exc}"[:300])
            return JSONResponse({"error": "Could not speak this reply."}, status_code=500)
        if not meta:
            return JSONResponse({"error": "Nothing to speak."}, status_code=400)
        return JSONResponse(meta)

    async def voice_speech(request: Request):
        """Ephemeral PCM16 for a spoken line (never from SQLite)."""
        speaker = getattr(daemon, "speaker", None) or getattr(svc, "speaker", None)
        if speaker is None:
            return JSONResponse({"error": "Voice is not ready."}, status_code=503)
        item = speaker.speech.get(request.path_params["id"])
        if not item:
            return JSONResponse({"error": "That speech clip has expired."}, status_code=404)
        rate = int(item.get("rate") or 24000)
        return Response(item["pcm"], media_type=f"audio/pcm;rate={rate};encoding=signed-int;bits=16",
                        headers={"Cache-Control": "no-store"})

    async def voice_turn(request: Request):
        """One thing said in Talk (the recording as the body; ?conversation=). LFM3-Omni hears it (checked
        against dictation of the same recording) and answers at once; the turn is kept in the thread (Tasks.talked).
        When there is work, it goes to the assistant as a task in this conversation (or to the task already
        at work there), which is then narrated while it works. Returns {"heard", "say" (a speech clip for the
        page, or null), "task" (or null), "conversation"}. 503 where Talk cannot hear this way: the page then
        transcribes with dictation and sends a task itself."""
        from ..voice.common import to_wav
        from ..voice.omni import VoiceBusy
        speaker = getattr(daemon, "speaker", None) or getattr(svc, "speaker", None)
        voice = getattr(svc, "voice", None)
        converter = voice.ffmpeg() if voice is not None else None
        if speaker is None or not converter or not (svc.config.get("voice.omni_model") and speaker.runtime.ready()):
            return JSONResponse({"error": "Talk is not set up. Open Settings, Voice & Phone."}, status_code=503)
        conversation = str(request.query_params.get("conversation") or "")
        if not conversation.startswith("app:"):
            conversation = "app:" + secrets.token_hex(6)
        work = pathlib.Path(tempfile.mkdtemp(prefix="coderunner-talk-"))
        dictation = None

        async def dictate(path, light: bool) -> str:
            try:
                return (await voice.transcribe(path, light=light)).strip()
            except Exception:                   # noqa: BLE001 - no dictation: Omni's words, if a transcript
                return ""
        try:
            sound, size = work / "said", 0
            with open(sound, "wb") as handle:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > VOICE_LIMIT:
                        return JSONResponse({"error": "That was too long."}, status_code=413)
                    handle.write(chunk)
            if not size:
                return JSONResponse({"error": "Nothing was heard."}, status_code=400)
            wav = work / "said.wav"
            await to_wav(converter, sound, wav)
            # Dictation writes down the same recording meanwhile: the owner's words are Omni's only where Omni
            # wrote a transcript, not an answer to them (voice.omni.pick_heard).
            dictation = asyncio.ensure_future(dictate(wav, True))
            try:
                heard, say, do = await speaker.talk_turn(wav.read_bytes(), conversation, dictation)
            except VoiceBusy:
                # The voice model is taking turns with the assistant's (it is working): dictation hears it, and
                # it goes to the work as it is, without a reply now.
                heard, say, do = (await dictation or await dictate(wav, False)), "", True
        except Exception as exc:
            svc.audit.write("voice.talk_failed", error=f"{type(exc).__name__}: {exc}"[:300])
            return JSONResponse({"error": "That could not be heard. Try again."}, status_code=500)
        finally:
            if dictation is not None and not dictation.done():
                dictation.cancel()
            shutil.rmtree(work, ignore_errors=True)
        # Transcription can finish after the owner has dismissed Talk. Check
        # before creating work, persisting a turn or starting spoken feedback.
        if await request.is_disconnected():
            return Response(status_code=204)
        if not heard:
            return JSONResponse({"error": "Nothing was heard."}, status_code=400)
        task = None
        if do:
            from .tasks import follow_up_error, remote_route
            steerable = getattr(daemon.tasks, "_steerable", None)
            active = steerable(conversation) if steerable is not None else None
            if reason := follow_up_error(svc, active):
                return JSONResponse({"error": reason}, status_code=409)
            if remote_route(svc)[1]:
                # Return the local transcript to the ordinary task review flow.
                return JSONResponse({"heard": heard, "review_task": True, "conversation": conversation})
            speaker.follow(conversation)
            if say:
                speaker.acknowledge(conversation, steer=active is not None)
            task = daemon.tasks.start(conversation, heard, principal(request))
        # The turn in the thread, in order: the owner's words (the task's request, or the message to the task at
        # work), then what was said back. Before it is spoken, so a thread opened now has it.
        with contextlib.suppress(Exception):
            daemon.tasks.talked(conversation, say, started=task, heard=heard)
        meta = None
        if say:
            with contextlib.suppress(Exception):
                meta = await speaker.say_now(say, conversation)
        return JSONResponse({"heard": heard, "say": meta, "task": task, "conversation": conversation})

    async def voice_talk(request: Request):
        """Talk in the app: {"action": "open" | "close", "conversations": [...]}. While open, the tasks in those
        conversations are narrated aloud (voice/narrator.py) whether or not spoken replies are on."""
        speaker = getattr(daemon, "speaker", None) or getattr(svc, "speaker", None)
        if speaker is None or not (svc.config.get("voice.omni_model") and speaker.runtime.ready()):
            return JSONResponse({"error": "Talk is not set up. Open Settings, Voice & Phone."}, status_code=503)
        body = await request.json()
        conversations = [str(c) for c in (body.get("conversations") or []) if str(c).startswith("app:")][:20]
        for conversation in conversations:
            (speaker.follow if body.get("action") == "open" else speaker.unfollow)(conversation)
        if body.get("action") == "open":
            speaker.warm()                  # the first reply should not wait for the model to load
        return JSONResponse({"ok": True})

    async def history(request: Request):
        conversation = f"web:{request.path_params['conversation']}"  # matches handle_message("web", ...)
        rows = svc.store.query("SELECT role, content, created FROM messages WHERE conversation = ? "
                               "ORDER BY id DESC LIMIT 50", (conversation,))
        return JSONResponse([{"role": r["role"], "content": json.loads(r["content"]), "created": r["created"]}
                             for r in reversed(rows)])

    async def tools(request: Request):
        return JSONResponse(svc.registry.describe())

    async def invoke_for_client(client: str, who: str, name: str, arguments: Any) -> tuple[Any, list[dict]]:
        """A guarded tool call on behalf of an MCP client.

        Each call is separate, so what a client has read is remembered for a while: after it
        reads untrusted content, its sensitive actions need fresh approval, and after it also
        reads private data, sharing that data somewhere new needs approval.
        """
        from ..agent import RunContext
        client = str(client or "local")[:64]
        ctx = RunContext(conversation=f"mcp:{client}", origin=f"mcp:{who}")
        tainted_until, content_until = mcp_taint.get(client, (0.0, 0.0))
        private_until, sources, shared = mcp_private.get(client, (0.0, set(), set()))
        now = time.time()
        ctx.tainted, ctx.content_tainted = tainted_until > now, content_until > now
        if private_until > now:
            ctx.private_sources, ctx.shared = set(sources), set(shared)
        token = current_run.set(ctx)
        try:
            result = await svc.registry.invoke(name, arguments or {}, ctx)
        finally:
            current_run.reset(token)
        if ctx.tainted:
            mcp_taint[client] = (now + MCP_TAINT_SECONDS,
                                 now + MCP_TAINT_SECONDS if ctx.content_tainted else content_until)
        if ctx.private_sources:
            mcp_private[client] = (now + MCP_TAINT_SECONDS, ctx.private_sources, ctx.shared)
        return result, [{"mime": mime, "data_b64": data} for mime, data in ctx.images]

    async def call_tool(request: Request):
        """Lets local MCP clients (the stdio bridge) use the assistant's guarded tools."""
        body = await request.json()
        result, images = await invoke_for_client(body.get("client", "local"), principal(request),
                                                 request.path_params["name"], body.get("arguments", {}))
        return JSONResponse({"result": result, "images": images})

    async def sandbox_file(request: Request):
        """A file on the assistant's own computer, as text, for the Code tab: one a command made or changed, which no
        edit event carried. Read-only and read in the sandbox; the app shows it as text, never runs or renders it."""
        from ..sandbox import files as sandbox_files
        path = str(request.query_params.get("path") or "")
        if not path.startswith("/") or "\0" in path:
            return JSONResponse({"error": "Which file?"}, status_code=400)
        if svc.sandbox is None:
            return JSONResponse({"error": "The assistant's computer is not running."}, status_code=503)
        path = sandbox_files.resolve(path)       # the file itself: the tab keeps the path it was read by
        try:
            found = await sandbox_files.run(svc.sandbox, "read", path=path, shown=sandbox_files.READ_MOST)
        except (httpx.TransportError, OSError):
            return JSONResponse({"error": "The assistant's computer is not running."}, status_code=503)
        if found.get("error"):
            words = {"missing": "That file is gone.", "directory": "That is a folder.",
                     "binary": "That file is not text.", "special": "That is not a file."}.get(found["error"], "That file could not be read.")
            return JSONResponse({"error": words, "kind": found["error"]}, status_code=404)
        return JSONResponse({"path": path, "body": found.get("body", ""), "lines": found.get("lines", 0),
                             "cut": bool(found.get("cut"))})

    async def open_file(request: Request):
        """A file an answer links to, or the search box found, opened on this computer when the owner clicks it:
        a file in the shared folders, or one a task made (saved to Downloads first). Documents, pictures, sound and video open in their usual app; anything
        that could run (an app, a script, code) is shown in Finder instead, so a link written by a model never
        starts a program. A folder (search finds those too) is shown in Finder: an app is a folder as well."""
        from ..files import attached
        index = svc.files
        try:
            body = await request.json()
            asked = str(body.get("path") or "")
            path = pathlib.Path(os.path.expanduser(asked)).resolve()
        except Exception:
            return JSONResponse({"error": "Which file?"}, status_code=400)
        # A file a task made: in the outputs folder, by its path in the sandbox or here. The sandbox writes that
        # folder, so what is opened is a copy taken without following links (attached.snapshot_output).
        relative = None
        sandbox_outputs = attached.SANDBOX_DIR.rsplit("/", 1)[0]
        if asked.startswith(sandbox_outputs + "/"):
            relative = asked[len(sandbox_outputs) + 1:]
        else:
            plain = os.path.normpath(os.path.expanduser(asked))
            for base in {os.path.normpath(str(attached.outputs_dir())), str(attached.outputs_dir().resolve())}:
                if plain.startswith(base + os.sep):
                    relative = plain[len(base) + 1:]
        made = False
        if relative is not None:
            copy = await asyncio.to_thread(attached.snapshot_output, relative)
            if copy is None:
                return JSONResponse({"error": "That file is not in the assistant's outputs folder."}, status_code=404)
            # Clicked, it is the owner's: saved to Downloads like a browser download, then opened or shown there.
            try:
                path, made = await asyncio.to_thread(attached.to_downloads, copy), True
            except OSError:
                return JSONResponse({"error": "It could not be saved to your Downloads folder."}, status_code=500)
        shared = not made and index is not None and (path.is_file() or path.is_dir()) and \
            index.folders.inside(str(path))
        if not (made or shared):
            if asked.startswith(("/workspace", "/app/", "/root", "/home/box", "/tmp")):
                return JSONResponse({"error": "That file is inside the assistant's computer. Ask it to save the "
                                              "file to its outputs folder."}, status_code=404)
            return JSONResponse({"error": "That file is not in your shared folders."}, status_code=404)
        from ..files.kinds import AUDIO, DATA, DOCS, IMAGES, PROSE, VIDEO
        opens = (path.is_file() and path.suffix.lower() in PROSE | DATA | DOCS | IMAGES | AUDIO | VIDEO
                 and not os.access(path, os.X_OK))
        if sys.platform == "darwin":
            argv = ["open", str(path)] if opens else ["open", "-R", str(path)]
        else:
            argv = ["xdg-open", str(path if opens else path.parent)]
        try:
            failed = (await asyncio.to_thread(subprocess.run, argv, capture_output=True, timeout=20)).returncode
        except (OSError, subprocess.TimeoutExpired):    # no opener here (xdg-open missing), or it hung
            failed = True
        svc.audit.write("file.opened", path=str(path), shown=not opens, origin=principal(request))
        saved = {"saved": str(path)} if made else {}
        if failed:
            if made:
                return JSONResponse({"opened": False, "shown": False, **saved})
            return JSONResponse({"error": "It could not be opened."}, status_code=500)
        return JSONResponse({"opened": opens, "shown": not opens, **saved})

    async def files(request: Request):
        """GET without `q`: the index's status. GET with `q`: the files that answer it, best first (`kind` keeps
        files of one kind, `limit` says how many, 8 by default). Two answers for a search box, asked for together
        while the question is typed:
          `instant=1`  at once, from the word index alone, no model: the typed words, the last one also as the
                       start of longer words unless the text ends in a space;
          `typing=1`   the full search, the last word read the same way, and the question's meaning waited for
                       at most a moment (search.MEANING_WAIT), then words and names answer without it.
        POST: share or forget a folder or a source, or index now."""
        index = svc.files
        if index is None:
            return JSONResponse({"error": "file index unavailable"}, status_code=503)
        if request.method == "GET":
            params = request.query_params
            query = params.get("q")
            if query:
                try:
                    limit = int(params.get("limit") or 8)
                except ValueError:
                    limit = 8
                kind = params.get("kind") or None
                if (params.get("instant") or "").lower() in ("1", "true"):
                    return JSONResponse(await index.keywords(query, kind, limit))
                typing = (params.get("typing") or "").lower() in ("1", "true")
                return JSONResponse(await index.search(query, kind, limit, typing=typing))
            return JSONResponse(index.status())
        body = await request.json()
        try:
            if body.get("add"):
                return JSONResponse({"added": index.add_root(str(body["add"])), **index.status()})
            if body.get("remove"):
                return JSONResponse({"forgotten": index.remove_root(str(body["remove"])), **index.status()})
            if body.get("source_add"):
                index.sources.add(str(body["source_add"]), search_only=body.get("search_only") is True)
                index.wake.set()
                return JSONResponse(index.sources.status())
            if body.get("source_remove"):
                index.remove_source(str(body["source_remove"]))
                return JSONResponse(index.sources.status())
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(await index.index_once(int(body.get("budget", 200))))

    async def schedules(request: Request):
        if svc.scheduler is None:
            return JSONResponse([])
        if request.method == "POST":
            body = await request.json()
            try:
                created = svc.scheduler.add(body["name"], body["spec"], body["prompt"], body.get("channel", ""),
                                            body.get("chat_id", ""), on_change=bool(body.get("on_change")))
            except (KeyError, ValueError) as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            return JSONResponse(created)
        return JSONResponse(svc.scheduler.list())

    async def delete_schedule(request: Request):
        sid = int(request.path_params["id"])
        if request.method == "PATCH":
            body = await request.json()
            if "enabled" in body and hasattr(svc.scheduler, "set_enabled"):
                return JSONResponse({"ok": bool(svc.scheduler.set_enabled(sid, bool(body["enabled"])))})
            if hasattr(svc.scheduler, "update"):
                return JSONResponse({"ok": bool(svc.scheduler.update(
                    sid, name=body.get("name"), spec=body.get("spec"), prompt=body.get("prompt"),
                    on_change=body.get("on_change"),
                ))})
            return JSONResponse({"error": "schedule update not supported"}, status_code=400)
        return JSONResponse({"removed": svc.scheduler.remove(sid)})

    async def pair_start(request: Request):
        from ..core import qr
        from . import remote as ts_remote
        code = "".join(secrets.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(8))
        svc.store.set_kv("pair_code", {"hash": _hash(code), "expires": time.time() + PAIR_TTL})
        failures.clear()
        svc.audit.write("remote.pair_started", by=principal(request))
        port = int(svc.config.get("gateway.admin_port") or 8224)
        ts_url = ""
        with contextlib.suppress(Exception):
            st = await asyncio.to_thread(ts_remote.status, port)
            if isinstance(st, dict) and st.get("serving") and st.get("url"):
                ts_url = str(st["url"]).rstrip("/")
        base_url = ts_url or f"http://127.0.0.1:{port}"
        pair_url = f"{base_url}/pair?code={code}"
        qr_svg = qr.to_svg(pair_url)
        return JSONResponse({"code": code, "expires_in": PAIR_TTL, "url": pair_url,
                             "tailscale_url": ts_url, "qr_svg": qr_svg})

    async def pair(request: Request):
        if request.method == "GET":
            return HTMLResponse((WEB_DIR / "index.html").read_text())
        if request.headers.get("x-coderunner") != "1":
            # A custom header forces a CORS preflight, so other websites cannot post here.
            return JSONResponse({"error": "Missing X-CodeRunner header"}, status_code=400)
        body = await request.json()
        pending = svc.store.get_kv("pair_code")
        client = request.client.host if request.client else "?"
        if not pending or pending["expires"] < time.time() or failures.get("total", 0) >= 5:
            return JSONResponse({"error": "No active pairing code. Run `coderunner remote pair`."}, status_code=403)
        if not hmac.compare_digest(_hash(str(body.get("code", "")).strip().upper()), pending["hash"]):
            failures["total"] = failures.get("total", 0) + 1
            if failures["total"] >= 5:
                svc.store.set_kv("pair_code", None)
            await asyncio.sleep(1)
            return JSONResponse({"error": "Wrong code"}, status_code=403)
        from .remote import decode_identity
        identity = decode_identity(request.headers)
        owners = svc.config.get("remote.owners", []) or []
        if owners and identity is not None and identity not in owners:
            return JSONResponse({"error": "This tailnet login may not pair"}, status_code=403)
        svc.store.set_kv("pair_code", None)
        device = secrets.token_urlsafe(32)
        name = str(body.get("name") or identity or client)[:80]
        svc.store.execute("INSERT INTO devices(id, name, created, last_seen) VALUES (?, ?, ?, ?)",
                          (_hash(device), name, time.time(), time.time()))
        svc.audit.write("remote.paired", device=name)
        secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        response = JSONResponse({"paired": True})
        response.set_cookie(DEVICE_COOKIE, device, max_age=180 * 86400, httponly=True, secure=secure,
                            samesite="strict")
        return response

    async def devices(request: Request):
        return JSONResponse(svc.store.query("SELECT substr(id, 1, 8) AS id, name, created, last_seen FROM devices"))

    async def remove_device(request: Request):
        svc.store.execute("DELETE FROM devices WHERE substr(id, 1, 8) = ?", (request.path_params["id"],))
        return JSONResponse({"removed": True})

    async def logout(request: Request):
        cookie = request.cookies.get(DEVICE_COOKIE, "")
        if cookie:
            svc.store.execute("DELETE FROM devices WHERE id = ?", (_hash(cookie),))
        response = RedirectResponse("/", status_code=303)
        response.delete_cookie(DEVICE_COOKIE)
        return response


    # ---- the app: tasks in the background, their live activity, and the sandbox's own computer ----------

    async def app_page(request: Request):
        return RedirectResponse("/app/", status_code=307)

    async def start_task(request: Request):
        from ..files import attached
        body = await request.json()
        message = str(body.get("message", "")).strip()
        given = body.get("attachments") or []
        if not isinstance(given, list):
            return JSONResponse({"error": "Attachments must be a list."}, status_code=400)
        files, missing = [], []
        for position, item in enumerate(given, 1):
            if attached.path_of(str(item)):
                files.append(str(item))
            else:
                missing.append(position)
        # Older clients allow best-effort attachment resolution. The app requires every file
        # the owner sees in the composer, including when replaying a previously uploaded file.
        if missing and body.get("require_attachments") is True:
            positions = ", ".join(map(str, missing[:attached.MAX_PER_TASK]))
            return JSONResponse({"error": f"Missing attachments ({positions}). Remove or replace them before sending.",
                                 "missing_attachments": missing[:attached.MAX_PER_TASK]}, status_code=409)
        if not message and not files:
            return JSONResponse({"error": "message is required"}, status_code=400)
        if len(files) > attached.MAX_PER_TASK:
            return JSONResponse({"error": f"At most {attached.MAX_PER_TASK} files to a message."}, status_code=400)
        # The old remote flag chooses Claude for one task. Choosing a provider does not confirm sending data.
        one_off_model = ""
        from ..models import remote
        retry = None
        if "retry_target" in body:
            from ..models import profiles
            if (body.get("confirm_remote") is not True or body.get("remote") or body.get("files_only")
                    or body.get("conversation") or given or daemon.tasks.model_destination()):
                return JSONResponse({"error": "Review this one-time remote request first."}, status_code=409)
            try:
                retry = profiles.retry_target(svc.config, body["retry_target"])
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=409)
            one_off_model = retry["model"]
        elif body.get("remote") and (getattr(svc, "remote", None) or {}).get("provider") != remote.PROVIDER:
            if not remote.key():
                return JSONResponse({"error": "No Anthropic key is kept.", "needs_key": True}, status_code=409)
            one_off_model = remote.MODELS[remote.claude_model(svc.config)]
        elif not svc.config.get("models.chat") and not getattr(svc, "remote", None):
            return JSONResponse({"error": "No model is set up yet."}, status_code=409)
        conversation = str(body.get("conversation") or "")
        if not conversation.startswith("app:"):
            conversation = "app:" + secrets.token_hex(6)
        # A normal follow-up must never join a one-off cloud task without its own disclosure.
        active = daemon.tasks._steerable(conversation) if hasattr(daemon.tasks, "_steerable") else None
        from .tasks import follow_up_error
        if reason := follow_up_error(svc, active):
            return JSONResponse({"error": reason}, status_code=409)
        files_only = body.get("files_only", False)
        if not isinstance(files_only, bool):
            return JSONResponse({"error": "Invalid file mode."}, status_code=400)
        if files_only:
            if body.get("remote") or daemon.tasks.model_destination() or getattr(svc.llm, "remote", False):
                return JSONResponse({"error": "Files only requires a local model. Switch models first."}, status_code=409)
            if svc.files is None:
                return JSONResponse({"error": "File search is unavailable. Check Files & Search."}, status_code=409)
            if active is not None and not active.files_only:
                return JSONResponse({"error": "Start a new task for Files only, or wait for this one to finish."}, status_code=409)
        depth = body.get("depth", "auto")
        if depth not in ("auto", "quick", "thorough"):
            return JSONResponse({"error": "Unknown task depth."}, status_code=400)
        if not retry:  # retry_target already binds the review to its exact saved profile
            from .tasks import remote_review
            payload = ["task", body.get("conversation"), message, files, depth]
            if review := remote_review(svc, body, payload, one_off_model):
                return JSONResponse(review, status_code=409)
        speaker = getattr(daemon, "speaker", None)
        if body.get("talk") and speaker is not None:
            speaker.follow(conversation)    # said in Talk: narrated from its first line
        return JSONResponse(daemon.tasks.start(conversation, message, principal(request), attachments=files,
                                               **({"files_only": True} if files_only else {}),
                                               **({"depth": depth} if depth != "auto" else {}),
                                               **({"retry_target": retry} if retry else {}),
                                               **({"remote": one_off_model} if one_off_model else {})))

    async def serves(base_url: str, model: str, key: str) -> str:
        """The owner's own OpenAI-compatible server has to answer, with that model, before it is used: the model's
        name as the server gives it, or ValueError saying what is wrong."""
        from ..models import remote
        try:
            async with httpx.AsyncClient(timeout=10, trust_env=False) as client:
                listed = (await client.get(f"{base_url}/models", headers={"Authorization": f"Bearer {key}"}
                                           if key else {})).json()
            served = [m.get("id") for m in listed.get("data", [])]
        except Exception:
            raise ValueError(f"No model server answered at {base_url}.") from None
        # A name the server dropped in an upgrade (bonsai2 to bonsai2.5) is taken as its successor; the
        # answer names the model used.
        if model not in served and "bonsai" in model.lower():
            model = next((name for name in [remote.successor(served, model)] if name and "bonsai" in name.lower()), model)
        if model not in served:
            raise ValueError(f"That server serves {', '.join(map(str, served)) or 'no model'}, not {model}.")
        return model

    async def remote_mode(request: Request):
        """Remote mode: the assistant's model on Anthropic's API with the owner's key (models/remote.py). GET says
        how it stands; POST {"action": "on", "key" or "key_file", "model"} turns it on, {"action": "off"} goes
        back to the model on this computer. The daemon starts again in place after either. {"action": "key",
        "key"} only keeps the key, for single tasks sent to Claude; nothing restarts. {"action": "server",
        "base_url", "model", "key"} uses the owner's own OpenAI-compatible model server instead."""
        from ..models import remote

        def state() -> dict:
            from ..models import profiles
            now = remote.active(svc.config)
            warning = remote.server_warning(now["host"], bool(now.get("hosted"))) \
                if now and now["provider"] == remote.SERVER else remote.WARNING
            return {"on": now is not None, **(now or {}), "has_key": bool(remote.key()), "warning": warning,
                    "retry_options": [] if now else profiles.retry_options(svc.config),
                    "models": [{"id": key, "name": name} for key, name in remote.MODELS.items()],
                    "local": svc.config.get("models.chat") or ""}
        if request.method == "GET":
            return JSONResponse(state())
        body = await request.json()
        from ..models import profiles
        profiles.ensure(svc.config)         # the setup in use now is kept as a profile before anything replaces it
        try:
            if body.get("action") == "key":
                # Only kept, for a task sent to Claude now and then; remote mode stays as it is.
                if body.get("key"):
                    remote.keep_key(str(body["key"]))
                else:
                    remote.keep_key_file(str(body.get("key_file") or ""))
                svc.audit.write("remote.key_kept", origin=principal(request))
                return JSONResponse(state())
            if body.get("action") == "on":
                if body.get("key"):
                    remote.keep_key(str(body["key"]))
                elif body.get("key_file"):
                    remote.keep_key_file(str(body["key_file"]))
                await asyncio.to_thread(remote.turn_on, svc.config, str(body.get("model") or remote.DEFAULT),
                                        lambda line: None)
            elif body.get("action") == "server":
                base_url, key = str(body.get("base_url") or "").rstrip("/"), str(body.get("key") or "")
                model = await serves(base_url, str(body.get("model") or ""), key)
                remote.use_server(svc.config, base_url, model, key)
            elif body.get("action") == "off":
                remote.turn_off(svc.config, forget=bool(body.get("forget")))
            else:
                return JSONResponse({"error": "action must be on, off, key or server"}, status_code=400)
        except (ValueError, RuntimeError) as exc:
            return JSONResponse({**state(), "error": str(exc)}, status_code=400)
        svc.audit.write("remote.changed", on=state()["on"], model=state().get("model", ""), origin=principal(request))
        restart = getattr(daemon, "restart_soon", None)
        if restart is not None:
            restart()
        return JSONResponse({**state(), "restarting": restart is not None})

    async def model_profiles(request: Request):
        """Saved model profiles (models/profiles.py). GET lists them, the active one marked; POST {"action": "add",
        "kind": "server" or "claude", "model", "base_url", "key", "name"} saves one, {"action": "switch", "id"}
        uses one (a server has to answer with its model first; the daemon starts again in place), {"action":
        "remove", "id"} deletes one that is not in use. Keys are never sent back."""
        from ..models import profiles, remote

        def listing() -> dict:
            return {"profiles": profiles.ensure(svc.config), "active": svc.config.get("models.active_profile") or ""}
        if request.method == "GET":
            return JSONResponse(listing())
        body = await request.json()
        action = body.get("action")
        try:
            if action == "add":
                kind = str(body.get("kind") or "")
                if kind not in ("server", "claude", "openai"):
                    raise ValueError("Add a model server, OpenAI or Claude; a model on this computer is chosen "
                                     "from the menu.")
                profile = profiles.add(svc.config, kind, str(body.get("model") or ""), str(body.get("base_url") or ""),
                                       str(body.get("key") or ""), str(body.get("name") or ""))
                svc.audit.write("profile.added", kind=kind, model=profile["model"], origin=principal(request))
                return JSONResponse({**listing(), "added": profile["id"]})
            if action == "remove":
                profiles.remove(svc.config, str(body.get("id") or ""))
                svc.audit.write("profile.removed", origin=principal(request))
                return JSONResponse(listing())
            if action != "switch":
                return JSONResponse({**listing(), "error": "action must be add, switch or remove"}, status_code=400)
            profile = profiles.find(svc.config, str(body.get("id") or ""))
            if profile["kind"] == "server":
                await serves(profile["base_url"], profile["model"], profiles.profile_key(profile["id"]))
            elif profile["kind"] == "claude" and not remote.key():
                raise ValueError("No Anthropic key is kept yet.")
            await asyncio.to_thread(profiles.switch, svc.config, profile["id"])
        except (ValueError, RuntimeError) as exc:
            return JSONResponse({**listing(), "error": str(exc)}, status_code=400)
        svc.audit.write("profile.switched", kind=profile["kind"], model=profile["model"], origin=principal(request))
        restart = getattr(daemon, "restart_soon", None)
        if restart is not None:
            restart()
        return JSONResponse({**listing(), "restarting": restart is not None})

    async def check(request: Request):
        """`coderunner check`: the core tasks run on this install and checked (server/check.py)."""
        job = getattr(daemon, "check", None)
        if job is None:
            return JSONResponse({"error": "the check is not available here"}, status_code=503)
        if request.method == "GET":
            return JSONResponse(job.public())
        body = await request.json()
        if body.get("action") == "stop":
            job.stop()
            return JSONResponse(job.public())
        names = [str(n) for n in body.get("names") or []] if isinstance(body.get("names"), list) else []
        suite = str(body.get("suite") or ("real" if body.get("real") else "check"))
        try:
            minutes = max(0, int(body.get("minutes") or 0))
        except (TypeError, ValueError):
            return JSONResponse({"error": "minutes must be a whole number"}, status_code=400)
        problem = job.start(names or None, long=bool(body.get("long")), suite=suite, minutes=minutes)
        if problem:
            return JSONResponse({**job.public(), "error": problem}, status_code=409)
        svc.audit.write("check.started", origin=principal(request), names=names, long=bool(body.get("long")))
        return JSONResponse(job.public())

    async def upload(request: Request):
        """A file the owner attaches to a task: the body is the file, X-File-Name its name (URL-encoded). It is kept where the
        file tools and the sandbox can reach it (files/attached.py), and named in a task by the id returned."""
        from ..files import attached
        try:
            name = urllib.parse.unquote(request.headers.get("x-file-name") or "") or request.query_params.get("name") or ""
            kept = await attached.save(request.stream(), name, attached.limit_bytes(svc.config))
        except attached.TooLarge as exc:
            return JSONResponse({"error": f"That file is {exc}."}, status_code=413)
        except ValueError as exc:
            return JSONResponse({"error": f"That file was not kept: {exc}."}, status_code=400)
        svc.audit.write("files.attached", name=kept["name"], kind=kept["kind"], size=kept["size"],
                        origin=principal(request))
        return JSONResponse(kept)

    async def outputs(request: Request):
        """The same top-level files the output route serves, newest first. No uploads or links."""
        from ..files import attached

        def recent():
            rows = []
            for name, modified in sorted(attached.outputs_now().items(), key=lambda item: -item[1]):
                try:
                    path = attached.output_path(name)
                    if path is not None:
                        rows.append({"name": name, "size": path.stat().st_size, "modified": modified})
                except OSError:
                    continue  # a task moved the file while the list was being read
            return rows

        return JSONResponse(await asyncio.to_thread(recent), headers={"Cache-Control": "no-store"})

    preview_slot = asyncio.Semaphore(1)

    async def preview_page(path, params):
        from ..files import attached
        from ..files.extract import Media
        number = params["page"]
        thumbnail = params.get("thumbnail") == "1"
        if path.suffix.lower() != ".pdf" or not re.fullmatch(r"[1-9][0-9]{0,5}", number):
            return JSONResponse({"error": "Invalid page"}, status_code=400)
        try:
            async with preview_slot:
                data = await asyncio.to_thread(attached.preview_bytes, path, (8 if thumbnail else 32) << 20)
                png, pages = await Media().preview_page(data, int(number), thumbnail=thumbnail)
        except (ValueError, RuntimeError, OSError):
            return JSONResponse({"error": "No page preview available"}, status_code=422)
        return Response(png, media_type="image/png", headers={"Cache-Control": "no-store",
                        "X-Content-Type-Options": "nosniff", "X-Page-Count": str(pages)})

    async def output_file(request: Request):
        """A file a task's code wrote to the sandbox's outputs folder, for the app to show under its answer: the
        same rule as an attached file (pictures, video, sound and PDFs in place, anything else as a download)."""
        from ..files import attached
        path = attached.output_path(request.path_params["name"])
        if path is None:
            return JSONResponse({"error": "no such file"}, status_code=404)
        if "page" in request.query_params:
            return await preview_page(path, request.query_params)
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        headers = {"Cache-Control": "private, no-cache", "X-Content-Type-Options": "nosniff",
                   "Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'"}
        if attached.INLINE.fullmatch(mime):
            return FileResponse(path, media_type=mime, headers=headers, content_disposition_type="inline", filename=path.name)
        return FileResponse(path, media_type="application/octet-stream", headers=headers, filename=path.name)

    async def uploaded(request: Request):
        """An attached file, for the app to show: pictures, video, sound and PDFs in place, anything else only
        as a download (an attached HTML page must never run as the daemon's own)."""
        from ..files import attached
        info, path = attached.describe(request.path_params["id"]), attached.path_of(request.path_params["id"])
        if info is None:
            return JSONResponse({"error": "no such file"}, status_code=404)
        if "page" in request.query_params:
            return await preview_page(path, request.query_params)
        headers = {"Cache-Control": "private, max-age=86400", "X-Content-Type-Options": "nosniff",
                   "Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'"}
        if info["inline"]:
            return FileResponse(path, media_type=info["mime"], headers=headers, content_disposition_type="inline",
                                filename=info["name"])
        return FileResponse(path, media_type="application/octet-stream", headers=headers, filename=info["name"])

    async def cancel_task(request: Request):
        return JSONResponse({"cancelled": daemon.tasks.cancel(request.path_params["id"])})

    async def shot(request: Request):
        """A picture of a page from a task's thread (tasks.py), by the name its event carries."""
        from .tasks import shots_dir
        name = request.path_params["name"]
        path = shots_dir() / name
        if not re.fullmatch(r"[0-9a-f]{12}-i?\d{1,2}\.jpg", name) or not path.is_file():
            return JSONResponse({"error": "no such picture"}, status_code=404)
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    async def conversations(request: Request):
        return JSONResponse(daemon.tasks.conversations())

    async def tray(request: Request):
        """What the desktop app's menu bar icon and its popover show (Tasks.tray)."""
        return JSONResponse(daemon.tasks.tray())

    async def conversation(request: Request):
        name = request.path_params["conversation"]
        if request.method == "DELETE":
            ok = daemon.tasks.delete_conversation(name)
            return JSONResponse({"ok": ok}, status_code=200 if ok else 409)
        if request.method == "PATCH":
            body = await request.json()
            ok = daemon.tasks.rename_conversation(name, str(body.get("title") or ""))
            return JSONResponse({"ok": ok}, status_code=200 if ok else 400)
        return JSONResponse({"conversation": name, "tasks": daemon.tasks.tasks(name),
                             "events": daemon.bus.since(0, conversation=name)})

    async def conversation_trace(request: Request):
        """A thread's trace, scrubbed, as a file to save and send to the developers (server/trace.py): Markdown,
        ?format=json, or ?format=zip with both. The app offers it in developer mode."""
        from . import trace
        name = request.path_params["conversation"]
        kind = request.query_params.get("format", "md")
        if kind not in ("md", "json", "zip"):
            return JSONResponse({"error": "format is md, json or zip"}, status_code=400)
        now = time.time()
        found = await asyncio.to_thread(trace.build, svc, svc.store, name, now)
        if found is None:
            return JSONResponse({"error": "no such thread"}, status_code=404)
        file = trace.filename(found, kind, now)
        headers = {"Content-Disposition": f'attachment; filename="{file}"', "Cache-Control": "no-store",
                   "X-Content-Type-Options": "nosniff"}
        if kind == "zip":
            return Response(trace.to_zip(found), media_type="application/zip", headers=headers)
        body, media = (trace.to_json(found), "application/json") if kind == "json" else \
            (trace.to_markdown(found), "text/markdown; charset=utf-8")
        return Response(body.encode(), media_type=media, headers=headers)

    async def events(request: Request):
        """Server-sent events: what every task does, as it happens (after `since`, so a reconnect misses none)."""
        try:
            since = int(request.query_params.get("since") or request.headers.get("last-event-id") or 0)
        except ValueError:
            since = 0
        if since < 0:                       # only what happens from now on
            since = daemon.bus.latest()
        queue = daemon.bus.subscribe()

        async def stream():
            try:
                last = since
                for event in daemon.bus.since(since):
                    last = event["seq"]
                    yield f"id: {event['seq']}\ndata: {json.dumps(event, default=str)}\n\n"
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), 15)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    if event.get("live"):
                        yield f"data: {json.dumps(event, default=str)}\n\n"
                        continue
                    if event["seq"] <= last:
                        continue
                    last = event["seq"]
                    yield f"id: {event['seq']}\ndata: {json.dumps(event, default=str)}\n\n"
            finally:
                daemon.bus.unsubscribe(queue)
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    async def focus(request: Request):
        """The task the owner has open in the app: its window comes to the front of the assistant's computer,
        and it goes first when tasks take turns at the model."""
        body = await request.json()
        conversation = str(body.get("conversation") or "")
        if getattr(svc, "turns", None) is not None:
            svc.turns.focus = conversation
        info: dict = {"shown": False}
        browser = getattr(svc, "browser", None)
        if conversation and browser is not None:
            import inspect
            if inspect.iscoroutinefunction(getattr(browser, "focus_info", None)):
                info = await browser.focus_info(conversation)
            elif hasattr(browser, "focus"):
                info = {"shown": bool(await browser.focus(conversation))}
        return JSONResponse({"conversation": conversation, **info})

    async def control(request: Request):
        """The owner took the screen in the app ("Take control") or handed it back ("Watching", "I'm done"). While
        they have it, the tasks' browser steps wait for them, so nothing clicks under their hands."""
        browser = getattr(svc, "browser", None)
        if request.method == "POST":
            body = {}
            with contextlib.suppress(Exception):
                body = await request.json()
            on = bool(body.get("on"))
            if on:                      # only with a screen to take: otherwise the tasks would wait on nothing
                screen = {}
                with contextlib.suppress(Exception):
                    screen = await svc.sandbox.desktop(start=False)
                on = bool(screen.get("available"))
            if browser is not None and hasattr(browser, "set_owner_control"):
                browser.set_owner_control(on, origin=principal(request))
        return JSONResponse({"on": bool(getattr(browser, "owner_control", False))})

    async def computer(request: Request):
        """The sandbox's screen for the app; POST brings it up. The password opens the screen through
        /api/computer/screen. Nothing here asks the owner to start or set anything up: while the screen is not
        there, the keeper (sandbox/keeper.py) gets the computer ready by itself and the app says only how that
        stands, in its own words: never the sandbox's error, a command to type, or a button."""
        if svc.config.get("sandbox.driver") == "none":
            return JSONResponse({"available": False, "running": False, "state": "disabled",
                                 "message": "The sandbox is turned off. You can still use chat and shared files.",
                                 "mode": svc.browser.mode, "browser_running": svc.browser.running()})
        keeper = getattr(svc, "computer", None)
        info = None
        with contextlib.suppress(Exception):
            info = await asyncio.wait_for(svc.sandbox.desktop(start=request.method == "POST"), 20)
        if info and info.get("available") and (info.get("running") or request.method == "GET"):
            if keeper is not None:
                keeper.saw_ready()
                if info.get("chrome") is False and info.get("running"):
                    keeper.screen_without_browser()
            shown = {**info, "state": "ready", "message": ""}
            shown.pop("error", None)
        else:
            if keeper is not None:
                keeper.kick(desktop=True)
                told = keeper.public()
            else:
                told = {"state": "absent", "message": "This install has no computer for the assistant."}
            if told["state"] == "ready":         # it was a moment ago; the next look finds out more
                told = {"state": "working", "message": "Getting the computer ready…"}
            shown = {"available": False, "running": False, **told}
        shown["mode"] = svc.browser.mode
        shown["browser_running"] = svc.browser.running()
        note = keeper.public_note() if keeper is not None and hasattr(keeper, "public_note") else None
        if isinstance(note, dict):          # "Tidied the assistant's computer": the app says it once
            shown["note"] = note
        return JSONResponse(shown)

    async def computer_screen(websocket: WebSocket):
        """The VM's VNC server, relayed as a binary websocket for the app's viewer (noVNC). A VM reached on a port
        published to loopback (Docker, a VM on a host-only network) sends its screen through its own server's
        websocket: this machine's port 5900 is not the VM's, and on a Linux PC sharing its desktop it was the
        owner's real screen, unprotected."""
        from urllib.parse import urlsplit

        from websockets.asyncio.client import connect

        from ..sandbox.client import on_loopback
        offered = websocket.scope.get("subprotocols") or []
        await websocket.accept(subprotocol="binary" if "binary" in offered else None)
        sandbox = svc.sandbox
        try:
            info = await sandbox.desktop(start=True)
            if on_loopback(sandbox.base_url):
                remote = await connect(sandbox.screen_url(), additional_headers={"Authorization": f"Bearer {sandbox.token}"},
                                       max_size=None, open_timeout=10, ping_interval=None, proxy=None)

                async def send(data: bytes) -> None:
                    await remote.send(data)

                async def chunks():
                    async for data in remote:
                        yield data if isinstance(data, bytes) else data.encode()

                async def close() -> None:
                    await remote.close()
            else:
                host = urlsplit(sandbox.base_url).hostname
                if not host:
                    raise ConnectionError("the sandbox has no address")
                reader, writer = await asyncio.wait_for(asyncio.open_connection(host, int(info.get("port") or 5900)), 10)

                async def send(data: bytes) -> None:
                    writer.write(data)
                    await writer.drain()

                async def chunks():
                    while chunk := await reader.read(65536):
                        yield chunk

                async def close() -> None:
                    writer.close()
        except Exception:
            keeper = getattr(svc, "computer", None)
            if keeper is not None:
                keeper.kick(desktop=True)
            await websocket.close(code=1011, reason="The computer's screen is not ready.")
            return
        svc.audit.write("computer.screen_opened", by=websocket.scope.get("state", {}).get("principal", "?"))

        async def upstream():
            try:
                while True:
                    message = await websocket.receive()
                    if message["type"] == "websocket.disconnect":
                        return
                    await send(message.get("bytes") or (message.get("text") or "").encode())
            except Exception:             # the app or the VM's side went away
                return

        async def downstream():
            try:
                async for chunk in chunks():
                    await websocket.send_bytes(chunk)
            except Exception:
                return

        tasks = [asyncio.create_task(upstream()), asyncio.create_task(downstream())]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in tasks:
            task.cancel()
        with contextlib.suppress(Exception):
            await close()
        with contextlib.suppress(Exception):
            await websocket.close()

    async def computer_terminal(websocket: WebSocket):
        """The owner's terminal on the VM (its /v1/terminal PTY), relayed for the app's Terminal tab: bytes both
        ways, and the app's resize messages as text. Each key the owner sends is marked (svc.terminal), so the
        assistant's next command waits while they type."""
        from websockets.asyncio.client import connect
        await websocket.accept()
        sandbox = svc.sandbox
        try:
            if sandbox is None or not hasattr(sandbox, "terminal_url"):
                raise ConnectionError("no sandbox")
            upstream = await connect(sandbox.terminal_url(),
                                     additional_headers={"Authorization": f"Bearer {sandbox.token}"},
                                     max_size=None, open_timeout=10, ping_interval=None, proxy=None)
        except Exception:
            keeper = getattr(svc, "computer", None)
            if keeper is not None:
                keeper.kick(desktop=True)
            await websocket.close(code=1011, reason="The computer is not ready.")
            return
        svc.audit.write("computer.terminal_opened", by=websocket.scope.get("state", {}).get("principal", "?"))
        typing = getattr(svc, "terminal", None)

        async def up():
            try:
                while True:
                    message = await websocket.receive()
                    if message["type"] == "websocket.disconnect":
                        return
                    if message.get("bytes") is not None:
                        if typing is not None:
                            typing.typed()
                        await upstream.send(message["bytes"])
                    elif message.get("text") is not None:
                        await upstream.send(message["text"])
            except (WebSocketDisconnect, ConnectionError, RuntimeError):
                return
            except Exception:              # the VM's side went away
                return

        async def down():
            try:
                async for data in upstream:
                    if isinstance(data, bytes):
                        await websocket.send_bytes(data)
                    else:
                        await websocket.send_text(data)
            except Exception:
                return

        tasks = [asyncio.create_task(up()), asyncio.create_task(down())]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in tasks:
            task.cancel()
        with contextlib.suppress(Exception):
            await upstream.close()
        with contextlib.suppress(Exception):
            await websocket.close()

    from .settings_api import settings_routes
    mcp_all, mcp_search, mcp_lifespan = mcp_apps(svc, invoke_for_client)
    app = Starlette(lifespan=mcp_lifespan, routes=[
        # Routes with ASGI endpoints rather than mounts: a mount redirects /mcp to /mcp/, which MCP clients do
        # not follow.
        Route("/mcp", mcp_all),
        Route("/mcp/", mcp_all),
        Route("/mcp/search", mcp_search),
        Route("/mcp/search/", mcp_search),
        Route("/", index, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/pair", pair, methods=["GET", "POST"]),
        Route("/api/status", status, methods=["GET"]),
        Route("/api/setup", setup, methods=["GET", "POST"]),
        Route("/api/approvals", approvals, methods=["GET"]),
        Route("/api/approvals/{id}", decide, methods=["POST"]),
        Route("/api/grants", grants, methods=["GET"]),
        Route("/api/grants/{id:int}", revoke, methods=["DELETE"]),
        Route("/api/browser/mac", mac_browser, methods=["GET"]),
        Route("/api/browser/mac/import", mac_browser_import, methods=["POST"]),
        Route("/api/browser/mac/signout", mac_browser_signout, methods=["POST"]),
        Route("/api/audit", audit, methods=["GET"]),
        Route("/api/chat", chat, methods=["POST"]),
        Route("/api/chat/{conversation}", history, methods=["GET"]),
        Route("/api/voice", voice_message, methods=["POST"]),
        Route("/api/voice/speak", voice_speak, methods=["POST"]),
        Route("/api/voice/speech/{id}", voice_speech, methods=["GET"]),
        Route("/api/voice/talk", voice_talk, methods=["POST"]),
        Route("/api/voice/turn", voice_turn, methods=["POST"]),
        Route("/api/tools", tools, methods=["GET"]),
        Route("/api/tools/{name}", call_tool, methods=["POST"]),
        Route("/api/schedules", schedules, methods=["GET", "POST"]),
        Route("/api/files", files, methods=["GET", "POST"]),
        Route("/api/files/open", open_file, methods=["POST"]),
        Route("/api/sandbox/file", sandbox_file, methods=["GET"]),
        Route("/api/schedules/{id:int}", delete_schedule, methods=["DELETE", "PATCH"]),
        Route("/api/pair", pair_start, methods=["POST"]),
        Route("/api/devices", devices, methods=["GET"]),
        Route("/api/devices/{id}", remove_device, methods=["DELETE"]),
        Route("/logout", logout, methods=["POST"]),
        Route("/app", app_page, methods=["GET"]),
        Mount("/app/", app=_AppFiles(directory=WEB_DIR / "app", html=True, check_dir=False)),
        Route("/api/tasks", start_task, methods=["POST"]),
        Route("/api/tasks/{id}/cancel", cancel_task, methods=["POST"]),
        Route("/api/shots/{name}", shot, methods=["GET"]),
        Route("/api/check", check, methods=["GET", "POST"]),
        Route("/api/profiles", model_profiles, methods=["GET", "POST"]),
        Route("/api/remote", remote_mode, methods=["GET", "POST"]),
        Route("/api/uploads", upload, methods=["POST"]),
        Route("/api/uploads/{id}", uploaded, methods=["GET"]),
        Route("/api/outputs", outputs, methods=["GET"]),
        Route("/api/outputs/{name}", output_file, methods=["GET"]),
        Route("/api/conversations", conversations, methods=["GET"]),
        Route("/api/tray", tray, methods=["GET"]),
        Route("/api/conversations/{conversation}", conversation, methods=["GET", "PATCH", "DELETE"]),
        Route("/api/conversations/{conversation}/trace", conversation_trace, methods=["GET"]),
        Route("/api/events", events, methods=["GET"]),
        Route("/api/computer", computer, methods=["GET", "POST"]),
        Route("/api/control", control, methods=["GET", "POST"]),
        Route("/api/focus", focus, methods=["POST"]),
        *settings_routes(svc, daemon),
        WebSocketRoute("/api/computer/screen", computer_screen),
        WebSocketRoute("/api/computer/terminal", computer_terminal),
    ])
    return OwnerAuth(app, svc)


def mcp_apps(svc, invoke):
    """The assistant's tools as an MCP server over Streamable HTTP (stateless: every request carries the token),
    at /mcp with every tool and /mcp/search with search, reading and memory only, for agents that run elsewhere
    (OpenClaw, LM Studio, a tool on another machine over the tailnet). Each principal is its own client for the
    taint and private-data memory."""
    import contextlib

    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    from .mcp_bridge import tool_names

    def build(name: str, selection: str) -> Server:
        server = Server(name)

        @server.list_tools()
        async def list_tools() -> list[types.Tool]:
            return [types.Tool(name=t["name"], description=t["description"], inputSchema=t["parameters"])
                    for t in tool_names(selection, svc.registry.describe())]

        @server.call_tool()
        async def call_tool(name: str, arguments: dict) -> list:
            if selection == "search" and name not in {t["name"] for t in tool_names("search", svc.registry.describe())}:
                raise ValueError(f"{name} is not offered on this endpoint")
            ctx = server.request_context
            who = "unknown"
            try:
                who = ctx.request.scope.get("state", {}).get("principal", "unknown") if ctx.request else "unknown"
            except Exception:
                pass
            result, images = await invoke(f"http:{who}:{selection}", who, name, arguments or {})
            text = result if isinstance(result, str) else json.dumps(result)
            content: list = [types.TextContent(type="text", text=text)]
            content += [types.ImageContent(type="image", data=image["data_b64"], mimeType=image["mime"])
                        for image in images]
            return content
        return server

    managers = [StreamableHTTPSessionManager(app=build("coderunner", "all"), stateless=True, json_response=True),
                StreamableHTTPSessionManager(app=build("coderunner-search", "search"), stateless=True,
                                             json_response=True)]

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with contextlib.AsyncExitStack() as stack:
            for manager in managers:
                await stack.enter_async_context(manager.run())
            yield

    class Endpoint:
        """An ASGI app (not a function, so Starlette's Route passes the connection through untouched)."""

        def __init__(self, manager):
            self.manager = manager

        async def __call__(self, scope, receive, send):
            await self.manager.handle_request(scope, receive, send)
    return Endpoint(managers[0]), Endpoint(managers[1]), lifespan


def admin_request(method: str, path: str, *, base_url: str, token: str, json_body: Any = None,
                  timeout: float = 900) -> Any:
    """Small synchronous client used by the CLI and the MCP bridge."""
    # trust_env=False: never route the admin token through a system or environment proxy.
    with httpx.Client(trust_env=False, timeout=timeout) as client:
        response = client.request(method, f"{base_url}{path}", json=json_body,
                                  headers={"Authorization": f"Bearer {token}"})
    if response.status_code == 409 and path == "/api/chat" and response.json().get("remote_review"):
        return response.json()
    if response.status_code >= 400:
        raise RuntimeError(f"{response.status_code}: {response.text[:500]}")
    return response.json()
