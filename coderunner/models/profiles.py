"""Saved model profiles: the model setups the owner keeps (a model on this computer, Claude on Anthropic's API, or
a model server of their own, each server with its own key) and switches between without entering them again.

A profile is kept in `models.profiles` and applied through the settings the rest of CodeRunner reads
(`models.chat`, `models.remote` and the server key, see remote.py), so switching never changes how a model runs.
Switching to one profile never touches another's settings or key: before profiles, one slot held Claude or the
server, and pointing it elsewhere lost the server's address, model and key.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import secrets
from typing import Any
from urllib.parse import urlsplit

from ..core import paths
from . import remote

KINDS = ("local", "claude", "server")
OPENAI = "https://api.openai.com/v1"     # "openai" is added as a hosted server at this address


def keys_dir() -> pathlib.Path:
    return paths.assistant_dir() / "server-keys"


def _key_path(profile_id: str) -> pathlib.Path:
    return keys_dir() / re.sub(r"[^a-z0-9-]", "", profile_id)


def _write_key(profile_id: str, key: str) -> None:
    path = _key_path(profile_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(key.strip() + "\n")
    os.replace(tmp, path)


def profile_key(profile_id: str) -> str:
    try:
        return _key_path(profile_id).read_text().strip()
    except OSError:
        return ""


def _label(kind: str, model: str, base_url: str = "") -> str:
    if kind == "server" and remote.hosted(base_url):
        return f"{model} · OpenAI"
    if kind == "server":
        return f"{model} · {urlsplit(base_url).hostname or 'server'}"
    if kind == "claude":
        return remote.MODELS.get(model, model)
    return model.removeprefix("coderunner-")


def _same(a: dict, b: dict) -> bool:
    return (a.get("kind"), a.get("model"), (a.get("base_url") or "").rstrip("/")) == \
        (b.get("kind"), b.get("model"), (b.get("base_url") or "").rstrip("/"))


def current(config) -> dict | None:
    """The setup in use now, as a profile (no id or name): Claude or the owner's server while remote mode is on,
    else the model on this computer. None when nothing is set up."""
    now = remote.active(config)
    if now and now["provider"] == remote.SERVER:
        return {"kind": "server", "model": now["model"], "base_url": now["base_url"],
                **({"hosted": True} if now.get("hosted") else {})}
    chosen = config.get("models.remote") or {}
    if chosen.get("provider") == remote.PROVIDER:
        return {"kind": "claude", "model": chosen.get("model") or remote.DEFAULT}
    # The model set up, not a smaller one a 16 GB Mac runs in its place while memory is short (Config.run).
    if config.saved("models.chat"):
        return {"kind": "local", "model": config.saved("models.chat")}
    return None


def listed(config) -> list[dict]:
    return [dict(p) for p in (config.get("models.profiles") or []) if isinstance(p, dict) and p.get("id")]


def _store(config, profiles: list[dict], active_id: str | None) -> None:
    config.set("models.profiles", profiles)
    config.set("models.active_profile", active_id or "")
    config.save()


def ensure(config) -> list[dict]:
    """The saved profiles, with the setup in use now kept as one if it is not saved yet (the first time: what was
    set up before profiles, its server key included), and the active one marked."""
    profiles = listed(config)
    added = False
    if not profiles and config.saved("models.chat") and current(config) and current(config)["kind"] != "local":
        # The local model stays a choice beside the remote one that is on (it was kept while remote mode ran).
        profiles.append(_new("local", config.saved("models.chat")))
        added = True
    now = current(config)
    match = next((p for p in profiles if now and _same(p, now)), None)
    if now and match is None:
        match = _new(now["kind"], now["model"], now.get("base_url", ""), hosted=bool(now.get("hosted")))
        if now["kind"] == "server" and remote.server_key():
            _write_key(match["id"], remote.server_key())
        profiles.append(match)
        added = True
    active_id = match["id"] if match else ""
    if added or config.get("models.active_profile") != active_id:
        _store(config, profiles, active_id)
    return [{**p, "active": p["id"] == active_id, "has_key": p["kind"] == "server" and bool(profile_key(p["id"]))}
            for p in profiles]


def _new(kind: str, model: str, base_url: str = "", name: str = "", hosted: bool = False) -> dict:
    profile: dict[str, Any] = {"id": secrets.token_hex(4), "kind": kind, "model": model,
                               "name": name.strip() or _label(kind, model, base_url)}
    if kind == "server":
        profile["base_url"] = base_url.strip().rstrip("/")
        if remote.hosted(profile["base_url"], hosted):
            profile["hosted"] = True
    return profile


def add(config, kind: str, model: str, base_url: str = "", key: str = "", name: str = "") -> dict:
    """A new saved profile (not switched to). A server's key is kept in a file of its own. kind "openai" is OpenAI's
    API: a hosted server at OPENAI with the owner's OpenAI key."""
    if kind == "openai":
        if not (key or "").strip():
            raise ValueError("Give your OpenAI API key.")
        kind, base_url = "server", OPENAI
    if kind not in KINDS:
        raise ValueError(f"A profile is one of {', '.join(KINDS)}.")
    if not (model or "").strip():
        raise ValueError("Give the model's name.")
    if kind == "server":
        parts = urlsplit((base_url or "").strip())
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("Give the server's address, such as http://100.64.0.5:8080/v1.")
    if kind == "claude" and model not in remote.MODELS:
        raise ValueError(f"Choose one of {', '.join(remote.MODELS)}.")
    ensure(config)
    profiles = listed(config)
    profile = _new(kind, model.strip(), base_url, name)
    if any(_same(p, profile) for p in profiles):
        raise ValueError("That setup is saved already.")
    if kind == "server" and key.strip():
        _write_key(profile["id"], key)
    profiles.append(profile)
    _store(config, profiles, config.get("models.active_profile"))
    return profile


def remove(config, profile_id: str) -> None:
    profiles = listed(config)
    if config.get("models.active_profile") == profile_id:
        raise ValueError("Switch to another profile before removing this one.")
    if not any(p["id"] == profile_id for p in profiles):
        raise ValueError("No such profile.")
    _store(config, [p for p in profiles if p["id"] != profile_id], config.get("models.active_profile"))
    _key_path(profile_id).unlink(missing_ok=True)


def find(config, profile_id: str) -> dict:
    found = next((p for p in listed(config) if p["id"] == profile_id), None)
    if found is None:
        raise ValueError("No such profile.")
    return found


def switch(config, profile_id: str, progress=lambda line: None) -> dict:
    """Use a saved profile. The caller checks first that a server profile's server answers with its model
    (gateway.py); this applies it. Other profiles, and their keys, are left as they are."""
    ensure(config)          # the setup in use now is saved before it is replaced
    profile = find(config, profile_id)
    if profile["kind"] == "server":
        remote.use_server(config, profile["base_url"], profile["model"], profile_key(profile_id),
                          is_hosted=bool(profile.get("hosted")))
    elif profile["kind"] == "claude":
        remote.turn_on(config, profile["model"], progress)
    else:
        config.set("models.chat", profile["model"])
        remote.turn_off(config)
    config.set("models.active_profile", profile_id)
    config.save()
    return profile

def retry_options(config) -> list[dict]:
    """One-off destinations. No live probes, keys, account names or endpoint paths in the UI or journal."""
    options = []
    rows = listed(config)
    if remote.key() and not any(p.get("kind") == "claude" for p in rows):
        rows.append({"id": "claude", "kind": "claude", "model": remote.claude_model(config)})
    for p in rows:
        if p.get("kind") == "claude" and p.get("model") in remote.MODELS and remote.key():
            host, provider = "api.anthropic.com", remote.PROVIDER
        elif p.get("kind") == "server" and p.get("base_url") and p.get("model"):
            parts = urlsplit(p["base_url"])
            if not parts.hostname or parts.hostname in {"localhost", "127.0.0.1", "::1", "host.docker.internal"}:
                continue
            if remote.hosted(p["base_url"]) and not profile_key(p["id"]):
                continue
            host, provider = parts.hostname, remote.SERVER
        else:
            continue
        # Bind confirmation to this exact saved destination even across queueing and restarts.
        stamp = repr((p["id"], provider, p["model"], p.get("base_url")))
        options.append({"id": p["id"], "model": p["model"], "host": host, "provider": provider,
                        "token": hashlib.sha256(stamp.encode()).hexdigest()})
    return options


def retry_target(config, token: str) -> dict:
    target = next((item for item in retry_options(config) if item["token"] == token), None)
    if not target:
        raise ValueError("That model setup changed. Review the destination again.")
    return target
