"""Passwords of the owner's protected files, kept so the owner is not asked for the same one again and again.

The owner types a file's password on a card in the app (agent.tools password_for, safety.policy SECRET_KINDS);
the model never sees it. A password that opened a file is held in memory for the conversation and tried first on
the next protected file of the same folder (statements usually share one): Recent, never on disk, forgotten after
an hour unused or when the conversation is deleted. With Remember ticked on the card it is kept across tasks
(KeptPasswords): on the Mac in the login Keychain, as generic passwords of the service "CodeRunner file password"
written and read through the files helper with the value on its stdin and stdout (never on a command line, which
any process can list); elsewhere in the secrets file (safety.secrets_store, mode 0600). Each kept password is
named by the path it is for: a file's own path, or a folder's path ending in "/". `coderunner secrets` lists those
names and deletes them.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import pathlib
import sys
import time
from typing import Protocol

from ..core import native
from .secrets_store import SecretStore

SERVICE = "CodeRunner file password"
RECENT_S = 3600         # a conversation's passwords are forgotten after an hour without use
RECENT_MOST = 64        # conversations held at once; the longest unused goes first
STORE_PREFIX = "file."  # names of kept file passwords in the secrets file (its NAME pattern allows no path)


def folder_account(path: pathlib.Path) -> str:
    """The name a password kept for a file's folder goes by: the folder's path, ending in "/"."""
    return str(path.parent).rstrip("/") + "/"


def file_account(path: pathlib.Path) -> str:
    return str(path)


# ---- this conversation's passwords, in memory ------------------------------------------------------------------

class Recent:
    """Passwords that opened a file in a conversation, by folder, held in memory only."""

    def __init__(self):
        self._held: dict[str, tuple[float, dict[str, str]]] = {}

    def note(self, conversation: str, path: pathlib.Path, password: str) -> None:
        if not conversation or not password:
            return
        self._tidy()
        _, folders = self._held.pop(conversation, (0.0, {}))
        folders[folder_account(path)] = password
        self._held[conversation] = (time.monotonic(), folders)
        while len(self._held) > RECENT_MOST:
            self._held.pop(next(iter(self._held)))

    def get(self, conversation: str, path: pathlib.Path) -> str:
        """The password that opened another file of this folder in this conversation, or ""."""
        self._tidy()
        return self._held.get(conversation, (0.0, {}))[1].get(folder_account(path), "")

    def forget(self, conversation: str) -> None:
        self._held.pop(conversation, None)

    def clear(self) -> None:
        self._held.clear()

    def _tidy(self) -> None:
        now = time.monotonic()
        for conversation, (used, _) in list(self._held.items()):
            if now - used > RECENT_S:
                del self._held[conversation]


RECENT = Recent()


# ---- passwords kept across tasks ---------------------------------------------------------------------------------

class Keychain(Protocol):
    """Where kept passwords live, one per account. Every method answers without raising: a Keychain that cannot
    be read is a password not kept, and the owner is asked again."""

    async def get(self, account: str) -> str | None: ...

    async def set(self, account: str, value: str) -> bool: ...

    async def delete(self, account: str) -> bool: ...

    async def accounts(self) -> list[str]: ...


class HelperKeychain:
    """The login Keychain on the Mac, through the files helper (files/helper.swift `keychain`). The helper never
    shows a dialog: an item it may not read without one reads as not kept."""

    TIMEOUT = 20

    def __init__(self, helper: str | None = None):
        self._helper = helper

    async def _path(self) -> str | None:
        if self._helper is None:
            from ..files.extract import HELPER_SOURCE
            self._helper = await native.ensure(HELPER_SOURCE, "files-helper") or ""
        return self._helper or None

    async def _run(self, *args: str, given: bytes | None = None) -> dict:
        helper = await self._path()
        if helper is None:
            return {"error": "the files helper could not be built"}
        try:
            proc = await asyncio.create_subprocess_exec(
                helper, "keychain", *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                stdin=asyncio.subprocess.DEVNULL if given is None else asyncio.subprocess.PIPE)
            out, _ = await asyncio.wait_for(proc.communicate(given), self.TIMEOUT)
            return json.loads(out or b"{}")
        except (OSError, ValueError, asyncio.TimeoutError):
            return {"error": "the Keychain could not be reached"}

    async def get(self, account: str) -> str | None:
        found = await self._run("get", account)
        return found.get("password") if isinstance(found.get("password"), str) else None

    async def set(self, account: str, value: str) -> bool:
        return bool((await self._run("set", account, given=value.encode())).get("kept"))

    async def delete(self, account: str) -> bool:
        return bool((await self._run("delete", account)).get("deleted"))

    async def accounts(self) -> list[str]:
        return [str(a) for a in (await self._run("list")).get("accounts") or []]


class StoreKeychain:
    """Off the Mac: the secrets file, each password as file.<sha12 of its account> with the account beside it (the
    file's names allow no path). Sandbox code cannot use these: a secret is sent only to the hosts the owner set
    for it, and these have none."""

    def __init__(self, store: SecretStore | None = None):
        self.store = store or SecretStore()

    @staticmethod
    def name(account: str) -> str:
        return STORE_PREFIX + hashlib.sha256(account.encode()).hexdigest()[:12]

    def _entry(self, name: str) -> dict:
        try:
            entry = json.loads(self.store.get(name) or "{}")
        except ValueError:
            return {}
        return entry if isinstance(entry, dict) else {}

    async def get(self, account: str) -> str | None:
        entry = self._entry(self.name(account))
        return entry.get("password") if entry.get("account") == account else None

    async def set(self, account: str, value: str) -> bool:
        try:
            self.store.set(self.name(account), json.dumps({"account": account, "password": value}))
        except (OSError, ValueError):
            return False
        return True

    async def delete(self, account: str) -> bool:
        return self.store.delete(self.name(account))

    async def accounts(self) -> list[str]:
        return sorted(str(self._entry(name).get("account") or name) for name in self.store.names()
                      if name.startswith(STORE_PREFIX))


class KeptPasswords:
    """The passwords the owner asked to remember, for a file or for the folder it is in."""

    def __init__(self, keychain: Keychain, where: str):
        self.keychain = keychain
        self.where = where                  # said where they are listed: "Keychain" or "secrets file"

    async def find(self, path: pathlib.Path) -> list[tuple[str, str]]:
        """(account, password) kept for this file, then for its folder."""
        found = []
        for account in (file_account(path), folder_account(path)):
            password = await self.keychain.get(account)
            if password:
                found.append((account, password))
        return found

    async def keep(self, path: pathlib.Path, password: str, folder: bool) -> bool:
        return await self.keychain.set(folder_account(path) if folder else file_account(path), password)

    async def drop(self, account: str) -> bool:
        return await self.keychain.delete(account)

    async def labels(self) -> list[str]:
        return await self.keychain.accounts()


def default(store: SecretStore | None = None) -> KeptPasswords:
    """The Keychain on a Mac where the files helper builds; the secrets file anywhere else."""
    from ..files.extract import HELPER_SOURCE
    if sys.platform == "darwin" and native.can_build(HELPER_SOURCE, "files-helper"):
        return KeptPasswords(HelperKeychain(), "Keychain")
    return KeptPasswords(StoreKeychain(store), "secrets file")
