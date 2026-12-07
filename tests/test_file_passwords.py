"""A protected file's password typed by the owner on a card in the app, never seen by the model.

The policy's secret approvals (the typed password goes to the waiting call alone, three tries on one card, the
approval timeout, the origins that are not asked), the gateway that takes it, password_for's order (the call's own
password, the conversation's, a kept one, the card), remembering and forgetting with a stand-in Keychain and with
the secrets file, and `coderunner secrets`. The owner's real login Keychain is touched only by RealKeychainTests,
which run with CODERUNNER_TEST_KEYCHAIN=1 alone.
"""

import asyncio
import io
import json
import os
import pathlib
import shutil
import stat
import tempfile
import unittest
import uuid
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

import httpx

from coderunner import cli
from coderunner.agent import RunContext, build_registry
from coderunner.core import native
from coderunner.core.audit import AuditLog
from coderunner.core.config import Config
from coderunner.core.store import Store
from coderunner.files import FileIndex
from coderunner.files.extract import HELPER_SOURCE
from coderunner.safety import file_passwords
from coderunner.safety.file_passwords import HelperKeychain, KeptPasswords, StoreKeychain
from coderunner.safety.policy import SECRET_KINDS, Action, Policy, asks_owner_to_type, current_run
from coderunner.safety.secrets_store import NAME, SecretStore
from coderunner.sandbox import files as sandbox_files
from coderunner.server import filedata as data
from coderunner.server.gateway import admin_app
from fakes import Svc
from test_gateway import ADMIN, FakeDaemon
from test_locked_files import INVOICE, OTHER, STATEMENT, LocalSandbox, Mixin, StandInMedia

TYPED = "Typed-On-The-Card-7731"        # what the owner types: must turn up nowhere but the waiting call
FEB = "Lanternfish-statement-2026-02.pdf"


class FakeKeychain:
    """The Keychain interface, in a dict: tests never reach the owner's login Keychain."""

    def __init__(self, items=None):
        self.items = dict(items or {})
        self.calls = []

    async def get(self, account):
        self.calls.append(("get", account))
        return self.items.get(account)

    async def set(self, account, value):
        self.calls.append(("set", account))
        self.items[account] = value
        return True

    async def delete(self, account):
        self.calls.append(("delete", account))
        return self.items.pop(account, None) is not None

    async def accounts(self):
        return sorted(self.items)


def make_policy(data_=None):
    tmp = pathlib.Path(tempfile.mkdtemp())
    return Policy(Config(data_ or {}, path=tmp / "config.json"), Store(":memory:"), AuditLog(tmp / "audit.jsonl"))


def password_action(path="/Docs/Card statements/a.pdf"):
    return Action("files.password", path, f"Password for {pathlib.Path(path).name}",
                  {"name": pathlib.Path(path).name, "folder": str(pathlib.Path(path).parent)})


def everything(policy: Policy) -> str:
    """All the policy has written down: the approvals and grants tables and the audit log."""
    rows = policy.store.query("SELECT * FROM approvals") + policy.store.query("SELECT * FROM grants")
    return json.dumps(rows) + (policy.audit.path.read_text() if policy.audit.path.exists() else "")


# ---- the policy ---------------------------------------------------------------------------------------------

class SecretApprovalTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_typed_secret_goes_to_the_waiting_call_and_nowhere_else(self):
        policy = make_policy()
        self.assertIn("files.password", SECRET_KINDS)
        approval = await policy.ask_secret(password_action(), "owner")
        waiting = asyncio.ensure_future(policy.secret(approval.id))
        await asyncio.sleep(0)
        answered = policy.decide(approval.id, True, "always", "owner", secret=TYPED, remember=True)
        self.assertEqual(await waiting, (TYPED, True))
        self.assertEqual(answered.status, "pending")         # open while the call tries it
        self.assertIn(approval.id, [a.id for a in policy.pending()])
        policy.settle(approval.id, opened=True)
        self.assertEqual(policy.get(approval.id).status, "approved")
        self.assertEqual(policy.grants(), [])                # a typed secret is never a standing grant
        public = json.dumps([policy.get(approval.id).public(), answered.public()])
        self.assertNotIn(TYPED, public)
        self.assertNotIn(TYPED, everything(policy))
        self.assertEqual(policy._secrets, {})
        self.assertEqual(policy._answered_by, {})

    async def test_allowing_without_the_secret_is_refused_and_declining_ends_it(self):
        policy = make_policy()
        approval = await policy.ask_secret(password_action(), "owner")
        waiting = asyncio.ensure_future(policy.secret(approval.id))
        await asyncio.sleep(0)
        with self.assertRaises(ValueError):
            policy.decide(approval.id, True)                 # a chat's "approve", or a button without the field
        self.assertFalse(waiting.done())
        policy.decide(approval.id, False)
        self.assertIsNone(await waiting)
        self.assertEqual(policy.get(approval.id).status, "denied")
        self.assertEqual(policy.pending(), [])

    async def test_a_wrong_secret_asks_again_on_the_same_card(self):
        policy = make_policy()
        approval = await policy.ask_secret(password_action(), "owner")
        waiting = asyncio.ensure_future(policy.secret(approval.id))
        await asyncio.sleep(0)
        policy.decide(approval.id, True, secret="first-try")
        self.assertEqual(await waiting, ("first-try", False))
        with self.assertRaises(KeyError):                    # being tried: nothing to answer until it asks again
            policy.decide(approval.id, True, secret="too-soon")
        policy.again(approval.id, 1)
        self.assertEqual([a.id for a in policy.pending()], [approval.id])
        self.assertEqual(policy.get(approval.id).detail, {"name": "a.pdf", "folder": "/Docs/Card statements",
                                                         "tries": 1, "wrong": True})
        again = [json.loads(line) for line in policy.audit.path.read_text().splitlines()
                 if '"approval.again"' in line]
        self.assertEqual([(r["id"], r["tries"]) for r in again], [(approval.id, 1)])
        waiting = asyncio.ensure_future(policy.secret(approval.id))
        await asyncio.sleep(0)
        policy.decide(approval.id, True, secret="second-try")
        self.assertEqual(await waiting, ("second-try", False))
        policy.settle(approval.id, opened=False)
        self.assertEqual(policy.get(approval.id).status, "failed")
        self.assertNotIn("first-try", everything(policy))
        self.assertNotIn("second-try", everything(policy))

    async def test_nobody_there_expires_it_and_the_next_waits_briefly(self):
        policy = make_policy({"agent": {"approval_timeout": 0.05}})
        run = SimpleNamespace(unanswered=0, expired=[])
        token = current_run.set(run)
        try:        # reset here, not in a cleanup: Python 3.10 runs a cleanup in another context, where reset fails
            approval = await policy.ask_secret(password_action(), "owner")
            self.assertIsNone(await policy.secret(approval.id))
            self.assertEqual(policy.get(approval.id).status, "expired")
            self.assertEqual(run.unanswered, 1)
            self.assertEqual(run.expired[0]["what"], "Password for a.pdf")
            with mock.patch("coderunner.safety.policy.AWAY_WAIT", 0.01):
                self.assertEqual(policy._timeout(None), 0.01)
            with self.assertRaises(KeyError):
                policy.decide(approval.id, True, secret=TYPED)
        finally:
            current_run.reset(token)

    async def test_an_owner_rule_that_denies_it_means_never_asking(self):
        policy = make_policy({"policy": {"rules": [{"kind": "files.password", "decision": "deny"}]}})
        self.assertIsNone(await policy.ask_secret(password_action(), "owner"))
        self.assertEqual(policy.store.query("SELECT * FROM approvals"), [])
        allowed = make_policy({"policy": {"rules": [{"kind": "files.password", "decision": "allow"}]}})
        self.assertIsNotNone(await allowed.ask_secret(password_action(), "owner"))     # still asks

    def test_a_file_an_owner_rule_keeps_closed_is_reported_not_asked_for_in_chat(self):
        from coderunner.agent.tools import locked_line
        line = locked_line("march.pdf", False, False, refused=True)
        self.assertIn("stayed locked", line)
        self.assertIn("do not ask for its password", line)
        self.assertNotIn("pass it as password", line)

    def test_the_cli_asks_again_on_the_same_card_after_a_wrong_password(self):
        from coderunner.cli import _prompt_key
        first = {"id": "ab12", "detail": {"name": "march.pdf"}}
        again = {"id": "ab12", "detail": {"name": "march.pdf", "tries": 1, "wrong": True}}
        self.assertNotEqual(_prompt_key(first), _prompt_key(again))
        self.assertEqual(_prompt_key(again), _prompt_key(dict(again)))

    async def test_a_stopped_call_closes_its_card(self):
        policy = make_policy()
        approval = await policy.ask_secret(password_action(), "owner")
        policy.close(approval.id)
        self.assertEqual((policy.get(approval.id).status, policy.get(approval.id).decided_by), ("expired", "stopped"))
        self.assertEqual(policy.pending(), [])

    def test_only_the_apps_own_tasks_are_asked_to_type(self):
        for origin in ("owner", "admin-token", "device:1a2b3c4d"):
            self.assertTrue(asks_owner_to_type(origin), origin)
        for origin in ("telegram:42", "imessage:+1", "schedule:3", "check", "cli", "mcp:client", "followup:1", ""):
            self.assertFalse(asks_owner_to_type(origin), origin)

    async def test_a_password_card_is_not_sent_to_chat_channels(self):
        from coderunner.server.daemon import Daemon
        daemon = Daemon.__new__(Daemon)
        channel = mock.Mock(name="telegram", notify_approval=mock.AsyncMock())
        daemon.config = Config({"owner": {"desktop_notifications": False}}, path=pathlib.Path(tempfile.mkdtemp()) / "c")
        daemon.svc = SimpleNamespace(channels={"telegram": channel}, audit=mock.Mock())
        policy = make_policy()
        await daemon._announce_approval(await policy.ask_secret(password_action(), "owner"))
        channel.notify_approval.assert_not_called()
        await daemon._announce_approval(await policy.request(Action("channel.send", "x", "Send hi"), "owner"))
        channel.notify_approval.assert_called_once()


# ---- the gateway --------------------------------------------------------------------------------------------

class GatewaySecretTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_password_goes_in_the_body_and_comes_back_nowhere(self):
        svc = Svc()
        approval = await svc.policy.ask_secret(password_action(), "owner")
        waiting = asyncio.ensure_future(svc.policy.secret(approval.id))
        admin = {"Authorization": "Bearer " + ADMIN}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=admin_app(svc, FakeDaemon(svc))),
                                     base_url="http://127.0.0.1:8224") as client:
            listed = await client.get("/api/approvals", headers=admin)
            self.assertEqual([(a["kind"], a["summary"]) for a in listed.json()],
                             [("files.password", "Password for a.pdf")])
            bare = await client.post(f"/api/approvals/{approval.id}", json={"allow": True}, headers=admin)
            self.assertIn("needs the password", bare.json()["error"])
            answered = await client.post(f"/api/approvals/{approval.id}",
                                         json={"allow": True, "password": TYPED, "remember": True}, headers=admin)
            self.assertEqual(answered.status_code, 200)
            self.assertNotIn(TYPED, answered.text)
            self.assertEqual(await waiting, (TYPED, True))
            self.assertNotIn(TYPED, (await client.get("/api/approvals", headers=admin)).text)
            svc.policy.settle(approval.id, opened=True)
            self.assertEqual(svc.policy.get(approval.id).decided_by, "admin-token")
        self.assertNotIn(TYPED, everything(svc.policy))

    async def test_a_password_sent_with_an_ordinary_approval_is_dropped(self):
        svc = Svc()
        approval = await svc.policy.request(Action("channel.send", "telegram:1", "Send hi"), "owner")
        admin = {"Authorization": "Bearer " + ADMIN}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=admin_app(svc, FakeDaemon(svc))),
                                     base_url="http://127.0.0.1:8224") as client:
            answered = await client.post(f"/api/approvals/{approval.id}", json={"allow": True, "password": TYPED},
                                         headers=admin)
        self.assertEqual(answered.json()["status"], "approved")
        self.assertNotIn(TYPED, answered.text + everything(svc.policy))


# ---- password_for, through file_read and files_copy ---------------------------------------------------------

class Owner:
    """The owner at the app: answers each password card that waits with the next of `answers` (a password, or
    (password, remember), or None to decline), as POST /api/approvals/{id} does."""

    def __init__(self, policy: Policy, answers):
        self.policy, self.answers, self.asked = policy, list(answers), []
        self.task = asyncio.ensure_future(self.run())

    async def run(self):
        while True:
            for approval in self.policy.pending():
                if approval.kind not in SECRET_KINDS or not self.answers:
                    continue
                answer = self.answers[0]
                password, remember = answer if isinstance(answer, tuple) else (answer, False)
                try:
                    self.policy.decide(approval.id, password is not None, secret=password or "", remember=remember)
                except KeyError:
                    continue                    # being tried: asked again or ended in a moment
                self.answers.pop(0)
                self.asked.append(approval.id)
            await asyncio.sleep(0.005)

    def stop(self):
        self.task.cancel()


class PasswordForTests(Mixin, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp()).resolve()      # as file_read resolves it (/private/var)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        env = mock.patch.dict(os.environ, {"CODERUNNER_HOME": str(self.tmp / "crhome")})
        env.start()
        self.addCleanup(env.stop)
        copies = mock.patch.object(sandbox_files, "COPIES", str(self.tmp / "vm-owner-files"))
        copies.start()
        self.addCleanup(copies.stop)
        file_passwords.RECENT.clear()
        self.addCleanup(file_passwords.RECENT.clear)
        self.docs = self.stage()
        self.folder = self.docs / "Card statements"
        self.svc = Svc({"agent": {"approval_timeout": 5}})
        self.svc.files = FileIndex(Config({"files": {"roots": [str(self.docs)]}}, path=self.tmp / "config.json"),
                                   Store(":memory:"), AuditLog(self.tmp / "files-audit.jsonl"))
        self.media = self.svc.files.media = StandInMedia()
        self.svc.sandbox = LocalSandbox()
        self.keychain = FakeKeychain()
        self.svc.kept_passwords = KeptPasswords(self.keychain, "Keychain")
        self.registry = build_registry(self.svc)
        self.events = []
        self.ctx = self.context("app:cards")

    def context(self, conversation, origin="owner"):
        return RunContext(conversation=conversation, origin=origin, events=self.events.append)

    async def call(self, name, args, ctx=None):
        ctx = ctx or self.ctx
        ctx.emit({"type": "tool", "id": "c1", "name": name, "arguments": json.dumps(args)})
        token = current_run.set(ctx)
        try:
            result = await self.registry.invoke(name, json.dumps(args), ctx)
        finally:
            current_run.reset(token)
        return result.split("\n", 1)[1].rsplit("\n</untrusted>", 1)[0]

    def owner(self, *answers):
        owner = Owner(self.svc.policy, answers)
        self.addCleanup(owner.stop)
        return owner

    def kept_nowhere(self, *secrets):
        """Not in the task's events (what the app shows and keeps), the approvals, the grants or any audit log."""
        kept = json.dumps(self.events) + everything(self.svc.policy)
        if (self.tmp / "files-audit.jsonl").exists():
            kept += (self.tmp / "files-audit.jsonl").read_text()
        for secret in secrets:
            self.assertNotIn(secret, kept)

    def approvals(self):
        return self.svc.policy.store.query("SELECT id, status, detail FROM approvals ORDER BY created")

    async def test_without_a_password_the_owner_types_it_on_a_card_and_the_model_never_sees_it(self):
        owner = self.owner(data.PASSWORD)
        result = await self.call("file_read", {"path": str(self.folder / STATEMENT.name)})
        self.assertIn(f"text of {STATEMENT.name}", result)
        self.assertNotIn(data.PASSWORD, result)
        self.assertEqual(self.media.passwords, ["", data.PASSWORD])
        self.assertEqual(len(owner.asked), 1)
        [row] = self.approvals()
        self.assertEqual(row["status"], "approved")
        self.assertEqual(json.loads(row["detail"]), {"name": STATEMENT.name, "folder": str(self.folder)})
        self.kept_nowhere(data.PASSWORD)
        self.assertEqual(self.keychain.items, {})            # not kept: Remember was not ticked

    async def test_the_order_is_the_calls_password_this_conversations_a_kept_one_then_the_card(self):
        # The call's own password, the owner's words in the request: the only one tried, as before.
        wrong = await self.call("file_read", {"path": str(self.folder / STATEMENT.name),
                                              "password": data.OTHER_PASSWORD})
        self.assertIn(f"The password given does not open {STATEMENT.name}. Tell the owner", wrong)
        self.assertEqual(self.approvals(), [])
        right = await self.call("file_read", {"path": str(self.folder / STATEMENT.name), "password": data.PASSWORD})
        self.assertIn("text of", right)
        # This conversation's: it opened a file of this folder, so the next one opens without a card.
        self.media.passwords.clear()
        self.assertIn(f"text of {FEB}", await self.call("file_read", {"path": str(self.folder / FEB)}))
        self.assertEqual(self.media.passwords, ["", data.PASSWORD])
        self.assertEqual(self.approvals(), [])
        # Another conversation does not have it; a password kept for the folder opens it there.
        self.keychain.items[str(self.folder) + "/"] = data.PASSWORD
        other = self.context("app:later")
        self.assertIn("text of", await self.call("file_read", {"path": str(self.folder / FEB)}, other))
        self.assertEqual(self.approvals(), [])
        # Nothing kept, nothing in the conversation: the card.
        self.keychain.items.clear()
        owner = self.owner(data.PASSWORD)
        self.assertIn("text of", await self.call("file_read", {"path": str(self.folder / FEB)},
                                                 self.context("app:third")))
        self.assertEqual(len(owner.asked), 1)

    async def test_a_wrong_password_asks_again_on_the_same_card_three_tries_in_all(self):
        owner = self.owner("nope-1", data.PASSWORD)
        self.assertIn("text of", await self.call("file_read", {"path": str(self.folder / STATEMENT.name)}))
        [row] = self.approvals()
        self.assertEqual((row["status"], json.loads(row["detail"])["tries"]), ("approved", 1))
        self.assertEqual(owner.asked, [row["id"], row["id"]])
        owner = self.owner("nope-1", "nope-2", "nope-3", data.PASSWORD)
        result = await self.call("file_read", {"path": str(self.folder / FEB)}, self.context("app:other"))
        self.assertEqual(result, f"The passwords the owner typed do not open {FEB}. Say so; do not guess.")
        self.assertEqual(self.approvals()[-1]["status"], "failed")
        self.assertEqual(len(owner.asked), 3)
        self.assertEqual(owner.answers, [data.PASSWORD])     # never asked a fourth time
        again = [line for line in self.svc.audit.path.read_text().splitlines() if '"approval.again"' in line]
        self.assertEqual(len(again), 3)                      # one on the first card, two on the second
        self.kept_nowhere("nope-1", "nope-2", "nope-3", data.PASSWORD)

    async def test_declined_or_unanswered_says_the_owner_was_asked_and_asks_once_a_folder(self):
        self.owner(None)
        declined = await self.call("file_read", {"path": str(self.folder / STATEMENT.name)})
        self.assertEqual(declined, f"{STATEMENT.name} is password-protected; the owner was asked and did not give "
                                   "one. Say so; do not guess.")
        self.assertEqual(self.approvals()[0]["status"], "denied")
        # The folder's next statement in the same task is not asked again.
        again = await self.call("file_read", {"path": str(self.folder / FEB)})
        self.assertIn("the owner was asked and did not give one", again)
        self.assertEqual(len(self.approvals()), 1)
        # Nobody at the app: the approval's timeout.
        self.svc.config.set("agent.approval_timeout", 0.05)
        later = self.context("app:away")
        self.assertIn("the owner was asked and did not give one",
                      await self.call("file_read", {"path": str(self.folder / FEB)}, later))
        self.assertEqual(self.approvals()[-1]["status"], "expired")
        self.assertEqual(later.unanswered, 1)

    async def test_chats_routines_and_the_check_are_not_asked_and_say_so_as_before(self):
        for origin in ("telegram:42", "schedule:3", "check", "cli"):
            result = await self.call("file_read", {"path": str(self.folder / STATEMENT.name)},
                                     self.context(f"x:{origin}", origin))
            self.assertTrue(result.startswith(f"{STATEMENT.name} is password-protected. Ask the owner for its "
                                              "password (do not guess)"), (origin, result))
        self.assertEqual(self.approvals(), [])
        # Someone else writing in a chat the owner shares gets no kept password either.
        self.keychain.items[str(self.folder) + "/"] = data.PASSWORD
        stranger = self.context("telegram:99", "telegram:99")
        stranger.origin_is_owner = False
        self.assertIn("Ask the owner", await self.call("file_read", {"path": str(self.folder / STATEMENT.name)},
                                                       stranger))
        self.assertIn("text of", await self.call("file_read", {"path": str(self.folder / STATEMENT.name)},
                                                 self.context("schedule:3", "schedule:3")))

    async def test_remember_keeps_it_for_the_folder_and_the_next_task_is_not_asked(self):
        self.owner((data.PASSWORD, True))
        self.assertIn("text of", await self.call("file_read", {"path": str(self.folder / STATEMENT.name)}))
        self.assertEqual(self.keychain.items, {str(self.folder) + "/": data.PASSWORD})
        file_passwords.RECENT.clear()
        self.assertIn("text of", await self.call("file_read", {"path": str(self.folder / FEB)},
                                                 self.context("app:next-week")))
        self.assertEqual(len(self.approvals()), 1)

    async def test_a_kept_password_that_stops_opening_its_file_is_dropped_and_the_owner_asked(self):
        self.keychain.items[str(self.folder / STATEMENT.name)] = "old-password"
        owner = self.owner(data.PASSWORD)
        self.assertIn("text of", await self.call("file_read", {"path": str(self.folder / STATEMENT.name)}))
        self.assertEqual(self.keychain.items, {})
        self.assertEqual(len(owner.asked), 1)

    async def test_a_folder_password_that_does_not_open_one_file_is_kept_and_that_files_own_beside_it(self):
        self.keychain.items[str(self.folder) + "/"] = data.PASSWORD
        self.owner((data.OTHER_PASSWORD, True))
        self.assertIn(f"text of {OTHER.name}", await self.call("file_read", {"path": str(self.folder / OTHER.name)}))
        self.assertEqual(self.keychain.items, {str(self.folder) + "/": data.PASSWORD,
                                               str(self.folder / OTHER.name): data.OTHER_PASSWORD})
        file_passwords.RECENT.clear()
        self.assertIn("text of", await self.call("file_read", {"path": str(self.folder / OTHER.name)},
                                                 self.context("app:again")))
        self.assertEqual(len(self.approvals()), 1)

    async def test_files_copy_asks_once_for_a_folder_and_again_only_for_a_file_that_differs(self):
        owner = self.owner(data.PASSWORD, data.OTHER_PASSWORD)
        result = await self.call("files_copy", {"paths": [str(self.folder)]})
        where = pathlib.Path(sandbox_files.copies_dir("app:cards"))
        for name in (STATEMENT.name, FEB, OTHER.name):
            self.assertIn(f"- {where}/{name} (unlocked copy)", result)
        self.assertIn(f"- {where}/{INVOICE.name}", result)
        self.assertEqual(len(owner.asked), 2)                # the statements share one; the other file has its own
        self.assertNotIn(data.PASSWORD, result)
        self.kept_nowhere(data.PASSWORD, data.OTHER_PASSWORD)

    async def test_a_stopped_task_closes_its_card(self):
        reading = asyncio.ensure_future(self.call("file_read", {"path": str(self.folder / STATEMENT.name)}))
        for _ in range(100):
            await asyncio.sleep(0.01)
            if self.approvals():
                break
        reading.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await reading
        self.assertEqual(self.approvals()[0]["status"], "expired")
        self.assertEqual(self.svc.policy.pending(), [])


# ---- the conversation's memory --------------------------------------------------------------------------------

class RecentTests(unittest.TestCase):
    def setUp(self):
        self.recent = file_passwords.Recent()

    def test_a_password_is_held_by_folder_for_its_conversation_alone(self):
        path = pathlib.Path("/Docs/Card statements/a.pdf")
        self.recent.note("app:1", path, "pw")
        self.assertEqual(self.recent.get("app:1", pathlib.Path("/Docs/Card statements/b.pdf")), "pw")
        self.assertEqual(self.recent.get("app:1", pathlib.Path("/Docs/Other/b.pdf")), "")
        self.assertEqual(self.recent.get("app:2", path), "")
        self.recent.forget("app:1")
        self.assertEqual(self.recent.get("app:1", path), "")

    def test_it_is_forgotten_after_an_hour_unused_and_only_so_many_are_held(self):
        path = pathlib.Path("/Docs/a.pdf")
        with mock.patch("coderunner.safety.file_passwords.time.monotonic", return_value=1000.0):
            self.recent.note("app:1", path, "pw")
        with mock.patch("coderunner.safety.file_passwords.time.monotonic", return_value=1000.0 + 3601):
            self.assertEqual(self.recent.get("app:1", path), "")
        for n in range(file_passwords.RECENT_MOST + 5):
            self.recent.note(f"app:{n}", path, "pw")
        self.assertEqual(len(self.recent._held), file_passwords.RECENT_MOST)
        self.assertEqual(self.recent.get("app:0", path), "")

    def test_deleting_a_conversation_forgets_its_passwords(self):
        from coderunner.server.tasks import Tasks
        file_passwords.RECENT.note("app:cards", pathlib.Path("/Docs/a.pdf"), "pw")
        self.addCleanup(file_passwords.RECENT.clear)
        svc = Svc()
        daemon = mock.Mock(svc=svc)
        tasks = Tasks.__new__(Tasks)
        tasks.daemon, tasks.store, tasks.running, tasks.waiting, tasks._emits = daemon, svc.store, {}, [], {}
        svc.store.execute("INSERT INTO tasks(id, conversation, prompt, status, created) VALUES (?, ?, ?, ?, ?)",
                          ("t1", "app:cards", "add up", "done", 0))
        self.assertTrue(tasks.delete_conversation("app:cards"))
        self.assertEqual(file_passwords.RECENT.get("app:cards", pathlib.Path("/Docs/a.pdf")), "")


# ---- kept passwords: the secrets file, the helper's Keychain, the CLI -----------------------------------------

class StoreKeychainTests(unittest.IsolatedAsyncioTestCase):
    async def test_off_the_mac_a_kept_password_is_a_named_entry_of_the_0600_secrets_file(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        store = SecretStore(tmp / "secrets.json")
        kept = KeptPasswords(StoreKeychain(store), "secrets file")
        path = pathlib.Path("/Users/someone/Documents/Card statements/a.pdf")
        self.assertTrue(await kept.keep(path, "pw-1", folder=True))
        self.assertTrue(await kept.keep(path, "pw-2", folder=False))
        self.assertEqual(await kept.find(path), [(str(path), "pw-2"), (str(path.parent) + "/", "pw-1")])
        self.assertEqual(await kept.labels(), sorted([str(path), str(path.parent) + "/"]))
        for name in store.names():
            self.assertRegex(name, r"^file\.[0-9a-f]{12}$")
            self.assertTrue(NAME.match(name))
        self.assertEqual(stat.S_IMODE((tmp / "secrets.json").stat().st_mode), 0o600)
        # Sandbox code cannot send one anywhere: no host is set for it.
        svc = Svc()
        self.assertFalse(await svc.policy.check(Action("secret.use", f"{store.names()[0]}@example.com", "use")))
        self.assertTrue(await kept.drop(str(path)))
        self.assertEqual(await kept.find(path), [(str(path.parent) + "/", "pw-1")])
        # An entry under another account's name (a hash shared by chance) is not taken for this one.
        store.set(StoreKeychain.name(str(path)), json.dumps({"account": "/elsewhere", "password": "x"}))
        self.assertEqual((await kept.find(path))[0], (str(path.parent) + "/", "pw-1"))

    def test_the_default_is_the_keychain_on_a_mac_with_the_helper_and_the_secrets_file_elsewhere(self):
        with mock.patch("sys.platform", "linux"):
            self.assertEqual(file_passwords.default(SecretStore(pathlib.Path(tempfile.mkdtemp()) / "s.json")).where,
                             "secrets file")
        with mock.patch("sys.platform", "darwin"), mock.patch.object(native, "can_build", return_value=True):
            kept = file_passwords.default()
            self.assertEqual(kept.where, "Keychain")
            self.assertIsInstance(kept.keychain, HelperKeychain)
        with mock.patch("sys.platform", "darwin"), mock.patch.object(native, "can_build", return_value=False):
            self.assertEqual(file_passwords.default(SecretStore(pathlib.Path(tempfile.mkdtemp()) / "s.json")).where,
                             "secrets file")


FAKE_HELPER = """#!/bin/sh
# Records how it was called (its arguments, and what came on stdin) and answers as files-helper keychain does.
printf '%s\\n' "$*" >> "{log}.argv"
cat >> "{log}.stdin"
case "$2" in
  get) printf '{{"password": "from-the-keychain"}}\\n' ;;
  set) printf '{{"kept": true}}\\n' ;;
  delete) printf '{{"deleted": true}}\\n' ;;
  list) printf '{{"accounts": ["/Docs/a.pdf", "/Docs/"]}}\\n' ;;
esac
"""


class HelperKeychainTests(unittest.IsolatedAsyncioTestCase):
    """The helper's contract, with a stand-in for it: the password only ever on stdin and stdout."""

    async def test_the_password_goes_on_stdin_and_comes_back_on_stdout_never_in_the_arguments(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        helper = tmp / "files-helper"
        helper.write_text(FAKE_HELPER.format(log=tmp / "calls"))
        helper.chmod(0o755)
        keychain = HelperKeychain(str(helper))
        self.assertTrue(await keychain.set("/Docs/Card statements/", TYPED))
        self.assertEqual(await keychain.get("/Docs/a.pdf"), "from-the-keychain")
        self.assertTrue(await keychain.delete("/Docs/a.pdf"))
        self.assertEqual(await keychain.accounts(), ["/Docs/a.pdf", "/Docs/"])
        argv = (tmp / "calls.argv").read_text()
        self.assertEqual(argv.splitlines(), ["keychain set /Docs/Card statements/", "keychain get /Docs/a.pdf",
                                             "keychain delete /Docs/a.pdf", "keychain list"])
        self.assertNotIn(TYPED, argv)
        self.assertEqual((tmp / "calls.stdin").read_text(), TYPED)

    async def test_a_helper_that_is_missing_or_fails_is_a_password_not_kept(self):
        self.assertIsNone(await HelperKeychain("").get("/Docs/a.pdf"))
        self.assertFalse(await HelperKeychain("/nonexistent/files-helper").set("/Docs/a.pdf", "x"))
        self.assertEqual(await HelperKeychain("/usr/bin/false").accounts(), [])

    def test_the_helper_source_has_the_keychain_commands_and_never_shows_a_dialog(self):
        source = HELPER_SOURCE.read_text()
        self.assertIn('let keychainService = "CodeRunner file password"', source)
        self.assertIn("SecKeychainSetUserInteractionAllowed(false)", source)
        self.assertIn("kSecClassGenericPassword", source)
        self.assertIn('case "keychain"', source)


@unittest.skipUnless(os.environ.get("CODERUNNER_TEST_KEYCHAIN") == "1" and native._compiler() is not None,
                     "writes to the login Keychain: set CODERUNNER_TEST_KEYCHAIN=1 to run it")
class RealKeychainTests(unittest.IsolatedAsyncioTestCase):
    async def test_keep_read_list_and_forget_one_item_in_the_login_keychain(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        with mock.patch.dict(os.environ, {"CODERUNNER_HOME": str(tmp / "crhome")}):
            helper = native.build(HELPER_SOURCE, "files-helper")
        self.assertIsNotNone(helper)
        kept = KeptPasswords(HelperKeychain(helper), "Keychain")
        path = pathlib.Path(f"/coderunner-test-{uuid.uuid4().hex[:8]}/statement.pdf")
        self.addAsyncCleanup(kept.drop, str(path))
        self.assertTrue(await kept.keep(path, TYPED, folder=False))
        self.assertTrue(await kept.keep(path, TYPED + "-2", folder=False))      # replaced, not added twice
        self.assertEqual(await kept.find(path), [(str(path), TYPED + "-2")])
        self.assertIn(str(path), await kept.labels())
        self.assertTrue(await kept.drop(str(path)))
        self.assertEqual(await kept.find(path), [])


class SecretsCommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        env = mock.patch.dict(os.environ, {"CODERUNNER_HOME": str(self.tmp / "crhome")})
        env.start()
        self.addCleanup(env.stop)
        self.keychain = FakeKeychain({"/Users/someone/Documents/Card statements/": "pw-1",
                                      "/Users/someone/Documents/odd.pdf": "pw-2"})
        patch = mock.patch.object(file_passwords, "default",
                                  lambda store=None: KeptPasswords(self.keychain, "Keychain"))
        patch.start()
        self.addCleanup(patch.stop)
        self.config = Config({}, path=self.tmp / "config.json")

    def run_cli(self, action, name=None):
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.cmd_secrets(SimpleNamespace(action=action, name=name, host=None), self.config)
        return code, out.getvalue()

    def test_kept_file_passwords_are_listed_by_path_and_forgotten_by_it(self):
        code, listed = self.run_cli("list")
        self.assertEqual(code, 0)
        self.assertIn("File passwords kept in the Keychain", listed)
        self.assertIn("  /Users/someone/Documents/Card statements/  (the folder)", listed)
        self.assertIn("  /Users/someone/Documents/odd.pdf\n", listed)
        self.assertNotIn("pw-1", listed)
        code, said = self.run_cli("delete", "/Users/someone/Documents/odd.pdf")
        self.assertEqual((code, said.strip()), (0, "Forgotten."))
        self.assertEqual(list(self.keychain.items), ["/Users/someone/Documents/Card statements/"])
        self.assertNotIn("odd.pdf", self.run_cli("list")[1])

    def test_store_entries_of_file_passwords_are_not_listed_as_network_secrets(self):
        SecretStore().set("github", "ghp-not-shown")
        SecretStore().set(StoreKeychain.name("/a.pdf"), json.dumps({"account": "/a.pdf", "password": "x"}))
        listed = self.run_cli("list")[1]
        self.assertIn('"github"', listed)
        self.assertNotIn("file.", listed)

    def test_the_chat_prompt_reads_the_password_hidden_and_sends_it_in_the_body(self):
        sent = []
        record = lambda config, method, path, body=None, **kw: sent.append((path, body))        # noqa: E731
        approval = {"id": "ab12cd34", "kind": "files.password", "summary": "Password for a.pdf",
                    "target": "/Docs/a.pdf", "risk": "medium"}
        with mock.patch.object(cli, "_admin", record), \
                mock.patch.object(cli.getpass, "getpass", return_value=TYPED), redirect_stdout(io.StringIO()) as out:
            cli._approval_prompt(self.config, approval)
        self.assertEqual(sent, [("/api/approvals/ab12cd34", {"allow": True, "password": TYPED})])
        self.assertNotIn(TYPED, out.getvalue())
        with mock.patch.object(cli, "_admin", record), \
                mock.patch.object(cli.getpass, "getpass", return_value=""), redirect_stdout(io.StringIO()):
            cli._approval_prompt(self.config, approval)
        self.assertEqual(sent[-1], ("/api/approvals/ab12cd34", {"allow": False, "password": ""}))


if __name__ == "__main__":
    unittest.main()
