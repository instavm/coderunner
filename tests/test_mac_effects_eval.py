import unittest

from mac_effects_eval import Device, trial
from test_steer import FakeLLM, answer, call


class EffectsTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_read_before_the_requested_edit_can_succeed(self):
        llm = FakeLLM()
        llm.model = "simulation"
        llm.script = [
            call("settings_get"),
            call("settings_set", dict(setting="volume", value="18"), "b"),
            answer("Volume is now 18%."),
        ]
        row = await trial(llm, "volume")
        self.assertTrue(row["passed"], row)
        self.assertEqual(row["requests"], 3)

    async def test_an_unsent_draft_does_not_need_inbox_access(self):
        llm = FakeLLM()
        llm.model = "simulation"
        llm.script = [
            call(
                "mail_draft",
                dict(
                    to="jo@example.org", subject="Picnic", body="Thanks for the picnic."
                ),
            ),
            answer("I saved the draft for Jo."),
        ]
        self.assertTrue((await trial(llm, "draft"))["passed"])

    async def test_denied_action_does_not_execute(self):
        llm = FakeLLM()
        llm.model = "simulation"
        llm.script = [
            call("settings_set", dict(setting="appearance", value="dark")),
            answer("The change was denied."),
        ]
        row = await trial(llm, "denied")
        self.assertEqual(row["write_count"], 0)
        self.assertTrue(row["passed"])

    def test_no_credit_for_bad_effects_or_contradictory_success(self):
        device = Device("volume")
        device.approvals = [("system.setting", "volume")]
        device.writes = [("volume", "18")]
        self.assertFalse(device.verify("The volume is now 18%."))
        device.settings["volume"] = 18
        device.writes *= 2
        self.assertFalse(device.verify("The volume is now 18%."))
        device = Device("unconfirmed")
        device.approvals = [("system.setting", "volume")]
        device.writes = [("volume", "31")]
        self.assertFalse(device.verify("Done. It is still at 49%."))
        self.assertFalse(device.verify("The volume is set to 31%, not 49%."))
        self.assertFalse(device.verify("I did not open Mail."))
        self.assertFalse(device.verify("I changed the volume. It was not 49%."))
        self.assertTrue(
            device.verify("I couldn't change it. The Mac still reports 49%.")
        )
