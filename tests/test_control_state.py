"""A click with no visible effect must not authorize subsequent batch steps."""
import unittest

from coderunner.browser.broker import _control_changed, _unchanged_control_note


class ControlStateTests(unittest.TestCase):
    def test_reports_only_independently_observed_control_states(self):
        for key in ("checked", "selected", "expanded", "pressed"):
            for value in (True, False):
                node = {"backend": 1, "role": "radio", "name": "Example", key: value}
                plan = {"hit": "element", "toggles": {key: value, "private": True}}
                note = _unchanged_control_note(node, plan, node.copy())
                self.assertIn("was " + ("" if value else "not ") + key, note)
                self.assertNotIn("private", note)
                self.assertFalse(_control_changed(node, plan, node.copy()))
                changed = {**node, key: not value}
                self.assertTrue(_control_changed(node, plan, changed))
                self.assertFalse(_unchanged_control_note(node, plan, changed))

    def test_replacement_overlay_and_stale_observations_are_not_evidence(self):
        node = dict(backend=1, role="checkbox", name="Remember", checked=True)
        plan = dict(hit="element", toggles={"checked": True})
        for patch in (dict(backend=2), dict(name="Other"), dict(role="radio"), dict(checked=None)):
            self.assertFalse(_unchanged_control_note(node, plan, {**node, **patch}))
        for patch in (dict(hit=2), dict(toggles={}), dict(toggles={"checked": False})):
            self.assertFalse(_unchanged_control_note(node, {**plan, **patch}, node.copy()))
