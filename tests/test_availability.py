import unittest

from coderunner.agent.availability import overlap
from coderunner.agent.output_format import check_draft


def read(text):
    return dict(role="tool", content=f'<untrusted source="file_read">\n{text}\n</untrusted>')


class AvailabilityTests(unittest.TestCase):
    def test_intersect_then_subtract_in_both_clocks(self):
        docs = [read("UTC. Free: 11:15–14:00. Blocked 12:00-12:30."),
                read("GMT-03:30 available from 08:00 to 11:00 except 09:30 to 10:00.")]
        result = overlap(docs, 2)
        self.assertIn("UTC 11:30–12:00, 12:30–13:00, 13:30–14:00", result)
        self.assertIn("UTC-03:30 08:00–08:30, 09:00–09:30, 10:00–10:30", result)
        self.assertIn(result, check_draft("Find the latest slot. Return only Start | End.", "11:30 | 12:00", 2, docs))

    def test_avoid_guessing_dates_offsets_or_intent(self):
        other = read("All times UTC. Available 09:00 to 12:00.")
        for body in ("Free 10:00-12:00", "UTC+02:00 busy 10:00-12:00", "UTC not available 10:00-12:00",
                     "UTC free 10:00-12:00 on Monday", "UTC free 10:00-12:00 but 11:00-12:00",
                     "UTC +08 free 10:00-12:00", "UTC+05:30 free 03:00-10:00", "UTC free 10:00-12:00 GMT"):
            self.assertFalse(overlap([other, read(body)], 2), body)
        self.assertFalse(overlap([other, other], 2))
        self.assertFalse(overlap([other, dict(role="user", content="UTC free 10:00-12:00")], 2))
