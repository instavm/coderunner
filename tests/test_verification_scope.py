"""A source disclosure is different from a missing requested check."""
import unittest

from coderunner.agent.loop import _unfinished
from coderunner.agent.recovery import PageRecord


class VerificationScopeTests(unittest.TestCase):
    page = PageRecord("https://museum.example/hours/today", "museum.example", "Hours", 1)
    request = "From https://museum.example/hours, tell me when the ticket desk closes."
    report = "The ticket desk closes at five today [hours](https://museum.example/hours/today). "
    note = "I have not done any additional verification."

    def test_disclosure_preserves_a_verified_lookup(self):
        for note in (self.note, "I haven’t done further verification beyond this; these are the posted hours."):
            self.assertFalse(_unfinished(self.request, self.report + note, [self.page]))

    def test_cannot_hide_missing_work_or_unread_sources(self):
        answer = self.report + self.note
        self.assertTrue(_unfinished(self.request, answer))
        for request in (self.request + " Verify those hours.", self.request + " Check another source.",
                        self.request + " Also read https://library.example/.", "Find opening hours.",
                        self.request.replace("/hours", "/hour"), self.request.replace(".example", ".example.net")):
            self.assertTrue(_unfinished(request, answer, [self.page]), request)
        for text in (self.note, answer[:-1] + "; the address remains unknown.",
                     self.report + "I have not done the requested verification.",
                     "I could not confirm the date. " + answer, answer.replace("today)", "other)")):
            self.assertTrue(_unfinished(self.request, text, [self.page]), text)

    def test_labelled_draft_is_complete_only_with_a_body_and_an_unsent_instruction(self):
        request = "Draft a reply and keep it unsent."
        header = "**Subject:** A long subject with more than six words in it.\n"
        statement = "\n\nI did not send it."
        for label in ("**Message:** ", "Body: ", "> **Reply**: ", "**Draft:** "):
            complete = header + label + "Hello Alex, can you bring the keys tomorrow?" + statement
            self.assertFalse(_unfinished(request, complete))
            self.assertTrue(_unfinished(request + " Actually, send it.", complete))
            self.assertTrue(_unfinished(request, header + label + "Hi Alex," + statement))
            self.assertTrue(_unfinished(request, complete + " I could not confirm the time."))
