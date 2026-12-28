import asyncio
import json
import os
import platform
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta

from coderunner.core.config import Config
from coderunner.connectors import ConnectorError, all_tools, check, load_connectors, redact
from coderunner.connectors import macos

HOSTILE = '"); do shell script "rm -rf ~"'


class FakeRunner:
    def __init__(self, stdout="{}", code=0, stderr="", raises=None):
        self.calls = []
        self.stdout, self.code, self.stderr, self.raises = stdout, code, stderr, raises

    async def __call__(self, argv, timeout):
        self.calls.append((list(argv), timeout))
        if self.raises:
            raise self.raises
        return self.code, self.stdout if isinstance(self.stdout, str) else json.dumps(self.stdout), self.stderr


def tools(runner):
    return {tool.name: tool for tool in all_tools(runner)}


class ArgvTests(unittest.IsolatedAsyncioTestCase):
    def assert_only_argv(self, argv, *values):
        self.assertEqual(argv[:4], ["/usr/bin/osascript", "-l", "JavaScript", "-e"])
        self.assertEqual(argv[5], "--")
        script, args = argv[4], argv[6:]
        for value in values:
            self.assertNotIn(value, script)
            self.assertIn(value, args)

    async def test_hostile_strings_reach_scripts_only_as_argv(self):
        runner = FakeRunner({"created": True})
        t = tools(runner)
        await t["calendar_create"].call({"title": HOSTILE, "start": "2026-10-12T15:00", "end": "2026-10-12T16:00",
                                         "calendar": HOSTILE + "cal", "notes": HOSTILE + "n", "location": "-x"})
        self.assert_only_argv(runner.calls[-1][0], HOSTILE, HOSTILE + "cal", HOSTILE + "n", "-x")
        await t["reminders_create"].call({"title": HOSTILE, "notes": HOSTILE + "n", "list": HOSTILE + "l"})
        self.assert_only_argv(runner.calls[-1][0], HOSTILE, HOSTILE + "n", HOSTILE + "l")
        await t["mail_draft"].call({"to": "a@example.com, b@example.com", "subject": HOSTILE, "body": HOSTILE + "b",
                                    "cc": "c@example.com"})
        argv = runner.calls[-1][0]
        self.assert_only_argv(argv, HOSTILE, HOSTILE + "b")
        self.assertEqual(argv[6:8], ["a@example.com\nb@example.com", "c@example.com"])
        for name, args in (("notes_search", {"query": HOSTILE}), ("notes_read", {"id": HOSTILE}),
                           ("contacts_find", {"query": HOSTILE}), ("reminders_list", {"list": HOSTILE}),
                           ("mail_recent", {"mailbox": HOSTILE}), ("mail_recent", {"query": HOSTILE}), ("mail_read", {"id": 42, "mailbox": HOSTILE})):
            runner.stdout = {}
            await t[name].call(args)
            self.assert_only_argv(runner.calls[-1][0], HOSTILE)

    async def test_note_body_is_escaped_html(self):
        runner = FakeRunner({"created": True})
        await tools(runner)["notes_create"].call({"title": "<b>Plan</b>", "body": "line & one\n\n<script>x</script>"})
        argv = runner.calls[-1][0]
        self.assertEqual(argv[6], "<h1>&lt;b&gt;Plan&lt;/b&gt;</h1><div>line &amp; one</div><div><br></div>"
                                  "<div>&lt;script&gt;x&lt;/script&gt;</div>")

    async def test_dates_become_epoch_milliseconds_and_ranges_are_checked(self):
        runner = FakeRunner({"events": []})
        events = tools(runner)["calendar_events"]
        await events.call({"start": "2026-10-12", "end": "2026-10-13T00:00:00Z", "max": 5000})
        argv = runner.calls[-1][0][6:]
        self.assertEqual(argv[0], str(int(datetime(2026, 10, 12).astimezone().timestamp() * 1000)))
        self.assertEqual(argv[1], str(int(datetime.fromisoformat("2026-10-13T00:00:00+00:00").timestamp() * 1000)))
        self.assertEqual(argv[2], "200")
        self.assertEqual(runner.calls[-1][1], macos.CALENDAR_TIMEOUT)
        for bad in ({"start": "tomorrow", "end": "2026-10-13"}, {"start": "2026-10-13", "end": "2026-10-12"},
                    {"start": "2026-01-01", "end": "2027-06-01"}):
            with self.assertRaises(ValueError):
                await events.call(bad)
        with self.assertRaises(ValueError):
            await events.call({})                                       # no dates and nothing to look for
        self.assertEqual(len(runner.calls), 1)
        await events.call({"query": "Dr Rao"})
        start, end, _, query = runner.calls[-1][0][6:]
        self.assertEqual(query, "Dr Rao")
        self.assertEqual(datetime.fromtimestamp(int(start) / 1000).strftime("%H:%M"), "00:00")
        self.assertAlmostEqual((int(end) - int(start)) / 86_400_000, 365, delta=0.1)
        await events.call({"query": "dentist", "start": "2026-01-01"})
        self.assertEqual(runner.calls[-1][0][6], str(int(datetime(2026, 1, 1).astimezone().timestamp() * 1000)))

    async def test_limits_and_flags(self):
        runner = FakeRunner({"messages": []})
        t = tools(runner)
        await t["mail_recent"].call({"limit": 500, "unread_only": True})
        self.assertEqual(runner.calls[-1][0][6:], ["inbox", "50", "1", ""])
        self.assertEqual(runner.calls[-1][1], macos.DEFAULT_TIMEOUT)
        await t["mail_recent"].call({})
        self.assertEqual(runner.calls[-1][0][6:], ["inbox", "20", "", ""])
        for bad in ("12; drop", -3, "abc"):
            with self.assertRaises(ValueError):
                await t["mail_read"].call({"id": bad})

    async def test_mail_draft_rejects_non_addresses(self):
        draft = tools(FakeRunner({}))["mail_draft"]
        for to in ("", "not-an-address", "Eve <eve@example.com>", "a@example.com\x00"):
            with self.assertRaises(ValueError):
                await draft.call({"to": to, "subject": "s", "body": "b"})


class SafetyTests(unittest.TestCase):
    def test_mail_is_sent_only_where_the_owner_switched_sending_on(self):
        self.assertNotIn(".send(", macos.MAIL_DRAFT)                    # a draft is still only a draft
        self.assertIn("msg.save()", macos.MAIL_DRAFT)
        senders = [tool for tool in all_tools() if tool.send]
        self.assertEqual([(t.name, t.connector, t.action) for t in senders], [("mail_send", "mail", "connector.send")])
        self.assertEqual([t.name for t in all_tools() if ".send(" in t.script], ["mail_send"])
        # Enabling Mail (to read it, to draft) does not bring sending with it.
        reading = load_connectors(Config({"connectors": {"enabled": ["mail"]}}), system="Darwin")
        self.assertNotIn("mail_send", {t.name for t in reading})
        sending = load_connectors(Config({"connectors": {"enabled": ["mail"], "send": ["mail"]}}), system="Darwin")
        self.assertIn("mail_send", {t.name for t in sending})
        alone = load_connectors(Config({"connectors": {"enabled": [], "send": ["mail"]}}), system="Darwin")
        self.assertEqual(alone, [])

    def test_the_approval_for_a_message_shows_who_it_goes_to_and_all_of_it(self):
        send = tools(None)["mail_send"]
        body = "Dear Asha,\n" + "The flat is free from 1 March. " * 40 + "\nRegards"
        args = {"to": "asha@example.com, ravi@example.org", "cc": "me@example.net", "subject": "The flat", "body": body}
        shown = send.describe(args)
        self.assertEqual(shown.splitlines()[0], "Send this email from your Mail account now")
        for part in ("asha@example.com", "ravi@example.org", "me@example.net", "Subject: The flat", body):
            self.assertIn(part, shown)
        self.assertEqual(send.target(args), "mail:asha@example.com,ravi@example.org,me@example.net")
        self.assertEqual(send.who(args), ["asha@example.com", "ravi@example.org", "me@example.net"])
        with self.assertRaises(ValueError):
            send.build({"to": "not an address", "subject": "x", "body": "y"})

    def test_only_three_reversible_settings_can_be_changed(self):
        change = tools(None)["settings_set"]
        self.assertEqual(set(macos.SETTINGS), {"appearance", "volume", "muted"})
        self.assertEqual(change.build({"setting": "Appearance", "value": "Dark"}), ["appearance", "dark"])
        self.assertEqual(change.build({"setting": "volume", "value": "30%"}), ["volume", "30"])
        self.assertEqual(change.build({"setting": "muted", "value": True}), ["muted", "true"])
        self.assertEqual(change.describe({"setting": "volume", "value": 30}), "Set this Mac's sound volume to 30%")
        self.assertEqual(change.describe({"setting": "muted", "value": "false"}), "Turn this Mac's sound back on")
        self.assertEqual((change.action, change.target({"setting": "appearance", "value": "light"})), ("system.setting", "appearance"))
        for bad in ({"setting": "firewall", "value": "off"}, {"setting": "volume", "value": "150"},
                    {"setting": "volume", "value": "loud"}, {"setting": "appearance", "value": "pink"},
                    {"setting": "filevault", "value": "false"}, {"setting": "", "value": "x"}):
            with self.assertRaises(ValueError):
                change.build(bad)
        # The script itself refuses a name it does not know, whatever reached it.
        self.assertIn("Not a setting the assistant may change", macos.SETTINGS_SET)
        for word in ("do shell script", "defaults write", "sudo", "security", "password"):
            self.assertNotIn(word, macos.SETTINGS_SET + macos.SETTINGS_GET + macos.PHONE_CALL)

    def test_a_call_is_dialled_for_the_owner_and_short_numbers_are_theirs_to_dial(self):
        call = tools(None)["phone_call"]
        self.assertEqual(call.build({"number": "+1 415 555 0142"}), ["+14155550142"])
        self.assertEqual(call.build({"number": "(212) 555-0187"}), ["2125550187"])
        self.assertEqual(call.describe({"number": "+1 415 555 0142", "name": "the plumber"}),
                         "Call +14155550142 (the plumber) from this Mac. FaceTime asks you to confirm, and you do the talking.")
        self.assertEqual((call.action, call.target({"number": "415 555 0142"}), call.who({"number": "415 555 0142"})),
                         ("phone.call", "4155550142", ["4155550142"]))
        for bad in ("112", "911", "100", "1800", "call me", "+1 415 555 0142 ext 4; rm", "tel:123456789", ""):
            with self.assertRaises(ValueError, msg=bad):
                call.build({"number": bad})
        self.assertIn("'tel:' + argv[0]", macos.PHONE_CALL)

    def test_write_and_untrusted_flags(self):
        t = tools(None)
        self.assertEqual({n for n, tool in t.items() if tool.write},
                         {"calendar_create", "reminders_create", "reminders_complete", "notes_create", "mail_draft", "mail_send", "settings_set",
                          "phone_call"})
        for name in ("mail_recent", "mail_read", "notes_search", "notes_read", "calendar_events", "contacts_find"):
            self.assertTrue(t[name].untrusted, name)
        for tool in t.values():
            self.assertTrue(set(tool.parameters["required"]) <= set(tool.parameters["properties"]))
            self.assertIn(tool.connector, macos.CONNECTORS)

    def test_describe_shows_every_written_field_in_full(self):
        t = tools(None)
        body = "Hi Sam,\n\n" + "All the details. " * 600 + "\nBest"
        summary = t["mail_draft"].describe({"to": "sam@example.com", "cc": "kim@example.com", "subject": "Plans",
                                            "body": body})
        for part in ("sam@example.com", "kim@example.com", "Plans", body, "NOT be sent"):
            self.assertIn(part, summary)
        summary = t["calendar_create"].describe({"title": "Dentist", "start": "2026-10-12T15:00",
                                                 "end": "2026-10-12T16:00", "notes": "Bring forms\nand card",
                                                 "location": "12 High St"})
        for part in ("Dentist", "2026-10-12T15:00", "2026-10-12T16:00", "Bring forms\nand card", "12 High St"):
            self.assertIn(part, summary)
        summary = t["notes_create"].describe({"title": "T", "body": "x" * 9000})
        self.assertIn("x" * 9000, summary)
        summary = t["reminders_create"].describe({"title": "Call", "due": "nonsense", "notes": "n", "list": "L"})
        for part in ("Call", "nonsense", "n", "L"):
            self.assertIn(part, summary)


class ErrorTests(unittest.IsolatedAsyncioTestCase):
    async def call(self, runner, name="calendar_events", args=None):
        return await tools(runner)[name].call(args or {"start": "2026-10-12", "end": "2026-10-13"})

    async def test_not_authorized(self):
        runner = FakeRunner("", 1, "execution error: Error: Error: Not authorized to send Apple events to Calendar."
                                   " (-1743)")
        with self.assertRaises(ConnectorError) as caught:
            await self.call(runner)
        self.assertIn("Privacy & Security → Automation", str(caught.exception))
        self.assertIn("Calendar", str(caught.exception))

    async def test_timeouts(self):
        with self.assertRaises(ConnectorError) as caught:
            await self.call(FakeRunner("", 1, "execution error: Error: Error: AppleEvent timed out. (-1712)"))
        self.assertIn("did not respond", str(caught.exception))
        with self.assertRaises(ConnectorError) as caught:
            await self.call(FakeRunner(raises=asyncio.TimeoutError()))
        self.assertIn("within 60 seconds", str(caught.exception))

    async def test_script_errors_and_bad_output(self):
        with self.assertRaises(ConnectorError) as caught:
            await self.call(FakeRunner("", 1, 'execution error: Error: Error: No calendar named "Work" (-2700)'))
        self.assertEqual(str(caught.exception), 'Calendar: No calendar named "Work"')
        with self.assertRaises(ConnectorError) as caught:
            await self.call(FakeRunner("", 1, "execution error: Error: Error: Can't get object. (-1728)"),
                            "notes_read", {"id": "x"})
        self.assertIn("Not found in Notes", str(caught.exception))
        with self.assertRaises(ConnectorError):
            await self.call(FakeRunner("not json"))
        with self.assertRaises(ConnectorError) as caught:
            await self.call(FakeRunner(raises=FileNotFoundError()))
        self.assertIn("macOS", str(caught.exception))

    async def test_real_process_timeout_kills_child(self):
        with self.assertRaises(asyncio.TimeoutError):
            await macos.run_process(["/bin/sleep", "5"], 0.2)


class ResultTests(unittest.IsolatedAsyncioTestCase):
    async def test_mail_is_redacted(self):
        runner = FakeRunner({"id": 7, "subject": "Your verification code is 482913", "sender": "x@example.com",
                             "content": "Use code 913377 or open https://example.com/reset?token=abc123 today. "
                                        "Room 1234 costs $1234."})
        result = await tools(runner)["mail_read"].call({"id": 7})
        self.assertNotIn("482913", result["subject"])
        self.assertNotIn("913377", result["content"])
        self.assertNotIn("token=abc123", result["content"])
        self.assertIn("Room 1234 costs $1234.", result["content"])
        runner.stdout = {"messages": [{"id": 1, "subject": "123456 is your sign-in code"}], "total": 1}
        result = await tools(runner)["mail_recent"].call({})
        self.assertEqual(result["messages"][0]["subject"], "[redacted code] is your sign-in code")

    async def test_contacts_are_flattened(self):
        runner = FakeRunner({"contacts": [{"name": "Sam", "organization": "", "phones": ["+1 555 0100"],
                                           "phone_labels": ["_$!<Mobile>!$_"], "emails": ["sam@example.com"],
                                           "email_labels": ["work"]}], "total": 1})
        result = await tools(runner)["contacts_find"].call({"query": "Sam"})
        self.assertEqual(result["contacts"][0]["phones"], [{"label": "Mobile", "value": "+1 555 0100"}])
        self.assertEqual(result["contacts"][0]["emails"], [{"label": "work", "value": "sam@example.com"}])

    async def test_check_runs_a_probe(self):
        runner = FakeRunner(["Home", "Work"])
        self.assertIn("2 found", await check("calendar", runner=runner))
        self.assertNotIn("Home", runner.calls[0][0][4])
        with self.assertRaises(ValueError):
            await check("photos", runner=runner)


class LoadTests(unittest.TestCase):
    def test_only_enabled_connectors_on_macos(self):
        config = Config({"connectors": {"enabled": ["calendar", "mail", "nonsense"]}})
        loaded = load_connectors(config, system="Darwin")
        self.assertEqual({t.connector for t in loaded}, {"calendar", "mail"})
        self.assertIn("mail_draft", {t.name for t in loaded})
        self.assertEqual(load_connectors(config, system="Linux"), [])
        self.assertEqual(load_connectors(Config({}), system="Darwin"), [])
        self.assertEqual(load_connectors(Config({"connectors": {"enabled": None}}), system="Darwin"), [])

    def test_runner_is_passed_through(self):
        runner = FakeRunner()
        loaded = load_connectors(Config({"connectors": {"enabled": ["notes"]}}), runner=runner, system="Darwin")
        self.assertTrue(loaded and all(t.runner is runner for t in loaded))


@unittest.skipUnless(platform.system() == "Darwin" and shutil.which("osacompile"), "needs macOS")
class ScriptSyntaxTests(unittest.TestCase):
    """Compile production scripts and exercise fixtures without contacting any apps."""

    def test_scripts_compile(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = [(t.name, t.script) for t in all_tools()] + list(macos.PROBES.items())
            scripts.append(("calendar_range", macos.CALENDAR_RANGE))
            for name, script in scripts:
                result = subprocess.run(["osacompile", "-l", "JavaScript", "-o", os.path.join(tmp, name + ".scpt"),
                                         "-e", script], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, f"{name}: {result.stderr}")

    def test_a_new_reminder_or_event_names_the_weekday_it_landed_on(self):
        fixture = """
        const made = {push: () => {}};
        function madeUpReminders() {
          return {defaultList: () => ({name: () => 'Home', reminders: made}), Reminder: () => ({id: () => 'r1'})};
        }
        function madeUpCalendar() {
          const home = {name: () => 'Home', events: made};
          return {calendars: {whose: () => () => [home]}, Event: () => ({uid: () => 'e1'})};
        }
        """

        def create(name, script, args):
            script = script.replace("Application('Reminders')", "madeUpReminders()").replace(
                "Application('Calendar')", "madeUpCalendar()") + fixture
            self.assertNotIn("Application(", script)            # never the apps of the Mac the tests run on
            return asyncio.run(macos.run_jxa(script, tools(None)[name].build(args), app="Test"))
        made = create("reminders_create", macos.REMINDERS_CREATE, {"title": "Pay the rent", "due": "2027-01-01T09:00"})
        self.assertEqual((made["due"][:16], made["weekday"]), ("2027-01-01T09:00", "Friday"))
        self.assertNotIn("due", create("reminders_create", macos.REMINDERS_CREATE, {"title": "Buy milk"}))
        made = create("calendar_create", macos.CALENDAR_CREATE,
                      {"title": "Dentist", "start": "2027-01-04T10:00", "end": "2027-01-04T11:00"})
        self.assertEqual((made["start"][:16], made["weekday"]), ("2027-01-04T10:00", "Monday"))

    def test_notes_without_a_query_are_the_last_changed_ones(self):
        fixture = """
        const rows = [['a', 'Old', 'first', 1], ['b', 'New', 'the shelf is 82 cm wide', 9], ['c', 'Middle', 'shelf', 5]];
        const some = rs => ({id: () => rs.map(r => r[0]), name: () => rs.map(r => r[1]),
          modificationDate: () => rs.map(r => new Date(2026, 0, r[3])),
          byId: id => ({plaintext: () => rows.find(r => r[0] === id)[2]}),
          whose: q => some(rs.filter(r => r[2].includes(q._or[1].plaintext._contains)))});
        function madeUpNotes() { return {notes: some(rows)}; }
        """
        script = macos.NOTES_SEARCH.replace("Application('Notes')", "madeUpNotes()") + fixture
        self.assertNotIn("Application(", script)                # never the Notes app of the Mac the tests run on

        def find(args):
            argv = tools(None)["notes_search"].build(args)
            return asyncio.run(macos.run_jxa(script, argv, app="Test"))
        latest = find({"limit": 2})
        self.assertEqual(([n["name"] for n in latest["notes"]], latest["total"]), (["New", "Middle"], 3))
        self.assertEqual(latest["notes"][0]["snippet"], "the shelf is 82 cm wide")
        self.assertTrue(latest["notes"][0]["modified"].startswith("2026-01-09"))
        self.assertEqual([n["name"] for n in find({"query": "first"})["notes"]], ["Old"])

    def test_calendar_occurrences_use_local_times_and_separate_moved_instances(self):
        # Use real NSDate bridging with an in-memory event list. Never open the calendar store.
        fixture = r"""
        function authorizedStore() {
          ObjC.import('EventKit');
          const date = s => $.NSDate.dateWithTimeIntervalSince1970(s);
          function event(start, original, status) {
            return {status, startDate: date(start), endDate: date(start + 60), occurrenceDate: date(original),
              eventIdentifier: $('series'), title: $('Lunch'), isAllDay: false, location: $(),
              calendar: {title: $('Home')}, notes: $('Private note')};
          }
          const rows = [event(400, 300, 0), event(100, 100, 0), event(200, 200, $.EKEventStatusCanceled),
                        event(40, 40, 0), event(500, 500, 0)];
          return {predicateForEventsWithStartDateEndDateCalendars(a, b, calendars) {
            if (a.timeIntervalSince1970 !== 100 || b.timeIntervalSince1970 !== 500 || calendars !== null)
              throw Error('Incorrect date range');
          }, eventsMatchingPredicate() {return {count: rows.length, objectAtIndex: i => rows[i]};}};
        }
        """

        def lookup(script, limit):
            script = fixture + script[script.index("function occurrences("):]
            # iso is used only by the direct lookup.
            return asyncio.run(macos.run_jxa(macos.PRELUDE + script, ["100000", "500000", limit], app="Test"))

        result = lookup(macos.CALENDAR_EVENTS, "1")
        self.assertEqual(result["total"], 2)
        self.assertEqual(len(result["events"]), 1)
        first = result["events"][0]
        self.assertEqual(first["id"], "series@100000")
        self.assertEqual(first["start"], datetime.fromtimestamp(100).astimezone().isoformat())
        self.assertNotIn("notes", first)
        indexed = {row["id"]: row for row in lookup(macos.CALENDAR_RANGE, "7")}
        self.assertEqual(set(indexed), {"series@100000", "series@300000"})
        self.assertEqual(indexed["series@300000"]["start"], 400000)
        self.assertEqual(indexed["series@300000"]["notes"], "Private")

    def test_events_name_the_people_in_them_and_are_found_by_them(self):
        # In-memory events with real text bridging. Never open the calendar store.
        fixture = r"""
        function authorizedStore() {
          ObjC.import('EventKit');
          const date = s => $.NSDate.dateWithTimeIntervalSince1970(s);
          const who = (name, mail, more) => ({name: name ? $(name) : $(), URL: $.NSURL.URLWithString('mailto:' + mail),
            isCurrentUser: false, participantType: $.EKParticipantTypePerson, ...more});
          const me = who('Me', 'me@example.com', {isCurrentUser: true}), zoe = who('Zoé Berg', 'zoe@example.com');
          const room = who('Room 4', 'room@example.com', {participantType: $.EKParticipantTypeRoom});
          const event = (start, title, organizer, list) => ({status: 0, startDate: date(start), endDate: date(start + 60),
            occurrenceDate: date(start), eventIdentifier: $(title), title: $(title), isAllDay: false, location: $(),
            calendar: {title: $('Work')}, notes: $('Private note'), hasAttendees: list.length > 0, organizer,
            attendees: {count: list.length, objectAtIndex: i => list[i]}});
          const rows = [event(110, 'Site visit', me, [me, zoe, room, who('', 'tom@example.com')]), event(120, 'Planning', zoe, [me, zoe]),
            event(130, 'Yoga', $(), []), event(140, 'Town hall', $(), Array.from({length: 23}, (_, i) => who('Guest ' + i, i + '@example.com'))),
            ...(MANY ? Array.from({length: 9}, (_, i) => event(200 + i, 'Call ' + i, zoe, [me])) : [])];
          return {predicateForEventsWithStartDateEndDateCalendars() {}, eventsMatchingPredicate() {
            return {count: rows.length, objectAtIndex: i => rows[i]}; }};
        }
        """

        def find(query="", many="false"):
            script = macos.CALENDAR_EVENTS[macos.CALENDAR_EVENTS.index("function occurrences("):]
            return asyncio.run(macos.run_jxa(macos.PRELUDE + fixture.replace("MANY", many) + script,
                                             ["100000", "500000", "50", query], app="Test"))
        day = {e["title"]: e for e in find()["events"]}
        self.assertEqual(day["Site visit"]["people"], ["Zoé Berg", "tom@example.com"])      # not the owner, not the room
        self.assertEqual(day["Planning"]["people"], ["Zoé Berg"])                           # named once
        self.assertNotIn("people", day["Yoga"])
        self.assertEqual((len(day["Town hall"]["people"]), day["Town hall"]["more_people"]), (20, 3))
        self.assertNotIn("notes", day["Site visit"])
        self.assertEqual([e["title"] for e in find("zoe")["events"]], ["Site visit", "Planning"])
        self.assertEqual([e["title"] for e in find("planning zoe berg")["events"]], ["Planning"])
        self.assertEqual({len(e.get("people", [])) for e in find(many="true")["events"]}, {0, 1, 2, 3})    # short in a long list

    def test_events_are_found_by_the_words_that_match_best(self):
        fixture = """
        function authorizedStore() { return {}; }
        function occurrences() {
          return [['Checkup with Dr. Rao', 400000], ['Hydration talk', 200000], ['Rao family dinner', 300000],
                  ['Dr Ráo, results', 150000], ['Yoga', 100000]].map(([title, start]) => ({title, start, end: start + 60000,
                  location: title === 'Yoga' ? 'Mill Street' : ''}));
        }
        """
        script = fixture + macos.CALENDAR_EVENTS[macos.CALENDAR_EVENTS.index("function eventsBetween("):]

        def find(query):
            return asyncio.run(macos.run_jxa(macos.PRELUDE + script, ["100000", "500000", "10", query], app="Test"))

        self.assertEqual([e["title"] for e in find("dr rao")["events"]], ["Dr Ráo, results", "Checkup with Dr. Rao"])
        self.assertEqual([e["title"] for e in find("yoga mill street")["events"]], ["Yoga"])
        missing = find("dentist")
        self.assertEqual((missing["total"], missing["events"], missing["later_events"]), (0, [], []))
        self.assertEqual(missing["searched"]["from"], datetime.fromtimestamp(100).astimezone().isoformat())
        everything = find("")
        self.assertEqual(everything["total"], 5)
        self.assertNotIn("searched", everything)
        self.assertNotIn("later_events", everything)

    def test_finished_reminders_come_latest_first_and_can_be_searched(self):
        fixture = """
        const rows = [['1', 'Pay the electricity bill', null, 'November', 20], ['2', 'Call the plumber', 8, '', null],
          ['3', 'Water filter', null, '', 40], ['4', 'Water filter', null, '', 200], ['5', 'Buy paint', null, 'for the hall', null]];
        for (let i = 0; i < 300; i++) rows.push(['x' + i, 'Old job ' + i, null, '', 400 + i]);
        const ago = d => d === null ? null : new Date(2026, 5, 30 - d);
        const some = rs => ({name: () => rs.map(r => r[1]), id: () => rs.map(r => r[0]), dueDate: () => rs.map(r => ago(r[2])),
          completed: () => rs.map(r => r[4] !== null), body: () => rs.map(r => r[3]), priority: () => rs.map(() => 0),
          completionDate: () => rs.map(r => ago(r[4])), whose: () => some(rs.filter(r => r[4] === null))});
        function madeUpReminders() { return {lists: () => [{name: () => 'Home', reminders: some(rows)}]}; }
        """
        script = macos.REMINDERS_LIST.replace("Application('Reminders')", "madeUpReminders()") + fixture
        self.assertNotIn("Application(", script)                # never the Reminders app of the Mac the tests run on

        def find(**args):
            argv = tools(None)["reminders_list"].build(args)
            return asyncio.run(macos.run_jxa(script, argv, app="Test"))
        every = find(include_completed=True)
        self.assertEqual((len(every["reminders"]), every["total"]), (200, 305))
        self.assertEqual([r["id"] for r in every["reminders"][:5]], ["2", "5", "1", "3", "4"])      # open, then the latest
        self.assertEqual(every["reminders"][2]["completed_on"][:10], "2026-06-10")
        self.assertNotIn("completed_on", every["reminders"][0])
        self.assertEqual([r["id"] for r in find(query="water FILTER", include_completed=True)["reminders"]], ["3", "4"])
        self.assertEqual([r["id"] for r in find(query="paint hall")["reminders"]], ["5"])           # title and notes
        self.assertEqual([r["id"] for r in find()["reminders"]], ["2", "5"])

    def test_completing_a_reminder_checks_its_title(self):
        fixture = """
        const kept = {a: {title: 'Call the plumber ', done: false}, b: {title: 'Buy milk', done: true}};
        const reminder = id => ({name: () => kept[id].title, dueDate: () => null, completionDate: () => new Date(2026, 5, 3),
          get completed() { return () => kept[id].done; }, set completed(v) { kept[id].done = v; }});
        function madeUpReminders() { return {reminders: {byId: reminder}}; }
        """
        script = macos.REMINDERS_COMPLETE.replace("Application('Reminders')", "madeUpReminders()") + fixture
        self.assertNotIn("Application(", script)                # never the Reminders app of the Mac the tests run on
        tool = tools(None)["reminders_complete"]

        def finish(**args):
            return asyncio.run(macos.run_jxa(script, tool.build(args), app="Test"))
        done = finish(id="a", title="Call the plumber")
        self.assertEqual((done["changed"], done["completed"]), (True, True))
        self.assertFalse(finish(id="b", title="Buy milk")["changed"])
        with self.assertRaisesRegex(macos.ConnectorError, "Buy milk.*Nothing was changed"):
            finish(id="b", title="Call the plumber")
        with self.assertRaises(ValueError):
            tool.build({"id": "a"})
        self.assertIn("Call the plumber", tool.describe({"id": "a", "title": "Call the plumber"}))

    def test_a_search_that_finds_nothing_in_the_range_looks_further_and_days_are_named(self):
        fixture = """
        function authorizedStore() { return {}; }
        function occurrences(store, from, to) {
          return [['Team call', 2], ['Dentist, cleaning', 40], ['Dentist', 400]].map(([title, day]) => {
            const start = new Date(2027, 0, day, 8, 45).getTime();
            return {title, start, end: start + 60000, location: ''};
          }).filter(event => event.start < to && event.end > from);
        }
        """
        script = fixture + macos.CALENDAR_EVENTS[macos.CALENDAR_EVENTS.index("function eventsBetween("):]
        first = datetime(2027, 1, 1).astimezone()

        def find(query, days):
            span = [str(int((first + timedelta(days=n)).timestamp() * 1000)) for n in (0, days)]
            return asyncio.run(macos.run_jxa(macos.PRELUDE + script, [*span, "10", query], app="Test"))

        near = find("dentist", 14)
        self.assertEqual((near["total"], near["events"]), (0, []))
        self.assertEqual([(e["title"], e["weekday"], e["start"][:16]) for e in near["later_events"]],
                         [("Dentist, cleaning", "Tuesday", "2027-02-09T08:45")])
        self.assertEqual(near["searched"]["later_events_until"][:10], "2028-01-01")
        self.assertEqual([e["title"] for e in find("dentist", 60)["events"]], ["Dentist, cleaning"])
        self.assertNotIn("later_events", find("team", 14))

    def test_a_mail_names_the_files_attached_to_it(self):
        fixture = """
        const mail = names => ({subject: () => 'Papers', sender: () => 'Lena', dateReceived: () => new Date(0), readStatus: () => true,
          content: () => 'See the file.', toRecipients: {address: () => []}, ccRecipients: {address: () => []},
          mailAttachments: {name: () => { if (!names) throw Error('unreadable'); return names; }}});
        const mails = {1: mail(['contract.pdf', 'plan.png']), 2: mail([]), 3: mail(null)};
        function madeUpMail() { return {inbox: {messages: {whose: q => () => [mails[q.id]]}}}; }
        """
        script = macos.MAIL_READ.replace("Application('Mail')", "madeUpMail()") + fixture
        self.assertNotIn("Application(", script)                # never the Mail app of the Mac the tests run on

        def read(number):
            return asyncio.run(macos.run_jxa(script, [str(number), "inbox"], app="Test"))
        self.assertEqual(read(1)["attachments"], ["contract.pdf", "plan.png"])
        self.assertNotIn("attachments", read(2))
        self.assertEqual((read(3)["content"], "attachments" in read(3)), ("See the file.", False))

    def test_reminders_name_the_weekday_they_are_due(self):
        fixture = """
        function madeUpReminders() {
          const rs = {id: () => ['a', 'b'], name: () => ['Pay the rent', 'Someday'], completed: () => [false, false],
            dueDate: () => [new Date(2027, 1, 1, 9, 0), null], body: () => ['', ''], priority: () => [0, 0]};
          return {lists: () => [{name: () => 'Home', reminders: {whose: () => rs}}]};
        }
        """
        script = macos.REMINDERS_LIST.replace("Application('Reminders')", "madeUpReminders()") + fixture
        rows = asyncio.run(macos.run_jxa(script, ["", "0", "10"], app="Test"))["reminders"]
        self.assertEqual([(r["title"], r["weekday"]) for r in rows], [("Pay the rent", "Monday"), ("Someday", None)])

    def test_calendar_automation_reports_partial_coverage(self):
        fixture = """
        function authorizedStore() { return null; }
        function automationCalendars() {
          return [{name: () => 'Unavailable', events: {whose() { throw Error('Offline'); }}}];
        }
        """

        def lookup(script):
            script = fixture + script[script.index("function eventsBetween("):]
            return asyncio.run(macos.run_jxa(macos.PRELUDE + script, ["100000", "500000", "10"], app="Test"))

        result = lookup(macos.CALENDAR_EVENTS)
        self.assertIn("recurring", result["warning"])
        self.assertEqual(result["skipped_calendars"], ["Unavailable"])
        with self.assertRaisesRegex(ConnectorError, "Offline"):
            lookup(macos.CALENDAR_RANGE)

    def test_sent_mail_is_found_by_the_people_it_went_to(self):
        fixture = """
        const rows = [...Array.from({length: 30}, (_, i) => [i + 100, 'Update ' + i, [['Shop', 'shop@example.com']]]),
          [5, 'Keys', [['Zoé Berg', 'zoe@example.com'], ['', 'office@flat.example']]], [7, 'Zoe came by', [['Tom', 'tom@example.com']]],
          [9, 'Unreadable', null]];
        const mail = r => ({toRecipients: {name: () => r[2].map(p => p[0]), address: () => r[2].map(p => p[1])}});
        const box = rows => ({messages: Object.assign(rows.map(mail), {id: () => rows.map(r => r[0]), subject: () => rows.map(r => r[1]),
          sender: () => rows.map(() => 'Me <me@example.com>'), dateReceived: () => rows.map(r => new Date(Date.UTC(2026, 0, 1 + r[0]))),
          readStatus: () => rows.map(() => true)})});
        const account = {mailboxes: {name: () => ['Sent Items'], whose: q => () => q.name === 'Sent Items' ? [box(rows)] : []}};
        function madeUpMail() { return {sentMailbox: box(rows), inbox: box(rows), accounts: () => [account]}; }
        """
        script = macos.MAIL_RECENT.replace("Application('Mail')", "madeUpMail()") + fixture
        self.assertNotIn("Application(", script)                # never the Mail app of the Mac the tests run on

        def find(query="", mailbox="sent", limit="20"):
            return asyncio.run(macos.run_jxa(script, [mailbox, limit, "", query], app="Test"))
        zoe = find("zoe")
        self.assertEqual([(m["id"], m["to"]) for m in zoe["messages"]],
                         [(7, ["Tom <tom@example.com>"]), (5, ["Zoé Berg <zoe@example.com>", "office@flat.example"])])
        self.assertNotIn("sender", zoe["messages"][0])          # the owner wrote all of these
        self.assertNotIn("recipients_searched", zoe)            # every message was looked at
        self.assertEqual([m["id"] for m in find("office@flat.example")["messages"]], [5])
        self.assertEqual(find("me@example.com keys")["total"], 1)
        self.assertEqual(find(limit="1")["messages"][0]["to"], ["Shop <shop@example.com>"])
        self.assertEqual(find("nobody")["total"], 0)
        self.assertEqual(find("zoe", "Sent Items"), zoe)
        inbox = find("zoe", "inbox")["messages"]
        self.assertEqual([(m["id"], m["sender"], "to" in m) for m in inbox], [(7, "Me <me@example.com>", False)])

    def test_mail_search_covers_the_whole_mailbox_and_names_the_others(self):
        fixture = """
        const day = n => new Date(Date.UTC(2026, 0, 1 + n));
        const box = rows => ({messages: {id: () => rows.map(r => r[0]), subject: () => rows.map(r => r[1]),
          sender: () => rows.map(r => r[2]), dateReceived: () => rows.map(r => day(r[0])), readStatus: () => rows.map(() => true),
          wasRepliedTo: () => { if (rows.length === 1) throw Error('unreadable'); return rows.map(r => r[0] === 7); },
          whose: () => box([]).messages}});
        const inbox = box([...Array.from({length: 90}, (_, i) => [i + 100, 'Offer ' + i, 'Shop']),
          [5, 'Your e-ticket: Mumbai to Pune', 'Rail'], [7, 'Pune office move', 'Zoé <zoe@example.com>']]);
        const boxes = {Archive: box([[3, 'Old invoice', 'Power Co']])};
        function madeUpMail() {
          return {inbox, mailboxes: {whose: () => () => []}, accounts: () => [{mailboxes: {name: () => ['INBOX', 'Archive'],
            whose: q => () => boxes[q.name] ? [boxes[q.name]] : []}}]};
        }
        """

        script = macos.MAIL_RECENT.replace("Application('Mail')", "madeUpMail()") + fixture
        self.assertNotIn("Application(", script)                # never the Mail app of the Mac the tests run on

        def find(query="", mailbox="inbox", limit="20"):
            return asyncio.run(macos.run_jxa(script, [mailbox, limit, "", query], app="Test"))
        newest = find(limit="2")
        self.assertEqual((newest["total"], [m["id"] for m in newest["messages"]]), (92, [189, 188]))
        self.assertNotIn("other_mailboxes", newest)
        self.assertEqual([m["id"] for m in find("train ticket Pune")["messages"]], [5])
        self.assertEqual([m["id"] for m in find("pune")["messages"]], [7, 5])          # the newest of equal matches
        self.assertEqual([m["id"] for m in find("ZOE")["messages"]], [7])
        self.assertEqual(find("invoice"), {"total": 0, "messages": [], "other_mailboxes": ["Archive"]})
        self.assertEqual([m["id"] for m in find("invoice", "Archive")["messages"]], [3])
        self.assertEqual([m["answered"] for m in find("pune")["messages"]], [True, False])
        self.assertNotIn("answered", find("invoice", "Archive")["messages"][0])         # not known, so not said

    def test_contacts_are_found_by_what_they_do_and_where_they_live(self):
        fixture = """
        const cards = [['Søren Åkesson', '', 'Leeds Heating and Water', 'Plumber', 'Leeds', 'United Kingdom'],
          ['Anna Plumber', '', 'Bakery', '', 'York', 'United Kingdom'], ['Olu Ade', 'Lulu', 'Studio 9', 'Piano Teacher', 'Lagos', 'Nigeria'],
          ...Array.from({length: 40}, (_, i) => ['Friend ' + i, null, null, null, null, null])];
        const list = rows => { const at = n => () => rows.map(r => r[n]), many = n => () => rows.map(r => r[n] ? [r[n]] : []);
          return {name: at(0), nickname: at(1), organization: at(2), jobTitle: at(3), department: () => { throw Error('unreadable'); },
            id: () => rows.map((_, i) => 'id' + i), addresses: {city: many(4), country: many(5)},
            phones: {value: many(0), label: many(0)}, emails: {value: many(0), label: many(0)},
            whose: q => list(rows.filter(r => r[0].toLowerCase().includes(q.name._contains.toLowerCase())))}; };
        function madeUpContacts() { return {people: list(cards)}; }
        """
        script = macos.CONTACTS_FIND.replace("Application('Contacts')", "madeUpContacts()") + fixture
        self.assertNotIn("Application(", script)            # never the Contacts app of the Mac the tests run on

        def find(query, limit="25"):
            return macos._contacts(asyncio.run(macos.run_jxa(script, [query, limit], app="Test")))

        def names(query):
            return [person["name"] for person in find(query)["contacts"]]
        self.assertEqual(names("Plumb"), ["Anna Plumber"])                       # a name comes before anything else
        self.assertEqual(names("leeds plumber"), ["Søren Åkesson", "Anna Plumber"])         # best match first
        self.assertEqual(names("piano teacher"), ["Olu Ade"])
        self.assertEqual(names("Lagos"), ["Olu Ade"])
        self.assertEqual(names("lulu"), ["Olu Ade"])
        self.assertEqual(names("akesson"), ["Søren Åkesson"])
        self.assertEqual({key: find("Olu")["contacts"][0][key] for key in ("organization", "job_title", "city")},
                         {"organization": "Studio 9", "job_title": "Piano Teacher", "city": "Lagos"})
        self.assertNotIn("city", find("Friend 7")["contacts"][0])
        self.assertEqual((find("Friend", "5")["total"], len(find("Friend", "5")["contacts"])), (40, 5))
        nobody = find("astronaut")
        self.assertEqual((nobody["contacts"], nobody["total"]), ([], 0))
        self.assertIn("job title, department, city or country of the 43 contacts", nobody["note"])
        self.assertEqual(names("?"), [])

    def test_argv_round_trip_through_osascript(self):
        values = [HOSTILE, "-e", "--", "", "é ✓\nsecond line"]
        script = "function run(argv) { return JSON.stringify(argv) }"
        result = asyncio.run(macos.run_jxa(script, values, app="Test"))
        self.assertEqual(result, values)


class RedactTests(unittest.TestCase):
    def test_nested_redirects_and_fragment_fields_do_not_hide_private_links(self):
        from urllib.parse import quote
        from coderunner.connectors.redact import private_browser_url, redact_browser_links

        public = "https://archive.example/rooms?postcode=4061&ticketCount=4#section-2"
        private = "https://archive.example/floor#access_token=fixture-marker"
        for _ in range(3):
            private = "https://guide.example/return?next=" + quote(private, safe="")
            public = "https://guide.example/return?next=" + quote(public, safe="")
            self.assertFalse(private_browser_url(public))
            self.assertEqual(redact_browser_links(public), public)
            self.assertTrue(private_browser_url(private))
            self.assertEqual(redact_browser_links(private), "[redacted link]")
        for link in ("https://gallery.example/#/return?accessToken=fixture-marker",
                     "https://gallery.example/#idToken=fixture-marker",
                     "https://gallery.example/visit?next=" + quote("https://door:fixture-marker@art.example/", safe=""),
                     "https://gallery.example/visit?next=" + quote("//door:fixture-marker@art.example/", safe=""),
                     "/visit?day=2&#38;sessionId=fixture-marker",
                     "catalog/map.html?signature=fixture-marker",
                     "./map#refreshToken=fixture-marker"):
            with self.subTest(link=link):
                self.assertEqual(redact_browser_links(f"Map ({link}). Next {public}"),
                                 f"Map ([redacted link]). Next {public}")

    def test_browser_links_keep_search_filters_and_mask_credentials(self):
        from coderunner.connectors.redact import redact_browser_links
        safe = "https://example.org/report?postcode=12345&room=21&date=2029-04-22"
        for link in ("/file?sig=fixture", "?sessionId=fixture", "//example.org/path?api-key=fixture",
                     "https://example.org/callback#access_token=fixture", "https://example.org/?a=1&amp;AUTH=fixture",
                     "https://example.org/return?next=%2Freport%3Ftoken%3Dfixture"):
            with self.subTest(link=link):
                self.assertEqual(redact_browser_links(f"See {link}. Next {safe}"), f"See [redacted link]. Next {safe}")
        self.assertEqual(redact_browser_links("Hours 08:00–17:30. Room 4021."), "Hours 08:00–17:30. Room 4021.")

    def test_masks_codes_links_and_tokens(self):
        cases = {
            "Your verification code is 482913.": "Your verification code is [redacted code].",
            "482913 is your Instagram code": "[redacted code] is your Instagram code",
            "Your OTP is 123 456": "Your OTP is [redacted code]",
            "G-551234 is your Google verification code.": "[redacted code] is your Google verification code.",
            "Passcode: 0042": "Passcode: [redacted code]",
            "Your security code:\n\n    7391\n": "Your security code:\n\n    [redacted code]\n",
            "Reset it: https://example.com/account/reset?t=abc. Thanks": "Reset it: [redacted link]. Thanks",
            "Sign in: https://app.example.com/login?next=/home": "Sign in: [redacted link]",
            "Magic: https://example.com/auth/magic/abc": "Magic: [redacted link]",
            "Go to https://example.com/x?token=abc&u=1 now": "Go to [redacted link] now",
            "Confirm (https://example.com/verify-email/abc)": "Confirm ([redacted link])",
            "key Zx7Qp2Lm9Vb4Nc8Rt1Wy6Hs3Jd5Kf0GaAbCdEfGh end": "key [redacted token] end",
        }
        for text, expected in cases.items():
            self.assertEqual(redact(text), expected, text)

    def test_keeps_ordinary_text(self):
        for text in ("Room 1234 on floor 3", "Price: $1234 or 1,234.56 EUR", "Order #12345678 has shipped",
                     "Call 555-1234 before 2026-10-10 at 09:00", "See https://example.com/blog/2026/plans",
                     "File q3-2026-annual-report-final-version-two.pdf", "Meeting at 1400 in building 1234",
                     "Donaudampfschifffahrtsgesellschaftskapitaen", ""):
            self.assertEqual(redact(text), text)


if __name__ == "__main__":
    unittest.main()
