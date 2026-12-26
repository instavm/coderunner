import unittest

from coderunner.agent import skills


class ScopeTests(unittest.TestCase):
    def test_no_loader_when_the_complete_registry_is_already_available(self):
        from coderunner.agent import Agent, build_registry
        from coderunner.agent.tools import ToolRegistry
        from fakes import Svc
        import shutil
        from types import SimpleNamespace

        svc = Svc()
        self.addCleanup(shutil.rmtree, svc.tmp)
        self.addCleanup(svc.store.close)
        svc.sandbox = SimpleNamespace()
        installed = build_registry(svc).tools
        only_python = ToolRegistry(svc, [installed["run_python"]])
        agent = Agent(svc, svc.llm, only_python)._for_request("Calculate 36 divided by 4")
        self.assertEqual(agent.skill, "text")
        self.assertEqual(set(agent.registry.tools), {"run_python"})
        self.assertNotIn("load_tools", agent._system())

    def test_restricted_registry_describes_only_installed_capabilities(self):
        for tools in ({"query": None, "update": None}, {"run_python": None}):
            prompt = skills.limited_instructions(tools)
            self.assertIn("approvals", prompt)
            self.assertIn("<untrusted>", prompt)
            self.assertIn("unfinished work", prompt)
            self.assertIn("do the clear parts", prompt)
            self.assertEqual("/app/uploads/outputs" in prompt, "run_python" in tools)
            for phantom in ("browser_open", "run_shell", "memory_save", "load_tools", "plan_update"):
                self.assertNotIn(phantom, prompt)
        self.assertFalse(skills.limited_instructions(self.tools))

    def setUp(self):
        self.tools = dict.fromkeys(set().union(*skills.TOOLS.values()))

    def test_plain_language_work_defers_execution_until_needed(self):
        from coderunner.agent import Agent, build_registry
        from fakes import Svc
        import shutil
        from types import SimpleNamespace

        svc = Svc()
        self.addCleanup(shutil.rmtree, svc.tmp)
        self.addCleanup(svc.store.close)
        svc.sandbox = SimpleNamespace()
        general = Agent(svc, svc.llm, build_registry(svc))
        for request in ("Describe how wind shapes dunes in 180 words.", "Write a short speech on curiosity."):
            writer = general._for_request(request)
            self.assertEqual(set(writer.registry.tools), {"load_tools"})
            self.assertNotIn("run_python", writer._system())
            self.assertFalse(skills.covers(writer.skill, "Calculate 7 times 15", self.tools))
        for request in ("Explain a 12% increase", "Write a poem of exactly 20 words", "Calculate 7 times 15"):
            self.assertIn("run_python", general._for_request(request).registry.tools)

    def test_single_capabilities(self):
        for request, expected in (
            ("List unread emails from Priya.", "mail"),
            ("Is this computer in light mode?", "settings"),
            ("Show my notes on houseplants", "notes"),
            ("Find reminders due today", "reminders"),
            ("Read /Volumes/Archive/log.txt", "reader"),
            ("Resize ~/Photos/Sunrise.tiff to 200 pixels", "processing"),
            ("Calculate 36 divided by 4", "text"),
        ):
            self.assertEqual(skills.select(request, self.tools), expected, request)

    def test_quoted_source_paths_keep_the_whole_name(self):
        path = "/Shared Files/Lease.pdf (signed).pdf"
        for left, right in (('"', '"'), ("“", "”"), ("'", "'"), ("`", "`")):
            text = f"Please compress {left}{path}{right} to 1 MB"
            self.assertEqual(skills.select(text, self.tools), "processing")
            self.assertEqual(skills.processing_input(text), path)
        self.assertFalse(skills.processing_input('Convert "/Shared/file.pdf copy"'))
        self.assertFalse(skills.processing_input('Convert "/Shared/file.pdf'))
        self.assertFalse(skills.processing_input('Trim "/workspace/Old film.mov"'))
        self.assertFalse(skills.direct_scope('Read "/Shared/One file.pdf" and "/Shared/Two files.pdf"', self.tools))

    def test_mixed_requests_keep_context(self):
        for text in (
            "Show reminders and my notes about the trip",
            "Read /Data/a.txt then email the report",
            "Read /Data/a.txt and /Data/b.txt",
            "Compose an email with the attached slides",
            "Read https://example.org/some/doc.txt",
            "Explain how this Mac changes volume",
            "Draft an email to send next Monday",
        ):
            self.assertFalse(skills.direct_scope(text, self.tools), text)

    def test_compose_does_not_offer_unnecessary_inbox_reads(self):
        self.assertEqual(skills.select("Compose an email to user@example.org thanking them.", self.tools), "compose")
        self.assertEqual(skills.TOOLS["compose"], {"mail_draft"})
        for request in ("Compose a reply to user@example.org based on the previous email.",
                        "Draft an email to user@example.org about their latest message.",
                        "Draft an email to Alex."):
            self.assertNotEqual(skills.select(request, self.tools), "compose")

    def test_a_short_tool_list_can_still_set_up_a_later_step(self):
        from coderunner.agent import Agent, build_registry
        from coderunner.connectors.macos import all_tools
        from fakes import Svc
        import shutil
        from types import SimpleNamespace

        svc = Svc()
        self.addCleanup(shutil.rmtree, svc.tmp)
        self.addCleanup(svc.store.close)
        svc.browser = svc.files = svc.sandbox = svc.scheduler = SimpleNamespace()
        svc.connectors = all_tools()
        agent = Agent(svc, svc.llm, build_registry(svc))
        for request, skill in (
            ("Mute my Mac for the next 30 minutes.", "settings"),
            ("Check my inbox now and check again in 15 minutes.", "mail"),
            ("Draft an email to user@example.org that I'm late. If they are silent for an hour, draft a second one.",
             "compose"),
            ("Show my notes on houseplants, and once more at 6 pm.", "notes"),
            ("Read /Data/log.txt now and again in an hour.", "reader"),
            ("Read https://example.org/status now and tell me if it changes in the next hour.", "web"),
        ):
            scoped = agent._for_request(request)
            self.assertEqual(scoped.skill, skill, request)
            self.assertIn("schedule_create", scoped.registry.tools, request)
            self.assertLess(len(scoped.registry.tools), len(agent.registry.tools), request)
        # Writing and sums have no later step, and a missing scheduler is not made up.
        for request in ("Write a short speech on curiosity.", "Calculate 7 times 15"):
            self.assertNotIn("schedule_create", agent._for_request(request).registry.tools, request)
        svc.scheduler = None
        without = Agent(svc, svc.llm, build_registry(svc))._for_request("Mute my Mac for the next 30 minutes.")
        self.assertEqual(set(without.registry.tools), {"settings_get", "settings_set", "load_tools"})

    def test_a_scheduler_does_not_stand_in_for_a_missing_connection(self):
        from coderunner.agent import Agent, build_registry
        from fakes import Svc
        import shutil
        from types import SimpleNamespace

        svc = Svc({"connectors": {"enabled": []}})
        self.addCleanup(shutil.rmtree, svc.tmp)
        self.addCleanup(svc.store.close)
        svc.sandbox = svc.scheduler = SimpleNamespace()
        agent = Agent(svc, svc.llm, build_registry(svc))._for_request("Check this computer's sound volume.")
        self.assertEqual((agent.skill, set(agent.registry.tools)), ("unavailable", set()))

    def test_disabled_settings_cannot_fall_back_to_sandbox(self):
        from coderunner.agent import Agent, build_registry
        from fakes import Svc
        from types import SimpleNamespace
        import shutil
        svc = Svc({"connectors": {"enabled": []}})
        self.addCleanup(shutil.rmtree, svc.tmp)
        self.addCleanup(svc.store.close)
        svc.sandbox = SimpleNamespace()
        registry = build_registry(svc)
        self.assertIn("run_shell", registry.tools)
        agent = Agent(svc, svc.llm, registry)._for_request("Check this computer's sound volume.")
        self.assertFalse(agent.registry.tools)
        self.assertIn("unavailable", agent._system())
        self.assertNotEqual(skills.select("Explain the volume on my Mac.", registry.tools), "unavailable")
        self.assertNotEqual(skills.select("Check the disk volume on my Mac.", registry.tools), "unavailable")

    def test_never_add_missing_tools(self):
        self.assertFalse(skills.direct_scope("Check the computer volume", {"file_read": None}))
        self.assertFalse(skills.direct_scope("Convert /Data/pic.tiff to PNG", {"run_python": None}))
        self.assertFalse(skills.direct_scope("Read /Data/a.txt", {"files_copy": None}))
