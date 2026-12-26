import asyncio
import json
import os
import time
import unittest
from unittest import mock

from coderunner.agent import RunContext, readable_times
from coderunner.agent.tools import Tool, ToolRegistry
from fakes import Svc


class ReadableTimesTests(unittest.TestCase):
    def setUp(self):
        zone = mock.patch.dict(os.environ, {"TZ": "UTC"})
        zone.start()
        time.tzset()
        self.addCleanup(time.tzset)
        self.addCleanup(zone.stop)

    def test_a_raw_time_gets_its_date_and_keeps_the_number(self):
        self.assertEqual(readable_times.add("id='a1', timestamp=1726692643.71, is_read=None"),
                         "id='a1', timestamp=1726692643.71 (Wed 2024-09-18 20:50 UTC), is_read=None")
        self.assertIn("1726692643710 (Wed 2024-09-18 20:50 UTC)", readable_times.add("startTime: 1726692643710"))

    def test_json_stays_json(self):
        rows = {"items": [{"created_utc": 1726692643.0, "id": 1726692643, "title": "x"}, {"sentAt": "1726692643"}],
                "text": "last_updated=1726692643\nnext"}
        out = json.loads(readable_times.add(json.dumps(rows)))
        self.assertEqual(out["items"][0], {"created_utc": "1726692643.0 (Wed 2024-09-18 20:50 UTC)",
                                           "id": 1726692643, "title": "x"})
        self.assertEqual(out["items"][1], {"sentAt": "1726692643 (Wed 2024-09-18 20:50 UTC)"})
        self.assertEqual(out["text"], "last_updated=1726692643 (Wed 2024-09-18 20:50 UTC)\nnext")
        nested = json.dumps({"body": json.dumps({"time": 1726692643})})
        self.assertIn("(Wed 2024-09-18 20:50 UTC)", json.loads(readable_times.add(nested))["body"])

    def test_other_numbers_are_left_alone(self):
        for text in ("phone: 1726692643", "order_id=1726692643", "update_id: 1726692643", "amount=1726692643",
                     "sent_bytes: 1726692643", "time: 17266926431", "date: 2024-09-18", "time: 1726692643 (Wed)",
                     "starting 1726692643", "date=9999999999", "https://x.example/?time=1726692643abc"):
            self.assertEqual(readable_times.add(text), text)

    def test_links_are_left_alone(self):
        for link in ("https://x.example/list?start=1726692643&page=2", "https://x.example/a?b=1&amp;end=1726692643",
                     "/list?updated=1726692643", "https://x.example/date=1726692643/more", "[more](https://x.example/?ts=1726692643)"):
            self.assertEqual(readable_times.add(f"See {link} now"), f"See {link} now")
            self.assertEqual(json.loads(readable_times.add(json.dumps({"url": link})))["url"], link)
        row = json.loads(readable_times.add(json.dumps({"url": "https://x.example/?a=1", "sent": 1726692643})))
        self.assertIn("2024-09-18", row["sent"])

    def test_a_tool_result_carries_the_date_but_a_file_does_not(self):
        async def rows(args, ctx):
            return [{"subject": "Hello", "date": 1726692643}]

        def ask(name):
            registry = ToolRegistry(Svc(), [Tool(name, "Rows.", {"type": "object", "properties": {}}, rows, untrusted=True)])
            return asyncio.run(registry.invoke(name, "{}", RunContext(conversation="c", origin="app")))
        self.assertIn("2024-09-18 20:50 UTC", ask("shop_orders"))
        self.assertNotIn("2024-09-18", ask("file_rows"))


if __name__ == "__main__":
    unittest.main()
