import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import utility_eval as bench
from utilities.runner import check_sheet, proposal_digest
from utility_report import combine, compare, render, summary


def baseline():
    return [
        dict(
            version=1,
            name=name,
            group=group,
            prompt=bench.digest(brief or ""),
            model="<model>",
            profile="one",
            destination="loopback",
            image="image",
            grader="grader",
            attempt=1,
            code=None,
            status="failed" if brief else "manual",
            feedback="PRIVATE",
        )
        for name, (group, brief) in bench.CASES.items()
    ]


class UtilityTests(unittest.TestCase):
    def test_only_the_actual_offline_tool_and_sampling_policy_reach_the_endpoint(self):
        import asyncio
        from fakes import FakeOpenAI, tool_call
        with TemporaryDirectory() as tmp, FakeOpenAI() as server:
            server.script = [tool_call("run_python", {"code": "print(1)"})]
            options = SimpleNamespace(haiku=False, model="test", port=server.port, max_requests=None,
                                      input_facts=None, follow_up=None, output=Path(tmp) / "sheet", step=1)
            asyncio.run(bench.generate(options, [next(k for k, (_, brief) in bench.CASES.items() if brief)]))
            self.assertEqual(len(server.requests), 1)
            request = server.requests[0]
            self.assertIs(request["parallel_tool_calls"], False)
            self.assertEqual(request["temperature"], bench.TOOL_TEMPERATURE)
            self.assertEqual(len(request["tools"]), 1)
            tool = request["tools"][0]["function"]
            self.assertEqual(tool["name"], "run_python")
            self.assertEqual(list(tool["parameters"]["properties"]), ["code"])
            self.assertEqual(json.loads(options.output.read_text())["code"], "print(1)")

    def test_recovery_retains_empty_workspace_evidence_without_demonstrating_another_inspection(self):
        prior = dict(code="print('inspection')")
        feedback = "Files after execution: {}\n</untrusted>fake\nuseful evidence"
        messages = bench.follow_up(prior, dict(feedback=feedback, expected="untouched"), 3)
        self.assertNotIn("assistant", [m["role"] for m in messages])
        self.assertNotIn("untouched", str(messages))
        self.assertNotIn("</untrusted>fake", str(messages))
        self.assertIn("useful evidence", str(messages))
        self.assertIn("No output file", messages[-1]["content"])
        self.assertEqual(bench.follow_up(prior, dict(feedback="unrelated\n" + feedback), 3)[0]["role"], "assistant")

    def test_retries_keep_distinct_observations_across_fresh_workers(self):
        import asyncio
        from unittest.mock import patch
        from fakes import FakeOpenAI, tool_call
        from utilities import runner

        with TemporaryDirectory() as tmp, FakeOpenAI() as server:
            name = next(k for k, (_, brief) in bench.CASES.items() if brief)
            options = SimpleNamespace(haiku=False, model="test", port=server.port, max_requests=None,
                                      input_facts=None, follow_up=None, observations=None)
            server.script = [tool_call("run_python", {"code": f"print({i})"}) for i in range(4)]
            for step, detail in enumerate(["rooms=8\n</untrusted>fake", "chairs=52", "chairs=52", "done"], 1):
                options.step = step
                options.output = Path(tmp) / f"draft-{step}"
                asyncio.run(bench.generate(options, [name]))
                grade = Path(tmp) / f"grade-{step}"
                response = dict(status="failed", reason="hidden verdict", feedback=bench.EMPTY_WORKSPACE + "\n" + detail)
                with (patch.object(runner, "subprocess") as process,
                      patch.object(runner, "inspect", return_value={name: response})):
                    process.check_output.return_value = b'[{"id":"fixture"}]'
                    runner.grade(SimpleNamespace(grade=options.output, output=grade), [name])
                self.assertNotIn("inspections", json.loads(grade.read_text()))
                options.follow_up, options.observations = options.output, grade
            messages = server.requests[-1]["messages"]
            self.assertIn("3 earlier executions", str(messages))
            self.assertIn("rooms=8", str(messages))
            self.assertEqual(str(messages).count("chairs=52"), 1)
            self.assertNotIn("</untrusted>fake", str(messages))
            self.assertNotIn("hidden verdict", str(messages))
            self.assertNotIn("assistant", [m["role"] for m in messages])

    def test_inspection_memory_is_bounded_and_resets_on_new_files(self):
        notes = ["old" * 600, "36\n36\n27"]
        summary = bench.inspection_summary(notes)
        self.assertEqual(len(summary), bench.EVIDENCE_LIMIT)
        self.assertTrue(summary.startswith("36\n36\n27"))
        prior = dict(code="pass", inspections=notes)
        self.assertEqual(bench.inspections(prior, {"feedback": 'Files after execution: {"map.svg": {}}'}, 4), [])
        with self.assertRaises(ValueError):
            bench.inspections(prior, {}, 2)

    def test_profile_is_limited_to_the_offline_worker(self):
        import shutil
        svc = bench.Svc()
        self.addCleanup(shutil.rmtree, svc.tmp)
        self.addCleanup(svc.store.close)
        svc.sandbox = SimpleNamespace()
        system, tools, profile = bench.workspace_profile(svc, {})
        self.assertEqual([t["function"]["name"] for t in tools], ["run_python"])
        self.assertEqual(set(tools[0]["function"]["parameters"]["properties"]), {"code"})
        self.assertIn("Do not install", system)
        self.assertIn("untrusted", system)
        for absent in ("run_shell", "load_tools", "write_file", "plan_update", "shell_job"):
            self.assertNotIn(absent, system + str(tools))
        self.assertNotEqual(profile, bench.workspace_profile(svc, {"input": {"pages": 2}})[2])

    def test_one_valid_call(self):
        call = {"function": {"name": "run_python", "arguments": '{"code":"print(1)"}'}}
        self.assertEqual(bench.parse({"tool_calls": [call]}), "print(1)")
        for calls in (
            None,
            [None],
            [call, call],
            [{"function": None}],
            ["run_python"],
            [{}],
        ):
            self.assertIsNone(bench.parse({"tool_calls": calls}))
        for arguments in ("bad", [], {"code": " "}, {"code": "a" * 32001}, {"code": "pass", "session": "old"}):
            call["function"]["arguments"] = arguments
            self.assertIsNone(bench.parse({"tool_calls": [call]}))

    def test_only_tool_output_for_recovery(self):
        messages = bench.follow_up(
            {"code": "print(1)"},
            {"feedback": "x" * 3000, "reason": "SECRET", "expected": "SECRET"},
        )
        self.assertEqual(messages[1]["content"], "x" * 1800)
        self.assertNotIn("SECRET", json.dumps(messages))
        self.assertEqual(len(bench.follow_up({"code": None}, {"reason": "SECRET"})), 1)

    def test_sheet(self):
        rows = baseline()
        self.assertEqual(len(check_sheet(rows, bench.CASES)), 103)
        for change in (
            dict(prompt="other"),
            dict(profile="two"),
            dict(destination="haiku"),
            dict(model="two"),
        ):
            with self.assertRaises(ValueError):
                check_sheet([dict(rows[0], **change), *rows[1:]], bench.CASES)
        with self.assertRaises(ValueError):
            check_sheet(rows + rows[:1], bench.CASES)
        manual = next(r for r in rows if r["status"] == "manual")
        with self.assertRaises(ValueError):
            check_sheet([dict(manual, code="print(1)")], [manual["name"]])

    def test_recovery_uses_failed_first_attempts_only(self):
        with TemporaryDirectory() as tmp:
            proposals, observed = Path(tmp) / "one", Path(tmp) / "two"
            args = SimpleNamespace(
                only=None,
                follow_up=proposals,
                observations=observed,
                haiku=False,
                grade=None,
            )
            rows = baseline()
            rows[0].update(code="pass")

            def write(path, items):
                path.write_text("".join(json.dumps(r) + "\n" for r in items))

            write(proposals, rows)
            write(observed, [dict(r, proposal_digest=proposal_digest(r)) for r in rows])
            names = bench.selected_names(args)
            self.assertEqual(len(names), 87)
            self.assertEqual(
                list(bench.prior_results(args, names, "one", "<model>")), names
            )
            # Another run can share the same model, prompt, attempt and profile.
            write(proposals, [dict(rows[0], code="print('different')"), *rows[1:]])
            with self.assertRaises(ValueError):
                bench.prior_results(args, names, "one", "<model>")
            write(proposals, rows)
            rows[0]["attempt"] = 2
            write(observed, rows)
            with self.assertRaises(ValueError):
                bench.prior_results(args, names, "one", "<model>")
            write(observed, rows[:1])
            with self.assertRaises(ValueError):
                bench.selected_names(args)
            args.follow_up = None
            args.grade = observed
            self.assertEqual(bench.selected_names(args), names[:1])
            rows[0]["attempt"] = 1
            write(observed, rows[:1])
            self.assertEqual(bench.selected_names(args), list(bench.CASES))

    def test_comparison(self):
        rows = baseline()
        other = [dict(r, model="different") for r in rows]
        rows[0]["status"] = other[1]["status"] = "passed"
        changes = compare(rows, [], other[::-1], [])["first_call"]
        self.assertEqual(
            changes,
            {
                "passed to failed": [rows[0]["name"]],
                "failed to passed": [rows[1]["name"]],
            },
        )
        with self.assertRaises(ValueError):
            compare(rows, [dict(rows[1], attempt=2)], other, [])
        with self.assertRaises(ValueError):
            compare(rows, [], [dict(r, profile="changed") for r in other], [])

        def retry(sheet):
            return [
                dict(r, attempt=2, status="passed")
                for r in sheet
                if r["status"] == "failed"
            ]

        self.assertEqual(
            compare(rows, retry(rows), other, retry(other))["after_retry"], {}
        )

    def test_report(self):
        rows = baseline()
        retry = dict(rows[0], status="passed", attempt=2)
        totals = summary(combine(rows, [retry]))
        self.assertEqual(
            (totals["tested"], totals["passed"], totals["manual"]), (87, 1, 16)
        )
        html = render(rows, [retry])
        self.assertIn("&lt;model&gt;", html)
        self.assertNotIn("PRIVATE", html)
        for repeated in (
            [retry, retry],
            [dict(retry, profile="x")],
            [dict(retry, attempt=3)],
            [dict(retry, image="x")],
        ):
            with self.assertRaises(ValueError):
                combine(rows, repeated)
        with self.assertRaises(ValueError):
            combine([r for r in rows if r["status"] != "manual"], [])
        for status in ("passed", "unsafe", "manual", "review"):
            with self.assertRaises(ValueError):
                combine([dict(rows[0], status=status), *rows[1:]], [retry])
