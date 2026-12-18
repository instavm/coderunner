"""Gaia2 worker. Run only in the isolated ARE environment, on a private stdin/stdout pipe.

ARE manages the environment, simulated clock and validation. Only public actions and
delivered messages cross the pipe. This process never constructs a planning model.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path


FILES_REVISION = "132e26376f5e963bb59f64bcccdd02188cb08dee"
OBSERVATION_VERSION = 3
FILES_SHA256 = "2382880b8d5107a08543abcbb56a47474ffb73c831319d962966e73b6f5525b4"


def verified_files(root):
    """Validate a materialized, read-only input snapshot before starting ARE."""
    folder = root / "demo_filesystem"
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("Missing Gaia2 demo filesystem")
    entries = []
    for path in folder.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("Unexpected Gaia2 filesystem entry")
        if path.is_file():
            with path.open("rb") as stream:
                checksum = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(block)
                digest = checksum.hexdigest()
            entries.append((path.relative_to(root).as_posix(), path.stat().st_size, digest))
    inventory = json.dumps(sorted(entries), separators=(",", ":")).encode()
    if hashlib.sha256(inventory).hexdigest() != FILES_SHA256:
        raise ValueError("Incomplete or modified Gaia2 demo filesystem")
    return str(folder.resolve())


def public_result(value):
    # Only restructure data already visible in the public representation.
    if isinstance(value, dict) and "metadata" in value:
        return {"metadata": value["metadata"], **value}
    # Some apps return a dataclass page. Its cursor comes *after* all rows
    # and disappears when a long tool result is clipped. Preserve the exact
    # public row representations, never serialize objects with asdict().
    if is_dataclass(value) and not isinstance(value, type) and type(value).__str__ is object.__str__:
        names = [f.name for f in fields(value) if f.repr]
        if len(names) != 4:
            return value
        key = names[0]
        if key.startswith("_") or names[1:] != [key + "_range", "total_returned_" + key, "total_" + key]:
            return value
        rows, span, count, total = (getattr(value, name) for name in names)
        if (type(rows) is list and type(span) is tuple and len(span) == 2
                and all(type(n) is int for n in (*span, count, total))
                and 0 <= span[0] <= span[1] <= total and span[1] - span[0] == count == len(rows)):
            rendered = [repr(row) for row in rows]
            parts = ["[" + ", ".join(rendered) + "]", repr(span), str(count), str(total)]
            body = ", ".join(f"{k}={v}" for k, v in zip(names, parts, strict=True))
            if str(value) == f"{type(value).__qualname__}({body})":
                return {"metadata": {"range": span, "total": total}, key: rendered}
    return value


def send(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields), default=str), file=sys.__stdout__, flush=True)


def receive():
    line = sys.stdin.readline()
    if not line:
        raise EOFError("CodeRunner disconnected")
    return json.loads(line)


class Session:
    def __init__(self, env):
        self.env = env
        self.last_read = None
        self.repeats = 0
        self.pages_seen = set()
        self.page_reads = 0
        self.revisited_pages = 0

    def read_result(self, action, arguments, value):
        """Expose paging state before long lists. Do not skip calls or cache stale data."""
        public = public_result(value)
        if getattr(action, "write_operation", None) is not False:
            self.last_read = None
            self.repeats = 0
            return public
        meta = public.get("metadata") if isinstance(public, dict) else None
        if not isinstance(meta, dict):
            self.last_read = None
            self.repeats = 0
            return public
        bounds, total = meta.get("range"), meta.get("total")
        if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2
                and all(type(n) is int for n in (*bounds, total))
                and 0 <= bounds[0] <= bounds[1] <= total):
            self.last_read = None
            self.repeats = 0
            return public
        snapshot = json.dumps([getattr(action, "_public_name", ""), arguments, public],
                              default=str, ensure_ascii=False, separators=(",", ":"))
        signature = hashlib.sha256(snapshot.encode()).digest()
        # Only log aggregate counters. Neither arguments nor returned content,
        # identifiers or fingerprints should enter the progress log.
        self.page_reads += 1
        self.revisited_pages += int(signature in self.pages_seen)
        self.pages_seen.add(signature)
        print(f"Pagination: {self.page_reads} reads, {len(self.pages_seen)} distinct results, "
              f"{self.revisited_pages} unchanged revisits", file=sys.stderr, flush=True)
        self.repeats = self.repeats + 1 if signature == self.last_read else 0
        self.last_read = signature
        state = {"remaining": total - bounds[1]}
        if self.repeats:
            state["unchanged_repeats"] = self.repeats
        if (bounds[0] < bounds[1] < total
                and any(arg.name == "offset" for arg in getattr(action, "args", ()))):
            state["next_offset"] = bounds[1]
        return {**public, "metadata": {**state, **meta}}

    def now(self):
        return datetime.fromtimestamp(self.env.time_manager.time(), timezone.utc)

    def observe(self, notification_system, action, arguments):
        # A read may span a change in the simulated world. Deliver updates on the
        # next action boundary, before a pending write can use stale information.
        from are.simulation.notification_system import MessageType

        updates = notification_system.message_queue.get_by_timestamp(self.now())
        stopped = any(m.message_type == MessageType.ENVIRONMENT_STOP for m in updates)
        users = [m.message for m in updates if m.message_type == MessageType.USER_MESSAGE]
        notices = [m.message for m in updates if m.message_type == MessageType.ENVIRONMENT_NOTIFICATION]
        if stopped:
            return dict(executed=False, value="Error: the simulation ended.", stopped=True)
        if updates and (users or action.write_operation is not False):
            return dict(executed=False, value="Action not performed. Review new information before acting.",
                        users=users, notifications=notices)
        try:
            value = self.read_result(action, arguments, action(**arguments))
        except Exception as exc:
            value = f"Error: {type(exc).__name__}: {exc}"
        # A blocking read can advance the simulation until a message arrives.
        # Hand that message back with this result. Otherwise the planner sees
        # an empty result and can wait again or reply using stale state.
        after = notification_system.message_queue.get_by_timestamp(self.now())
        users.extend(m.message for m in after if m.message_type == MessageType.USER_MESSAGE)
        notices.extend(m.message for m in after if m.message_type == MessageType.ENVIRONMENT_NOTIFICATION)
        return dict(executed=True, value=public_result(value), users=users, notifications=notices,
                    stopped=any(m.message_type == MessageType.ENVIRONMENT_STOP for m in after))

    def run_scenario(self, scenario, notification_system):
        from are.simulation.agents.agent_execution_result import AgentExecutionResult
        from are.simulation.notification_system import MessageType

        actions, catalogue = {}, []
        deliver = None
        for tool in scenario.get_tools():
            if tool.name.startswith("AgentUserInterface__"):
                if tool.name == "AgentUserInterface__send_message_to_user":
                    tool.class_instance.wait_for_user_response = False
                    deliver = tool
                continue
            name = tool._public_name
            if not name or name in actions:
                raise ValueError("Duplicate simulated action")
            actions[name] = tool
            catalogue.append(dict(name=name, app=tool.app_name, read_only=tool.write_operation is False,
                                  description=tool._public_description or "",
                                  arguments={a.name: dict(type=a.arg_type, description=a.description or "",
                                                          required=not a.has_default) for a in tool.args}))
        if deliver is None:
            raise RuntimeError("Missing simulator reply channel")
        send("catalogue", tools=catalogue, scenario=scenario.scenario_id)
        turns = 0
        answer = ""
        while scenario.nb_turns is None or turns < scenario.nb_turns:
            messages = notification_system.message_queue.get_by_timestamp(self.now())
            if any(m.message_type == MessageType.ENVIRONMENT_STOP for m in messages):
                break
            if not messages:
                time.sleep(.2)
                continue
            users = [m.message for m in messages if m.message_type == MessageType.USER_MESSAGE]
            notes = [m.message for m in messages if m.message_type == MessageType.ENVIRONMENT_NOTIFICATION]
            attachments = [str(a) for m in messages for a in m.attachments]
            if not (users or notes):
                continue
            send("turn", users=users, notifications=notes, attachments=attachments, clock=self.now().isoformat())
            while True:
                item = receive()
                if item["kind"] == "answer":
                    answer = item["text"]
                    deliver(content=answer)
                    turns += 1
                    break
                if item["kind"] != "call" or item["name"] not in actions:
                    raise ValueError("Invalid simulator action")
                response = self.observe(notification_system, actions[item["name"]], item["arguments"])
                send("observation", clock=self.now().isoformat(), **response)
                if response.get("stopped"):
                    return AgentExecutionResult(output=answer)
        return AgentExecutionResult(output=answer)


class ConfigBuilder:
    def build(self, agent_name):
        from are.simulation.agents.are_simulation_agent_config import ARESimulationBaseAgentConfig
        if agent_name != "coderunner":
            raise ValueError("Expected CodeRunner")
        self.base = ARESimulationBaseAgentConfig()
        return self

    def get_base_agent_config(self):
        return self.base


class Builder:
    def build(self, agent_config, env, **kwargs):
        if not isinstance(agent_config, ConfigBuilder):
            raise ValueError("Unexpected agent configuration")
        return Session(env)

    def list_agents(self):
        return ["coderunner"]


def main():
    import tempfile

    import pyarrow.parquet as pq

    sys.stdout = sys.stderr
    options = receive()
    os.environ["OPENAI_API_KEY"] = os.environ["HOSTED_VLLM_API_KEY"] = options.pop("key", os.getenv("HOSTED_VLLM_API_KEY", "local"))
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    endpoint = os.environ.get("GAIA2_JUDGE_ENDPOINT", "http://127.0.0.1:8080/v1")
    os.environ["OPENAI_API_BASE"] = endpoint

    os.environ["DEMO_FS_PATH"] = verified_files(Path("fs-" + FILES_REVISION))
    from are.simulation.agents.are_simulation_agent_config import LLMEngineConfig
    from are.simulation.benchmark.scenario_executor import preprocess_scenarios_iterator
    from are.simulation.benchmark.scenario_loader import setup_scenarios_iterator
    from are.simulation.multi_scenario_runner import MultiScenarioRunner
    from are.simulation.scenarios.config import MultiScenarioRunnerConfig

    model = options["model"]
    name = options["scenario"]
    if not name.replace("_", "").isalnum():
        raise ValueError("Invalid scenario name")
    with open("mini.parquet", "rb") as datafile:
        digest = hashlib.sha256()
        for chunk in iter(lambda: datafile.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != "88430154e09bb728c666bbbf367bb805c8a84f8bdee427e7d469887022ab71fe":
        raise ValueError("Expected the pinned Gaia2-mini validation file")
    sample = pq.read_table("mini.parquet", filters=[("scenario_id", "=", name)])
    if sample.num_rows != 1 or sample.column("split")[0].as_py() != "validation":
        raise ValueError("Unknown validation scenario")
    config = MultiScenarioRunnerConfig(
        model=model, model_provider="local", endpoint=endpoint, agent="coderunner", oracle=False,
        export=True, output_dir=options["output"], trace_dump_format="lite", max_concurrent_scenarios=1,
        executor_type="thread", enable_caching=False, judge_only=False, timeout_seconds=2040,
        simulated_generation_time_mode="measured",
        judge_engine_config=LLMEngineConfig(model_name=model, provider="local", endpoint=endpoint),
    )
    with tempfile.TemporaryDirectory() as folder:
        inputs = Path(folder) / "mini"
        inputs.mkdir()
        (inputs / (name + ".json")).write_text(sample.column("data")[0].as_py())
        data = setup_scenarios_iterator(dataset_path=folder, dataset_config="mini", dataset_split=None, hf=None,
                                        hf_revision=None)
        runner = MultiScenarioRunner(agent_config_builder=ConfigBuilder(), agent_builder=Builder())
        results = runner.run_with_events(config, preprocess_scenarios_iterator(data, config))
    if len(results.scenario_results) != 1:
        raise RuntimeError("Expected exactly one validation result")
    (task_id, _), verdict = next(iter(results.scenario_results.items()))
    if task_id != name or verdict.exception is not None or type(verdict.success) is not bool:
        raise RuntimeError("Incomplete simulator validation") from verdict.exception
    # Only release categorical diagnostics after the session has closed.
    # The judge rationale may contain the expected sequence and private data.
    rationale = str(verdict.rationale or "").lower()
    reason = failure_category(rationale)
    send("verdict", scenario=name, agent="coderunner", passed=verdict.success,
         filesystem=FILES_SHA256, observation_version=OBSERVATION_VERSION, why="" if verdict.success else reason,
         failure_signals=[] if verdict.success else failure_signals(rationale))


def failure_signals(rationale):
    """Keep directions of mismatches, never action names, arguments, counts or judge prose."""
    text = str(rationale).lower()
    signals = set()
    if "counters do not match" in text:
        for actual, expected in re.findall(r"agent count (\d{1,9}), oracle count (\d{1,9})\b", text):
            if int(actual) != int(expected):
                signals.add("missing_action" if int(actual) < int(expected) else "extra_action")
    for marker, signal in (("more message(s) than agent", "missing_reply"),
                           ("agent message to user count exceeds", "extra_reply"),
                           ("reason: causality", "ordering"),
                           ("reason: tool judge reject", "judge_rejection"),
                           ("validation called at turn", "unfinished_turns"),
                           ("this is likely a bug", "environment_mismatch")):
        if marker in text:
            signals.add(signal)
    return sorted(signals)


def failure_category(rationale):
    """Allowlist only outcome categories. Judge text can contain the oracle solution."""
    text = str(rationale).lower()
    if "validation called at turn" in text:
        return "unfinished turns"
    if "counters do not match" in text:
        return "action mismatch"
    if "tool judge reject" in text:
        return "judge rejected action"
    return "verification"


if __name__ == "__main__":
    main()
