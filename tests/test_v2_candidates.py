"""Unit tests for V1-Clean and V2-Rescue competition candidates."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
import zipfile

from gemma_agent.config import load_yaml, validate
from gemma_agent.packaging import build
from gemma_agent.v2_candidates import (
    BENCHMARK_22_VALID_TASKS,
    BENCHMARK_24_TASKS,
    NATIVE_TOOLS,
    V1_CLEAN,
    V2_RESCUE,
    V3_TURBO,
    V3_TURBO_RESCUE,
    V35_GOLD,
    V4_PRECISION,
    materialize_v1_clean,
    materialize_v2_rescue,
    materialize_v3_turbo,
    materialize_v3_turbo_rescue,
    materialize_v35_gold,
    materialize_v4_precision,
)

GRAPH_TOOLS = {"get_code_neighbors", "search_similar_code", "get_code_subgraph"}


class V2CandidatesTests(unittest.TestCase):
    def test_v1_clean_bundle_and_reproducible_zip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "v1"
            meta = materialize_v1_clean(root)
            self.assertEqual(meta["model"], "gemma-4-31b-it-qat-w4a16-ct")
            self.assertEqual(meta["evaluation"]["max_time_minutes"], 8)
            self.assertEqual(meta["evaluation"]["max_tool_calls"], 36)
            self.assertEqual(meta["evaluation"]["timeout_seconds"], 240)

            agent = load_yaml(root, "agent.yaml")
            self.assertEqual(agent["tools"], NATIVE_TOOLS)
            self.assertFalse(set(agent["tools"]) & GRAPH_TOOLS)
            self.assertNotIn("skills", agent)
            self.assertIn("{problem_description}", agent["instruction"])
            self.assertIn("{hints?}", agent["instruction"])
            # Guard against unguarded {hints}
            self.assertNotIn("{hints}", agent["instruction"])
            self.assertEqual(agent["generate_content_config"]["temperature"], 0.4)
            self.assertEqual(agent["generate_content_config"]["max_output_tokens"], 8192)
            self.assertEqual(
                agent["generate_content_config"]["thinking_config"]["thinking_budget"], 4096
            )

            z1 = Path(tmp) / "a.zip"
            z2 = Path(tmp) / "b.zip"
            m1 = build(root, z1)
            m2 = build(root, z2)
            self.assertEqual(m1["archive_sha256"], m2["archive_sha256"])
            with zipfile.ZipFile(z1) as arc:
                self.assertIn("agent.yaml", arc.namelist())
                self.assertIn("eval_config.yaml", arc.namelist())
                self.assertIsNone(arc.testzip())

    def test_v2_rescue_sequential_agent_contracts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "v2"
            meta = materialize_v2_rescue(root)
            self.assertEqual(meta["model"], "gemma-4-31b-it-qat-w4a16-ct")
            self.assertEqual(meta["evaluation"]["max_time_minutes"], 9)
            self.assertEqual(meta["evaluation"]["max_tool_calls"], 42)
            self.assertEqual(meta["evaluation"]["timeout_seconds"], 240)

            agent = load_yaml(root, "agent.yaml")
            self.assertEqual(agent["agent_class"], "SequentialAgent")
            self.assertEqual(len(agent["sub_agents"]), 2)

            primary = load_yaml(root, "sub_agents/primary_solver.yaml")
            rescue = load_yaml(root, "sub_agents/rescue_solver.yaml")
            self.assertEqual(primary["output_key"], "stage1_notes")
            self.assertEqual(primary["tools"], NATIVE_TOOLS)
            self.assertIn("submit_patch", primary["tools"])
            self.assertEqual(rescue["include_contents"], "none")
            self.assertEqual(rescue["tools"], NATIVE_TOOLS)
            self.assertEqual(rescue["generate_content_config"]["temperature"], 0.8)

            # Safe ADK optional templating check
            for cfg in (primary, rescue):
                instr = cfg["instruction"]
                self.assertIn("{problem_description}", instr)
                self.assertIn("{hints?}", instr)
                self.assertNotIn("{hints}", instr)
                self.assertNotIn("{stage1_notes}", instr)
            self.assertIn("{stage1_notes?}", rescue["instruction"])

            # Verify no relative ".." includes anywhere
            for p in root.rglob("*.yaml"):
                self.assertNotIn("..", p.read_text(encoding="utf-8"))

            z = Path(tmp) / "v2.zip"
            m = build(root, z)
            self.assertTrue(m["archive_sha256"])

    def test_benchmark_24_tasks_integrity(self):
        self.assertEqual(len(BENCHMARK_24_TASKS), 24)
        self.assertEqual(len(set(BENCHMARK_24_TASKS)), 24)
        self.assertNotIn("requests_6757", BENCHMARK_24_TASKS)
        repos = [re.split(r"_", t)[0] for t in BENCHMARK_24_TASKS]
        self.assertEqual(repos.count("fastapi"), 10)
        self.assertEqual(repos.count("rich"), 10)
        self.assertEqual(repos.count("requests"), 3)
        self.assertEqual(repos.count("httpx"), 1)

    def test_v3_turbo_and_turbo_rescue_contracts(self):
        with TemporaryDirectory() as tmp:
            r3 = Path(tmp) / "v3"
            m3 = materialize_v3_turbo(r3)
            self.assertEqual(m3["evaluation"]["max_time_minutes"], 7)
            self.assertEqual(m3["evaluation"]["max_tool_calls"], 36)
            a3 = load_yaml(r3, "agent.yaml")
            self.assertEqual(a3["generate_content_config"]["thinking_config"]["thinking_budget"], 2048)
            self.assertEqual(a3["generate_content_config"]["temperature"], 0.5)
            self.assertIn("timeout 20", a3["instruction"])
            self.assertIn("NEVER call `write_file` on `/tmp/...`", a3["instruction"])
            self.assertIn("{problem_description}", a3["instruction"])
            self.assertIn("{hints?}", a3["instruction"])
            self.assertNotIn("{hints}", a3["instruction"])

            r3r = Path(tmp) / "v3r"
            m3r = materialize_v3_turbo_rescue(r3r)
            self.assertEqual(m3r["evaluation"]["max_time_minutes"], 7.5)
            self.assertEqual(m3r["evaluation"]["max_tool_calls"], 38)
            p1 = load_yaml(r3r, "sub_agents/primary_solver.yaml")
            p2 = load_yaml(r3r, "sub_agents/rescue_solver.yaml")
            self.assertEqual(p1["generate_content_config"]["thinking_config"]["thinking_budget"], 2048)
            self.assertEqual(p2["generate_content_config"]["thinking_config"]["thinking_budget"], 2048)
            self.assertEqual(p2["include_contents"], "none")
            self.assertIn("{stage1_notes?}", p2["instruction"])
            self.assertNotIn("{stage1_notes}", p2["instruction"])
            self.assertEqual(len(BENCHMARK_22_VALID_TASKS), 22)

            r35 = Path(tmp) / "v35"
            m35 = materialize_v35_gold(r35)
            self.assertEqual(m35["evaluation"]["max_time_minutes"], 7.5)
            self.assertEqual(m35["evaluation"]["max_tool_calls"], 36)
            a35 = load_yaml(r35, "agent.yaml")
            self.assertEqual(a35["generate_content_config"]["thinking_config"]["thinking_budget"], 3072)
            self.assertEqual(a35["generate_content_config"]["temperature"], 0.4)
            self.assertIn("timeout 20", a35["instruction"])
            self.assertIn("{problem_description}", a35["instruction"])
            self.assertIn("{hints?}", a35["instruction"])
            self.assertNotIn("{hints}", a35["instruction"])

    def test_v4_precision_contract_and_reproducible_zip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "v4"
            meta = materialize_v4_precision(root)
            self.assertEqual(meta["model"], "gemma-4-31b-it-qat-w4a16-ct")
            self.assertEqual(meta["evaluation"]["max_time_minutes"], 8)
            self.assertEqual(meta["evaluation"]["max_tool_calls"], 28)
            self.assertEqual(meta["evaluation"]["max_turns"], 64)
            self.assertEqual(meta["evaluation"]["timeout_seconds"], 240)

            agent = load_yaml(root, "agent.yaml")
            self.assertEqual(agent["tools"], NATIVE_TOOLS)
            self.assertFalse(set(agent["tools"]) & GRAPH_TOOLS)
            self.assertNotIn("skills", agent)
            self.assertEqual(agent["generate_content_config"]["temperature"], 0.2)
            self.assertEqual(agent["generate_content_config"]["max_output_tokens"], 8192)
            self.assertEqual(agent["generate_content_config"]["thinking_config"]["thinking_budget"], 4096)
            self.assertIs(agent["generate_content_config"]["thinking_config"]["include_thoughts"], True)
            self.assertIn("{problem_description}", agent["instruction"])
            self.assertIn("{hints?}", agent["instruction"])
            self.assertNotIn("{hints}", agent["instruction"])
            self.assertIn("28 tool calls", agent["instruction"])
            self.assertIn("call budget is exhausted", agent["instruction"])
            self.assertIn("__all__", agent["instruction"])
            self.assertIn("NEVER revert or abandon a valid source fix", agent["instruction"])

            z1, z2 = Path(tmp) / "a.zip", Path(tmp) / "b.zip"
            m1, m2 = build(root, z1), build(root, z2)
            self.assertEqual(m1["archive_sha256"], m2["archive_sha256"])

    def test_config_rejects_invalid_include_contents(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "bad"
            materialize_v2_rescue(root)
            rescue_path = root / "sub_agents/rescue_solver.yaml"
            rescue_path.write_text(
                rescue_path.read_text(encoding="utf-8").replace("include_contents: none", "include_contents: invalid"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                validate(root)


if __name__ == "__main__":
    unittest.main()
