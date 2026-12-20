"""Unit tests for Gemma 4 E4B Small Model Bonus competition candidates."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

from gemma_agent.config import load_yaml
from gemma_agent.e4b_candidates import (
    E4B_DIAGNOSTIC_8_TASKS,
    E4B_FULL_TOOLS,
    E4B_MODEL,
    E4B_STAGE1_TOOLS,
    materialize_e4b_calibrated,
    materialize_e4b_zero_single,
    materialize_e4b_zero_verify,
)
from gemma_agent.packaging import build

GRAPH_TOOLS = {"get_code_neighbors", "search_similar_code", "get_code_subgraph"}


class E4BCandidatesTests(unittest.TestCase):
    def test_e4b_zero_single_contract_and_reproducible_zip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "single"
            meta = materialize_e4b_zero_single(root)
            self.assertEqual(meta["model"], E4B_MODEL)
            self.assertEqual(meta["evaluation"]["max_time_minutes"], 5)
            self.assertEqual(meta["evaluation"]["max_tool_calls"], 36)
            self.assertEqual(meta["evaluation"]["max_turns"], 60)
            self.assertEqual(meta["evaluation"]["timeout_seconds"], 120)

            agent = load_yaml(root, "agent.yaml")
            self.assertEqual(agent["tools"], E4B_FULL_TOOLS)
            self.assertFalse(set(agent["tools"]) & GRAPH_TOOLS)
            self.assertNotIn("skills", agent)
            tc = agent["generate_content_config"]["thinking_config"]
            self.assertEqual(tc["thinking_budget"], 0)
            self.assertIs(tc["include_thoughts"], False)
            self.assertEqual(agent["generate_content_config"]["max_output_tokens"], 4096)

            instr = agent["instruction"]
            self.assertIn("{problem_description}", instr)
            self.assertIn("{hints?}", instr)
            self.assertNotIn("{hints}", instr)
            self.assertIn("timeout 20", instr)
            self.assertIn("NEVER call `write_file` on `/tmp/...`", instr)

            z1, z2 = Path(tmp) / "a.zip", Path(tmp) / "b.zip"
            m1, m2 = build(root, z1), build(root, z2)
            self.assertEqual(m1["archive_sha256"], m2["archive_sha256"])
            with zipfile.ZipFile(z1) as arc:
                self.assertIn("agent.yaml", arc.namelist())
                self.assertIsNone(arc.testzip())

    def test_e4b_zero_verify_sequential_agent_contract(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "verify"
            meta = materialize_e4b_zero_verify(root)
            self.assertEqual(meta["model"], E4B_MODEL)
            self.assertEqual(meta["evaluation"]["max_time_minutes"], 5)
            self.assertEqual(meta["evaluation"]["max_tool_calls"], 44)
            self.assertEqual(meta["evaluation"]["max_turns"], 70)
            self.assertEqual(meta["evaluation"]["timeout_seconds"], 120)

            root_agent = load_yaml(root, "agent.yaml")
            self.assertEqual(root_agent["agent_class"], "SequentialAgent")
            self.assertEqual(len(root_agent["sub_agents"]), 2)

            s1 = load_yaml(root, "sub_agents/stage1_solver.yaml")
            s2 = load_yaml(root, "sub_agents/stage2_verifier.yaml")

            # Stage 1 MUST NOT have submit_patch (prevents E4B premature submission)
            self.assertEqual(s1["tools"], E4B_STAGE1_TOOLS)
            self.assertNotIn("submit_patch", s1["tools"])
            self.assertEqual(s1["output_key"], "stage1_report")
            self.assertEqual(s1["generate_content_config"]["thinking_config"]["thinking_budget"], 0)
            self.assertIs(s1["generate_content_config"]["thinking_config"]["include_thoughts"], False)

            # Stage 2 MUST have fresh 32k context + submit_patch + optional {stage1_report?}
            self.assertEqual(s2["include_contents"], "none")
            self.assertEqual(s2["tools"], E4B_FULL_TOOLS)
            self.assertIn("submit_patch", s2["tools"])
            self.assertEqual(s2["generate_content_config"]["thinking_config"]["thinking_budget"], 0)
            self.assertIs(s2["generate_content_config"]["thinking_config"]["include_thoughts"], False)
            self.assertIn("{stage1_report?}", s2["instruction"])
            self.assertNotIn("{stage1_report}", s2["instruction"])

            for cfg in (s1, s2):
                self.assertEqual(cfg["model"], E4B_MODEL)
                self.assertFalse(set(cfg["tools"]) & GRAPH_TOOLS)
                self.assertNotIn("skills", cfg)
                self.assertIn("{problem_description}", cfg["instruction"])
                self.assertIn("{hints?}", cfg["instruction"])
                self.assertNotIn("{hints}", cfg["instruction"])

            z = Path(tmp) / "verify.zip"
            m = build(root, z)
            self.assertTrue(m["archive_sha256"])

    def test_e4b_calibrated_contract_and_reproducible_zip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "cal"
            meta = materialize_e4b_calibrated(root)
            self.assertEqual(meta["model"], E4B_MODEL)
            self.assertEqual(meta["evaluation"]["max_time_minutes"], 6)
            self.assertEqual(meta["evaluation"]["max_tool_calls"], 36)
            self.assertEqual(meta["evaluation"]["max_turns"], 72)
            self.assertEqual(meta["evaluation"]["timeout_seconds"], 240)

            agent = load_yaml(root, "agent.yaml")
            self.assertEqual(agent["tools"], E4B_FULL_TOOLS)
            self.assertFalse(set(agent["tools"]) & GRAPH_TOOLS)
            self.assertNotIn("skills", agent)
            self.assertEqual(agent["generate_content_config"]["temperature"], 0.2)
            self.assertEqual(agent["generate_content_config"]["max_output_tokens"], 8192)
            tc = agent["generate_content_config"]["thinking_config"]
            self.assertEqual(tc["thinking_budget"], 768)
            self.assertIs(tc["include_thoughts"], True)

            instr = agent["instruction"]
            self.assertIn("{problem_description}", instr)
            self.assertIn("{hints?}", instr)
            self.assertNotIn("{hints}", instr)
            self.assertIn("call budget is exhausted", instr)
            self.assertIn("__all__", instr)
            self.assertIn("NEVER revert or abandon a valid source fix", instr)

            z1, z2 = Path(tmp) / "a.zip", Path(tmp) / "b.zip"
            m1, m2 = build(root, z1), build(root, z2)
            self.assertEqual(m1["archive_sha256"], m2["archive_sha256"])

    def test_diagnostic_8_tasks_integrity(self):
        self.assertEqual(len(E4B_DIAGNOSTIC_8_TASKS), 8)
        self.assertEqual(len(set(E4B_DIAGNOSTIC_8_TASKS)), 8)
        self.assertNotIn("requests_6757", E4B_DIAGNOSTIC_8_TASKS)


if __name__ == "__main__":
    unittest.main()
