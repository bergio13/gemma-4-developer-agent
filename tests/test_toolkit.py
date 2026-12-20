"""Local tests use tiny repositories; never download snapshots or model weights."""

import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "submission/skills/repair-tools/scripts"))
sys.dont_write_bytecode = True

from common import contained, emit, run
from navigation import search, symbols
from patch_inspection import inspect, protected
from verification import syntax, test as verify_test
from gemma_agent.config import MAX_SIZE, validate, load_yaml
from gemma_agent.evaluation import quota_estimate
from gemma_agent.packaging import build
from gemma_agent.preparation import split_tasks, prepare
from gemma_agent.reporting import normalize_result, report, compare


class TemporaryCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path


class NavigationTests(TemporaryCase):
    def test_hidden_and_executable_examples_are_included(self):
        self.write(".github/workflows/task.yml", "anchor: value")
        self.write("docs_src/example.py", "def anchor():\n    pass\n")
        self.write(".git/hidden", "anchor")
        self.write("node_modules/excluded.js", "anchor")
        result = search(self.root, ["anchor"])
        self.assertEqual({h["path"] for h in result["matches"]},
                         {".github/workflows/task.yml", "docs_src/example.py"})
        self.assertFalse(result["truncated"])

    def test_search_limits_and_literals(self):
        self.write("a.py", "[literal]\n" * 40)
        result = search(self.root, ["[literal]"], max_results=3)
        self.assertEqual(len(result["matches"]), 3)
        self.assertTrue(result["truncated"])
        self.write("b.py", "[literal]")
        self.assertLessEqual(search(self.root, ["[literal]"], max_files=1)["files_scanned"], 1)
        for kwargs in ({"max_results": 0}, {"max_seconds": 100}, {"max_files": 99999}):
            with self.assertRaises(ValueError):
                search(self.root, ["x"], **kwargs)

    def test_binary_and_large_files_skipped(self):
        (self.root / "binary").write_bytes(b"anchor\0")
        self.write("large", "anchor" * 50000)
        self.assertEqual(search(self.root, ["anchor"])["matches"], [])

    def test_path_traversal_rejected(self):
        for path in ("../outside", "a/../../b", "/etc/passwd", "C:\\outside", "..\\outside"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                contained(self.root, path)

    def test_symlinks_are_not_followed(self):
        outside = self.write("outside.py", "anchor")
        link = self.root / "link.py"
        try:
            link.symlink_to(outside)
        except OSError:
            self.skipTest("OS does not permit creating symlinks")
        with self.assertRaises(ValueError):
            contained(self.root, "link.py")
        self.assertEqual([h["path"] for h in search(self.root, ["anchor"])["matches"]], ["outside.py"])

    def test_python_symbols(self):
        self.write("source.py", "class Anchor:\n    async def repair(self):\n        return 1\n")
        result = symbols(self.root, "source.py", "repair")
        self.assertEqual(result["symbols"][0]["line"], 2)

    def test_json_output_bounded_even_with_escaped_content(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            emit({"text": "\0\\\"" * 5000})
        self.assertLessEqual(len(output.getvalue().strip()), 4800)
        self.assertTrue(json.loads(output.getvalue())["truncated"])

    def test_runpy_transport_from_an_unrelated_directory(self):
        self.write(".github/source.py", "anchor = 1\n")
        script = ROOT / "submission/skills/repair-tools/scripts/toolkit.py"
        command = ("import runpy,sys; "
                   f"sys.argv=[{str(script)!r},'search','--root',{str(self.root)!r},'--term','anchor']; "
                   f"runpy.run_path({str(script)!r}, run_name='__main__')")
        result = subprocess.run([sys.executable, "-I", "-B", "-c", command],
                                cwd=self.root.parent, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["matches"][0]["path"], ".github/source.py")


class ProcessTests(TemporaryCase):
    def test_output_is_drained_and_capped(self):
        result = run([sys.executable, "-c", "print('x'*200000)"], self.root, 5, 200)
        self.assertEqual(result["exit_code"], 0)
        self.assertLessEqual(len(result["output"]), 200)
        self.assertTrue(result["truncated"])

    def test_timeout_kills_child(self):
        marker = self.root / "leaked.txt"
        child = "import time; from pathlib import Path; time.sleep(2); Path('leaked.txt').write_text('leak')"
        parent = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{child!r}]); print('ready',flush=True); time.sleep(20)"
        result = run([sys.executable, "-c", parent], self.root, 0.5)
        self.assertTrue(result["timed_out"])
        time.sleep(2.2)
        self.assertFalse(marker.exists())

    @unittest.skipIf(os.name == "nt", "POSIX process-group behavior")
    def test_exited_parent_cannot_leave_stdout_child(self):
        child = "import time; time.sleep(2); open('leaked.txt','w').write('leak')"
        result = run([sys.executable, "-c", f"import subprocess,sys; subprocess.Popen([sys.executable,'-c',{child!r}])"], self.root, 0.3)
        self.assertTrue(result["timed_out"])
        time.sleep(2.1)
        self.assertFalse((self.root / "leaked.txt").exists())

    def test_syntax_does_not_import_or_write_bytecode(self):
        self.write("source.py", "raise RuntimeError('must not execute')\n")
        self.assertTrue(syntax(self.root, ["source.py"])["ok"])
        self.assertFalse((self.root / "__pycache__").exists())
        self.write("source.py", "def broken(\n")
        self.assertFalse(syntax(self.root, ["source.py"])["ok"])

    def test_suite_and_traversal_targets_rejected(self):
        self.write("tests/test_a.py", "def test_a(): pass")
        for targets in (["tests"], ["."], ["../test_a.py"], ["--collect-only"]):
            with self.assertRaises(ValueError):
                verify_test(self.root, targets)


class PatchTests(TemporaryCase):
    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)

    def baseline(self):
        self.git("init", "-q")
        self.git("config", "user.name", "Toolkit Test")
        self.git("config", "user.email", "test@example.invalid")
        self.write("package/module.py", "value = 1\n")
        self.write("tests/test_module.py", "assert True\n")
        self.git("add", ".")
        self.git("commit", "-qm", "baseline")

    def test_protected_paths_match_documented_policy(self):
        for path in ("tests/a.py", "test/a.py", "testing/a.py", "src/test_a.py", "src/a_test.py",
                     "conftest.py", "pyproject.toml", "src/hook.pth", "setup.cfg", "pytest.ini"):
            self.assertTrue(protected(path), path)
        for path in ("docs_src/tutorial.py", ".github/workflows/tests.yml", "package/module.py", "tests/data.json"):
            self.assertFalse(protected(path), path)

    def test_new_file_and_whitespace_without_index_mutation(self):
        self.baseline()
        before = self.git("ls-files", "--stage").stdout
        self.write("package/new file.py", "answer = 42 \n")
        result = inspect(self.root)
        self.assertTrue(result["eligible_change"])
        self.assertTrue(result["files"][0]["new"])
        self.assertEqual(result["files"][0]["whitespace_lines"], [1])
        self.assertEqual(self.git("ls-files", "--stage").stdout, before)

    def test_protected_only_and_artifact_only_are_not_eligible(self):
        self.baseline()
        self.write("tests/test_module.py", "assert False\n")
        self.write("repro.py", "print('scratch')\n")
        result = inspect(self.root)
        self.assertFalse(result["eligible_change"])

    def test_staged_new_file_and_deleted_implementation(self):
        self.baseline()
        self.write("package/new.py", "x = 1\n")
        self.git("add", "package/new.py")
        (self.root / "package/module.py").unlink()
        result = inspect(self.root)
        self.assertTrue(result["eligible_change"])
        self.assertEqual(len(result["files"]), 2)
        self.assertTrue(next(p for p in result["files"] if p["path"] == "package/new.py")["new"])

    def test_harness_tag_prevents_hiding_committed_changes(self):
        self.baseline()
        self.git("tag", "_swegemma_baseline")
        self.write("package/module.py", "value = 2\n")
        self.git("commit", "-qam", "agent change")
        result = inspect(self.root)
        self.assertEqual(result["baseline"], "_swegemma_baseline")
        self.assertTrue(result["eligible_change"])


class PackagingTests(TemporaryCase):
    def source(self):
        destination = self.root / "candidate"
        shutil.copytree(ROOT / "submission", destination, ignore=shutil.ignore_patterns("__pycache__"))
        return destination

    def test_reproducible_archive_and_external_manifest(self):
        source = self.source()
        first, second = self.root / "first.zip", self.root / "second.zip"
        a, b = build(source, first), build(source, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertEqual(a["identity"], b["identity"])
        self.assertTrue(first.with_suffix(".manifest.json").exists())
        with zipfile.ZipFile(first) as archive:
            self.assertIn("agent.yaml", archive.namelist())
            self.assertNotIn("submission/agent.yaml", archive.namelist())
            self.assertFalse(any(name.endswith("manifest.json") for name in archive.namelist()))

    def test_invalid_extensions_roots_model_and_size(self):
        source = self.source()
        bad = source / "bad.bin"
        bad.write_bytes(b"x")
        with self.assertRaises(ValueError):
            validate(source)
        bad.unlink()
        (source / "root_agent.yaml").write_text("{}")
        with self.assertRaises(ValueError):
            validate(source)
        (source / "root_agent.yaml").unlink()
        agent = source / "agent.yaml"
        text = agent.read_text()
        agent.write_text(text.replace("gemma-4-12b-it-qat-w4a16-ct", "unpermitted-model"))
        with self.assertRaises(ValueError):
            validate(source)
        agent.write_text(text)
        nested = text + "\nsub_agents:\n  - agent_class: LlmAgent\n    name: second\n    model: gemma-4-31b-it-qat-w4a16-ct\n"
        agent.write_text(nested)
        with self.assertRaises(ValueError):
            validate(source)
        agent.write_text(text)
        with mock.patch("gemma_agent.config.MAX_SIZE", 10), self.assertRaises(ValueError):
            validate(source)

    def test_include_traversal_cycle_and_symlink(self):
        source = self.source()
        path = source / "configs/sampling.yaml"
        for text in ("!include ../outside.yaml", "!include configs/sampling.yaml"):
            path.write_text(text)
            with self.assertRaises(ValueError):
                load_yaml(source, "configs/sampling.yaml")

    def test_candidate_variants_keep_matching_budgets(self):
        source = self.source()
        helper = prepare(source, self.root / "helper", "helpers")
        workflow = prepare(source, self.root / "workflow", "workflow", "gemma-4-31b-it-qat-w4a16-ct")
        self.assertEqual(helper["evaluation"], workflow["evaluation"])
        self.assertFalse((self.root / "workflow/skills").exists())
        self.assertEqual(workflow["model"], "gemma-4-31b-it-qat-w4a16-ct")


class EvaluationTests(TemporaryCase):
    def test_grouped_reproducible_split_and_smoke_retention(self):
        tasks = [{"instance_id": f"{repo}-{commit}-{i}", "repo": repo, "base_commit": str(commit)}
                 for repo in ("a", "b") for commit in range(5) for i in range(2)]
        smoke = ["a-0-0", "b-0-0"]
        split = split_tasks(tasks, smoke)
        self.assertEqual(split, split_tasks(list(reversed(tasks)), smoke))
        self.assertTrue(set(smoke) <= set(split["development"]))
        self.assertTrue(set(smoke) <= set(split["initial"]))
        for task in tasks:
            same_group = {t["instance_id"] for t in tasks if (t["repo"], t["base_commit"]) == (task["repo"], task["base_commit"])}
            if task["instance_id"] in split["holdout"]:
                self.assertTrue(same_group <= set(split["holdout"]))
        self.assertEqual(len(split["holdout"]), 4)

    def test_single_group_repo_stays_in_development(self):
        tasks = [{"instance_id": str(i), "repo": "r", "base_commit": "one"} for i in range(3)]
        self.assertEqual(split_tasks(tasks, ["0", "1"])["holdout"], [])

    def test_malformed_results_and_quota_rejected(self):
        good = {"resolved": False, "duration_seconds": 1.0, "agent_patch": "", "error": "snapshot setup failure"}
        self.assertEqual(normalize_result(good, "id")["status"], "setup_failure")
        for field, value in (("resolved", "false"), ("duration_seconds", float("nan")), ("agent_patch", [])):
            bad = {**good, field: value}
            with self.assertRaises(ValueError):
                normalize_result(bad, "id")
        self.assertFalse(quota_estimate(10, 1, 1200, 600)["fits"])
        self.assertTrue(quota_estimate(2, 5, 1200, 600)["fits"])

    def make_run(self, name, rows, ids=("a", "b")):
        directory = self.root / name
        directory.mkdir()
        metadata = {"task_ids": list(ids), "evaluation": {"max_time_minutes": 4}, "dataset_sha256": "hash",
                    "versions": {"swegemma": "pinned"}, "sandbox": "subprocess", "startup_seconds": 3,
                    "panel": "development", "initial_panel_size": 1, "identity": name, "status": "complete"}
        (directory / "run.json").write_text(json.dumps(metadata))
        (directory / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        return directory

    def row(self, task, solved=False):
        return {"instance_id": task, "resolved": solved, "status": "solved" if solved else "empty_patch",
                "duration_seconds": 2, "empty_patch": not solved}

    def test_report_keeps_missing_tasks_and_malformed_lines(self):
        directory = self.make_run("run", [self.row("a")])
        with (directory / "results.jsonl").open("a") as stream:
            stream.write("\n{bad json")
        result = report(directory)
        self.assertEqual(result["tasks"], 2)
        self.assertEqual(result["missing"], ["b"])
        self.assertEqual(len(result["malformed_lines"]), 1)

    def test_compare_gains_regressions_and_budget_matching(self):
        baseline = self.make_run("baseline", [self.row("a", True), self.row("b")])
        candidate = self.make_run("candidate", [self.row("a"), self.row("b", True)])
        result = compare(baseline, candidate)
        self.assertEqual(result["gains"], ["b"])
        self.assertEqual(result["regressions"], ["a"])
        self.assertFalse(result["eligible_for_promotion"])
        metadata = json.loads((candidate / "run.json").read_text())
        metadata["evaluation"]["max_time_minutes"] = 5
        (candidate / "run.json").write_text(json.dumps(metadata))
        with self.assertRaises(ValueError):
            compare(baseline, candidate)

    def test_promotion_requires_improvement_and_complete_larger_panel(self):
        baseline = self.make_run("baseline", [self.row("a"), self.row("b")])
        candidate = self.make_run("candidate", [self.row("a", True), self.row("b")])
        # Historical two-task results remain readable but cannot qualify for promotion.
        self.assertFalse(compare(baseline, candidate)["eligible_for_promotion"])
        (candidate / "results.jsonl").write_text(json.dumps(self.row("a", True)))
        self.assertFalse(compare(baseline, candidate)["eligible_for_promotion"])

    def test_evaluation_writes_each_failure_and_success_and_stops_server(self):
        from gemma_agent.evaluation import evaluate
        data = self.root / "data"
        tasks = [{"instance_id": i, "repo": "r", "base_commit": "base", "patch": "REFERENCE_ONLY"}
                 for i in ("a", "b")]
        self.write("data/tasks.jsonl", "\n".join(json.dumps(t) for t in tasks))
        panels = self.write("panels.json", json.dumps(split_tasks(tasks, ["a", "b"])))
        source = self.root / "source"
        shutil.copytree(ROOT / "submission", source)
        result_dir = self.root / "run"
        args = SimpleNamespace(data_dir=data, agent_dir=source, output=result_dir, split=panels,
                               panel="smoke", promotion=None, timing_run=None, remaining_hours=5,
                               model_path=self.root / "model", sandbox="subprocess")
        official_module = ModuleType("swegemma.models")
        official_module.load_tasks = lambda path: [SimpleNamespace(instance_id=i) for i in ("a", "b")]
        evaluator = SimpleNamespace(evaluate_task=mock.AsyncMock(side_effect=[
            RuntimeError("container setup failed"),
            {"resolved": True, "duration_seconds": 1, "agent_patch": "implementation patch"}]))
        server = mock.Mock()
        with mock.patch.dict(sys.modules, {"swegemma": ModuleType("swegemma"), "swegemma.models": official_module}), \
             mock.patch("gemma_agent.evaluation.require_versions", return_value={"swegemma": "test-only"}), \
             mock.patch("gemma_agent.evaluation.start_server", return_value=(server, None, None, 1)), \
             mock.patch("gemma_agent.evaluation.make_evaluator", return_value=evaluator), \
             mock.patch("gemma_agent.evaluation.build", side_effect=lambda s, o, official: build(s, o)):
            result = evaluate(args)
        server.stop.assert_called_once()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(report(result_dir)["verified_solves"], 1)
        self.assertEqual(report(result_dir)["completed"], 2)
        self.assertNotIn("REFERENCE_ONLY", (result_dir / "run.json").read_text())


if __name__ == "__main__":
    unittest.main()
