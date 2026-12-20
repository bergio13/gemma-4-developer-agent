"""CLI driver for the Gemma 4 E4B Small Model Bonus campaign."""

import argparse
import ast
import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import time
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from gemma_agent.a31_improvement import RECOVERY_REPAIR_INPUTS_FILE
from gemma_agent.config import file_digest
from gemma_agent.e4b_candidates import (
    E4B_CALIBRATED,
    E4B_CANDIDATE_NAMES,
    E4B_DIAGNOSTIC_8_TASKS,
    E4B_MODEL,
    E4B_MODEL_INPUT,
    E4B_ZERO_SINGLE,
    E4B_ZERO_VERIFY,
    build_all_e4b,
)
from gemma_agent.notebook_import import OFFICIAL_IMAGE, PINNED_WHEELHOUSE

OWNER = "giochelavaipiatti"
COMPETITION = "gemma-4-developer-agent"
DEADLINE = datetime(2026, 12, 2, 23, 59, tzinfo=timezone.utc)
CAMPAIGN = PROJECT / "experiments/campaign/e4b-small-model"
RECIPE_PATH = PROJECT / "docs" / RECOVERY_REPAIR_INPUTS_FILE


def _b64_zip(directory: Path, *, only_files: list[str] | None = None) -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        if only_files is not None:
            paths = [directory / rel for rel in only_files]
        else:
            paths = [
                p for p in sorted(directory.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
            ]
        for p in paths:
            rel = p.relative_to(directory).as_posix()
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_notebook(cells: list[tuple[str, str]], title: str) -> dict:
    nb_cells = []
    for idx, (kind, source) in enumerate(cells):
        if kind == "code":
            # Verify notebook Python syntax (allowing top-level await via wrapper)
            try:
                ast.parse(source)
            except SyntaxError:
                wrapped = "async def _nb_cell():\n" + "\n".join("    " + line for line in source.splitlines())
                ast.parse(wrapped)
        cell = {"cell_type": kind, "metadata": {}, "source": source}
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        nb_cells.append(cell)
    return {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "e4b_campaign_title": title,
        },
        "cells": nb_cells,
    }


def build_cpu_preflight_notebook(output_path: Path) -> Path:
    """Create a 0-GPU Kaggle notebook verifying E4B compilation, thinking config, and Stage 1->2 handoff."""
    single_b64 = _b64_zip(CAMPAIGN / "candidates" / E4B_ZERO_SINGLE)
    verify_b64 = _b64_zip(CAMPAIGN / "candidates" / E4B_ZERO_VERIFY)
    cal_b64 = _b64_zip(CAMPAIGN / "candidates" / E4B_CALIBRATED)
    single_sha = file_digest(PROJECT / "dist/e4b-zero-single/submission.zip")
    verify_sha = file_digest(PROJECT / "dist/e4b-zero-verify/submission.zip")
    cal_sha = file_digest(PROJECT / "dist/e4b-calibrated/submission.zip")

    setup_code = f'''import base64, io, json, os, subprocess, sys, zipfile
from pathlib import Path

WORK = Path("/kaggle/working/e4b_preflight")
WORK.mkdir(parents=True, exist_ok=True)

wheel_candidates = [
    Path("/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse"),
    Path("/kaggle/input/gemma-4-developer-agent-wheelhouse"),
]
WHEEL_DIR = next((p for p in wheel_candidates if p.is_dir()), None)
assert WHEEL_DIR is not None, f"Wheelhouse not found in {{wheel_candidates}}"
print("Using wheelhouse:", WHEEL_DIR)

pkgs = [
    "swegemma==0.2.11",
    "adk-submission==0.2.13",
    "adk-eval-core==0.1.0",
    "google-adk==1.36.1",
    "google-genai==2.11.0",
]
cmd = [sys.executable, "-m", "pip", "install", "--no-index", f"--find-links={{WHEEL_DIR}}", "--no-deps", *pkgs]
res = subprocess.run(cmd, capture_output=True, text=True)
if res.returncode != 0:
    cmd = [sys.executable, "-m", "pip", "install", "--no-index", f"--find-links={{WHEEL_DIR}}", *pkgs]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stdout[-2000:])
    print(res.stderr[-2000:])
    assert res.returncode == 0, "Wheelhouse pip install failed"
print("Organizer stack installed successfully.")

CAND_B64 = {{
    {E4B_ZERO_SINGLE!r}: {single_b64!r},
    {E4B_ZERO_VERIFY!r}: {verify_b64!r},
    {E4B_CALIBRATED!r}: {cal_b64!r},
}}
EXPECTED_ZIPS = {{
    {E4B_ZERO_SINGLE!r}: {single_sha!r},
    {E4B_ZERO_VERIFY!r}: {verify_sha!r},
    {E4B_CALIBRATED!r}: {cal_sha!r},
}}
for name, b64 in CAND_B64.items():
    dest = WORK / "candidates" / name
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(b64))) as z:
        z.extractall(dest)
print("Extracted E4B candidates:", list(CAND_B64))
'''

    verify_code = f'''import asyncio, json, subprocess, tarfile, tempfile
from pathlib import Path
from unittest.mock import patch
from importlib import metadata as importlib_metadata

from adk_submission import validate_directory
from adk_submission.discovery import discover_declared_models
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator
from swegemma.harness.agent_runner import run_agent_sandbox
from swegemma.models import Task

E4B_MODEL = {E4B_MODEL!r}
E4B_ZERO_SINGLE = {E4B_ZERO_SINGLE!r}
E4B_ZERO_VERIFY = {E4B_ZERO_VERIFY!r}
E4B_CALIBRATED = {E4B_CALIBRATED!r}

report = {{
    "versions": {{
        pkg: importlib_metadata.version(pkg)
        for pkg in ("swegemma", "adk-submission", "adk-eval-core", "google-adk", "google-genai")
    }},
    "validations": {{}},
    "contract_tests": {{}},
}}

limits, gen_constraints = build_submission_limits()

for name in (E4B_ZERO_SINGLE, E4B_ZERO_VERIFY, E4B_CALIBRATED):
    cdir = WORK / "candidates" / name
    validate_directory(cdir, limits=limits)
    models = set(discover_declared_models(cdir))
    assert models == {{E4B_MODEL}}, f"Unexpected models for {{name}}: {{models}}"
    report["validations"][name] = {{"validate_directory": "ok", "models": sorted(models)}}
    print(f"[PASS] Official validate_directory & single-model check: {{name}} -> {{sorted(models)}}")

SNAP_DIR = WORK / "snapshots"
SNAP_DIR.mkdir(parents=True, exist_ok=True)
SNAP_TGZ = SNAP_DIR / "demo_e4b.tgz"
with tempfile.TemporaryDirectory() as tmp:
    repo_dir = Path(tmp) / "repo"
    (repo_dir / "pkg").mkdir(parents=True)
    (repo_dir / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "pkg" / "calc.py").write_text("def add(a, b):\\n    return a - b\\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@t", "add", "-A"], cwd=repo_dir, check=True)
    subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@t", "commit", "-qm", "init"], cwd=repo_dir, check=True)
    with tarfile.open(SNAP_TGZ, "w:gz") as tar:
        for item in repo_dir.iterdir():
            tar.add(item, arcname=item.name)

(WORK / "dummy.jsonl").write_text("", encoding="utf-8")
(WORK / "wheels").mkdir(exist_ok=True)

async def run_contract(candidate_name: str, script: list, hints_text: str, tag: str):
    seen_calls = []
    idx = {{"i": 0}}

    async def scripted_generate(self, llm_request, stream=False):
        cfg = llm_request.config
        sys_instr = str(cfg.system_instruction) if cfg and cfg.system_instruction else ""
        tc = getattr(cfg, "thinking_config", None) if cfg else None
        tool_names = []
        if cfg and cfg.tools:
            for t in cfg.tools:
                for fd in getattr(t, "function_declarations", None) or []:
                    tool_names.append(fd.name)
        seen_calls.append({{
            "call": idx["i"],
            "sys_tail": sys_instr[-700:],
            "num_contents": len(llm_request.contents or []),
            "thinking_budget": getattr(tc, "thinking_budget", None) if tc else None,
            "include_thoughts": getattr(tc, "include_thoughts", None) if tc else None,
            "tool_names": sorted(tool_names),
        }})
        action = script[min(idx["i"], len(script) - 1)]
        idx["i"] += 1
        if action["type"] == "tool":
            part = types.Part(function_call=types.FunctionCall(name=action["name"], args=action["args"]))
            yield LlmResponse(content=types.Content(role="model", parts=[part]))
        else:
            part = types.Part(text=action["text"])
            yield LlmResponse(content=types.Content(role="model", parts=[part]))

    models_reg = {{E4B_MODEL: LiteLlm(model=f"openai/{{E4B_MODEL}}")}}
    task = Task(
        instance_id="demo_e4b",
        repo="demo/calc",
        base_commit="0" * 40,
        problem_statement="Fix pkg/calc.py add() so add(2, 3) returns 5 instead of -1.",
        hints_text=hints_text,
        patch="",
        test_patch="",
    )
    cfg = EvalConfig(
        tasks_path=WORK / "dummy.jsonl",
        snapshots_dir=SNAP_DIR,
        results_dir=WORK / f"tmp_{{tag}}",
        submission_dir=WORK / "candidates" / candidate_name,
        models=models_reg,
        sandbox="subprocess",
        timeout_seconds=60,
        max_time_minutes=2,
        max_tool_calls=20,
        max_turns=20,
        limits=limits,
        generation_constraints=gen_constraints,
        wheels_dir=WORK / "wheels",
        verbose=False,
    )
    ev = Evaluator(cfg)
    try:
        with patch.object(LiteLlm, "generate_content_async", scripted_generate):
            patch_text, error, trace = await run_agent_sandbox(ev.docker, ev.config, task, SNAP_TGZ)
        return patch_text, error, seen_calls
    finally:
        ev.docker.cleanup_all()

# Contract A: E4B-Zero-Single without hints + zero-think verification
p_a, err_a, calls_a = await run_contract(
    E4B_ZERO_SINGLE,
    [
        {{"type": "tool", "name": "edit_file", "args": {{"filepath": "pkg/calc.py", "old_string": "return a - b", "new_string": "return a + b"}}}},
        {{"type": "tool", "name": "submit_patch", "args": {{}}}},
        {{"type": "text", "text": "Done"}},
    ],
    hints_text="",
    tag="single_no_hints",
)
assert err_a is None, f"E4B-Zero-Single errored: {{err_a}}"
assert "return a + b" in (p_a or ""), f"Missing patch: {{p_a}}"
assert "Fix pkg/calc.py add()" in calls_a[0]["sys_tail"]
assert calls_a[0]["thinking_budget"] == 0, f"Expected thinking_budget=0, got {{calls_a[0]}}"
assert calls_a[0]["include_thoughts"] is False, f"Expected include_thoughts=False, got {{calls_a[0]}}"
report["contract_tests"]["e4b_zero_single_no_hints"] = {{"passed": True, "calls": len(calls_a), "thinking_budget": calls_a[0]["thinking_budget"]}}
print("[PASS] Contract A: E4B-Zero-Single zero-think + no hints")

# Contract B: E4B-Zero-Single with hints
p_b, err_b, calls_b = await run_contract(
    E4B_ZERO_SINGLE,
    [
        {{"type": "tool", "name": "edit_file", "args": {{"filepath": "pkg/calc.py", "old_string": "return a - b", "new_string": "return a + b"}}}},
        {{"type": "tool", "name": "submit_patch", "args": {{}}}},
        {{"type": "text", "text": "Done"}},
    ],
    hints_text="Hint: check minus vs plus.",
    tag="single_with_hints",
)
assert err_b is None and "Hint: check minus vs plus." in calls_b[0]["sys_tail"]
report["contract_tests"]["e4b_zero_single_with_hints"] = {{"passed": True, "calls": len(calls_b)}}
print("[PASS] Contract B: E4B-Zero-Single with hints")

# Contract C: E4B-Zero-Verify Stage 1 (no submit_patch!) edits & hands off -> Stage 2 verifies & keeps & submits
p_c, err_c, calls_c = await run_contract(
    E4B_ZERO_VERIFY,
    [
        {{"type": "tool", "name": "edit_file", "args": {{"filepath": "pkg/calc.py", "old_string": "return a - b", "new_string": "return a + b"}}}},
        {{"type": "text", "text": "FILES: pkg/calc.py\\nFIX: Changed a - b to a + b.\\nREPRO_CMD: python3 -c \\"import pkg.calc as c; assert c.add(2,3)==5\\"\\nRISKS: none"}},
        {{"type": "tool", "name": "run_command", "args": {{"command": "cd /workspace && git diff && python3 -c \\"import pkg.calc as c; assert c.add(2,3)==5\\""}}}},
        {{"type": "tool", "name": "submit_patch", "args": {{}}}},
        {{"type": "text", "text": "Done"}},
    ],
    hints_text="",
    tag="verify_keep_pass",
)
assert err_c is None, f"Contract C errored: {{err_c}}"
assert "return a + b" in (p_c or "")
assert "submit_patch" not in calls_c[0]["tool_names"], f"Stage 1 must NOT have submit_patch: {{calls_c[0]['tool_names']}}"
assert "submit_patch" in calls_c[2]["tool_names"], f"Stage 2 must have submit_patch: {{calls_c[2]['tool_names']}}"
assert calls_c[0]["thinking_budget"] == 0 and calls_c[2]["thinking_budget"] == 0
assert "Changed a - b to a + b." in calls_c[2]["sys_tail"], f"Stage 2 missing stage1_report: {{calls_c[2]}}"
assert calls_c[2]["num_contents"] <= 2, f"Stage 2 did not reset context! num_contents={{calls_c[2]['num_contents']}}"
report["contract_tests"]["e4b_zero_verify_keep_pass"] = {{
    "passed": True,
    "calls": len(calls_c),
    "stage1_tools": calls_c[0]["tool_names"],
    "stage2_tools": calls_c[2]["tool_names"],
    "stage2_num_contents": calls_c[2]["num_contents"],
}}
print("[PASS] Contract C: E4B-Zero-Verify Stage 1 -> Stage 2 handoff & monotonic pass")

# Contract D: E4B-Zero-Verify Stage 1 writes BUGGY fix -> Stage 2 catches & repairs it!
p_d, err_d, calls_d = await run_contract(
    E4B_ZERO_VERIFY,
    [
        {{"type": "tool", "name": "edit_file", "args": {{"filepath": "pkg/calc.py", "old_string": "return a - b", "new_string": "return a * b"}}}},
        {{"type": "text", "text": "FILES: pkg/calc.py\\nFIX: Changed to multiplication.\\nREPRO_CMD: python3 -c \\"import pkg.calc as c; assert c.add(2,3)==5\\"\\nRISKS: wrong op"}},
        {{"type": "tool", "name": "run_command", "args": {{"command": "cd /workspace && python3 -c \\"import pkg.calc as c; assert c.add(2,3)==5\\""}}}},
        {{"type": "tool", "name": "edit_file", "args": {{"filepath": "pkg/calc.py", "old_string": "return a * b", "new_string": "return a + b"}}}},
        {{"type": "tool", "name": "submit_patch", "args": {{}}}},
        {{"type": "text", "text": "Done"}},
    ],
    hints_text="",
    tag="verify_catch_repair",
)
assert err_d is None, f"Contract D errored: {{err_d}}"
assert "return a + b" in (p_d or "") and "return a * b" not in (p_d or ""), f"Stage 2 failed to repair patch: {{p_d}}"
report["contract_tests"]["e4b_zero_verify_catch_repair"] = {{"passed": True, "calls": len(calls_d)}}
print("[PASS] Contract D: E4B-Zero-Verify Stage 2 catches & repairs buggy Stage 1 patch")

# Contract E: E4B-Calibrated (think=768, include_thoughts=True, no hints + with hints)
p_e1, err_e1, calls_e1 = await run_contract(
    E4B_CALIBRATED,
    [
        {{"type": "tool", "name": "edit_file", "args": {{"filepath": "pkg/calc.py", "old_string": "return a - b", "new_string": "return a + b"}}}},
        {{"type": "tool", "name": "submit_patch", "args": {{}}}},
        {{"type": "text", "text": "Done"}},
    ],
    hints_text="",
    tag="calibrated_no_hints",
)
assert err_e1 is None and "return a + b" in (p_e1 or "")
assert calls_e1[0]["thinking_budget"] == 768, f"Expected thinking_budget=768, got {{calls_e1[0]}}"
assert calls_e1[0]["include_thoughts"] is True, f"Expected include_thoughts=True, got {{calls_e1[0]}}"
assert "Fix pkg/calc.py add()" in calls_e1[0]["sys_tail"]
p_e2, err_e2, calls_e2 = await run_contract(
    E4B_CALIBRATED,
    [
        {{"type": "tool", "name": "edit_file", "args": {{"filepath": "pkg/calc.py", "old_string": "return a - b", "new_string": "return a + b"}}}},
        {{"type": "tool", "name": "submit_patch", "args": {{}}}},
        {{"type": "text", "text": "Done"}},
    ],
    hints_text="Hint: check minus vs plus.",
    tag="calibrated_with_hints",
)
assert err_e2 is None and "Hint: check minus vs plus." in calls_e2[0]["sys_tail"]
report["contract_tests"]["e4b_calibrated"] = {{
    "passed": True,
    "thinking_budget": calls_e1[0]["thinking_budget"],
    "include_thoughts": calls_e1[0]["include_thoughts"],
}}
print("[PASS] Contract E: E4B-Calibrated (think=768, include_thoughts=True, with/without hints)")

report["all_passed"] = True
out_file = Path("/kaggle/working/e4b_preflight_report.json")
out_file.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
print(json.dumps(report, indent=2))
'''

    nb = _make_notebook(
        [
            ("markdown", "# Gemma 4 E4B Official Compiler & Contract Preflight (CPU-only, 0 GPU Quota)"),
            ("code", setup_code),
            ("code", verify_code),
        ],
        title="e4b-cpu-preflight",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return output_path


def build_gpu_diagnostic_notebook(
    output_path: Path,
    tasks: list[str],
    candidates: list[str],
    *,
    max_wall_minutes: float = 12.0,
) -> Path:
    """Create a wall-capped L4x4 paired E4B live diagnostic notebook."""
    cand_b64 = {name: _b64_zip(CAMPAIGN / "candidates" / name) for name in candidates}
    src_b64 = _b64_zip(PROJECT / "src")
    docs_b64 = _b64_zip(PROJECT / "docs", only_files=[RECOVERY_REPAIR_INPUTS_FILE])

    setup_code = f'''import base64, glob, importlib, io, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

RUN_START = time.monotonic()
MAX_WALL_SECONDS = {max_wall_minutes!r} * 60.0  # Strict wall-clock guard to protect remaining GPU quota

for _k, _v in {{
    "PYTHONDONTWRITEBYTECODE": "1",
    "TRANSFORMERS_NO_TF": "1",
    "TRANSFORMERS_NO_FLAX": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_ENGINE_READY_TIMEOUT_S": "1200",
    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1",
    "NCCL_DEBUG": "WARN",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "LITELLM_TELEMETRY": "False",
    "LITELLM_LOG": "WARNING",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "OTEL_SDK_DISABLED": "true",
    "OTEL_PYTHON_DISABLED": "true",
}}.items():
    os.environ[_k] = _v
os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
os.environ.setdefault("LOCAL_API_KEY", "EMPTY")

WORK = Path("/kaggle/working/e4b_gpu_diagnostic")
WORK.mkdir(parents=True, exist_ok=True)

gpu_check = subprocess.run(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
    capture_output=True, text=True, timeout=15, check=True,
)
gpu_names = gpu_check.stdout.strip().splitlines()
print("Detected GPUs:", gpu_names)
assert len(gpu_names) >= 1, "No GPUs detected"

def extract_b64(b64_str, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(b64_str))) as z:
        z.extractall(dest)

extract_b64({src_b64!r}, WORK / "src")
extract_b64({docs_b64!r}, WORK / "docs")
sys.path.insert(0, str(WORK / "src"))

CANDIDATES = {candidates!r}
TASKS = {tasks!r}
CAND_B64 = {cand_b64!r}
for name, b64 in CAND_B64.items():
    extract_b64(b64, WORK / "candidates" / name)

DATA_DIR = next(p for p in [
    Path("/kaggle/input/competitions/gemma-4-developer-agent"),
    Path("/kaggle/input/gemma-4-developer-agent"),
] if (p / "tasks.jsonl").is_file())
WHEEL_DIR = next(p for p in [
    Path("/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse"),
    Path("/kaggle/input/gemma-4-developer-agent-wheelhouse"),
] if p.is_dir())
MODEL_DIR = next(p for p in [
    Path("/kaggle/input/models/google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2"),
    Path("/kaggle/input/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2"),
] if (p / "config.json").is_file())

print("DATA_DIR :", DATA_DIR)
print("WHEEL_DIR:", WHEEL_DIR)
print("MODEL_DIR:", MODEL_DIR)

for _pattern in (
    "/usr/local/lib/python*/dist-packages/*cutlass*.pth",
    "/usr/local/lib/python*/site-packages/*cutlass*.pth",
):
    for _pth in glob.glob(_pattern):
        Path(_pth).unlink(missing_ok=True)
_tmp_wheels = Path("/tmp/gemma-e4b-wheelhouse")
_tmp_wheels.mkdir(exist_ok=True)
for _whl in sorted(WHEEL_DIR.glob("*.whl")):
    if "cutlass" in _whl.name.lower():
        continue
    _name = _whl.name.replace("cu128", "+cu128") if "cu128" in _whl.name and "+" not in _whl.name else _whl.name
    _target = _tmp_wheels / _name
    if not _target.exists():
        _target.symlink_to(_whl)
res = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--force-reinstall",
     *map(str, sorted(_tmp_wheels.glob("*.whl")))],
    capture_output=True, text=True,
)
if res.returncode != 0:
    print(res.stdout[-3000:])
    print(res.stderr[-3000:])
    raise RuntimeError("Failed to install pinned organizer wheelhouse")
importlib.invalidate_caches()
from gemma_agent.official import require_versions
print("Verified organizer versions:", require_versions())
print(f"Installed organizer stack in {{time.monotonic() - RUN_START:.1f}}s")
'''

    eval_code = '''import asyncio, json, statistics, time, zipfile
from pathlib import Path
from swegemma.models import load_tasks
from gemma_agent.official import make_evaluator, measured_task, start_server, stop_server_verified
from gemma_agent.environment_profiles import build_catalog, prepare_profile
from gemma_agent.prepared_evaluation import prepared_evaluation

print(f"Wall-clock safety cap: {MAX_WALL_SECONDS/60:.1f} min ({2*MAX_WALL_SECONDS/60:.1f} charged min max)")

recipe = json.loads((WORK / "docs" / "a31_holdout_cpu_repair_inputs.json").read_text(encoding="utf-8"))
supplemental_roots = {}
for src in recipe.get("public_sources", []) + recipe.get("private_sources", []):
    slug = src["ref"].split("/")[-1]
    for candidate_root in [
        Path("/kaggle/input/datasets") / src["ref"],
        Path("/kaggle/input") / slug,
    ]:
        if candidate_root.is_dir():
            supplemental_roots[src["label"]] = str(candidate_root)
            break

CATALOG_PATH = WORK / "wheel_catalog.json"
roots = {"competition": str(DATA_DIR / "wheels"), **supplemental_roots}
build_catalog(roots, recipe["wheel_inventories"], CATALOG_PATH)
print("Built offline wheel catalog from:", roots)

all_tasks = {t.instance_id: t for t in load_tasks(DATA_DIR / "tasks.jsonl")}
selected_tasks = [all_tasks[tid] for tid in TASKS]
print(f"Loaded {len(selected_tasks)} tasks for {len(CANDIDATES)} E4B candidates.")

profiles = {}
for t in selected_tasks:
    prof_dir = WORK / "profiles" / t.instance_id
    await prepare_profile(WORK / "candidates" / CANDIDATES[0], DATA_DIR, t.instance_id, CATALOG_PATH, prof_dir)
    profiles[t.instance_id] = prof_dir / "profile.json"
print(f"Prepared {len(profiles)} task profiles in {time.monotonic() - RUN_START:.1f}s")

server, models, adapters, startup_s = start_server(WORK / "candidates" / CANDIDATES[0], MODEL_DIR)
print(f"E4B vLLM server ready in {startup_s:.1f}s (total elapsed {time.monotonic() - RUN_START:.1f}s)")

RESULTS_JSONL = Path("/kaggle/working/e4b_diagnostic_results.jsonl")
RESULTS_DIR = WORK / "eval_runs"
records = []
stopped_early = False

def extract_e4b_telemetry(trace_dict):
    steps = (trace_dict or {}).get("steps") or []
    authors = []
    s1_calls = 0
    s2_calls = 0
    s2_activated = False
    s2_edited = False
    edit_calls = 0
    edit_errors = 0
    submit_called = False
    n_tools = 0
    for s in steps:
        for tc in s.get("tool_calls") or []:
            n_tools += 1
            fn = tc.get("function_name") or ""
            auth = (tc.get("extra") or {}).get("author") or ""
            if auth and (not authors or authors[-1] != auth):
                authors.append(auth)
            if auth == "stage1_solver":
                s1_calls += 1
            elif auth == "stage2_verifier":
                s2_activated = True
                s2_calls += 1
                if fn in ("edit_file", "write_file"):
                    s2_edited = True
            if fn == "edit_file":
                edit_calls += 1
            if fn == "submit_patch":
                submit_called = True
        obs = s.get("observation") or {}
        for res in obs.get("results") or []:
            content = str(res.get("content") or "")
            if '"error_type": "FileEditError"' in content or "FileEditError" in content:
                edit_errors += 1
    return {
        "authors_sequence": authors,
        "stage1_calls": s1_calls,
        "stage2_calls": s2_calls,
        "stage2_activated": s2_activated,
        "stage2_edited": s2_edited,
        "edit_file_calls": edit_calls,
        "edit_file_errors": edit_errors,
        "submit_called": submit_called,
        "tool_calls_traced": n_tools,
        "num_steps": len(steps),
    }

try:
    total = len(selected_tasks) * len(CANDIDATES)
    done = 0
    for idx, task in enumerate(selected_tasks):
        if time.monotonic() - RUN_START > MAX_WALL_SECONDS:
            print(f"[BUDGET GUARD] Stopping cleanly before {task.instance_id} at {time.monotonic() - RUN_START:.0f}s")
            stopped_early = True
            break
        rotated = CANDIDATES[idx % len(CANDIDATES):] + CANDIDATES[:idx % len(CANDIDATES)]
        for cname in rotated:
            if time.monotonic() - RUN_START > MAX_WALL_SECONDS:
                print(f"[BUDGET GUARD] Stopping cleanly before {cname}/{task.instance_id} at {time.monotonic() - RUN_START:.0f}s")
                stopped_early = True
                break
            done += 1
            cdir = WORK / "candidates" / cname
            out_dir = RESULTS_DIR / cname / task.instance_id
            out_dir.mkdir(parents=True, exist_ok=True)
            evaluator = make_evaluator(cdir, DATA_DIR, out_dir, models, adapters, sandbox="subprocess")
            t0 = time.perf_counter()
            try:
                with prepared_evaluation(evaluator, task, profiles[task.instance_id], out_dir):
                    raw = await measured_task(evaluator, task, index=done, total=total)
            except Exception as exc:
                raw = {
                    "instance_id": task.instance_id,
                    "resolved": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "agent_patch": "",
                    "phase_timings": {"competition_task_seconds": time.perf_counter() - t0},
                }
            finally:
                evaluator.docker.cleanup_all()

            telem = extract_e4b_telemetry(raw.get("trace"))
            comp_s = (raw.get("phase_timings") or {}).get("competition_task_seconds") or (time.perf_counter() - t0)
            row = {
                "candidate": cname,
                "instance_id": task.instance_id,
                "resolved": bool(raw.get("resolved")),
                "competition_task_seconds": round(float(comp_s), 2),
                "patch_len": len(raw.get("agent_patch") or ""),
                "agent_error": raw.get("agent_error"),
                "grading_error": raw.get("grading_error"),
                "error": raw.get("error"),
                **telem,
            }
            records.append(row)
            with RESULTS_JSONL.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\\n")
            print(
                f"[{done:2d}/{total}] {cname:16s} {task.instance_id:15s} "
                f"res={str(row['resolved']):5s} t={row['competition_task_seconds']:5.1f}s "
                f"tc={row['tool_calls_traced']:2d} (s1={row['stage1_calls']:2d}/s2={row['stage2_calls']:2d}) "
                f"ed={row['edit_file_calls']}/{row['edit_file_errors']}err "
                f"sub={row['submit_called']} patch={row['patch_len']:4d}",
                flush=True,
            )
finally:
    shutdown = stop_server_verified(server)
    print("Server shutdown:", shutdown)

summary = {
    "startup_seconds": round(startup_s, 1),
    "total_wall_seconds": round(time.monotonic() - RUN_START, 1),
    "stopped_early": stopped_early,
    "candidates": {},
}
for cname in CANDIDATES:
    crows = [r for r in records if r["candidate"] == cname]
    times = [r["competition_task_seconds"] for r in crows]
    solves = sum(r["resolved"] for r in crows)
    mean_t = statistics.mean(times) if times else 0.0
    proj_120_h = (startup_s + 120 * mean_t) / 3600.0
    summary["candidates"][cname] = {
        "tasks": len(crows),
        "resolved": solves,
        "resolve_rate": round(solves / max(1, len(crows)), 4),
        "mean_task_seconds": round(mean_t, 1),
        "median_task_seconds": round(statistics.median(times), 1) if times else 0.0,
        "projected_120_task_hours": round(proj_120_h, 2),
        "non_empty_patches": sum(r["patch_len"] > 0 for r in crows),
        "explicit_submits": sum(r["submit_called"] for r in crows),
        "stage2_activations": sum(r["stage2_activated"] for r in crows),
        "stage2_edits": sum(r["stage2_edited"] for r in crows),
        "edit_file_calls": sum(r["edit_file_calls"] for r in crows),
        "edit_file_errors": sum(r["edit_file_errors"] for r in crows),
    }

by_key = {(r["candidate"], r["instance_id"]): r["resolved"] for r in records}
pairs = {}
if len(CANDIDATES) >= 2:
    c0, c1 = CANDIDATES[0], CANDIDATES[1]
    common = [t for t in TASKS if (c0, t) in by_key and (c1, t) in by_key]
    gains = [t for t in common if by_key[(c1, t)] and not by_key[(c0, t)]]
    regs = [t for t in common if by_key[(c0, t)] and not by_key[(c1, t)]]
    pairs[f"{c0}-vs-{c1}"] = {"common": len(common), "gains": gains, "regressions": regs, "net": len(gains) - len(regs)}
summary["pairwise"] = pairs

SUMMARY_PATH = Path("/kaggle/working/e4b_diagnostic_summary.json")
SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")

ARCHIVE_PATH = Path("/kaggle/working/e4b_diagnostic_artifacts.zip")
with zipfile.ZipFile(ARCHIVE_PATH, "w", compression=zipfile.ZIP_DEFLATED) as z:
    if RESULTS_JSONL.is_file():
        z.write(RESULTS_JSONL, "e4b_diagnostic_results.jsonl")
    z.write(SUMMARY_PATH, "e4b_diagnostic_summary.json")
    for p in sorted(RESULTS_DIR.rglob("*")):
        if p.is_file() and p.suffix in (".json", ".patch", ".log"):
            z.write(p, p.relative_to(RESULTS_DIR).as_posix())

print("\\n=== E4B DIAGNOSTIC SUMMARY ===")
print(json.dumps(summary, indent=2))
'''

    nb = _make_notebook(
        [
            ("markdown", f"# Gemma 4 E4B Paired Live Diagnostic ({len(tasks)} tasks x {len(candidates)} candidates, max {max_wall_minutes}m wall)"),
            ("code", setup_code),
            ("code", eval_code),
        ],
        title="e4b-gpu-diagnostic",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return output_path


def launch_kaggle_notebook(notebook_path: Path, slug_prefix: str, *, gpu: bool, timeout_s: int, attach_supplements: bool) -> dict:
    from kaggle import api
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType

    recipe = json.loads(RECIPE_PATH.read_text(encoding="utf-8"))
    supplements = (recipe["public_sources"] + recipe.get("private_sources", [])) if attach_supplements else []
    slug = f"{slug_prefix}-{time.strftime('%m%d%H%M%S', time.gmtime())}"
    text = notebook_path.read_text(encoding="utf-8")
    if len(text.encode("utf-8")) >= 1_000_000:
        raise ValueError(f"Notebook source exceeds 1MB Kaggle upload limit: {len(text.encode('utf-8'))} bytes")

    req = ApiSaveKernelRequest()
    req.slug = f"{OWNER}/{slug}"
    req.new_title = slug
    req.text = text
    req.kernel_type = "notebook"
    req.language = "python"
    req.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    req.enable_gpu = gpu
    req.enable_tpu = False
    req.enable_internet = False
    req.is_private = True
    req.machine_shape = "NvidiaL4" if gpu else "None"
    req.docker_image = OFFICIAL_IMAGE
    req.session_timeout_seconds = timeout_s
    req.competition_data_sources = [COMPETITION]
    req.dataset_data_sources = [PINNED_WHEELHOUSE] + [f"{s['ref']}/{s['version']}" for s in supplements]
    req.model_data_sources = [E4B_MODEL_INPUT] if gpu else []

    with api.build_kaggle_client() as conn:
        resp = conn.kernels.kernels_api_client.save_kernel(req)
        d = resp.to_dict()
        if resp.error or not resp.ref:
            raise RuntimeError(f"Kaggle rejected notebook launch: {d}")
        return {
            "ref": resp.ref.removeprefix("/code/"),
            "slug": slug,
            "kernel_id": resp.kernel_id,
            "version_number": resp.version_number,
            "url": "https://www.kaggle.com/code/" + resp.ref.removeprefix("/code/"),
            "gpu": gpu,
            "source_bytes": len(text.encode("utf-8")),
            "launched_at_utc": datetime.now(timezone.utc).isoformat(),
        }


def submit_candidate(zip_path: Path, label: str, description: str) -> dict:
    from kaggle import api

    now = datetime.now(timezone.utc)
    if now >= DEADLINE:
        raise RuntimeError("Competition submission deadline has passed")
    if not zip_path.is_file():
        raise FileNotFoundError(zip_path)
    previous = api.competition_submissions(COMPETITION, page_size=20)
    terminal = {"COMPLETE", "ERROR", "FAILED", "CANCELLED", "CANCELED"}
    for item in previous or []:
        st = item.status.name.removeprefix("SUBMISSION_STATUS_")
        if st not in terminal:
            raise RuntimeError(f"Submission {item.ref} is still pending ({st})")
        dt = item.date if item.date.tzinfo else item.date.replace(tzinfo=timezone.utc)
        if dt.astimezone(timezone.utc).date() == now.date():
            raise RuntimeError("Today's daily submission slot has already been used")

    sha = file_digest(zip_path)
    msg = f"{label} ({sha[:12]}): {description}"
    resp = api.competition_submit(str(zip_path), msg, COMPETITION, quiet=True)
    if not resp.ref:
        raise RuntimeError(f"Submission failed: {resp.message}")
    receipt = {
        "label": label,
        "zip": str(zip_path.resolve()),
        "zip_sha256": sha,
        "ref": resp.ref,
        "message": resp.message,
        "submitted_at_utc": now.isoformat(),
    }
    receipt_path = CAMPAIGN / f"submission-{label.lower()}-{resp.ref}.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    p_cpu = sub.add_parser("cpu-preflight")
    p_cpu.add_argument("--build-only", action="store_true")
    p_gpu = sub.add_parser("gpu-diagnostic")
    p_gpu.add_argument("--tasks", type=int, default=8)
    p_gpu.add_argument("--candidates", nargs="+", default=[E4B_ZERO_SINGLE, E4B_ZERO_VERIFY])
    p_gpu.add_argument("--max-wall-minutes", type=float, default=12.0)
    p_gpu.add_argument("--slug-prefix", default="gemma-e4b-diag")
    p_gpu.add_argument("--build-only", action="store_true")
    p_sub = sub.add_parser("submit")
    p_sub.add_argument("candidate", choices=list(E4B_CANDIDATE_NAMES))
    p_sub.add_argument("--description", required=True)
    args = parser.parse_args()

    if args.cmd == "build":
        print(json.dumps(build_all_e4b(PROJECT), indent=2))
    elif args.cmd == "cpu-preflight":
        build_all_e4b(PROJECT)
        nb_path = CAMPAIGN / "notebooks" / "e4b_cpu_preflight.ipynb"
        build_cpu_preflight_notebook(nb_path)
        if args.build_only:
            print(json.dumps({"notebook": str(nb_path), "bytes": nb_path.stat().st_size}, indent=2))
        else:
            receipt = launch_kaggle_notebook(
                nb_path, "gemma-e4b-cpu-preflight", gpu=False, timeout_s=1800, attach_supplements=False
            )
            (CAMPAIGN / "cpu-preflight-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(receipt, indent=2))
    elif args.cmd == "gpu-diagnostic":
        build_all_e4b(PROJECT)
        tasks = list(E4B_DIAGNOSTIC_8_TASKS[: args.tasks])
        nb_path = CAMPAIGN / "notebooks" / f"{args.slug_prefix}_{len(tasks)}t.ipynb"
        build_gpu_diagnostic_notebook(nb_path, tasks, args.candidates, max_wall_minutes=args.max_wall_minutes)
        if args.build_only:
            print(json.dumps({
                "notebook": str(nb_path),
                "bytes": nb_path.stat().st_size,
                "tasks": tasks,
                "candidates": args.candidates,
                "max_wall_minutes": args.max_wall_minutes,
            }, indent=2))
        else:
            # Session timeout gives +4 min buffer for clean shutdown/archiving
            timeout_s = int((args.max_wall_minutes + 4.0) * 60)
            receipt = launch_kaggle_notebook(
                nb_path, f"{args.slug_prefix}-{len(tasks)}t", gpu=True, timeout_s=timeout_s, attach_supplements=True
            )
            (CAMPAIGN / f"{args.slug_prefix}-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(receipt, indent=2))
    elif args.cmd == "submit":
        summary = build_all_e4b(PROJECT)
        zip_path = Path(summary["candidates"][args.candidate]["zip"])
        receipt = submit_candidate(zip_path, args.candidate, args.description)
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
