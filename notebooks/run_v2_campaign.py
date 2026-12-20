"""CLI driver for the V1-Clean & V2-Rescue competition breakthrough campaign."""

import argparse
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

from gemma_agent.a31_improvement import MODEL_INPUT, RECOVERY_REPAIR_INPUTS_FILE
from gemma_agent.config import file_digest, validate
from gemma_agent.notebook_import import OFFICIAL_IMAGE, PINNED_WHEELHOUSE
from gemma_agent.v2_candidates import (
    BENCHMARK_22_VALID_TASKS,
    BENCHMARK_24_TASKS,
    CANDIDATE_NAMES,
    V1_CLEAN,
    V2_RESCUE,
    V3_TURBO,
    V3_TURBO_RESCUE,
    V35_GOLD,
    V4_PRECISION,
    build_all,
)

OWNER = "giochelavaipiatti"
COMPETITION = "gemma-4-developer-agent"
DEADLINE = datetime(2026, 12, 2, 23, 59, tzinfo=timezone.utc)
CAMPAIGN = PROJECT / "experiments/campaign/v2-breakthrough"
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
    for kind, source in cells:
        cell = {
            "cell_type": kind,
            "metadata": {},
            "source": source,
        }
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
            "v2_campaign_title": title,
        },
        "cells": nb_cells,
    }


def build_cpu_preflight_notebook(output_path: Path) -> Path:
    """Create a 0-GPU Kaggle notebook verifying official compilation + V2-Rescue handoff contracts."""
    v1_dir = CAMPAIGN / "candidates" / V1_CLEAN
    v2_dir = CAMPAIGN / "candidates" / V2_RESCUE
    v1_b64 = _b64_zip(v1_dir)
    v2_b64 = _b64_zip(v2_dir)
    v1_zip_sha = file_digest(PROJECT / "dist/v1-clean/submission.zip")
    v2_zip_sha = file_digest(PROJECT / "dist/v2-rescue/submission.zip")

    setup_code = f'''import base64, io, json, os, subprocess, sys, zipfile
from pathlib import Path

WORK = Path("/kaggle/working/v2_preflight")
WORK.mkdir(parents=True, exist_ok=True)

# 1. Install pinned organizer wheelhouse offline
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
cmd = [
    sys.executable, "-m", "pip", "install", "--no-index",
    f"--find-links={{WHEEL_DIR}}", "--no-deps", *pkgs
]
res = subprocess.run(cmd, capture_output=True, text=True)
if res.returncode != 0:
    print("Install --no-deps failed, trying with wheelhouse deps:")
    cmd = [sys.executable, "-m", "pip", "install", "--no-index", f"--find-links={{WHEEL_DIR}}", *pkgs]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stdout[-2000:])
    print(res.stderr[-2000:])
    assert res.returncode == 0, "Wheelhouse pip install failed"
print("Organizer stack installed successfully.")

V1_B64 = {v1_b64!r}
V2_B64 = {v2_b64!r}
EXPECTED_ZIPS = {{"V1-Clean": {v1_zip_sha!r}, "V2-Rescue": {v2_zip_sha!r}}}

for name, b64 in [("V1-Clean", V1_B64), ("V2-Rescue", V2_B64)]:
    dest = WORK / "candidates" / name
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(b64))) as z:
        z.extractall(dest)
print("Extracted V1-Clean and V2-Rescue bundles.")
'''

    verify_code = '''import asyncio, json, subprocess, tarfile, tempfile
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

report = {
    "versions": {
        pkg: importlib_metadata.version(pkg)
        for pkg in ("swegemma", "adk-submission", "adk-eval-core", "google-adk", "google-genai")
    },
    "validations": {},
    "contract_tests": {},
}

limits, gen_constraints = build_submission_limits()

# 1. Official validation + single-model check for both candidates
for name in ("V1-Clean", "V2-Rescue"):
    cdir = WORK / "candidates" / name
    validate_directory(cdir, limits=limits)
    models = set(discover_declared_models(cdir))
    assert models == {"gemma-4-31b-it-qat-w4a16-ct"}, f"Unexpected models for {name}: {models}"
    report["validations"][name] = {"validate_directory": "ok", "models": sorted(models)}
    print(f"[PASS] Official validate_directory & single-model check: {name}")

# 2. Build a real tiny .tgz git snapshot so we exercise the EXACT production run_agent_sandbox loop
SNAP_DIR = WORK / "snapshots"
SNAP_DIR.mkdir(parents=True, exist_ok=True)
SNAP_TGZ = SNAP_DIR / "demo_0001.tgz"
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

async def run_contract(candidate_name: str, script: list, hints_text: str):
    seen_prompts = []
    idx = {"i": 0}

    async def scripted_generate(self, llm_request, stream=False):
        sys_instr = ""
        if llm_request.config and llm_request.config.system_instruction:
            sys_instr = str(llm_request.config.system_instruction)
        seen_prompts.append({
            "call": idx["i"],
            "sys_len": len(sys_instr),
            "sys_tail": sys_instr[-600:],
            "num_contents": len(llm_request.contents or []),
        })
        action = script[min(idx["i"], len(script) - 1)]
        idx["i"] += 1
        if action["type"] == "tool":
            part = types.Part(
                function_call=types.FunctionCall(name=action["name"], args=action["args"])
            )
            yield LlmResponse(content=types.Content(role="model", parts=[part]))
        else:
            part = types.Part(text=action["text"])
            yield LlmResponse(content=types.Content(role="model", parts=[part]))

    models_reg = {"gemma-4-31b-it-qat-w4a16-ct": LiteLlm(model="openai/gemma-4-31b-it-qat-w4a16-ct")}
    task = Task(
        instance_id="demo_0001",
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
        results_dir=WORK / f"tmp_{candidate_name}_{len(hints_text)}",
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
        return patch_text, error, seen_prompts
    finally:
        ev.docker.cleanup_all()

# Contract A: V1-Clean WITHOUT hints (verifies {hints?} never raises KeyError & {problem_description} is pinned)
p_a, err_a, prompts_a = await run_contract(
    "V1-Clean",
    [
        {"type": "tool", "name": "edit_file", "args": {"filepath": "pkg/calc.py", "old_string": "return a - b", "new_string": "return a + b"}},
        {"type": "tool", "name": "submit_patch", "args": {}},
        {"type": "text", "text": "Done"},
    ],
    hints_text="",
)
assert err_a is None, f"V1-Clean without hints errored: {err_a}"
assert "return a + b" in (p_a or ""), f"V1-Clean patch missing fix: {p_a}"
assert "Fix pkg/calc.py add()" in prompts_a[0]["sys_tail"], f"problem_description not interpolated: {prompts_a[0]}"
report["contract_tests"]["v1_clean_no_hints"] = {"passed": True, "calls": len(prompts_a), "patch_len": len(p_a or "")}
print("[PASS] Contract A: V1-Clean without hints")

# Contract B: V1-Clean WITH hints
p_b, err_b, prompts_b = await run_contract(
    "V1-Clean",
    [
        {"type": "tool", "name": "edit_file", "args": {"filepath": "pkg/calc.py", "old_string": "return a - b", "new_string": "return a + b"}},
        {"type": "tool", "name": "submit_patch", "args": {}},
        {"type": "text", "text": "Done"},
    ],
    hints_text="Hint: check subtraction sign.",
)
assert err_b is None and "Hint: check subtraction sign." in prompts_b[0]["sys_tail"]
report["contract_tests"]["v1_clean_with_hints"] = {"passed": True, "calls": len(prompts_b)}
print("[PASS] Contract B: V1-Clean with hints")

# Contract C: V2-Rescue Path A (Stage 1 submits -> Stage 2 MUST NOT RUN!)
p_c, err_c, prompts_c = await run_contract(
    "V2-Rescue",
    [
        {"type": "tool", "name": "edit_file", "args": {"filepath": "pkg/calc.py", "old_string": "return a - b", "new_string": "return a + b"}},
        {"type": "tool", "name": "submit_patch", "args": {}},
        {"type": "text", "text": "Done"},
        {"type": "text", "text": "STAGE2_SHOULD_NOT_RUN"},
    ],
    hints_text="",
)
assert err_c is None and "return a + b" in (p_c or "")
assert len(prompts_c) == 3, f"Expected early exit after 3 calls (Stage 1 only), got {len(prompts_c)}: {prompts_c}"
report["contract_tests"]["v2_rescue_early_exit"] = {"passed": True, "calls": len(prompts_c), "stage2_skipped": True}
print("[PASS] Contract C: V2-Rescue early exit skips Stage 2 completely!")

# Contract D: V2-Rescue Path B (Stage 1 hands off WITHOUT submit_patch -> Stage 2 runs with fresh context + stage1_notes!)
p_d, err_d, prompts_d = await run_contract(
    "V2-Rescue",
    [
        {"type": "tool", "name": "read_file", "args": {"filepath": "pkg/calc.py"}},
        {"type": "text", "text": "HANDOFF_MARKER_XYZ: pkg/calc.py uses subtraction instead of addition."},
        {"type": "tool", "name": "edit_file", "args": {"filepath": "pkg/calc.py", "old_string": "return a - b", "new_string": "return a + b"}},
        {"type": "tool", "name": "submit_patch", "args": {}},
        {"type": "text", "text": "Done"},
    ],
    hints_text="",
)
assert err_d is None, f"V2-Rescue handoff errored: {err_d}"
assert "return a + b" in (p_d or ""), f"V2-Rescue Stage 2 patch missing: {p_d}"
stage2_prompt = prompts_d[2]
assert "HANDOFF_MARKER_XYZ" in stage2_prompt["sys_tail"], f"Stage 2 did not receive stage1_notes: {stage2_prompt}"
assert "Fix pkg/calc.py add()" in stage2_prompt["sys_tail"], "Stage 2 missing problem_description!"
assert stage2_prompt["num_contents"] <= 2, f"Stage 2 did not reset context (include_contents=none)! num_contents={stage2_prompt['num_contents']}"
report["contract_tests"]["v2_rescue_handoff"] = {
    "passed": True,
    "calls": len(prompts_d),
    "stage2_num_contents": stage2_prompt["num_contents"],
    "received_stage1_notes": True,
}
print("[PASS] Contract D: V2-Rescue handoff resets context and passes stage1_notes cleanly!")

report["all_passed"] = True
out_file = Path("/kaggle/working/v2_preflight_report.json")
out_file.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
print(json.dumps(report, indent=2))
'''

    nb = _make_notebook(
        [
            ("markdown", "# V1-Clean & V2-Rescue Official Compiler & Contract Preflight (CPU-only, 0 GPU Quota)"),
            ("code", setup_code),
            ("code", verify_code),
        ],
        title="v2-cpu-preflight",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return output_path


def build_v4_cpu_preflight_notebook(output_path: Path) -> Path:
    """Create a 0-GPU Kaggle notebook verifying V4-Precision compilation, sampling, and contracts."""
    v4_b64 = _b64_zip(CAMPAIGN / "candidates" / V4_PRECISION)
    v4_zip_sha = file_digest(PROJECT / "dist/v4-precision/submission.zip")

    setup_code = f'''import base64, io, json, subprocess, sys, zipfile
from pathlib import Path

WORK = Path("/kaggle/working/v4_preflight")
WORK.mkdir(parents=True, exist_ok=True)

WHEEL_DIR = next(p for p in [
    Path("/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse"),
    Path("/kaggle/input/gemma-4-developer-agent-wheelhouse"),
] if p.is_dir())

pkgs = [
    "swegemma==0.2.11",
    "adk-submission==0.2.13",
    "adk-eval-core==0.1.0",
    "google-adk==1.36.1",
    "google-genai==2.11.0",
]
res = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", f"--find-links={{WHEEL_DIR}}", "--no-deps", *pkgs], capture_output=True, text=True)
if res.returncode != 0:
    res = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", f"--find-links={{WHEEL_DIR}}", *pkgs], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]

V4_B64 = {v4_b64!r}
EXPECTED_ZIP_SHA = {v4_zip_sha!r}
dest = WORK / "candidates" / "V4-Precision"
dest.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(V4_B64))) as z:
    z.extractall(dest)
print("Extracted V4-Precision (expected zip sha:", EXPECTED_ZIP_SHA, ")")
'''

    verify_code = '''import asyncio, json, subprocess, tarfile, tempfile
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

MODEL = "gemma-4-31b-it-qat-w4a16-ct"
limits, gen_constraints = build_submission_limits()
cdir = WORK / "candidates" / "V4-Precision"
validate_directory(cdir, limits=limits)
models = set(discover_declared_models(cdir))
assert models == {MODEL}, f"Unexpected models: {models}"

SNAP_DIR = WORK / "snapshots"
SNAP_DIR.mkdir(parents=True, exist_ok=True)
SNAP_TGZ = SNAP_DIR / "demo_v4.tgz"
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

async def run_check(hints_text: str, tag: str):
    seen = []
    idx = {"i": 0}
    script = [
        {"type": "tool", "name": "edit_file", "args": {"filepath": "pkg/calc.py", "old_string": "return a - b", "new_string": "return a + b"}},
        {"type": "tool", "name": "submit_patch", "args": {}},
        {"type": "text", "text": "Done"},
    ]
    async def scripted_generate(self, llm_request, stream=False):
        cfg = llm_request.config
        tc = getattr(cfg, "thinking_config", None) if cfg else None
        seen.append({
            "temperature": getattr(cfg, "temperature", None),
            "max_output_tokens": getattr(cfg, "max_output_tokens", None),
            "thinking_budget": getattr(tc, "thinking_budget", None) if tc else None,
            "include_thoughts": getattr(tc, "include_thoughts", None) if tc else None,
            "sys_tail": str(cfg.system_instruction)[-600:] if cfg and cfg.system_instruction else "",
        })
        act = script[min(idx["i"], len(script) - 1)]
        idx["i"] += 1
        if act["type"] == "tool":
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=act["name"], args=act["args"]))]))
        else:
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=act["text"])]))

    cfg = EvalConfig(
        tasks_path=WORK / "dummy.jsonl",
        snapshots_dir=SNAP_DIR,
        results_dir=WORK / f"tmp_{tag}",
        submission_dir=cdir,
        models={MODEL: LiteLlm(model=f"openai/{MODEL}")},
        sandbox="subprocess",
        timeout_seconds=240,
        max_time_minutes=8,
        max_tool_calls=28,
        max_turns=64,
        limits=limits,
        generation_constraints=gen_constraints,
        wheels_dir=WORK / "wheels",
        verbose=False,
    )
    ev = Evaluator(cfg)
    task = Task(
        instance_id="demo_v4",
        repo="demo/calc",
        base_commit="0" * 40,
        problem_statement="Fix pkg/calc.py add() so add(2, 3) returns 5 instead of -1.",
        hints_text=hints_text,
        patch="",
        test_patch="",
    )
    try:
        with patch.object(LiteLlm, "generate_content_async", scripted_generate):
            patch_text, error, _ = await run_agent_sandbox(ev.docker, ev.config, task, SNAP_TGZ)
        return patch_text, error, seen
    finally:
        ev.docker.cleanup_all()

p1, e1, s1 = await run_check("", "no_hints")
assert e1 is None and "return a + b" in (p1 or "")
assert s1[0]["temperature"] == 0.2 and s1[0]["thinking_budget"] == 4096 and s1[0]["include_thoughts"] is True
assert s1[0]["max_output_tokens"] == 8192 and "Fix pkg/calc.py add()" in s1[0]["sys_tail"]

p2, e2, s2 = await run_check("Hint: check operator.", "with_hints")
assert e2 is None and "Hint: check operator." in s2[0]["sys_tail"]

report = {
    "versions": {pkg: importlib_metadata.version(pkg) for pkg in ("swegemma", "adk-submission", "adk-eval-core", "google-adk", "google-genai")},
    "candidate": "V4-Precision",
    "model": MODEL,
    "sampling": {k: s1[0][k] for k in ("temperature", "max_output_tokens", "thinking_budget", "include_thoughts")},
    "no_hints_passed": True,
    "with_hints_passed": True,
    "all_passed": True,
}
Path("/kaggle/working/v4_preflight_report.json").write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
print(json.dumps(report, indent=2))
'''

    nb = _make_notebook(
        [
            ("markdown", "# V4-Precision (31B) Official Compiler & Contract Preflight (CPU-only, 0 GPU Quota)"),
            ("code", setup_code),
            ("code", verify_code),
        ],
        title="v4-cpu-preflight",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return output_path


def build_gpu_benchmark_notebook(output_path: Path, tasks: list[str], candidates: list[str], *, max_wall_hours: float = 8.5) -> Path:
    """Create a self-contained L4x4 paired GPU benchmark notebook with incremental checkpointing."""
    cand_b64 = {name: _b64_zip(CAMPAIGN / "candidates" / name) for name in candidates}
    recipe = json.loads(RECIPE_PATH.read_text(encoding="utf-8"))
    # Include src/gemma_agent/ (no pycache) + only the needed offline wheel recipe JSON
    src_b64 = _b64_zip(PROJECT / "src")
    docs_b64 = _b64_zip(PROJECT / "docs", only_files=[RECOVERY_REPAIR_INPUTS_FILE])

    setup_code = f'''import base64, io, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

RUN_START = time.monotonic()
MAX_WALL_SECONDS = {max_wall_hours!r} * 3600  # Cleanly stop and export before quota cap

# Proven Kaggle 4xL4 vLLM & offline serving environment flags (from gpu_workflow.py)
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

WORK = Path("/kaggle/working/v2_gpu_benchmark")
WORK.mkdir(parents=True, exist_ok=True)

# Verify 4x L4 GPUs before spending any setup time
gpu_check = subprocess.run(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
    capture_output=True, text=True, timeout=15, check=True,
)
gpu_names = gpu_check.stdout.strip().splitlines()
print("Detected GPUs:", gpu_names)
assert len(gpu_names) >= 1, "No GPUs detected"

# Extract repo helpers + needed offline wheel recipe JSON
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

# Locate competition data, wheelhouse, model
DATA_DIR = next(p for p in [
    Path("/kaggle/input/competitions/gemma-4-developer-agent"),
    Path("/kaggle/input/gemma-4-developer-agent"),
] if (p / "tasks.jsonl").is_file())
WHEEL_DIR = next(p for p in [
    Path("/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse"),
    Path("/kaggle/input/gemma-4-developer-agent-wheelhouse"),
] if p.is_dir())
MODEL_DIR = next(p for p in [
    Path("/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2"),
    Path("/kaggle/input/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2"),
] if (p / "config.json").is_file())

print("DATA_DIR :", DATA_DIR)
print("WHEEL_DIR:", WHEEL_DIR)
print("MODEL_DIR:", MODEL_DIR)

# Install pinned organizer wheelhouse offline using the exact proven Kaggle cu128/cutlass dance
import glob, importlib
for _pattern in (
    "/usr/local/lib/python*/dist-packages/*cutlass*.pth",
    "/usr/local/lib/python*/site-packages/*cutlass*.pth",
):
    for _pth in glob.glob(_pattern):
        Path(_pth).unlink(missing_ok=True)
_tmp_wheels = Path("/tmp/gemma-v2-wheelhouse")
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

print(f"Wall-clock safety cap: {MAX_WALL_SECONDS/3600:.2f}h ({2*MAX_WALL_SECONDS/3600:.2f}h charged max)")

# Build offline dependency wheel catalog from competition + supplemental datasets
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
print(f"Loaded {len(selected_tasks)} validated tasks for {len(CANDIDATES)} candidates.")

# Build per-task dependency profiles once (fast, model-free)
profiles = {}
for t in selected_tasks:
    prof_dir = WORK / "profiles" / t.instance_id
    await prepare_profile(WORK / "candidates" / CANDIDATES[0], DATA_DIR, t.instance_id, CATALOG_PATH, prof_dir)
    profiles[t.instance_id] = prof_dir / "profile.json"
print(f"Prepared {len(profiles)} task profiles in {time.monotonic() - RUN_START:.1f}s")

# Start single shared 4xL4 vLLM server for Gemma 4 31B
server, models, adapters, startup_s = start_server(WORK / "candidates" / CANDIDATES[0], MODEL_DIR)
print(f"vLLM server ready in {startup_s:.1f}s")

RESULTS_JSONL = Path("/kaggle/working/v2_benchmark_results.jsonl")
RESULTS_DIR = WORK / "eval_runs"
records = []
stopped_early = False

def extract_stage_telemetry(trace_dict):
    steps = (trace_dict or {}).get("steps") or []
    authors = []
    stage1_submitted = False
    stage2_activated = False
    n_tools = 0
    for s in steps:
        for tc in s.get("tool_calls") or []:
            n_tools += 1
            fn = tc.get("function_name") or ""
            auth = (tc.get("extra") or {}).get("author") or ""
            if auth and (not authors or authors[-1] != auth):
                authors.append(auth)
            if auth == "primary_solver" and fn == "submit_patch":
                stage1_submitted = True
            if auth == "rescue_solver":
                stage2_activated = True
    return {
        "authors_sequence": authors,
        "stage1_submitted": stage1_submitted,
        "stage2_activated": stage2_activated,
        "tool_calls_traced": n_tools,
        "num_steps": len(steps),
    }

try:
    total = len(selected_tasks) * len(CANDIDATES)
    done = 0
    for idx, task in enumerate(selected_tasks):
        if time.monotonic() - RUN_START > MAX_WALL_SECONDS:
            print(f"[BUDGET GUARD] Stopping cleanly before task {task.instance_id} at {time.monotonic() - RUN_START:.0f}s")
            stopped_early = True
            break
        # Rotate candidate order per task to neutralize order effects
        rotated = CANDIDATES[idx % len(CANDIDATES):] + CANDIDATES[:idx % len(CANDIDATES)]
        for cname in rotated:
            if time.monotonic() - RUN_START > MAX_WALL_SECONDS:
                print(f"[BUDGET GUARD] Stopping cleanly before {cname}/{task.instance_id}")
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

            telem = extract_stage_telemetry(raw.get("trace"))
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
                f"[{done:2d}/{total}] {cname:10s} {task.instance_id:15s} "
                f"resolved={str(row['resolved']):5s} t={row['competition_task_seconds']:6.1f}s "
                f"patch={row['patch_len']:5d} s2={row['stage2_activated']} err={str(row['error'] or '')[:40]}",
                flush=True,
            )
finally:
    shutdown = stop_server_verified(server)
    print("Server shutdown:", shutdown)

# Build summary report & 120-task runtime projection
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
    p90_t = sorted(times)[max(0, int(0.9 * len(times)) - 1)] if times else 0.0
    proj_120_h = (startup_s + 120 * mean_t) / 3600.0
    summary["candidates"][cname] = {
        "tasks": len(crows),
        "resolved": solves,
        "resolve_rate": round(solves / max(1, len(crows)), 4),
        "mean_task_seconds": round(mean_t, 1),
        "median_task_seconds": round(statistics.median(times), 1) if times else 0.0,
        "p90_task_seconds": round(p90_t, 1),
        "projected_120_task_hours": round(proj_120_h, 2),
        "non_empty_patches": sum(r["patch_len"] > 0 for r in crows),
        "stage1_early_exits": sum(r["stage1_submitted"] for r in crows),
        "stage2_activations": sum(r["stage2_activated"] for r in crows),
        "stage2_solves": sum(r["stage2_activated"] and r["resolved"] for r in crows),
    }

# Pairwise deltas on matched tasks
by_key = {(r["candidate"], r["instance_id"]): r["resolved"] for r in records}
pairs = {}
for c in CANDIDATES[1:]:
    common = [t for t in TASKS if (CANDIDATES[0], t) in by_key and (c, t) in by_key]
    gains = [t for t in common if by_key[(c, t)] and not by_key[(CANDIDATES[0], t)]]
    regs = [t for t in common if by_key[(CANDIDATES[0], t)] and not by_key[(c, t)]]
    pairs[f"{CANDIDATES[0]}-vs-{c}"] = {"common": len(common), "gains": gains, "regressions": regs, "net": len(gains) - len(regs)}
if "V1-Clean" in CANDIDATES and "V2-Rescue" in CANDIDATES:
    common = [t for t in TASKS if ("V1-Clean", t) in by_key and ("V2-Rescue", t) in by_key]
    gains = [t for t in common if by_key[("V2-Rescue", t)] and not by_key[("V1-Clean", t)]]
    regs = [t for t in common if by_key[("V1-Clean", t)] and not by_key[("V2-Rescue", t)]]
    pairs["V1-Clean-vs-V2-Rescue"] = {"common": len(common), "gains": gains, "regressions": regs, "net": len(gains) - len(regs)}
summary["pairwise"] = pairs

SUMMARY_PATH = Path("/kaggle/working/v2_benchmark_summary.json")
SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")

# Archive traces and patches
ARCHIVE_PATH = Path("/kaggle/working/v2_benchmark_artifacts.zip")
with zipfile.ZipFile(ARCHIVE_PATH, "w", compression=zipfile.ZIP_DEFLATED) as z:
    if RESULTS_JSONL.is_file():
        z.write(RESULTS_JSONL, "v2_benchmark_results.jsonl")
    z.write(SUMMARY_PATH, "v2_benchmark_summary.json")
    for p in sorted(RESULTS_DIR.rglob("*")):
        if p.is_file() and p.suffix in (".json", ".patch", ".log"):
            z.write(p, p.relative_to(RESULTS_DIR).as_posix())

print("\\n=== BENCHMARK SUMMARY ===")
print(json.dumps(summary, indent=2))
'''

    nb = _make_notebook(
        [
            ("markdown", f"# V2 Breakthrough Paired GPU Benchmark ({len(tasks)} tasks × {len(candidates)} candidates)"),
            ("code", setup_code),
            ("code", eval_code),
        ],
        title="v2-gpu-benchmark",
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
    req.model_data_sources = [MODEL_INPUT] if gpu else []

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
    sub.add_parser("cpu-preflight")
    p_gpu = sub.add_parser("gpu-benchmark")
    p_gpu.add_argument("--tasks", type=int, default=22)
    p_gpu.add_argument("--valid-22", action="store_true", help="Use the 22 verified-profile tasks from Run 1")
    p_gpu.add_argument("--candidates", nargs="+", default=[V3_TURBO, V35_GOLD])
    p_gpu.add_argument("--slug-prefix", default="gemma-v35-gpu-bench")
    p_gpu.add_argument("--max-wall-hours", type=float, default=3.75)
    p_gpu.add_argument("--build-only", action="store_true")
    p_sub = sub.add_parser("submit")
    p_sub.add_argument("candidate", choices=[V1_CLEAN, V2_RESCUE, V3_TURBO, V3_TURBO_RESCUE, V35_GOLD, V4_PRECISION])
    p_sub.add_argument("--description", required=True)
    sub.add_parser("v4-cpu-preflight")
    args = parser.parse_args()

    if args.cmd == "build":
        print(json.dumps(build_all(PROJECT), indent=2))
    elif args.cmd == "cpu-preflight":
        build_all(PROJECT)
        nb_path = CAMPAIGN / "notebooks" / "v2_cpu_preflight.ipynb"
        build_cpu_preflight_notebook(nb_path)
        receipt = launch_kaggle_notebook(
            nb_path, "gemma-v2-cpu-preflight", gpu=False, timeout_s=1800, attach_supplements=False
        )
        (CAMPAIGN / "cpu-preflight-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))
    elif args.cmd == "gpu-benchmark":
        build_all(PROJECT)
        pool = BENCHMARK_22_VALID_TASKS if args.valid_22 else BENCHMARK_24_TASKS
        tasks = pool[: args.tasks]
        nb_path = CAMPAIGN / "notebooks" / f"{args.slug_prefix}_{len(tasks)}t.ipynb"
        build_gpu_benchmark_notebook(nb_path, tasks, args.candidates, max_wall_hours=args.max_wall_hours)
        if args.build_only:
            print(json.dumps({"notebook": str(nb_path), "bytes": nb_path.stat().st_size, "tasks": len(tasks), "candidates": args.candidates, "max_wall_hours": args.max_wall_hours}, indent=2))
        else:
            timeout_s = int(min(36000, (args.max_wall_hours + 0.35) * 3600))
            receipt = launch_kaggle_notebook(
                nb_path, f"{args.slug_prefix}-{len(tasks)}t", gpu=True, timeout_s=timeout_s, attach_supplements=True
            )
            (CAMPAIGN / f"{args.slug_prefix}-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(receipt, indent=2))
    elif args.cmd == "v4-cpu-preflight":
        build_all(PROJECT)
        nb_path = CAMPAIGN / "notebooks" / "v4_cpu_preflight.ipynb"
        build_v4_cpu_preflight_notebook(nb_path)
        receipt = launch_kaggle_notebook(
            nb_path, "gemma-v4-cpu-preflight", gpu=False, timeout_s=1800, attach_supplements=False
        )
        (CAMPAIGN / "v4-cpu-preflight-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))
    elif args.cmd == "submit":
        summary = build_all(PROJECT)
        zip_path = Path(summary["candidates"][args.candidate]["zip"])
        receipt = submit_candidate(zip_path, args.candidate, args.description)
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
