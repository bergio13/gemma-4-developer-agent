# Autonomous SWE Agents with Gemma 4 (Kaggle Developer Agent Competition)

![Main Track](https://img.shields.io/badge/Main%20Track%20(31B)-Top%2017.3%25%20%7C%20%231%2C235%20%2F%207%2C139-blue)
![Small Model Bonus](https://img.shields.io/badge/Small%20Model%20(E4B)-Top%2010.4%25%20%7C%20%2390%20%2F%20863-brightgreen)
![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey)
![Stack](https://img.shields.io/badge/Stack-Gemma%204%20%7C%20vLLM%200.19.1%20%7C%20Google%20ADK-orange)

Engineering write-up, reproducible declarative agent configs, validation harness, and full ablation log for **[Google – The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent)** (Sep–Dec 2026, 7,139 teams).

Every candidate runs strictly **offline** inside the competition sandbox using quantized open-weight Gemma 4 models (`gemma-4-31b-it-qat-w4a16-ct` and `gemma-4-e4b-it-qat-w4a16-ct`), declarative Google ADK YAML configs, and Kaggle-only compute — zero LoRA hacks, zero external APIs, and zero reward hacking.

---

## Final Official Standings (Private Leaderboard)

| Track | Final Candidate | Public LB | **Private LB** | **Final Rank** | Outcome |
| --- | --- | :---: | :---: | :---: | --- |
| **Main Track (31B)** | [`V4-Precision`](configs/v4-precision/) | `0.17` | **`0.17`** | **#1,235 / 7,139 (Top 17.3%)** | **0.00 shakeup**, `+31%` over `A31` (`0.13`), `+113%` over `V3-Turbo` (`0.08`) |
| **Small Model Bonus (E4B)** | [`E4B-Zero-Verify`](configs/e4b-zero-verify/) | `0.06` | **`0.06896`** | **#90 / 863 (Top 10.4%)** | **4/58 private tasks — 1 task off 1st place** (`0.0862` = 5/58) |

> **Competition context (Dec 18, 2026 official ruling):** Kaggle and Google DeepMind disqualified the preliminary #1 team (`Yurnero`, `0.34`) for injecting runtime `pytest` hooks to inspect hidden test code and forge passing assertions. The legitimate 1st–3rd place winners (`zegggg`, `Frank G.`, `SkyeWalk`) all finished at **`0.22`** Private — with 3rd place (`SkyeWalk`) confirming the **exact same core 31B hyperparameters** we converged on in `V4-Precision` (`thinking_budget: 4096`, `temperature: 0.2`, `max_output_tokens: 8192`, `max_tool_calls: 28`, `max_time_minutes: 8`, `timeout_seconds: 240`, zero LoRA).

---

## Results at a Glance

![Generalization Audit: Public vs. Private Leaderboard Shakeup](assets/public_vs_private_lb.svg)

![31B Local Paired Benchmarks: Resolve Rate vs. 12-Hour Runtime Cliff](assets/runtime_vs_score.svg)

---

## Validation Pipeline

Rather than blindly tuning against a noisy 1-submission-per-day public leaderboard, every candidate passed through a three-stage gate under tight Kaggle compute quotas (30h/week L4×4 GPU at 2× billing rate):

```mermaid
flowchart LR
    A["1. Local Build & Unit Tests\n(deterministic ZIP + SHA-256\nconfig & schema contracts)"] --> B["2. 0-GPU Official CPU Preflight\n(pinned wheelhouse +\nmocked run_agent_sandbox)"]
    B --> C["3. Paired L4x4 GPU Benchmark\n(interleaved order, wall-clock\nguard, 120-task runtime proj.)"]
    C --> D["4. Trace Forensics\n(edit loops, timeouts,\ncompaction drift, handoffs)"]
    D -->|fix root cause| A
    C -->|beat control & <12h cap| E["Kaggle Submission\n(public + unseen private LB)"]
```

- **Zero-GPU Contract Preflight**: Validates every bundle against the exact pinned organizer stack (`swegemma==0.2.11`, `adk-submission==0.2.13`, `adk-eval-core==0.1.0`, `google-adk==1.36.1`, `google-genai==2.11.0`) and runs `run_agent_sandbox` with scripted tool calls to verify templating, `thinking_config` serialization, and Stage 1→2 handoffs *before* burning GPU quota.
- **Deterministic Offline Packaging**: Normalized ZIP builds verified by SHA-256 (`pyproject.toml` + `src/gemma_agent/packaging.py`).
- **Honest Failure Accounting**: Broken offline environments (`requests_6757` expired public mTLS cert, incomplete profiles `httpx_3672` and `fastapi_15588`) are documented and excluded symmetrically across arms.

---

## Key Final Configs (At a Glance)

### 1. Main Track Final: [`configs/v4-precision/`](configs/v4-precision/) (`0.17` Public / `0.17` Private)

When `V1-Clean` (`9/22` local, `think=4096`) narrowly timed out at 12 hours, `V3-Turbo` cut the **wrong knob** (`thinking_budget: 4096 → 2048`, `temperature: 0.4 → 0.5`) — passing the clock while collapsing Private LB to **`0.08`**. `V4-Precision` restored reasoning depth and low-variance decoding, buying the 12h margin instead by cutting doomed tail exploration (`max_tool_calls: 36 → 28`):

```yaml
# configs/v4-precision/configs/sampling.yaml      # configs/v4-precision/eval_config.yaml
temperature: 0.2                                   evaluation:
top_p: 0.95                                          timeout_seconds: 240
max_output_tokens: 8192                              verification_timeout_seconds: 300
thinking_config:                                     max_tool_calls: 28   # cut from 36
  include_thoughts: true                             max_time_minutes: 8
  thinking_budget: 4096   # restored from 2048       max_turns: 64
seed: 42
```

Core prompt & tool design inside [`configs/v4-precision/`](configs/v4-precision/):
- **6 flat native tools only** (`run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch`) — graph tools and custom skill wrappers removed.
- **Compaction-pinned task spec**: verbatim `{problem_description}` + `{hints?}` anchored at the tail of `system.md` so requirements survive ADK's 14k-token compaction.
- **Trace-driven guards**: no `write_file` to `/tmp/...`, `timeout 20` / `timeout 45` around repros and targeted `pytest`, whole-repo `git grep -n -F` checking sibling paths (`sync`/`async`, `v1`/`v2`), `edit_file` anti-loop with `python3 -c` fallback after 2 misses, and instant `submit_patch` when budget expires.

### 2. Small Model Final: [`configs/e4b-zero-verify/`](configs/e4b-zero-verify/) (`#90 / 863`, `0.06896` Private)

E4B's #1 failure mode is **prematurely submitting an unverified wrong patch** (often in 6–15 calls with >70% budget left), while running 3–4× faster than 31B. We fixed this structurally with a 2-stage `SequentialAgent`:

```yaml
# configs/e4b-zero-verify/agent.yaml
agent_class: SequentialAgent
name: gemma_e4b_zero_verify
sub_agents:
  - config_path: sub_agents/stage1_solver.yaml    # 4 tools (NO submit_patch), think=0, temp=0.3
  - config_path: sub_agents/stage2_verifier.yaml  # 6 tools (HAS submit_patch), include_contents: none
```

```mermaid
flowchart LR
    S1["Stage 1: stage1_solver\n(4 tools — NO submit_patch)\nthink=0, temp=0.3, seed=42"] -->|output_key: stage1_report\n+ edited /workspace| S2["Stage 2: stage2_verifier\n(6 tools — HAS submit_patch)\ninclude_contents: none (fresh 32k)\nthink=0, temp=0.5, seed=43"]
    S2 -->|compiles & repro PASSES| KEEP["Keep diff untouched\nsubmit_patch() -> Done"]
    S2 -->|empty diff / FAIL| FIX["Diagnose / git checkout\nFix & re-verify -> submit_patch()"]
```

On the live L4×4 diagnostic ([`benchmarks/e4b_gpu_diag_summary.json`](benchmarks/e4b_gpu_diag_summary.json)), `E4B-Zero-Single` prematurely edited the wrong file (`rich/box.py`) in 6 calls (`False`), whereas **`E4B-Zero-Verify`** fixed `rich/table.py` in Stage 1, verified it in a fresh 32k context in Stage 2, and passed in **43.4s** (projecting **3.87h / 12h** for 120 tasks).

---

## Full Quantitative Results

### Controlled Paired L4×4 Benchmarks ([`benchmarks/`](benchmarks/))

| Run | Candidate | Valid Tasks | Resolved | Mean Task Time | Proj. 120-Task Runtime* | Key Takeaway |
| --- | --- | :---: | :---: | ---: | ---: | --- |
| Run 1 | [`A31`](configs/a31-4m/) *(baseline, 4m, graph+skills)* | 22 | 5 / 22 (22.7%) | 232.1s | 7.86h | Fast but cuts off solvable repairs at 4 min |
| Run 1 | [`V1-Clean`](configs/v1-clean/) *(8m, 36c, think=4096, temp=0.4)* | 22 | **9 / 22 (40.9%)** | 352.2s | **11.86h** | **+4 wins / 0 regressions vs `A31`**, too close to 12h cap |
| Run 1 | [`V2-Rescue`](configs/v2-rescue/) *(2-stage, 9m, 42c)* | 22 | 7 / 22 (31.8%) | 414.9s | 13.95h | Over 12h cap; lost 3 solves vs `V1-Clean` |
| Run 2 | [`V3-Turbo`](configs/v3-turbo/) *(7m, 36c, think=2048, temp=0.5)* | 22 | 8 / 22 (36.4%) | 293.4s | 9.89h | Saved 2h, cost 1 solve & hurt private generalization |
| Run 2 | [`V3-Turbo-Rescue`](configs/v3-turbo-rescue/) *(2-stage, 7.5m, 38c)* | 22 | 8 / 22 (36.4%) | 321.0s | 10.81h | 0 Stage-2 rescues across 5 activations |
| Run 3 | [`V3-Turbo`](configs/v3-turbo/) *(pass 2, 20 paired tasks)* | 20 | 8 / 20 (40.0%) | 291.3s | 9.82h | Identical 8 solves as Pass 1 (high reproducibility) |
| Run 3 | [`V3.5-Gold`](configs/v35-gold/) *(7.5m, 36c, think=3072, temp=0.4)* | 20 | 8 / 20 (40.0%) | 316.9s | 10.67h | Tied `V3-Turbo` while +0.85h slower |

*\*Projected 120-task runtime = measured vLLM startup (`~6.4–7.1 min`) + `120 × mean_valid_task_seconds`.*

### All Live Kaggle Submissions

| Track | Ref | Date (UTC) | Candidate | Patch Bytes | Public LB | **Private LB** | Outcome |
| :---: | :---: | :---: | --- | ---: | :---: | :---: | --- |
| Main | `57627346` | Oct 25 | 12B Baseline | 44,788 | `0.06` | `0.05` | 31B dominated 12B (`3/9` vs `1/9` local) |
| Main | `58718880` | Nov 22 | [`A31`](configs/a31-4m/) | 76,749 | `0.17` | `0.13` | `-0.04` private shakeup |
| Main | `58992780` | Nov 27 | [`V1-Clean`](configs/v1-clean/) | 0 | — | — | **12h Notebook Timeout** (matched `11.86h` proj.) |
| Main | `59079998` | Nov 29 | [`V3-Turbo`](configs/v3-turbo/) | 101,649 | `0.17` | `0.08` | `-0.09` private collapse (`think=2048`, `temp=0.5`) |
| **Main** | **`59196926`** | **Dec 1** | **[`V4-Precision`](configs/v4-precision/)** | **118,840** | **`0.17`** | **`0.17`** | **#1,235 / 7,139 · 0.00 shakeup** |
| **Small** | **`59150235`** | **Nov 30** | **[`E4B-Zero-Verify`](configs/e4b-zero-verify/)** | **61,734** | **`0.06`** | **`0.06896`** | **#90 / 863 · 1 task off #1** |
| Small | `59252260` | Dec 2 | [`E4B-Calibrated`](configs/e4b-calibrated/) | 135,118 | `0.05` | `0.05` | Unselected post-deadline follow-up |

---

## Negative Results (What Did *Not* Work)

1. **Custom Python skill wrappers (`repair-tools` / `ShellEdit`)**: Replacing native editing lost 2/3 matched solves (`A31` 3/6 vs `ShellEdit` 1/6); in earlier screens (`D2`), the model made 53 failed edits and **0** model-driven helper calls.
2. **Code-graph / embedding tools**: Consumed tool calls without raising repair rate; removing them simplified tool schemas for both 31B and E4B.
3. **31B 2-stage rescue (`V2-Rescue` / `V3-Turbo-Rescue`)**: Unlike E4B (which exits early), 31B already spends its full budget — adding a Stage 2 handoff produced **0 rescues** in Run 2 and blew the 12h cap in Run 1.
4. **Direct weight-space edit (layer-59 MLP `down_proj` LoRA)**: Tested on `gemma-4-31b-it-qat-w4a16-ct` with zero/random controls. On stuck-read traces, `edit_file − read_file` log-prob shifted by only `+0.000002` and `+0.000013` (vs `+1.375` on an already-passing edit), failing its behavioral replay gate before full evaluation.
5. **12B vs 31B at equal wall-clock budget**: 31B beat 12B `3/9` vs `1/9` locally (`0.17` vs `0.06` Public LB) with zero regressions.
6. **Cutting 31B thinking budget to beat 12h (`V3-Turbo`)**: `think=2048` + `temp=0.5` tied `0.17` Public but collapsed to **`0.08` Private**.

See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for the full chronological ledger (Oct 25 – Dec 18, 2026) and exact bundle SHA-256 checksums.

---

## Repository Structure

```text
├── assets/                   # Generated SVG charts (runtime frontier & LB shakeup)
├── configs/                  # Exact declarative YAML & prompt bundles (11 candidates)
│   ├── v4-precision/         # Final 31B submission (#1,235 / 7,139, 0.17 Private)
│   ├── e4b-zero-verify/      # Final E4B submission (#90 / 863, 0.06896 Private)
│   └── ...                   # a31-4m, v1-clean, v2-rescue, v3-turbo, v35-gold, e4b-*
├── benchmarks/               # Competition-data-free aggregate JSON results & preflights
├── docs/
│   ├── EXPERIMENTS.md        # Chronological campaign ledger & SHA-256 digests
│   └── COMPETITION_REFERENCE.md
├── notebooks/
│   ├── run_v2_campaign.py    # 31B build, preflight & paired-benchmark CLI driver
│   └── run_e4b_campaign.py   # E4B build, preflight & diagnostic CLI driver
├── src/gemma_agent/          # Packaging, validation, candidate builders & evaluation core
├── tests/                    # Candidate, contract, toolkit & budget-reporting tests
├── pyproject.toml            # Local package config (Python >=3.12, PyYAML)
├── requirements-kaggle.txt   # Exact pinned organizer wheelhouse versions
└── LICENSE                   # Apache License 2.0
```

## Quick Start

```bash
# Install locally (no GPU required)
pip install -e . pytest

# Run the full portfolio test suite
pytest tests/test_v2_candidates.py tests/test_e4b_candidates.py tests/test_budget_reporting.py tests/test_toolkit.py -v

# Deterministically rebuild & SHA-256 verify all 31B and E4B bundles
python notebooks/run_v2_campaign.py build
python notebooks/run_e4b_campaign.py build
```

## Data Security & Licensing

This repository contains **only original code, declarative agent configs, prompts, generated charts, and aggregate numeric summaries** under the **Apache License 2.0**. Zero Kaggle competition data (`tasks.jsonl`, repository snapshots, graphs, embeddings, wheels), model weights, raw per-task traces, or credentials are included.
