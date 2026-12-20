# Complete Experiment & Campaign Ledger

Chronological summary of every major experiment conducted between **October 25** and **December 18, 2026** on Kaggle-only compute (`gemma-4-developer-agent`). Detailed historical notes are also preserved in [`TEST_RESULTS.md`](../TEST_RESULTS.md) (references to local archived `experiments/` zips are intentionally excluded from git to comply with Kaggle Data Security rules).

## Phase 1: Infrastructure, Controls & Model Selection (Oct 25 – Nov 26)

| Date | Stage | Outcome | Key Finding |
| --- | --- | --- | --- |
| Oct 25 | 12B single-agent submission (`57627346`) | Public `0.06` / Private `0.05` | Established end-to-end submission pipeline |
| Oct 26 – Nov 1 | A/B & C/D workflow screens | 0/2 each | Reduced task time up to 61.1% (`B` vs `A`); surfaced collection & watchdog bugs |
| Nov 2 – Nov 10 | CPU environment diagnostics & repairs | 151/151 Linux checks; 9/10 healthy pairs | Isolated `requests_6757` expired public mTLS client cert (March 13, 2026) |
| Nov 11 | Fresh A/B panel + workflow screen + A/D2 confirmation | `A` 2/9 vs `D2` 0/9 | `D2` made 53 failed edits & 0 model-driven helper calls; dropped |
| Nov 12 – Nov 13 | 12B (`A`) vs 31B (`A31`) equal-budget comparison | **`A31` 3/9 vs `A` 1/9** (0 regressions) | Switched main track to `gemma-4-31b-it-qat-w4a16-ct` |
| Nov 22 | Frozen `A31` submission (`58718880`, 4m) | Public `0.17` / Private `0.13` | Beat 12B by `+0.11` Public LB |
| Nov 25 | 4m vs 5m task-budget pilot (`A31`) | Both 1/4 (`requests_7309`) | 4m used 846s vs 1,180s |
| Nov 25 | Direct weight-space edit (layer-59 `down_proj` rank-1/4 LoRA) | Failed replay gate (0.699 GPU h) | `+0.000002` / `+0.000013` shift on stuck reads; only moved already-good edit (`+1.375`) |
| Nov 25 – Nov 26 | Prompt / thinking / `ShellEdit` / `Probe` screens | `A31` 3/6 vs `ShellEdit` 1/6; `A31` & `Probe` 0/6 | Custom shell-edit wrapper lost 2 solves; reverted to flat native tools |
| Nov 26 | `A31` vs `A31-Direct` vs `A31-Review` (18 evals) | All tied 2/6 | All 12 misses had already located relevant files; bottleneck was completion/verification, not retrieval |

## Phase 2: 31B Breakthrough Campaign (Nov 27 – Dec 1)

| Candidate | Model | Local Paired Benchmark | Proj. 120-Task Runtime | Public LB | **Private LB** | Decision |
| --- | --- | --- | ---: | :---: | :---: | --- |
| `A31` | 31B | 5/22 (22.7%) | 7.86h | `0.17` | `0.13` | Superseded |
| `V1-Clean` | 31B | **9/22 (40.9%)** | **11.86h** | Timeout | — | Proved `+4/0` gain; exceeded 12h cap |
| `V2-Rescue` | 31B | 7/22 (31.8%) | 13.95h | — | — | Dropped (over 12h cap, regressed 3 solves) |
| `V3-Turbo` | 31B | 8/22 (36.4%) · 8/20 (40.0%) | 9.89h / 9.82h | `0.17` | `0.08` | Beat timeout; `think=2048` + `temp=0.5` hurt private |
| `V3-Turbo-Rescue` | 31B | 8/22 (36.4%) | 10.81h | — | — | Dropped (0 Stage-2 rescues) |
| `V3.5-Gold` | 31B | 8/20 (40.0%) | 10.67h | — | — | Dropped (tied `V3-Turbo`, slower) |
| **`V4-Precision`** | **31B** | CPU preflight `all_passed` | `<12h` (clean) | **`0.17`** | **`0.17`** | **Final Main Track Pick (#1,235 / 7,139 — Top 17.3%)** |

## Phase 3: Small Model Bonus Track (Gemma 4 E4B, Nov 29 – Dec 2)

| Candidate | Architecture | Local L4×4 Diagnostic | Proj. 120-Task Runtime | Public LB | **Private LB** | Decision |
| --- | --- | --- | ---: | :---: | :---: | --- |
| `E4B-Zero-Single` | Single `LlmAgent`, `think=0`, 5m/36c | 0/1 (`rich_2725`: early wrong edit) | 1.77h | — | — | Baseline control |
| **`E4B-Zero-Verify`** | **2-stage `SequentialAgent` (`NO submit_patch` → fresh 32k verifier), `think=0`, 5m/44c** | **1/2 (`rich_2725`: passed in 43.4s)** | **3.87h** | **`0.06`** | **`0.06896`** | **Final Small Model Pick (#90 / 863 — Top 10.4%)** |
| `E4B-Calibrated` | Single `LlmAgent`, `think=768`, `include_thoughts=true`, `temp=0.2`, 6m/36c | CPU preflight `all_passed` | `<12h` (clean) | `0.05` | `0.05` | Scored post-deadline; confirmed `E4B-Zero-Verify` stronger |

## Reproducing Exact Candidate Archives

| Candidate | Directory | SHA-256 of Deterministic `submission.zip` |
| --- | --- | --- |
| `V4-Precision` | [`configs/v4-precision/`](../configs/v4-precision/) | `2963a2bc466517bf44f1aa8e21e0a8e3ff89c33cf913c8691adefb610a782424` |
| `V3-Turbo` | [`configs/v3-turbo/`](../configs/v3-turbo/) | `fdaa88059cebc8867c869c4c3ed01ddeac3ff7d7f45443716cadebeb79b04380` |
| `V1-Clean` | [`configs/v1-clean/`](../configs/v1-clean/) | `a15bd81d69e1557894b3f7d1eaac1fbe2a1f69927207c36b26bd0b3256e3f923` |
| `A31` | [`configs/a31-4m/`](../configs/a31-4m/) | `0f6117414643536f9ee9a2bcdd456aa41aafc6b2412090c4582aff49e35bd644` |
| `E4B-Zero-Verify` | [`configs/e4b-zero-verify/`](../configs/e4b-zero-verify/) | `445828d91f69389bc49e8d7bc05afb9b4211400162088467605799c6cb648a69` |
| `E4B-Zero-Single` | [`configs/e4b-zero-single/`](../configs/e4b-zero-single/) | `6acfb1707fdf209ade9fafae5c1aa66389394f29d0e2d437de9b94899980e4fe` |
| `E4B-Calibrated` | [`configs/e4b-calibrated/`](../configs/e4b-calibrated/) | `9a6cb63aa08912152a00ecff01bda7e9b887de638480d7daad42fcb2bc7fc9fd` |

## Competition Outcome Summary (Dec 18, 2026)

- **Main Track ($65,000, 7,139 teams)**: Preliminary #1 (`Yurnero`, `0.34`) was disqualified for evaluation tampering (`sys._getframe` reading hidden test source code and forging assertions). Final top 3 (`zegggg`, `Frank G.`, `SkyeWalk`) tied at `0.22`. **Giorgio (`V4-Precision`) finished #1,235 / 7,139 (Top 17.3%, `0.17` Private)**.
- **Small Model Bonus ($10,000, 863 eligible teams)**: Final top 5 tied at `0.0862` (5/58 tasks), led by `Jabrail`. **Giorgio (`E4B-Zero-Verify`) finished #90 / 863 (Top 10.4%, `0.06896` Private — 4/58 tasks)**.
