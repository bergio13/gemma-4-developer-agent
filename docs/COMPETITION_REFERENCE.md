# Kaggle Gemma 4 Developer Agent Competition reference

Verified on **November 26, 2026**, against the current Kaggle competition pages and API, the organizer's starter notebook, and the harness version pinned for this repository. This is a section-by-section paraphrase of the rules and an operational reference. The official competition pages, incorporated rules and Kaggle terms form the binding agreement. Kaggle's Foundational Rules say they prevail over conflicting sponsor-specific terms. [Main competition](https://www.kaggle.com/competitions/gemma-4-developer-agent) · [Official rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules) · [Kaggle Terms of Service](https://www.kaggle.com/terms)

## Competition, dates and prizes

**Google – The Gemma 4 Developer Agent Competition** is a featured, skills-based competition, Kaggle ID **149921**, slug `gemma-4-developer-agent`. Google LLC is the sponsor, based at 1600 Amphitheatre Parkway, Mountain View, California 94043, USA. Kaggle Inc. operates the platform. The objective is to build an offline Gemma agent that can navigate a repository and create patches that fix real Python issues. Prompting, agent design and post-training are possible approaches. The official rules make LoRA optional and the Overview encourages graph use. [Overview](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview) · [Rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules)

| Event | Official date or deadline | Europe/Rome |
| --- | --- | --- |
| Main track opens | September 23, 2026 | September 23 |
| Optional research paper closes | November 12, 2026 at 23:59 UTC | November 13 at 00:59 CET |
| Main-track entry and team merger close | November 25, 2026 at 23:59 UTC | November 26 at 00:59 CET |
| Main-track final submission closes | **December 2, 2026 at 23:59 UTC** | **December 3 at 00:59 CET** |

Kaggle's timeline applies 23:59 UTC to deadlines unless otherwise specified and can be revised by the organizers. Entry requires accepting the rules by the entry deadline. The submission deadline applies to the receipt of a valid submission. Check the active submissions page for final-selection controls and the latest organizer guidance on queued work. [Timeline](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/timeline) · [Submissions](https://www.kaggle.com/competitions/gemma-4-developer-agent/submissions)

| Prize | Amount and eligibility |
| --- | --- |
| Main leaderboard | **$65,000** total. First **$37,000**, second **$18,000**, third **$10,000**. |
| Small Model Development bonus | **$10,000** for the highest-ranked eligible submission using E2B or E4B as its base model. Include that entry among the team's final picks. Normal rules and tie-breaking apply. LoRA is allowed. An eligible small-model entry can also qualify for the main leaderboard awards and participants can enter the paper track. |
| Separate paper track | **$35,000** total. Overall Best Paper **$15,000**, Best New Resource **$10,000**, Best New Application **$10,000**. |

The API's **$75,000** headline equals the main prizes and the small-model bonus. The current Overview shows **$110,000** including the paper track. Use the specific award terms for eligibility. Kaggle provides a separately filtered small-model standings notebook. [Main prizes and small-model terms](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/prizes) · [Small-model standings](https://www.kaggle.com/code/ryanholbrook/gemma-4-developer-agent-small-model-leaderboard) · [Paper rules](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/rules)

## Official rulebook by topic

### Entering and submitting

- **Acceptance and eligibility.** Register on Kaggle and accept the competition rules before entry closes. A submission also signifies acceptance. There is no purchase requirement. Entrants must be at least 18 or the age of majority where they reside, whichever is higher. The sponsor can agree to a youth exception with the appropriate guardian consent. The rules list Crimea, the areas named DNR and LNR, Cuba, Iran, and North Korea among excluded residences, and bar people or represented entities subject to US export controls or sanctions. Local laws can impose additional restrictions or affect prize availability.
- **Representatives and staff.** Entrants representing an employer or entity bind both themselves and that entity and warrant consent covering participation and possible prizes, plus compliance with its policies. Competition Entity employees, interns, contractors, officers and directors can participate where their internal policies and specific rules permit, with prize ineligibility. Competition Entities include the sponsor, Kaggle and related entities. The sponsor can verify eligibility, decide disputes and disqualify entrants who provide false required information.
- **Accounts and teams.** One authentic Kaggle account and at most one team per person. Every teammate registers individually and confirms membership on Kaggle. The main-track team limit is **five**. The team leader can request a merger through Kaggle while the deadline remains open. The merged team must meet the size cap, cumulative submission allowance and all other eligibility terms. The sponsor's cumulative formula is submissions per day multiplied by elapsed competition days, subject to the general merger conditions at the time of the request.
- **Submission limits.** The main-track cap is **one scored submission per day per team** and **up to two selected final submissions**. Kaggle staff also announced a separate **one pending submission per team** restriction. A pending scored job can prevent a new upload even when the daily allowance would otherwise permit one. The rules define a final submission as a user selection or, in the absence of one, a Kaggle automatic selection.
- **Validity and integrity.** Entries must comply with the posted format and deadline. Invalid, incomplete, damaged, altered, counterfeit, fraudulent or late entries can be void. Do not incorporate human predictions or hand labels of evaluation records. A multi-stage competition can require valid entries at multiple stages when its website says so. The sponsor may disqualify cheating, unfair play, tampering, abuse or harassment, and Kaggle can remove an excluded entrant from the leaderboard and withhold platform awards.

[Specific Rules §§2.1–2.3 and 2.7, Foundational Rules §§3.1–3.8 and 3.18](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules) · [Kaggle team submission limits](https://www.kaggle.com/docs/competitions) · [Staff announcement on pending jobs](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747519)

### Data, tools, sharing and licensing

| Topic | Rule and practical consequence |
| --- | --- |
| Competition data | The competition-specific terms allow commercial and non-commercial use, including competition development, academic research, education and Kaggle forum use. The data-use heading specifies Apache 2.0. The same rules impose data-security and access restrictions, so broad permitted purposes do not grant permission to redistribute the competition data to outsiders. |
| Data security | Take suitable precautions against access by anyone who has not accepted the rules. Do not make competition data available to nonparticipants, including through public mirrors or bundled artifacts. Notify Kaggle promptly of a suspected unauthorized disclosure or access and cooperate in correcting it. |
| Team-private work | Competition-related code and data may be shared within the official team. Private sharing across teams or outside teams is prohibited unless expressly allowed. An official team merger changes the team boundary. |
| Public code | If sharing competition code publicly, share it through this competition's Kaggle discussions or associated notebooks for all competitors. Respect third-party rights. The rules treat shared code as licensed under an OSI-approved license permitting commercial use, including use in models that depend on it. |
| Open-source dependencies | Use open-source code under an OSI-approved license that permits commercial use when that code is used in the model or to generate the submission, subject to any specific terms. Keep records of licenses and provenance for every external dependency used in the entry. |
| External data and models for development | Allowed unless prohibited by the host. External data must be publicly and equally available at no cost, or meet the host's reasonableness standard. The host can consider access, geography, software-license costs and price. An inexpensive subscription is a possible example, with eligibility still dependent on the host's assessment. The scorer has a separate four-model allowlist and runs offline. |
| Automated ML tools | Teams may use appropriately licensed automated ML tools if the team can still meet the winner license, delivery, reproducibility and warranty obligations. |
| Winner license | The competition's named license is **Apache 2.0**. The operative clause requires an OSI-approved license for the winning submission and producing source, permitting commercial use by the sponsor. The clause makes exceptions for qualifying commercially available third-party software and certain incompatible input datasets or pretrained models. Those exceptions do not create a right to use or redistribute third-party materials outside their own terms. |

[Specific Rules §§2.4–2.6 and 2.8, Foundational Rules §§3.5–3.6 and 3.14](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules) · [OSI approved licenses](https://opensource.org/licenses) · [Apache 2.0 text](https://www.apache.org/licenses/LICENSE-2.0)

### Ranking, awards and legal conditions

| Official rule section | What it covers |
| --- | --- |
| Foundational §§2–3 | Kaggle hosts and administers the contest on the sponsor's behalf as an independent contractor. The sponsor decides winners and awards prizes. The competition period runs to the final deadline. The sponsor may add or change deadlines and publishes changes on the site. Entrants are responsible for checking and converting them. |
| Foundational §7 | Public ranking uses the public scoring split. Final standing uses the private leaderboard, subject to compliance. Ties go to the earlier submitted entry. If a result is disqualified, the next eligible ranked entry moves up. |
| Foundational §8 | Potential winners are reached by email. A response is required within **one week** of first notification. A potential winner may decline within **one week** after the final deadline. A non-response or declination can forfeit the award and may lead to disqualification. A declining entrant may be asked for verification materials. Sponsor decisions are final, and Kaggle publishes the final standings. |
| Specific §2.8 and Foundational §9 | Potential winners provide software and documentation sufficient to regenerate the winning entry, including training, inference, compute and environment details. The sponsor may require architecture, preprocessing, loss, training details, hyperparameters and a reproducible repository. For qualifying commercial software, provide its identity, procurement and configuration details. Winners must have authority to grant the required license and supply eligibility, license, release, and tax forms. |
| Foundational §9 | Sponsor reviews eligibility and compliance. It may disqualify or allow **one week** after notice to remedy defects, including licensing issues. Acceptance paperwork is due **two weeks** after notification of required documents. Awards are normally issued around **30 days** after receipt. Prizes are nontransferable. Eligible teammates split monetary awards equally unless they unanimously agree to another allocation and notify Kaggle before issuance. |
| Foundational §§10–11 | Winners bear prize taxes and must provide required tax documentation. Withholding and applicable law govern payments. Failure to comply can forfeit an award. US residents may receive a Form 1099. Examples of required acceptance forms are W-9 and W-8BEN. |
| Foundational §§12–13 | By participating, entrants accept the stated publicity use of their name and likeness unless law prohibits it. Kaggle and the sponsor handle submitted personal data as independent controllers. Data may be transferred internationally to the sponsor. Kaggle's privacy policy and support channels cover account data and access, correction, portability or deletion requests. |
| Foundational §§14–15 | Entrants warrant originality, sufficient ownership and licensing rights, and legal compliance. The rules include indemnity, defense and release provisions concerning submissions, rights violations, misrepresentation, competition participation, prizes and technical failures. Kaggle and the sponsor disclaim responsibility for specified website, transmission, submission and award-notice failures. |
| Foundational §§16–17 | The sponsor can cancel, suspend or change the competition when its operation or integrity is compromised, and can disqualify tampering. Participation, submission and prizes do not establish an employment or confidential relationship. |
| Specific §2.9 | California law governs, excluding its conflict-of-laws rules, subject to any applicable contradictory specific terms. The stated exclusive venue is the federal or state courts in Santa Clara County, California. Invalid provisions are severable. |
| Foundational §18 | Defines competition data, entry, final submission, participant, public and private leaderboards, sponsor, submission and team. An entry is joining or accepting the rules. A submission is the separate evaluated artifact in the required format. |

[Official competition rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules) · [Winning model documentation guidelines](https://www.kaggle.com/WinningModelDocumentationGuidelines) · [Kaggle privacy](https://www.kaggle.com/privacy) · [Kaggle support](https://www.kaggle.com/contact) · [US sanctions programs](https://ofac.treasury.gov/sanctions-programs-and-country-information)

## Data description

### Published and scoring splits

- The mounted public development dataset contains **129 tasks** from `fastapi/fastapi`, `Textualize/rich`, `psf/requests` and `encode/httpx`. They include real fixes and feature requests. The public leaderboard is calculated on a hidden scoring split. Kaggle replaces the mounted public training data during competition scoring.
- The official Data page says there are **about 120** hidden cases, split approximately evenly between the public and private leaderboard evaluations, and that hidden cases come from private repositories. The harness guide and a staff reply distinguish those repositories from the development set. Treat runtime calculations using 120 as estimates and the actual hidden task count and identities as undisclosed.
- Curation mined changes spanning functional Python code and tests, linked changes to issue descriptions, and filtered out mechanical changes, low-signal cases and documentation-only work. The published verification design requires failure on the original snapshot with tests applied and success with the reference fix and tests together. Hidden tasks also received a frontier-model solvability check, with success or proximity to passing by one test case. This describes curation. Public controls should be checked in the actual local runner because environment mismatches can invalidate individual local results.

[Data description](https://www.kaggle.com/competitions/gemma-4-developer-agent/data) · [Staff note on training versus scoring environments](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747248#3535945)

### Files and schemas

| Artifact | Contents and use |
| --- | --- |
| `tasks.jsonl` | One JSON object per public task. The top-level file visible in the API is **1,984,455 bytes** in the checked data view. |
| `snapshots/<instance_id>.tgz` | **129** compressed Git snapshots. The working tree is frozen at the task's base commit and later commits are removed. The agent can consult snapshot history and make comparisons inside its task workspace. |
| `graphs/<repo_short>_<base_commit>.json` | Serialized directed NetworkX multigraph for Python syntax, calls and dependencies. The data description lists 127 commit-named objects plus 129 task-name hard links, or 256 logical names. The browsable API tree lists 127 canonical files. Resolve the task by repository and commit when a task-name alias is absent. |
| `embeddings/<repo_short>_<base_commit>.npz` | Per-symbol arrays for offline retrieval. The same 127 canonical files and 129 logical aliases distinction applies. Members are `<node_id>.npy`, each a **256-element float32** vector. |
| `wheels/` | **124** offline historical dependency wheels. This data directory is distinct from the organizer's pinned notebook software wheelhouse. The Docker task environment mounts its wheel input at `/wheels/` for offline dependency setup. |
| `docker/` | Four files, `Dockerfile.sandbox`, `Dockerfile.public`, `imp.py` and `telnetlib.py`. The published Docker sandbox uses Python **3.13** and the shims help older suites. The pinned Kaggle notebook host used in this repo is Python **3.12**. |
| `sandbox/setup.py` | Organizer preparation routine for public snapshots. It recognizes dependency declarations such as `pyproject.toml`, `setup.cfg` and requirements files. Its documented Docker workflow installs offline and makes the workspace importable. Actual preparation depends on the backend. |
| `sample_submission/` | Organizer's declarative example with a root agent, evaluation config, sampling config, prompts, subagent and example adapter directories. The starter notebook demonstrates switching between the four permitted models and removing sample adapters tied to 31B when switching model size. |
| `HARNESS_README.md` | Technical reference for the compiler, evaluator, tool schemas, isolation and local CLI. A copy is kept next to this document. |
| `/kaggle/working/submission.parquet` | Internal prediction table produced during scoring. `id` maps to the task ID and `prediction` contains the generated unified diff or `NO_PATCH`. The competition entry is the agent ZIP. |

| Public task field | Meaning |
| --- | --- |
| `instance_id` | Repository short name and issue or pull request identifier, such as `httpx_3672`. |
| `repo` | Source repository in owner/name form. |
| `base_commit` | Forty-character Git commit SHA locating the original snapshot. |
| `problem_statement` | Bug report or feature description supplied to the agent. |
| `hints_text` | Optional maintainer or issue context. It can be empty. |
| `patch` | Reference unified diff for public development, analysis and controls. Hidden task inputs omit it. |
| `test_patch` | Public evaluation test diff. During scoring, the private verifier gets its tests separately through the secret solution artifact. |
| `created_at` | ISO 8601 issue or pull request creation timestamp. |

Graph metadata comprises `directed`, `multigraph` and a general metadata object `graph`. `nodes` records a qualified `id`, a readable `name` and source `text` for each code entity. `edges` records `source`, `target`, a relationship `type` such as `calls`, and an integer `key` to distinguish multiple edges between the same symbols. To avoid accidental leakage in local evaluation, keep `patch` and `test_patch` out of agent prompts and accessible task files. [Official data and schema](https://www.kaggle.com/competitions/gemma-4-developer-agent/data) · [Starter notebook](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent) · [Harness guide](HARNESS_README.md)

## What you can submit

### Archive and declarative configuration

Submit **`submission.zip` with `agent.yaml` at the archive root**. Keep only one root agent configuration. The harness's general discovery logic also recognizes `agent.yml`, `root_agent.yaml` and `root_agent.yml`. Use the exact `agent.yaml` name required by the competition Evaluation page. A nested wrapper directory around the full bundle would put it in the wrong location. [Official evaluation](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/evaluation) · [Root discovery and schema](HARNESS_README.md#2-submission-contract--declarative-agent-schema-adk-submission)

| Optional path | Purpose |
| --- | --- |
| `eval_config.yaml` | Per-task agent limits under the `evaluation` mapping. |
| `configs/` and `prompts/` | Sampling settings, text instructions, or other supported YAML configuration referenced by the agent. |
| `sub_agents/` | Declaratively configured delegation, agents used as tools, or workflow elements. |
| `skills/<skill-name>/SKILL.md` | Skill manifest with YAML frontmatter including its name. A skill can carry reference materials and runnable sandboxed scripts. |
| `adapters/<adapter-name>/adapter_config.json` and `adapter_model.safetensors` | Optional PEFT LoRA adapter for the selected base. |

- The organizer's sandboxed compiler supports `LlmAgent` by default, along with `SequentialAgent`, `ParallelAgent` and `LoopAgent`. Declare available harness tools by name. To invoke a subagent as a tool, use an `agent_tool` entry with its config path and optional `skip_summarization`. The compiler resolves configured components against its registries. Arbitrary host Python entry points, callbacks, servers or graders are outside the supported submission interface.
- The root and subagent configuration can set instructions, descriptions, skills, delegation references, generation parameters, and optional adapter names. State references can include `problem_description`, `hints` when present, and a declared agent output key. The task prompt is also supplied by the harness and includes the issue, available hints, budget, applicable tools, and a bounded workspace listing.
- The official `!include` paths resolve relative to the including file. Text and Markdown includes supply UTF-8 strings. YAML files are parsed recursively with cycle checks and depth 10. Bundle paths must remain within the archive, with traversal and symlinks rejected. The repository's helper validator is an additional check and may be more restrictive than the official compiler.
- Skill scripts execute inside the task environment through `run_skill_script` using the shared task time budget and workspace. The skill interface also supports loading instructions and resources. The Overview mentions Bash scripts, while the pinned submission extension allowlist omits standalone `.sh` files. Use supported `.py` skill scripts or the registered shell tool for shell commands.

[Model, tool and skill rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview) · [ADK configuration reference](https://adk.dev/agents/config/) · [Harness guide](HARNESS_README.md) · [Organizer starter validation](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent)

### Models, adapters and structural limits

| Accepted base model identifier | Small-model prize eligible |
| --- | --- |
| `gemma-4-31b-it-qat-w4a16-ct` | No |
| `gemma-4-12b-it-qat-w4a16-ct` | No |
| `gemma-4-e4b-it-qat-w4a16-ct` | Yes, if selected as a final submission |
| `gemma-4-e2b-it-qat-w4a16-ct` | Yes, if selected as a final submission |

All agents within a submission must resolve to **one** of these quantized base models. The harness checks the root, subagent and tool-agent declarations and can inspect other agent YAML files in the bundle. Local CLI registrations include other checkpoints, which do not confer scoring eligibility. Earlier Overview copies that list only 31B predate the current allowlist. Staff describe possible concurrent model calls using `ParallelAgent`, with tool calls still executed sequentially. Test the exact workflow on the pinned stack before relying on that behavior. [Current model rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview) · [Model expansion announcement](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748287) · [Official model inputs](https://www.kaggle.com/models/google/gemma-4/other)

The scorer serves the registered base checkpoint. Weight changes for an entry belong in the supported PEFT LoRA format, with base-compatible tensors and tokenizer/module layout. Multiple agents can use distinct adapter names while sharing the same base. Adapter names start with an alphanumeric character and may then include letters, digits, periods, underscores and hyphens. The documented server provisions adapter slots from discovered adapters and sizes rank from their configs, with a fallback of 128 when rank is unavailable. Validate adapter compatibility and GPU memory on the pinned stack. The full archive still counts against the 3 GiB unpacked budget, including every adapter. [Model and adapter rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview) · [Adapter serving and sizing](HARNESS_README.md#34-multi-lora-serving-adapters--sizing-guidelines)

| Check | Pinned harness limit |
| --- | --- |
| Unpacked archive, including adapters | **3 GiB = 3,221,225,472 bytes**. The starter asserts at most this size. This repository builds strictly below it. Leave headroom. |
| Allowed file suffixes | `.yaml`, `.yml`, `.md`, `.txt`, `.py`, `.json`, `.safetensors`. Adapter tensors use `.safetensors`. |
| Files | 10,000 total, of which at most 1,000 are YAML. |
| YAML and skills | 50 MiB YAML size bound, including the documented include expansion bound. Each skill directory is capped at 50 MiB. |
| Instructions | 1,000,000 characters per agent and 10,000,000 across the tree. |
| Agent and skill counts | 500 compiled agents, depth 50, and up to 1,000 skills. |
| Loop agent | Up to 500 iterations. |
| Context | **32,768 tokens**, shared by input history, generated reasoning and output. |
| `max_output_tokens` | 1–32,768, default 16,384 in the pinned constraints. |
| `thinking_config.thinking_budget` | 0–32,768, default 4,096 in the pinned constraints. Zero disables thinking. Positive values cap reasoning per generation request through the serving integration. |
| Other generation settings | Registered schema fields include temperature, top-p, top-k, penalties, stop sequences, MIME type, seed and thinking controls. Temperature must be nonnegative, top-p between zero and one, and top-k positive. Host-altering options and extra tool declarations inside generation config are rejected. |

`include_thoughts: false` with a positive thinking budget removes thought content from responses and subsequent context under the documented serving path while retaining current-turn reasoning. If neither reasoning field is specified, the flag can act as the fallback reasoning switch. The schema accepts `thinking_level` MINIMAL, LOW, MEDIUM, HIGH or NONE, but the pinned vLLM path is documented and tested with numeric `thinking_budget`. A fixed seed aids comparisons. This repository observed different outcomes with the same seed. [Pinned generation and archive limits](HARNESS_README.md#24-enforced-structural-limits--generation-constraints) · [Starter configuration](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent) · [Observed results](../TEST_RESULTS.md)

## Execution, tools and grading

### Three different clocks

| Clock | What it measures |
| --- | --- |
| **Competition generation clock** | Up to **12 hours** across all scoring tasks, including task setup and excluding patch validation. For roughly 120 tasks, 12 hours averages six minutes per task before allowing for setup and overhead. This is a planning calculation. |
| **Configured per-task agent wall clock** | Starts after the task environment is prepared. Inference, tool work and the agent's idle or reasoning time consume it. A command timeout and a call or turn limit can also constrain progress. |
| **Kaggle notebook GPU quota** | Account charging for GPU session time, including startup, setup, local grading and idle time. The L4 ×4 rate in the competition Overview is **2× elapsed time** relative to T4 ×2 and P100. It can change. Account usage and remaining quota should be verified in Kaggle. |

L4 ×4 machines supply **96 GB aggregate VRAM** across four 24 GB cards. Kaggle restricts this accelerator to notebooks attached to the competition and requires Internet Off on all L4 sessions. Violating the restriction can lead to moderation. A closed model server does not end an active notebook session, so save or download the artifacts and end the session to stop its billing. [Scoring clock](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/evaluation) · [Accelerator policy](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview) · [NVIDIA L4 on Google Cloud](https://cloud.google.com/compute/docs/gpus#l4-gpus)

| Inference setting | Meaning and documented default |
| --- | --- |
| `evaluation.max_time_minutes` | Per-task agent limit. Documented harness default 60 minutes. The historical sample used one minute. |
| `evaluation.max_tool_calls` | Charged tool-call limit. Documented scoring inference default 100. The local CLI default can be unset. The historical sample used 10. |
| `evaluation.max_turns` | Agent loop turn limit. Documented fallback 500. The historical sample used 50. |
| `evaluation.timeout_seconds` | Phase 1 single-command timeout, documented default 300 seconds. A failing command does not by itself end the agent session. |
| Phase 2 verification timeout | The pinned scoring guide documents **300 seconds** for pytest. The local CLI exposes its own verification timeout. |
| Tool response limits | Default 5,000 characters for command stdout and stderr individually and documented diff or graph output caps. `read_file` returns at most 150 lines and 10,000 characters. |

For example, this repository's scored A31 uses four minutes, 60 charged calls, 80 turns and a 60-second command timeout. These are candidate choices. Changing them should be evaluated on total repair rate and the competition runtime projection. Include server startup and measured setup in conservative runtime planning. Avoid uploading a configuration whose forecast relies on every task finishing far before its declared limit without evidence. [Pinned budgets and context management](HARNESS_README.md#7-budgets-operational-limits--context-management) · [A31 results](../TEST_RESULTS.md)

### Registered tools

`run_command` executes a shell command in the offline workspace and accepts one `command` argument. For the pinned implementation, the command timeout is limited by the configured timeout and the remaining agent time, with a five-second floor in that remaining-time calculation. Shell commands can run targeted checks. Other files are accessed through the scoped workspace tools by repository-relative paths. [Official tool registry](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview) · [Harness tool details](HARNESS_README.md#6-built-in-tools-reference-swegemmatools)

| Tool | Key inputs and behavior | Charged call |
| --- | --- | :---: |
| `run_command` | `command`. Returns capped output, exit code or a structured error. | Yes |
| `get_status` | Budget use, time remaining, limits and patch status. Generation and wall time still elapse. | No |
| `submit_patch` | Captures the eligible working-tree diff and ends the repair when the current turn finishes. Call after inspection and verification. | No |
| `read_file` | `filepath`, optional `start_line` and `end_line`. Inclusive, one-based bounds. Response identifies truncation. | Yes |
| `edit_file` | `filepath`, `old_string`, `new_string`, optional `allow_multiple` default false. Exact matching is followed by whitespace-tolerant and token-oriented matching. Ambiguous matches require explicit permission. | Yes |
| `write_file` | `filepath` and `content`. Creates or overwrites a workspace file and can create parent directories. | Yes |
| `get_code_neighbors` | `node`, optional `edge_type`, and `max_neighbors` default 50. Finds callers, callees and other graph relationships. | Yes |
| `search_similar_code` | `query` and `k` default 10. Use an indexed symbol name or qualified path. Retrieval relies on stored embeddings and can fall back to lexical matching. | Yes |
| `get_code_subgraph` | `nodes`, a list of symbols. Returns relationships induced by the listed nodes. | Yes |

The harness can recover from ordinary tool errors and issue continuation nudges when a turn ends without a patch. The documented integration uses up to three consecutive nudges without valid tool progress. The pinned technical guide records ADK context compaction after 15 events or at a 14,336-token threshold, overlap of two events and retention of five, plus prefix-cache settings of 2,048 minimum tokens, 1,800 seconds and ten cache intervals. It also describes transient model request retries. These are harness implementation settings, separate from the submission schema. [Interaction protocol](HARNESS_README.md#5-harness-to-agent-interaction-protocol) · [Compaction and retry settings](HARNESS_README.md#72-automatic-context-window-compaction--prefix-caching)

### Phase 1 generation and Phase 2 verification

1. **Prepare.** Create a task workspace from a snapshot, configure offline dependencies, and mark a Git baseline. Agent and verification workspaces are isolated. The documented Docker backend runs offline with two vCPUs and 4 GiB memory per container. Kaggle's starter uses the subprocess backend. Do not assume Docker's Python version or resource caps also apply to that backend.
2. **Generate.** The agent uses the provided issue, hints where present, tools and workspace. A final `submit_patch` captures the diff and normally terminates the agent loop. If the session ends first, the harness can recover the working-tree diff. A timeout can still yield a verified repair if the correct patch was already on disk.
3. **Extract.** The harness marks untracked files for inclusion and captures a binary-capable Git diff against its baseline. Keep scratch files out of the submission diff, for example by creating them in the task's temporary directory through `run_command`. Test and runner configuration changes are protected. Script or documentation changes can be legitimate where the issue requires them and the paths are eligible.
4. **Verify independently.** In a fresh workspace, the official verifier applies the eligible agent patch, restores protected paths, applies the official test patch, and runs the selected pytest targets under hermetic test settings. The pinned guide describes temporarily disabling the AnyIO plugin and the pytest-timeout plugin option in this command while retaining the verifier's external timeout.
5. **Score.** A task resolves only when pytest exits **0** and its JUnit report confirms at least one pass, no failures or errors, and all required test nodes present and passing. Required nodes cannot be skipped. The score is resolved tasks divided by all tasks in the scoring split. No eligible patch or a failed application cannot earn a repair. Faster execution, successful tool calls, and explicit submission have diagnostic value and no partial-credit category.

The pinned guide lists protected Python test paths under `tests/`, `test/` and `testing/`, filenames `test_*.py` or `*_test.py`, and configs or hooks including `conftest.py`, `pytest.ini`, `.pytest.ini`, `pyproject.toml`, `tox.ini`, `setup.cfg`, `sitecustomize.py`, `usercustomize.py`, `_swegemma_stubs.py` and `*.pth`. The verifier also protects paths associated with the official test patch. Deliver the requested behavior through the implementation. [Official metric](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/evaluation) · [Pinned extraction and grading procedure](HARNESS_README.md#8-patch-extraction--phase-2-verification-verify_task)

### Reproduce the organizer's environment

| Input | Reproducible configuration used in this repo |
| --- | --- |
| Competition attachment | `gemma-4-developer-agent`. The usual mounted directory is `/kaggle/input/competitions/gemma-4-developer-agent`. The toolkit also accepts `/kaggle/input/gemma-4-developer-agent` when `tasks.jsonl` and `snapshots/` are present. |
| Organizer wheelhouse | `metric/gemma-4-developer-agent-wheelhouse/31`. Usual mount is `/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse`. A flat input mount is also supported by this repo. Check the inventory and hashes. |
| Model | Attach the official version **2** input for the chosen variant. The mount used by the starter is `/kaggle/input/models/google/gemma-4/other/<model-id>/2`. A ZIP can omit model weights because Kaggle supplies the registered base. |
| Notebook Python | Python **3.12** on the official Kaggle image pinned in the toolkit. The saved image digest is `sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461`. |
| Library pins | `swegemma 0.2.11`, `adk-submission 0.2.13`, `adk-eval-core 0.1.0`, `google-adk 1.36.1`, `google-genai 2.11.0`, `vllm 0.19.1` and `transformers 5.13.1`. |
| Serving | The documented L4 setup uses tensor parallelism **4**, **0.90** GPU memory utilization, a **32,768**-token context, Gemma-specific reasoning and tool-call parsers and automatic tool choice. The 12B variant requires the starter's model-type and architecture override on this pinned stack. |

These are verified starter or repository settings for reproducibility. The official scorer controls its own runtime. Kaggle's notebook source upload limit and the 3 GiB uncompressed **agent ZIP** limit apply to different artifacts. This repository checks its prepared notebook source against **1,000,000 bytes** before private import. [Organizer starter notebook, version 3 source](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent) · [Wheelhouse](https://www.kaggle.com/datasets/metric/gemma-4-developer-agent-wheelhouse) · [Local pins](../requirements-kaggle.txt) · [Wheel inventory](wheelhouse_inventory.json)

## Participant workflow

1. **Join and attach inputs.** Accept the rules before the entry deadline. Open the organizer's starter as a reference and attach the public competition dataset, the specified offline wheelhouse and the model variation. Use an eligible Kaggle environment. Verify the selected machine, offline setting, model version and mounts before starting.
2. **Build the agent.** Keep the selected model consistent across the tree. Compile the configuration with the official compiler on the pinned stack. Check resolved tool names, generation settings, skills and adapters. Run an actual transport check for any skill or editing path on which the agent depends. Keep keys, raw benchmark data, logs and private experiment records out of the submission archive.
3. **Test grades before spending GPU time.** Use fresh empty and public-reference controls to validate each local task environment. Inspect failed controls for imports, dependencies or test-runner issues. Keep diagnostic setup changes and exploratory controls outside the submitted agent, and retain blocked tasks in reports. An available patch or clean tool response is insufficient by itself for validation.
4. **Run a bounded model evaluation.** Use fresh task environments and record candidate hashes, budgets, model input, test environment and execution order. Compare verified repairs first. Check approximate generation time across the full hidden workload. Keep the original output ZIP and manifest, patches, grader logs and traces where available. Avoid extrapolating a competitive score from a few hand-picked development cases.
5. **Package and submit.** Validate the contents of the exact `submission.zip`, including the root YAML, size, allowed files and configuration. Submit the ZIP through the competition's submission flow and record its hash and Kaggle reference. Kaggle's generic notebook flow uses a saved version and the generated output file, where the competition interface offers it. The official starter puts `submission.zip` in `/kaggle/working`. The internal parquet is produced by the evaluator.
6. **Track scoring and select finalists.** Check the state and score on the submissions page. Explicitly select up to two eligible finals in Kaggle before the deadline, including any small-model entry for the bonus. Recheck the competition page for new rules, updated queue guidance and the selections Kaggle shows.

[Starter notebook](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent) · [Official evaluation](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/evaluation) · [Kaggle submission workflow](https://www.kaggle.com/docs/competitions) · [Local toolkit commands](TOOLKIT.md) · [Competition submissions](https://www.kaggle.com/competitions/gemma-4-developer-agent/submissions)

### Queue and timeout handling

- Kaggle staff reported **20–24 hours** as typical submission-to-score turnaround in the November queue update. Their breakdown at that time was about 8–9 hours waiting for a machine, 9–10 hours running the notebook and 2–2.5 hours scoring. Approximately 94% finished within 24 hours in that snapshot. This was an observation, and later waits can differ. Budget submission lead time separately from the agent's 12-hour generation clock. [November staff queue update](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/760471)
- For ordinary pending or queued entries, the staff update advised waiting. Earlier staff notices document recovery for particular infrastructure failures and the one-pending restriction. Those historical recoveries do not promise recovery for a new run. Record the submission reference and check the staff thread for the applicable guidance. [Queue failures and recovery](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747519) · [Early infrastructure reruns](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743683)
- Plan to finish all tasks within 12 hours. The current Evaluation page specifies the deadline but does not promise a score for an incomplete run. The checked November 26 forum question about partial results contained no organizer confirmation. Use a runtime margin and avoid basing a finalist on an assumed partial-score policy. [Official 12-hour limit](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/evaluation) · [Open clarification about overruns](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/761995)

### Project-specific evidence

- The best recorded public entry is frozen **A31 at 0.17**, after the **0.06** 12B entry. Archived local results, including A31-Probe, ShellEdit, the model and time comparisons, and the weight-edit replay, are linked in the test log. These local scores measure development or local holdout performance. [Campaign test and results log](../TEST_RESULTS.md)
- The project validated nine healthy pairs on the original ten-task local panel. Requests 6757 remains blocked by an expired public mTLS certificate. The separate certificate-time experiment is diagnostic and does not count toward the strict gate. Kaggle staff said the public training repositories differ from the test set and that scored reference patches passed in their environment. [Local certificate evidence](../experiments/campaign/CERTIFICATE_EVIDENCE_20261110.md) · [Staff clarification](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747248#3535945)

## Separate paper track

The optional research track uses Kaggle Writeups and is open to original, unpublished agentic software engineering research. Participation in the main prediction track is optional. It opened **September 22, 2026** and closed **November 12 at 23:59 UTC**. The paper rules list a five-person team limit, five submissions per day and up to two final selections for that track. [Paper overview and timeline](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/overview) · [Paper rules](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/rules)

- The submission is a formally submitted Writeup, up to **3,000 words**. Include a title and subtitle, abstract, introduction, research methods and experiments, related work and citations. The track is non-archival. Optional supporting code goes in a public, freely accessible Kaggle notebook. An accessible paper PDF can be linked through the public project field. Private Kaggle resources attached to a public Writeup may become public after the deadline.
- The five equally weighted rubric categories are **novelty, quality, relevance, verifiability and clarity**, each scored **0–5** and averaged. The paper Evaluation page describes awards for three submissions, earlier-entry tie-breaking and replacement by the next eligible paper after disqualification. Individual rubric results are private. Suitable topics include tuning and reinforcement learning, repository comprehension, benchmark construction and graph reasoning.

[Paper requirements and rubric](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/overview) · [Paper rules and prizes](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/rules)
