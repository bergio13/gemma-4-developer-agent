"""Create immutable experiment candidates and repository/commit grouped panels."""

from collections import defaultdict
import json
from pathlib import Path
import random
import shutil

import yaml

from .config import MODELS, load_yaml, validate


def write_candidate_text(path, text):
    """Keep byte identities stable when preparing Windows bundles on Linux."""
    original = path.read_bytes() if path.exists() else b''
    normalized = text.replace('\r\n', '\n').replace('\r', '\n')
    if path.exists() and path.read_text(encoding='utf-8') == normalized:
        return
    newline = '\r\n' if b'\r\n' in original else ('\r' if b'\r' in original else '\n')
    path.write_bytes(normalized.replace('\n', newline).encode('utf-8'))


def read_tasks(path):
    tasks = []
    seen = set()
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                task = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed task JSON on line {number}") from error
            if not isinstance(task, dict) or any(not isinstance(task.get(k), str) or not task[k]
                                                for k in ("instance_id", "repo", "base_commit")):
                raise ValueError(f"Missing task identity on line {number}")
            if task["instance_id"] in seen:
                raise ValueError(f"Duplicate task ID: {task['instance_id']}")
            seen.add(task["instance_id"])
            tasks.append(task)
    if not tasks:
        raise ValueError("No tasks found")
    return tasks


def split_tasks(tasks, smoke_ids, seed=42):
    ids = {t["instance_id"] for t in tasks}
    smoke_ids = set(smoke_ids)
    if len(smoke_ids) < 2 or not smoke_ids <= ids:
        raise ValueError("Supply at least two known smoke task IDs, all present in the dataset")
    groups = defaultdict(lambda: defaultdict(list))
    for task in tasks:
        groups[task["repo"]][task["base_commit"]].append(task["instance_id"])
    rng = random.Random(seed)
    development, holdout = [], []
    for repo in sorted(groups):
        commits = sorted(groups[repo])
        eligible = [commit for commit in commits if not smoke_ids.intersection(groups[repo][commit])]
        rng.shuffle(eligible)
        count = min(len(commits) - 1, len(eligible), max(1, round(len(eligible) * 0.2))) if len(commits) > 1 else 0
        held = set(eligible[:count])
        for commit in commits:
            (holdout if commit in held else development).extend(groups[repo][commit])
    panel = []
    dev_set = set(development)
    for repo in sorted(groups):
        available = sorted(t["instance_id"] for t in tasks if t["repo"] == repo and t["instance_id"] in dev_set)
        fixed = sorted(smoke_ids.intersection(available))
        others = [i for i in available if i not in fixed]
        rng.shuffle(others)
        panel.extend(fixed + others[:max(0, 3 - len(fixed))])
    broader = list(panel)
    queues = {}
    for repo in sorted(groups):
        queues[repo] = sorted(t['instance_id'] for t in tasks
                              if t['repo'] == repo and t['instance_id'] in dev_set and t['instance_id'] not in panel)
        rng.shuffle(queues[repo])
    if len(broader) > 20:
        raise ValueError('Initial panel exceeds the 20-task development allocation')
    while len(broader) < 20 and any(queues.values()):
        for queue in queues.values():
            if queue and len(broader) < 20:
                broader.append(queue.pop(0))
    # This artifact contains identities only, never issue text, reference patches or tests.
    return {"schema_version": 1, "seed": seed, "smoke": sorted(smoke_ids),
            "development_pool": sorted(development), "development": sorted(broader),
            "holdout": sorted(holdout), "initial": sorted(panel),
            "groups": {t["instance_id"]: [t["repo"], t["base_commit"]] for t in tasks}}


def prepare(source, output, variant="helpers", model="gemma-4-12b-it-qat-w4a16-ct",
            thinking_budget=None, seed=None, prompt_file=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Candidate output must be a new directory outside its source")
    if model not in MODELS:
        raise ValueError("Model is not permitted")
    if thinking_budget is not None and (type(thinking_budget) is not int or not 0 <= thinking_budget <= 32768):
        raise ValueError('Thinking budget must be an integer from 0 to 32768')
    if seed is not None and type(seed) is not int:
        raise ValueError('Seed must be an integer')
    prompt = Path(prompt_file).read_text(encoding='utf-8') if prompt_file else None
    if variant not in ('helpers', 'baseline', 'workflow'):
        raise ValueError('Unknown candidate variant')
    shutil.copytree(source, output)
    for path in [*output.rglob("*.yaml"), *output.rglob("*.yml")]:
        # Resolve includes before rewriting only agent documents; prompt text stays external.
        document = load_yaml(output, path.relative_to(output).as_posix())
        if isinstance(document, dict) and "model" in document:
            text = path.read_text(encoding="utf-8")
            import re
            text = re.sub(r"(?m)^(\s*model:\s*).*$", lambda m: m[1] + model, text)
            text = re.sub(r"(?m)^\s*adapter:.*\n?", "", text)
            write_candidate_text(path, text)
    adapters = output / "adapters"
    if adapters.exists():
        shutil.rmtree(adapters)
    budget = {"evaluation": {"timeout_seconds": 60, "verification_timeout_seconds": 300,
                             "max_tool_calls": 60, "max_time_minutes": 4, "max_turns": 80}}
    write_candidate_text(output / "eval_config.yaml", yaml.safe_dump(budget))
    if variant == "workflow":
        agent = load_yaml(output, "agent.yaml")
        agent.pop("skills", None)
        write_candidate_text(output / "agent.yaml", yaml.safe_dump(agent, sort_keys=False))
        skills = output / "skills"
        if skills.exists():
            shutil.rmtree(skills)
    elif variant not in ("helpers", "baseline"):
        raise ValueError("Unknown candidate variant")
    if thinking_budget is not None or seed is not None or prompt is not None:
        agent = load_yaml(output, 'agent.yaml')
        sampling = agent['generate_content_config']
        if thinking_budget is not None:
            sampling.setdefault('thinking_config', {}).update(
                thinking_budget=thinking_budget, include_thoughts=thinking_budget != 0)
        if seed is not None:
            sampling['seed'] = seed
        if prompt is not None:
            agent['instruction'] = prompt
        write_candidate_text(output / 'agent.yaml', yaml.safe_dump(agent, sort_keys=False))
    return validate(output)
