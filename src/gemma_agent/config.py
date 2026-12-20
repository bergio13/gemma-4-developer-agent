"""Read declarative submissions without executing participant code."""

import hashlib
import json
import math
from pathlib import Path, PurePosixPath

import yaml

MODELS = frozenset(f"gemma-4-{size}-it-qat-w4a16-ct" for size in ("12b", "31b", "e4b", "e2b"))
EXTENSIONS = frozenset((".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors"))
MAX_SIZE = 3 * 1024**3
ROOT_NAMES = ("agent.yaml", "agent.yml", "root_agent.yaml", "root_agent.yml")
TOOLS = ("run_command", "submit_patch", "get_status", "read_file", "edit_file", "write_file",
         "get_code_neighbors", "search_similar_code", "get_code_subgraph")
PINS = {"swegemma": "0.2.11", "adk-submission": "0.2.13", "adk-eval-core": "0.1.0",
        "google-adk": "1.36.1", "google-genai": "2.11.0", "vllm": "0.19.1",
        "transformers": "5.13.1"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def safe_path(root, relative):
    root = Path(root).resolve()
    relative = str(relative)
    path = PurePosixPath(relative.replace("\\", "/"))
    if not relative or path.is_absolute() or ".." in path.parts or ":" in relative or "\0" in relative:
        raise ValueError(f"Unsafe submission path: {relative!r}")
    candidate = root.joinpath(*path.parts)
    for part in (candidate, *candidate.parents):
        if part == root:
            break
        if part.is_symlink():
            raise ValueError(f"Symlink is not permitted: {relative}")
    if not candidate.resolve().is_relative_to(root):
        raise ValueError(f"Path escapes submission: {relative}")
    return candidate


def load_yaml(root, relative, stack=()):
    path = safe_path(root, relative)
    if len(stack) >= 10 or path in stack:
        raise ValueError("Cyclic or excessive !include nesting")
    if path.stat().st_size > 50 * 1024**2:
        raise ValueError(f"YAML too large: {relative}")

    class Loader(yaml.SafeLoader):
        pass

    def include(loader, node):
        name = loader.construct_scalar(node)
        target = safe_path(root, name)
        if target.suffix.lower() in (".md", ".txt"):
            return target.read_text(encoding="utf-8")
        if target.suffix.lower() not in (".yaml", ".yml"):
            raise ValueError(f"Unsupported include: {name}")
        return load_yaml(root, name, (*stack, path))

    Loader.add_constructor("!include", include)
    return yaml.load(path.read_text(encoding="utf-8"), Loader=Loader)


def inventory(root):
    if Path(root).is_symlink():
        raise ValueError("Submission root cannot be a symlink")
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Missing submission directory: {root}")
    files = []
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        if path.is_symlink():
            raise ValueError(f"Symlink is not permitted: {path}")
        if path.is_file():
            if path.suffix.lower() not in EXTENSIONS:
                raise ValueError(f"Disallowed submission file: {path.relative_to(root)}")
            files.append(path)
    if len(files) > 10000 or sum(p.stat().st_size for p in files) >= MAX_SIZE:
        raise ValueError("Submission exceeds file count or unpacked size limit")
    return files


def validate(root):
    root = Path(root).resolve()
    files = inventory(root)
    names = [name for name in ROOT_NAMES if (root / name).is_file()]
    if len(names) != 1:
        raise ValueError("Exactly one root agent YAML is required")
    agent = load_yaml(root, names[0])
    if not isinstance(agent, dict) or not agent.get("name"):
        raise ValueError("Agent name is required")
    kind = agent.get("agent_class", "LlmAgent")
    if kind == "SequentialAgent":
        children = agent.get("sub_agents", [])
        if not children or any(not isinstance(ref, dict) or set(ref) != {"config_path"} for ref in children):
            raise ValueError("Sequential agents require references to child configurations")
        leaves = [load_yaml(root, ref["config_path"]) for ref in children]
        if len({leaf.get("name") for leaf in leaves if isinstance(leaf, dict)}) != len(leaves):
            raise ValueError("Sequential agents require distinct named child agents")
    elif kind == "LlmAgent":
        leaves = [agent]
    else:
        raise ValueError("Expected a root LlmAgent or SequentialAgent")
    models, visited = set(), set()

    def inspect_document(document):
        if not isinstance(document, (dict, list)) or id(document) in visited:
            return
        visited.add(id(document))
        if len(visited) > 10000:
            raise ValueError("Excessive YAML document expansion")
        if isinstance(document, dict):
            if "model" in document:
                if not isinstance(document["model"], str):
                    raise ValueError("Model declaration must be a string")
                models.add(document["model"])
            if "config_path" in document and not safe_path(root, document["config_path"]).is_file():
                raise ValueError("Referenced agent configuration is missing")
            for item in document.values():
                inspect_document(item)
        else:
            for item in document:
                inspect_document(item)

    documents = []  # Keep objects alive while detecting recursive YAML aliases.
    for file in files:
        if file.suffix.lower() in (".yaml", ".yml"):
            document = load_yaml(root, file.relative_to(root).as_posix())
            documents.append(document)
            inspect_document(document)
    if len(models) != 1 or not models <= MODELS:
        raise ValueError(f"Exactly one permitted canonical model required: {sorted(models)}")
    for leaf in leaves:
        validate_llm(root, leaf)
    evaluation = load_yaml(root, "eval_config.yaml")["evaluation"]
    required = ("timeout_seconds", "max_tool_calls", "max_time_minutes", "max_turns")
    if any(type(evaluation.get(k)) not in (int, float) or not math.isfinite(evaluation[k]) or evaluation[k] <= 0 for k in required):
        raise ValueError("Evaluation limits must be positive numbers")
    hashes = {p.relative_to(root).as_posix(): file_digest(p) for p in files}
    return {"model": next(iter(models)), "evaluation": evaluation, "files": hashes,
            "identity": digest(json.dumps(hashes, sort_keys=True).encode())}


def validate_llm(root, agent):
    if (not isinstance(agent, dict) or agent.get("agent_class", "LlmAgent") != "LlmAgent"
            or agent.get("sub_agents") or agent.get("agent_tools")):
        raise ValueError("Expected an LlmAgent with no child agents")
    if not agent.get("name") or not isinstance(agent.get("instruction"), str):
        raise ValueError("Agent name and instruction are required")
    if "include_contents" in agent and agent["include_contents"] not in ("default", "none"):
        raise ValueError(f"Invalid include_contents: {agent['include_contents']!r}")
    if "output_key" in agent and (not isinstance(agent["output_key"], str) or not agent["output_key"].strip()):
        raise ValueError("output_key must be a non-empty string")
    for tool in agent.get("tools", []):
        if isinstance(tool, str) and tool not in TOOLS:
            raise ValueError(f"Unsupported harness tool: {tool}")
    for skill in agent.get("skills", []):
        directory = safe_path(root, skill)
        content = (directory / "SKILL.md").read_text(encoding="utf-8")
        header = yaml.safe_load(content.split("---", 2)[1]) if content.startswith("---") else {}
        if header.get("name") != directory.name or not header.get("description"):
            raise ValueError(f"Invalid skill front matter: {skill}")
    sampling = agent.get("generate_content_config", {})
    if 'seed' in sampling and type(sampling['seed']) is not int:
        raise ValueError('Seed must be an integer')
    if not 1 <= sampling.get("max_output_tokens", 0) <= 32768:
        raise ValueError("max_output_tokens must be between 1 and 32768")
    if not 0 <= sampling.get("thinking_config", {}).get("thinking_budget", 0) <= 32768:
        raise ValueError("Invalid thinking budget")
    if not 0 <= sampling.get("top_p", 1) <= 1 or sampling.get("temperature", 0) < 0:
        raise ValueError("Invalid sampling parameters")
