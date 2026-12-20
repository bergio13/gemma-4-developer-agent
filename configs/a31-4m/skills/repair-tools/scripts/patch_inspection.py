"""Inspect the patch against the harness baseline without altering the index."""

from pathlib import PurePosixPath

from common import contained, run, workspace
from verification import syntax

PROTECTED = {"conftest.py", "pytest.ini", ".pytest.ini", "pyproject.toml", "tox.ini",
             "setup.cfg", "sitecustomize.py", "usercustomize.py", "_swegemma_stubs.py"}


def protected(path):
    path = PurePosixPath(path.replace("\\", "/"))
    return (path.name in PROTECTED or path.suffix == ".pth" or
            (path.suffix == ".py" and (path.name.startswith("test_") or
             path.name.endswith("_test.py") or bool(set(path.parts[:-1]) & {"test", "tests", "testing"}))))


def artifact(path):
    path = PurePosixPath(path)
    return (bool(set(path.parts) & {"__pycache__", ".pytest_cache", ".venv", "build", "dist"}) or
            path.suffix in {".pyc", ".pyo", ".log", ".tmp"} or
            path.name in {"repro.py", "debug.py", ".coverage"})


def inspect(root):
    root = workspace(root)
    # Use a binary-safe NUL-delimited list for paths with spaces and newlines.
    def git(*args):
        completed = run(["git", *args], root, timeout=10, max_output=1024**2,
                        decode_errors="surrogateescape", merge_stderr=False)
        if completed["exit_code"] or completed["timed_out"]:
            raise ValueError((completed["stderr"] or completed["output"])[:500])
        if completed["truncated"]:
            raise ValueError("Git metadata exceeds inspection bound")
        return completed["output"]

    tag = run(["git", "rev-parse", "--verify", "_swegemma_baseline"], root, timeout=5)
    baseline = "_swegemma_baseline" if tag["exit_code"] == 0 else "HEAD"
    changed = git("diff", "--no-renames", "--name-status", "-z", baseline).split("\0")
    statuses = dict(zip(changed[1::2], changed[0::2]))
    new = git("ls-files", "--others", "--exclude-standard", "-z").split("\0")
    paths = sorted({p for p in [*statuses, *new] if p})
    if len(paths) > 200:
        raise ValueError("Too many changed files for focused patch inspection")
    whitespace = run(["git", "diff", "--check", baseline], root, timeout=10, max_output=1200)
    records, syntax_paths = [], []
    for path in paths:
        file = contained(root, path)
        is_new = path in new or statuses.get(path) == "A"
        record = {"path": path, "new": is_new, "protected": protected(path), "artifact": artifact(path)}
        if file.is_file() and file.stat().st_size > 1024**2:
            record["large_file"] = True
        if is_new and file.is_file() and file.stat().st_size <= 1024**2:
            data = file.read_bytes()
            record["empty"] = not data
            record["whitespace_lines"] = [i for i, line in enumerate(data.splitlines(), 1)
                                           if line.rstrip(b" \t") != line][:10]
        record["eligible"] = not record["protected"] and not record["artifact"] and not record.get("empty", False)
        records.append(record)
        if file.is_file() and file.suffix == ".py" and not record.get("large_file"):
            syntax_paths.append(path)
    syntax_result = syntax(root, syntax_paths) if syntax_paths and len(syntax_paths) <= 30 else None
    return {"baseline": baseline, "files": records, "eligible_change": any(p["eligible"] for p in records),
            "whitespace": whitespace, "syntax": syntax_result,
            "classification_limit": "Additional hidden test-patch paths may be reset by grading."}
