"""Syntax checks and narrowly selected existing pytest nodes."""

import os
import sys

from common import contained, run


def syntax(root, paths):
    if not 1 <= len(paths) <= 30:
        raise ValueError("Select 1–30 Python files")
    errors = []
    for path in paths:
        file = contained(root, path)
        if file.suffix != ".py" or file.stat().st_size > 1024**2:
            raise ValueError("Syntax checks require Python files under 1 MiB")
        try:
            compile(file.read_bytes(), str(file), "exec")
        except (SyntaxError, ValueError) as error:
            errors.append({"path": path, "error": str(error)[:500]})
    return {"checked": len(paths), "errors": errors, "ok": not errors}


def test(root, targets, timeout=30):
    if not 1 <= len(targets) <= 8:
        raise ValueError("Select 1–8 explicit test files or nodes")
    for target in targets:
        path = target.split("::", 1)[0]
        file = contained(root, path)
        if target.startswith("-") or not file.is_file() or file.suffix != ".py":
            raise ValueError("Full suites and directories are refused; select a Python test file")
    return run([sys.executable, "-m", "pytest", *targets, "-q", "--tb=short", "--disable-warnings"],
               root, timeout=timeout)
