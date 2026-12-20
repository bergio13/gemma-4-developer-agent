"""Bounded lexical search, including hidden source paths, and AST outlines."""

import ast
import os
import time

from common import contained, workspace

SKIP = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
        ".mypy_cache", ".ruff_cache", "build", "dist", ".tox"}


def search(root, terms, path=".", max_results=20, max_files=1500, max_seconds=5):
    root = workspace(root)
    start = contained(root, path)
    if not terms or len(terms) > 12 or any(not t or len(t) > 200 for t in terms):
        raise ValueError("Supply 1–12 nonempty literal terms of at most 200 characters")
    if not 1 <= max_results <= 50 or not 1 <= max_files <= 5000 or not 0 < max_seconds <= 10:
        raise ValueError("Search limits exceed allowed bounds")
    deadline = time.monotonic() + max_seconds
    hits, files, entries, scanned_bytes, skipped = [], 0, 0, 0, 0
    truncated = False

    def paths():
        nonlocal entries, truncated
        if start.is_file():
            yield start
            return
        pending = [start]
        while pending:
            directory = pending.pop()
            try:
                with os.scandir(directory) as items:
                    for item in items:
                        entries += 1
                        if entries > 20000 or time.monotonic() >= deadline:
                            truncated = True
                            return
                        if item.is_symlink():
                            continue
                        if item.is_dir(follow_symlinks=False):
                            if item.name not in SKIP:
                                pending.append(type(start)(item.path))
                        elif item.is_file(follow_symlinks=False):
                            yield type(start)(item.path)
            except OSError:
                continue

    for file in paths():
        if files >= max_files or time.monotonic() >= deadline or scanned_bytes >= 16 * 1024**2:
            truncated = True
            break
        files += 1
        try:
            if file.stat().st_size > 256 * 1024:
                skipped += 1
                continue
            with file.open("rb") as stream:
                data = stream.read(256 * 1024 + 1)
            scanned_bytes += len(data)
            if len(data) > 256 * 1024 or b"\0" in data:
                skipped += 1
                continue
            text = data.decode("utf-8", errors="replace")
            relative = file.relative_to(root).as_posix()
            for number, line in enumerate(text.splitlines(), 1):
                if any(term.casefold() in line.casefold() for term in terms):
                    hits.append({"path": relative, "line": number, "text": line[:180]})
                    if len(hits) >= max_results:
                        truncated = True
                        break
            if len(hits) >= max_results:
                break
        except OSError:
            skipped += 1
    return {"matches": hits, "files_scanned": files, "entries_visited": entries,
            "bytes_scanned": scanned_bytes, "files_skipped": skipped, "truncated": truncated}


def symbols(root, path, term=""):
    file = contained(root, path)
    if file.stat().st_size > 256 * 1024:
        raise ValueError("Symbol inspection is limited to 256 KiB files")
    tree = ast.parse(file.read_text(encoding="utf-8"), filename=path)
    result = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not term or term.casefold() in node.name.casefold():
                result.append({"name": node.name, "kind": type(node).__name__,
                               "line": node.lineno, "end_line": node.end_lineno})
                if len(result) == 40:
                    break
    return {"path": path, "symbols": result, "truncated": len(result) == 40}
