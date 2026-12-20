"""Single bounded JSON interface for the sandbox helper modules."""

import argparse
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import emit
from navigation import search, symbols
from patch_inspection import inspect
from verification import syntax, test


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("search", "symbols", "syntax", "test", "inspect"):
        child = sub.add_parser(name)
        child.add_argument("--root", default="/workspace" if Path("/workspace").is_dir() else ".")
        if name in ("search", "symbols"):
            child.add_argument("--term", action="append", default=[])
        if name in ("search", "symbols", "syntax"):
            child.add_argument("--path", action="append", default=[])
        if name == "search":
            child.add_argument("--max-results", type=int, default=20)
            child.add_argument("--max-files", type=int, default=1500)
            child.add_argument("--max-seconds", type=float, default=5)
        if name == "test":
            child.add_argument("--target", action="append", required=True)
            child.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    try:
        if args.command == "search":
            result = search(args.root, args.term, (args.path or ["."])[0], args.max_results,
                            args.max_files, args.max_seconds)
        elif args.command == "symbols":
            if len(args.path) != 1 or len(args.term) > 1:
                raise ValueError("Symbol inspection requires one --path and at most one --term")
            result = symbols(args.root, args.path[0], (args.term or [""])[0])
        elif args.command == "syntax":
            result = syntax(args.root, args.path)
        elif args.command == "test":
            result = test(args.root, args.target, args.timeout)
        else:
            result = inspect(args.root)
        emit(result)
        return int(bool(result.get("errors")) or bool(result.get("timed_out")) or
                   result.get("exit_code", 0) != 0)
    except (ValueError, OSError, SyntaxError, subprocess.SubprocessError) as error:
        emit({"error": type(error).__name__, "message": str(error)[:1000]})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
