"""Explicit panels through the official Evaluator, with durable per-task records."""

import asyncio
import json
import math
import os
from pathlib import Path
import shutil
import time

from .config import digest, validate
from .official import make_evaluator, require_versions, result_dict, start_server
from .packaging import build
from .preparation import read_tasks
from .reporting import normalize_result


def quota_estimate(count, remaining_hours, startup_seconds, task_seconds):
    values = (remaining_hours, startup_seconds, task_seconds)
    if any(not math.isfinite(v) for v in values) or remaining_hours <= 0 or startup_seconds < 0 or task_seconds <= 0 or count < 1:
        raise ValueError("Quota and timing estimates must be finite and positive")
    projected = startup_seconds + count * task_seconds
    allowance = remaining_hours * 3600 * 0.8
    return {"projected_seconds": projected, "quota_allowance_seconds": allowance,
            "fits": projected < allowance, "tasks": count}


def append_result(path, row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


async def evaluate_panel(args):
    data_dir, source, output = Path(args.data_dir), Path(args.agent_dir), Path(args.output)
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    if args.panel not in ("smoke", "initial", "development", "holdout"):
        raise ValueError("Unknown task panel")
    ids = split[args.panel]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Task panel is empty or contains duplicates")
    candidate = validate(source)
    if args.panel == "holdout":
        if not args.promotion:
            raise ValueError("Holdout requires --promotion from a successful larger development comparison")
        approval = json.loads(Path(args.promotion).read_text(encoding="utf-8"))
        if not approval.get("development_qualified") or approval.get("candidate_identity") != candidate["identity"]:
            raise ValueError("Holdout promotion does not match this candidate")
    task_metadata = read_tasks(data_dir / "tasks.jsonl")
    indexed = {t["instance_id"]: t for t in task_metadata}
    if any(i not in indexed or split["groups"].get(i) != [indexed[i]["repo"], indexed[i]["base_commit"]] for i in ids):
        raise ValueError("Panel identities do not match the mounted dataset")
    if args.timing_run:
        from .reporting import report
        measured = report(args.timing_run)
        if not measured["completed"] or measured["malformed_lines"]:
            raise ValueError("Timing source contains no valid measurements")
        task_estimate = measured["max_task_seconds"]
        startup_estimate = measured["startup_seconds"] or 1200
    elif args.panel == "smoke":
        # First calibration has no measurements: use explicit conservative caps.
        task_estimate = candidate["evaluation"]["max_time_minutes"] * 60 + 300 + 120
        startup_estimate = 1200
    else:
        raise ValueError("Run a smoke calibration first, then pass --timing-run")
    estimate = quota_estimate(len(ids), args.remaining_hours, startup_estimate, task_estimate)
    if not estimate["fits"]:
        raise ValueError(f"Batch exceeds 80% of remaining quota: {estimate}")
    if output.exists():
        raise ValueError("Results output must be a new directory; existing runs are immutable")
    pinned = require_versions()
    output.mkdir(parents=True)
    shutil.copytree(source, output / "candidate")
    candidate = validate(output / "candidate")
    build(output / "candidate", output / "submission.zip", official=True)
    run = {"schema_version": 1, "identity": candidate["identity"], "model": candidate["model"],
           "evaluation": candidate["evaluation"], "panel": args.panel, "task_ids": ids,
           "initial_panel_size": len(split["initial"]), "sandbox": args.sandbox,
           "dataset_sha256": digest((data_dir / "tasks.jsonl").read_bytes()), "versions": pinned,
           "estimate": estimate, "startup_seconds": None,
           "status": "starting", "model_path": str(args.model_path)}
    manifest_path = output / "run.json"

    def save_run():
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, manifest_path)

    save_run()
    server = None
    wall_start = time.monotonic()
    try:
        server, models, adapters, startup = start_server(output / "candidate", args.model_path)
        run.update(startup_seconds=startup, status="running")
        save_run()
        if not quota_estimate(len(ids), args.remaining_hours, startup, task_estimate)["fits"]:
            raise RuntimeError("Measured startup would exceed 80% quota allowance")
        from swegemma.models import load_tasks
        official_tasks = {t.instance_id: t for t in load_tasks(data_dir / "tasks.jsonl")}
        evaluator = make_evaluator(output / "candidate", data_dir, output / "official", models, adapters, args.sandbox)
        for index, task_id in enumerate(ids, 1):
            elapsed = time.monotonic() - wall_start
            remaining = len(ids) - index + 1
            if elapsed + remaining * task_estimate >= args.remaining_hours * 3600 * 0.8:
                raise RuntimeError("Measured batch time leaves insufficient quota reserve")
            started = time.monotonic()
            try:
                result = await evaluator.evaluate_task(task=official_tasks[task_id], task_index=index, total_tasks=len(ids))
                raw = result_dict(result)
                raw_path = output / "raw" / f"{index:04d}.json"
                raw_path.parent.mkdir(exist_ok=True)
                raw_path.write_text(json.dumps(raw, default=str, indent=2) + "\n", encoding="utf-8")
                if isinstance(raw, dict) and isinstance(raw.get("agent_patch"), str):
                    patches = output / "patches"
                    patches.mkdir(exist_ok=True)
                    (patches / f"{index:04d}.patch").write_text(raw["agent_patch"], encoding="utf-8")
                try:
                    record = normalize_result(raw, task_id)
                    record["raw_path"] = raw_path.relative_to(output).as_posix()
                except (ValueError, TypeError) as error:
                    record = {"instance_id": task_id, "resolved": False, "status": "malformed_result",
                              "duration_seconds": time.monotonic() - started, "error": str(error)}
            except Exception as error:
                record = normalize_result({"resolved": False, "duration_seconds": time.monotonic() - started,
                                           "error": f"{type(error).__name__}: {error}"}, task_id)
            # Host wall-clock includes work omitted by some official duration fields.
            record["duration_seconds"] = max(record["duration_seconds"], time.monotonic() - started)
            append_result(output / "results.jsonl", record)
            print(f"[{index}/{len(ids)}] {task_id}: {record['status']} ({record['duration_seconds']:.1f}s)", flush=True)
            task_estimate = max(task_estimate, record["duration_seconds"])
        run["status"] = "complete"
    except BaseException as error:
        run.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            if server is not None:
                server.stop()
        finally:
            run["wall_seconds"] = time.monotonic() - wall_start
            save_run()
    return run


def evaluate(args):
    return asyncio.run(evaluate_panel(args))
