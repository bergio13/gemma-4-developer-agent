"""Integration with the organizer's pinned libraries and serving lifecycle.

The VllmConfig/EvalConfig calls follow the official starter notebook v3.
No participant entrypoint, custom runtime, compactor or grader is installed.
"""

from importlib import metadata
import dataclasses
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time

from .config import PINS, file_digest, validate


def versions():
    found = {}
    for name, expected in PINS.items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = None
        found[name] = {"expected": expected, "installed": installed, "ok": installed == expected}
    return found


def require_versions():
    found = versions()
    wrong = [name for name, result in found.items() if not result["ok"]]
    if wrong:
        raise RuntimeError("Install the recorded organizer wheelhouse versions: " + ", ".join(wrong))
    return found


def validate_official(agent_dir):
    from adk_submission import validate_directory
    from adk_submission.discovery import discover_declared_models
    from swegemma.config import build_submission_limits

    limits, generation = build_submission_limits()
    validate_directory(Path(agent_dir), limits=limits)
    discovered = set(discover_declared_models(Path(agent_dir)))
    local = validate(agent_dir)
    if discovered != {local["model"]}:
        raise ValueError(f"Official and local model discovery disagree: {discovered}")
    return limits, generation


def start_server(agent_dir, model_path):
    import litellm
    import torch
    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS

    require_versions()
    validate_official(agent_dir)
    model = validate(agent_dir)["model"]
    model_path = Path(model_path)
    if not (model_path / "config.json").is_file():
        raise ValueError(f"Model configuration is missing: {model_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; run model evaluations manually on Kaggle")
    litellm.drop_params = True
    gpu_count = torch.cuda.device_count()
    adapters = discover_adapters(str(agent_dir), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    adapter_map = getattr(adapters, "adapters", None) or {}
    ranks = [r for a in adapter_map.values() if (r := getattr(a, "rank", None)) and r > 0]
    extra = ("--hf-overrides", '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}') if "-12b-" in model else ()
    config = VllmConfig(
        model=str(model_path), host="127.0.0.1", port=8000,
        tool_call_parser="gemma4", reasoning_parser="gemma4", max_model_len=32768,
        dtype="bfloat16" if torch.cuda.is_bf16_supported() else "auto",
        gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
        enable_lora=bool(adapter_map), max_loras=max(1, len(adapter_map)),
        max_lora_rank=max(ranks) if ranks else 128, scheduler_reserve_full_isl=False,
        tensor_parallel_size=4 if gpu_count >= 4 else (2 if gpu_count >= 2 else 1),
        startup_timeout=1200, extra_args=extra)
    server = VllmServer(config, adapter_manifest=adapters)
    started = time.monotonic()
    try:
        server.start()
        models = server.create_model_registry(aliases=[model], model_prefix="openai/",
                                              api_key=os.environ.get("LOCAL_API_KEY", "EMPTY"))
    except BaseException:
        server.stop()
        raise
    return server, models, adapters, time.monotonic() - started


def make_evaluator(agent_dir, data_dir, result_dir, models, adapters, sandbox="subprocess"):
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig
    from swegemma.evaluate import Evaluator

    limits, generation = validate_official(agent_dir)
    data_dir = Path(data_dir)
    budget = validate(agent_dir)["evaluation"]
    config = EvalConfig(
        tasks_path=data_dir / "tasks.jsonl", snapshots_dir=data_dir / "snapshots",
        results_dir=Path(result_dir), submission_dir=Path(agent_dir), models=models,
        sandbox=sandbox, timeout_seconds=budget["timeout_seconds"],
        verification_timeout_seconds=budget.get("verification_timeout_seconds", 300),
        max_time_minutes=budget["max_time_minutes"], max_tool_calls=budget["max_tool_calls"],
        max_turns=budget["max_turns"], limits=limits, generation_constraints=generation,
        adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2,
                                                       token_threshold=14336, event_retention_size=5),
        graph_dir=str(data_dir / "graphs"), embeddings_dir=str(data_dir / "embeddings"),
        wheels_dir=data_dir / "wheels", verbose=False)
    return Evaluator(config)


def stop_server_verified(server):
    """Use the official stop method, then verify its owned process tree and port."""
    import signal
    import socket
    from .watchdog import _descendants, _processes, _signal_known

    process=server.process
    if process is None:
        raise RuntimeError('Model shutdown has no process identity to verify')
    known={}
    processes=_descendants(process.pid,known)
    if process.pid not in processes:
        server.stop()
        raise RuntimeError('Model process exited before shutdown ownership was captured')
    known[process.pid]=processes[process.pid][1]
    started=time.monotonic()
    server.stop()
    def live():
        current=_processes()
        return [pid for pid,start in known.items()
            if pid in current and current[pid][1]==start and current[pid][2]!='Z']
    # Clean up only the processes captured from this server's tree.
    for sig,grace in ((signal.SIGTERM,5),(signal.SIGKILL,2)):
        if not live():
            break
        _signal_known(known,sig)
        deadline=time.monotonic()+grace
        while live() and time.monotonic()<deadline:
            time.sleep(.1)
    process.poll()
    if live():
        raise RuntimeError('Model server processes remain after official shutdown and cleanup')
    try:
        connection=socket.create_connection((server.config.host,server.config.port),timeout=1)
    except ConnectionRefusedError:
        connection=None
    if connection is not None:
        connection.close()
        raise RuntimeError('Model server port remains occupied after shutdown')
    return {'status':'complete','cleanup_complete':True,'port_released':True,
        'owned_processes':sorted(known),'elapsed_seconds':time.monotonic()-started}


def result_dict(result):
    if hasattr(result, 'model_dump'):
        raw = result.model_dump(mode='json', exclude={'trace'})
        trace = getattr(result, 'trace', None)
        raw['trace'] = trace.to_dict() if hasattr(trace, 'to_dict') else trace
    else:
        raw = dataclasses.asdict(result) if dataclasses.is_dataclass(result) else result
    if isinstance(raw, dict):
        raw = dict(raw)
        raw.setdefault('error', raw.get('error_message'))
        raw.setdefault('trace_json_path', raw.get('trace_path'))
    return raw


async def measured_task(evaluator, task, index=1, total=1):
    """Observe the official Phase 1 boundary; never alter budgets or execution."""
    original = evaluator._run_agent_sandbox
    observed = {}
    async def phase_one(*args, **kwargs):
        started = time.perf_counter()
        patch, error, trace = await original(*args, **kwargs)
        observed.update(agent_error=error, competition_task_seconds=time.perf_counter()-started)
        return patch, error, trace
    evaluator._run_agent_sandbox = phase_one
    started = time.perf_counter()
    try:
        raw = result_dict(await evaluator.evaluate_task(task=task, task_index=index, total_tasks=total))
    finally:
        evaluator._run_agent_sandbox = original
    if not isinstance(raw, dict):
        raise ValueError('Official task result must be an object')
    if observed:
        elapsed = time.perf_counter()-started
        raw['agent_error'] = observed['agent_error']
        raw['grading_error'] = raw.get('error') if raw.get('error') != observed['agent_error'] else None
        raw['phase_timings'] = {'competition_task_seconds': observed['competition_task_seconds'],
                               'grading_and_orchestration_seconds': max(0, elapsed-observed['competition_task_seconds'])}
    raw['trace_complete'] = True
    raw['artifact_kind'] = 'actual_run'
    return raw


async def grade_controls(agent_dir, data_dir, output, task_ids, sandbox='subprocess', *, capture_environment=False,
                         environment_profile=None, certificate_diagnostic=None):
    """Direct official verify_task: no agent, model registry, or server is started."""
    from swegemma.deduplication import resolve_task_snapshot_paths
    from swegemma.harness.verification import verify_task
    from swegemma.models import load_tasks
    output, data_dir = Path(output), Path(data_dir)
    if certificate_diagnostic not in (None,'strict','exploratory'):
        raise ValueError('Unknown certificate diagnostic condition')
    if certificate_diagnostic and (list(task_ids) != ['requests_6757'] or not environment_profile or sandbox!='subprocess'):
        raise ValueError('Certificate comparison requires a Requests 6757 profile and fresh subprocess sandboxes')
    exploratory = certificate_diagnostic == 'exploratory'
    kind = 'exploratory_certificate_control' if exploratory else (
        'local_environment_control' if environment_profile else 'grading_control')
    eligibility = {'certificate_time_policy':'ignore_validity_period',
                   'health_gate_eligible':False,'promotion_eligible':False} if exploratory else {}
    if output.exists():
        raise ValueError('Control outputs are immutable')
    installed_versions = require_versions()
    input_identity = {'dataset_sha256': file_digest(data_dir / 'tasks.jsonl'),
                      'candidate_identity': validate(agent_dir)['identity'],
                      'versions': installed_versions, 'task_ids': sorted(task_ids), 'sandbox': sandbox}
    input_identity.update(eligibility)
    tasks = {t.instance_id: t for t in load_tasks(data_dir / 'tasks.jsonl')}
    if not task_ids or any(i not in tasks or not tasks[i].patch for i in task_ids):
        raise ValueError('Controls require known tasks with public reference patches')
    output.mkdir(parents=True)
    records = []
    environments = {}
    profile_identity = None
    if environment_profile:
        from .environment_profiles import load_profile
        profile, _ = load_profile(environment_profile)
        profile_identity = profile['identity']
        input_identity['environment_profile_identity'] = profile_identity
    try:
        for index, task_id in enumerate(task_ids):
            task = tasks[task_id]
            paths = resolve_task_snapshot_paths(data_dir / 'snapshots', task_id, task.repo)
            if capture_environment:
                from .grading_environment import capture_environment as capture, environment_identity
                capture_options = {'environment_profile':environment_profile} if environment_profile else {}
                environment = await capture(agent_dir, data_dir, output / f'{index:04d}-environment',
                                            task, paths, sandbox, **capture_options)
                environments[task_id] = {'status': environment['status'],
                    'identity': environment_identity(environment), 'cleanup_complete': environment['cleanup_complete']}
            for condition, patch in [('empty', ''), ('reference', task.patch)]:
                destination = output / f'{index:04d}-{condition}'
                destination.mkdir()
                evaluator = make_evaluator(agent_dir, data_dir, destination, {}, None, sandbox)
                try:
                    preparation = nullcontext(None)
                    if environment_profile:
                        from .local_preparation import prepared_verification
                        options = {}
                        if certificate_diagnostic:
                            from .certificate_diagnostics import verification_probe
                            options['after_prepare'] = verification_probe(exploratory)
                        preparation = prepared_verification(evaluator, task, environment_profile, destination, **options)
                    with preparation as prepared:
                        raw = result_dict(await verify_task(evaluator.docker, evaluator.config, task, paths[0],
                            base_snapshot_path=paths[1], patch_path=paths[2], agent_patch=patch, start_time=time.perf_counter()))
                    raw['artifact_kind'] = kind
                    raw.update(eligibility)
                    if prepared is not None:
                        raw['local_preparation'] = prepared
                    (destination / 'result.json').write_text(json.dumps(raw, default=str, indent=2), encoding='utf-8')
                    (destination / 'grading.log').write_text(raw.get('test_output') or '', encoding='utf-8')
                    record = {'instance_id': task_id, 'condition': condition, 'resolved': raw['resolved'],
                              'test_exit_code': raw.get('test_exit_code'), 'error': raw.get('error'),
                              'artifact_kind':kind, **eligibility}
                    if prepared is not None:
                        record.update(preparation_complete=prepared['complete'],
                                      official_verifier_sha256=prepared['official_verifier_sha256'])
                    records.append(record)
                finally:
                    evaluator.docker.cleanup_all()
        health = {}
        for task_id in task_ids:
            empty, reference = [next(r for r in records if r['instance_id'] == task_id and r['condition'] == condition)
                                for condition in ('empty', 'reference')]
            health[task_id] = {'healthy': empty['resolved'] is False and type(empty['test_exit_code']) is int
                              and empty['test_exit_code'] > 0 and reference['resolved'] is True
                              and reference['test_exit_code'] == 0}
            if environment_profile:
                health[task_id]['healthy'] = health[task_id]['healthy'] and all(
                    r.get('preparation_complete') is True for r in (empty, reference))
        result = {'artifact_kind': kind, **eligibility,
                  'status': 'complete', 'records': records,
                  'tasks': {} if exploratory else health, 'input_identity': input_identity}
        if exploratory:
            result['comparison_only'] = health
        if capture_environment:
            result['environments'] = environments
            input_identity['environment_identities'] = {k: v['identity'] for k, v in environments.items()}
    except BaseException as error:
        result = {'artifact_kind': kind if exploratory else 'incomplete_run', **eligibility,
                  'status': 'failed', 'records': records,
                  'input_identity': input_identity, 'environments': environments, 'error': str(error)}
        raise
    finally:
        filename = 'exploratory-controls.json' if exploratory else 'controls.json'
        (output / filename).write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result
