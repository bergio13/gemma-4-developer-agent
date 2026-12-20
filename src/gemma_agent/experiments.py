"""Explicit paired batches, immutable artifacts, and charged-quota accounting."""

import asyncio
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
import zipfile

from .config import digest, file_digest, load_yaml, safe_path, validate
from .evaluation import append_result
from .official import make_evaluator, measured_task, require_versions, start_server, validate_official
from .packaging import build
from .preparation import read_tasks
from .reporting import compare, normalize_result, read_run, report
from .traces import diagnostics, finite

BUDGET = {'timeout_seconds': 60, 'verification_timeout_seconds': 300, 'max_tool_calls': 60,
          'max_time_minutes': 4, 'max_turns': 80}


def candidate_budget(experiment, name):
    from .challengers import SCOPES, budget
    if experiment.get('scope') in SCOPES:
        return budget(name)
    if experiment.get('scope') == 'task_budget_pilot' and name == 'A31-5m':
        return dict(BUDGET, max_time_minutes=5)
    return BUDGET


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def charged_estimate(count, remaining_hours, startup_seconds, task_seconds, multiplier,
                     campaign_spent_hours, setup_seconds=0, campaign_allocation_hours=12):
    values = (remaining_hours, startup_seconds, task_seconds, multiplier, campaign_spent_hours,
              setup_seconds, campaign_allocation_hours)
    if (any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
            or remaining_hours <= 0 or startup_seconds < 0 or task_seconds <= 0 or multiplier <= 0
            or campaign_spent_hours < 0 or setup_seconds < 0 or campaign_allocation_hours <= 0
            or type(count) is not int or count < 0):
        raise ValueError('Quota estimates require finite measured values and a confirmed positive multiplier')
    projected = (startup_seconds + count * task_seconds + setup_seconds) * multiplier / 3600
    working = round(campaign_allocation_hours * .8, 12)
    allowance = min(working - campaign_spent_hours, remaining_hours * .8)
    return {'projected_charged_hours': projected, 'allowance_charged_hours': allowance,
            'fits': projected < allowance, 'quota_multiplier': multiplier,
            'campaign_allocation_hours': campaign_allocation_hours, 'working_allocation_hours': working}


def paired_order(task_ids, candidates):
    if len(set(task_ids)) != len(task_ids) or len(set(candidates)) != len(candidates):
        raise ValueError('Task and candidate IDs must be unique')
    return [(candidate, task) for index, task in enumerate(task_ids)
            for candidate in (candidates if index % 2 == 0 else list(reversed(candidates)))]


def load_experiment(path):
    path = Path(path).resolve()
    spec = json.loads(path.read_text(encoding='utf-8'))
    if spec.get('schema_version') != 1 or spec.get('seed') not in (42, 43):
        raise ValueError('Experiment requires schema_version 1 and seed 42 (43 for repeats)')
    if not isinstance(spec.get('candidates'), dict) or not spec['candidates']:
        raise ValueError('An explicit candidate matrix is required')
    for name, candidate in spec['candidates'].items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            raise ValueError('Unsafe candidate name')
        source = safe_path(path.parent, candidate['path'])
        found = validate(source)
        if found['identity'] != candidate['identity']:
            raise ValueError(f'Candidate identity changed: {name}')
        if found['evaluation'] != candidate_budget(spec, name):
            raise ValueError(f'Candidate budgets differ from the frozen campaign: {name}')
        agent = load_yaml(source, 'agent.yaml')
        leaves = ([load_yaml(source, child['config_path']) for child in agent['sub_agents']]
                  if agent.get('agent_class') == 'SequentialAgent' else [agent])
        for leaf in leaves:
            if leaf['generate_content_config'].get('seed') != spec['seed']:
                raise ValueError(f'Candidate seed differs from experiment: {name}')
            if leaf.get('adapter'):
                raise ValueError('Adapters are deferred for this campaign')
    if spec.get('scope') == 'task_budget_pilot':
        from .gpu_scope import validate_task_budget_candidates
        validate_task_budget_candidates({
            name: safe_path(path.parent, item['path']) for name, item in spec['candidates'].items()
        })
    from .a31_improvement import SCOPES, validate_candidates
    if spec.get('scope') in SCOPES:
        validate_candidates({name: safe_path(path.parent, item['path'])
            for name, item in spec['candidates'].items()})
    return spec


def export_archive(source, output):
    """Byte-stable export with a hash index; include incomplete attempts."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError('Archive must be new and outside the artifact tree')
    output.parent.mkdir(parents=True, exist_ok=True)
    files = sorted((p for p in source.rglob('*') if p.is_file()), key=lambda p: p.relative_to(source).as_posix())
    if any(p.is_symlink() for p in source.rglob('*')):
        raise ValueError('Artifact export cannot contain symlinks')
    hashes = {p.relative_to(source).as_posix(): file_digest(p) for p in files}
    with zipfile.ZipFile(output, 'x', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, checksum in hashes.items():
            data = (source / name).read_bytes()
            if digest(data) != checksum:
                raise ValueError(f'Artifact changed during export: {name}')
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    manifest = {'artifact_kind': 'experiment_export', 'files': hashes, 'archive_sha256': file_digest(output)}
    write_json(output.with_suffix('.manifest.json'), manifest)
    return manifest


def persist_task(destination, index, raw, task_id):
    raw_dir = destination / 'raw'; raw_dir.mkdir(exist_ok=True)
    raw_path = raw_dir / f'{index:04d}.json'
    # Raw evidence retains nonstandard values too; normalized records reject them.
    raw_path.write_text(json.dumps(raw, default=str, indent=2) + '\n', encoding='utf-8')
    for directory, suffix, content in [('patches', 'patch', raw.get('agent_patch') or ''),
                                       ('grading', 'log', raw.get('test_output') or '')]:
        target = destination / directory; target.mkdir(exist_ok=True)
        (target / f'{index:04d}.{suffix}').write_text(content if isinstance(content, str) else repr(content), encoding='utf-8')
    try:
        row = normalize_result(raw, task_id)
    except (ValueError, TypeError) as error:
        row = {'instance_id': task_id, 'resolved': False, 'status': 'malformed_result',
               'duration_seconds': raw.get('host_duration_seconds') if finite(raw.get('host_duration_seconds')) else None,
               'error': str(error)}
    trace_path = raw.get('trace_json_path')
    # Only inspect artifacts within this task's official output directory.
    if trace_path and Path(trace_path).resolve().is_relative_to(destination.resolve()):
        row['trace_diagnostics'] = diagnostics(path=trace_path, complete=raw.get('trace_complete') is True)
        if row['trace_diagnostics']['explicit_submission'] is False and isinstance(raw.get('agent_patch'), str) and raw['agent_patch'].strip():
            row['trace_diagnostics']['fallback_extraction'] = True
    row['raw_path'] = raw_path.relative_to(destination).as_posix()
    append_result(destination / 'results.jsonl', row)
    return row


def reusable(source, identity, metadata, task_id):
    old, rows, malformed = read_run(source)
    keys = ('evaluation', 'dataset_sha256', 'versions', 'sandbox', 'comparison_seed')
    if malformed or old.get('identity') != identity or any(old.get(k) != metadata.get(k) for k in keys):
        raise ValueError(f'Incompatible reuse run: {source}')
    if old.get('status') != 'complete' or old.get('artifact_kind') != 'actual_run':
        raise ValueError(f'Cannot reuse an incomplete or fixture run: {source}')
    return rows.get(task_id)


async def batch_evaluate(args):
    environment = getattr(args,'environment_bundle',None)
    scope = getattr(args,'scope_policy',None)
    if bool(environment)!=bool(scope):
        raise ValueError('Environment bundle and scope policy must be supplied together')
    if environment:
        from .gpu_batch import run_prepared_batch
        return await run_prepared_batch(args)
    started = time.monotonic()
    allocation = getattr(args, 'campaign_allocation_hours', 12)
    ledger_path = getattr(args, 'budget_ledger', None)
    ledger = json.loads(Path(ledger_path).read_text(encoding='utf-8')) if ledger_path else None
    if ledger and (ledger.get('artifact_kind') != 'continuation_budget_ledger'
                   or ledger.get('campaign_allocation_hours') != allocation
                   or ledger.get('quota_multiplier') != args.quota_multiplier):
        raise ValueError('Continuation ledger does not match the requested allocation and multiplier')
    experiment_path = Path(args.experiment).resolve()
    spec = load_experiment(experiment_path)
    from .a31_improvement import SCOPES
    if spec.get('scope') in (*SCOPES, 'task_budget_pilot'):
        raise ValueError('Experiment requires its prepared environment and scope')
    stage = spec['stages'][args.stage]
    data_dir = Path(args.data_dir)
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('Batch output must be a new immutable directory')
    split = json.loads(Path(args.split).read_text(encoding='utf-8'))
    ids = stage.get('task_ids') or split[stage['panel']]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Task matrix must be nonempty and distinct')
    task_metadata = {t['instance_id']: t for t in read_tasks(data_dir / 'tasks.jsonl')}
    if any(i not in task_metadata or split['groups'].get(i) != [task_metadata[i]['repo'], task_metadata[i]['base_commit']] for i in ids):
        raise ValueError('Task identities differ from frozen split')
    names = stage['candidates']
    if not names or any(name not in spec['candidates'] for name in names):
        raise ValueError('Unknown candidate in stage matrix')
    selected = {name: spec['candidates'][name] for name in names}
    pinned = require_versions()
    from swegemma.deduplication import resolve_task_snapshot_paths
    for task_id in ids:
        snapshot, base_snapshot, patch = resolve_task_snapshot_paths(data_dir / 'snapshots', task_id, task_metadata[task_id]['repo'])
        if any(p is not None and not Path(p).is_file() for p in (snapshot, base_snapshot, patch)):
            raise ValueError(f'Missing official snapshot inputs: {task_id}')
    models_to_candidates = defaultdict(list)
    candidates = {}
    for name, item in selected.items():
        source = safe_path(experiment_path.parent, item['path'])
        info = validate(source)
        model_path = Path(args.model_root) / info['model'] / '2'
        if not (model_path / 'config.json').is_file() or not any(p.stat().st_size > 0 for p in model_path.glob('*.safetensors')):
            raise ValueError(f'Missing official model input: {model_path}')
        validate_official(source)
        candidates[name] = (source, info, model_path)
        models_to_candidates[info['model']].append(name)
    if args.stage != 'screen-ab':
        if not args.timing_run:
            raise ValueError('Later stages require measured --timing-run')
        measurements = [report(p) for p in args.timing_run]
        if any(r['completed'] != r['tasks'] or r['malformed_lines'] or r['run_status'] != 'complete' for r in measurements):
            raise ValueError('Timing sources must be complete')
        task_seconds = max(r['max_task_seconds'] for r in measurements)
        known_startups = [r['startup_seconds'] for r in measurements if finite(r.get('startup_seconds'))]
        if not known_startups:
            raise ValueError('Timing sources do not expose model startup; calibrate before extending')
        startup_seconds = max(known_startups)
        if set(models_to_candidates) - {r.get('model') for r in measurements}:
            # New base model has no relevant measurements yet: retain calibration caps.
            task_seconds, startup_seconds = max(660, task_seconds), max(1200, startup_seconds)
    else:
        task_seconds, startup_seconds = 660, 1200
    # Contract checks, grading controls and setup are required evidence, not solves.
    contracts = json.loads(Path(args.contracts).read_text(encoding='utf-8'))
    if (contracts.get('status') != 'pass' or contracts.get('artifact_kind') != 'official_contract_check'
            or any(item['identity'] not in contracts.get('candidate_identities', []) for item in selected.values())):
        raise ValueError('Official compilation and helper transport checks must pass for these identities')
    if stage['panel'] == 'holdout':
        proof = json.loads(Path(args.promotion).read_text(encoding='utf-8')) if args.promotion else {}
        if (not proof.get('development_qualified') or
                {proof.get('baseline_identity'), proof.get('candidate_identity')} != {item['identity'] for item in selected.values()}):
            raise ValueError('Holdout requires the frozen development comparison')
        if len(names) != 2 or set(ids) != set(split['holdout']) or set(ids) != set(proof.get('holdout_task_ids') or []):
            raise ValueError('Evaluate control and frozen winner on the full holdout together')
    dataset_hash = file_digest(data_dir / 'tasks.jsonl')
    metadata = {'evaluation': BUDGET, 'dataset_sha256': dataset_hash, 'versions': pinned,
                'sandbox': args.sandbox, 'comparison_seed': spec['seed'], 'panel': stage['panel'],
                'task_ids': ids, 'initial_task_ids': split['initial'], 'holdout_task_ids': split['holdout'],
                'artifact_kind': 'actual_run', 'official_validated': True, 'contracts_passed': True,
                'quota_multiplier': args.quota_multiplier, 'status': 'starting', 'startup_seconds': None}
    reuse_rows, reuse_startups = {}, {}
    for name in names:
        for previous in stage.get('reuse_runs', {}).get(name, []):
            previous = Path(previous)
            previous_startup = read_run(previous)[0].get('startup_seconds')
            if finite(previous_startup):
                reuse_startups[name] = max(reuse_startups.get(name, 0), previous_startup)
            for task_id in ids:
                row = reusable(previous, selected[name]['identity'], metadata, task_id)
                if row:
                    reuse_rows[name, task_id] = (previous, row)
    pending_count = len(ids) * len(names) - len(reuse_rows)
    for key, actual in [('expected_reused_results', len(reuse_rows)),
                        ('expected_new_evaluations', pending_count)]:
        if key in stage and stage[key] != actual:
            raise ValueError(f'Frozen matrix {key} differs: expected {stage[key]}, found {actual}')
    restarts = sum(any((name, task_id) not in reuse_rows for name in group for task_id in ids)
                   for group in models_to_candidates.values())
    estimate = charged_estimate(pending_count, args.remaining_hours, startup_seconds * restarts,
                                task_seconds, args.quota_multiplier, args.campaign_spent_hours,
                                campaign_allocation_hours=allocation)
    if not estimate['fits']:
        raise ValueError(f'Batch deferred: charged quota reserve would be exceeded: {estimate}')
    output.mkdir(parents=True)
    shutil.copy2(experiment_path, output / 'experiment.json')
    shutil.copy2(args.split, output / 'panels.json')
    shutil.copy2(args.contracts, output / 'contracts.json')
    batch = {'artifact_kind': 'incomplete_run', 'stage': args.stage, 'status': 'starting', 'estimate': estimate,
             'quota_multiplier': args.quota_multiplier, 'campaign_spent_before_hours': args.campaign_spent_hours,
             'remaining_account_hours_before': args.remaining_hours, 'execution_order': [], 'wall_seconds': None}
    batch.update(reused_result_count=len(reuse_rows), new_evaluation_count=pending_count,
                 campaign_allocation_hours=allocation, working_allocation_hours=round(allocation * .8, 12),
                 budget_ledger_id=ledger.get('ledger_id') if ledger else None,
                 cost_basis='Host elapsed-time estimate; confirmed account quota is recorded separately')
    if ledger:
        shutil.copy2(ledger_path, output / 'budget-ledger-before.json')
    write_json(output / 'batch.json', batch)
    manifests = {}
    for name, (source, info, _) in candidates.items():
        target = output / name; target.mkdir()
        shutil.copytree(source, target / 'candidate')
        build(target / 'candidate', target / 'submission.zip', official=True)
        manifests[name] = {**metadata, 'identity': info['identity'], 'model': info['model'],
                           'parent_identity': selected[name].get('parent_identity')}
        write_json(target / 'run.json', manifests[name])
    from swegemma.models import load_tasks
    tasks = {t.instance_id: t for t in load_tasks(data_dir / 'tasks.jsonl')}
    server = None
    task_times = defaultdict(float)
    try:
        batch['status'] = 'running'
        for model_index, (model, group) in enumerate(models_to_candidates.items()):
            elapsed_cost = (time.monotonic()-started) * args.quota_multiplier / 3600
            future_restarts = sum(any((name, task_id) not in reuse_rows for name in future for task_id in ids)
                                  for future in list(models_to_candidates.values())[model_index:])
            before_start = charged_estimate(pending_count, args.remaining_hours-elapsed_cost,
                startup_seconds * future_restarts, task_seconds, args.quota_multiplier,
                args.campaign_spent_hours+elapsed_cost, campaign_allocation_hours=allocation)
            if not before_start['fits']:
                raise RuntimeError('Batch checkpointed before server startup: quota reserve would be exceeded')
            if any((name, task_id) not in reuse_rows for name in group for task_id in ids):
                first = group[0]
                server, registry, adapters, startup = start_server(output / first / 'candidate', candidates[first][2])
                startup_seconds = max(startup_seconds, startup)
            else:
                registry, adapters, startup = None, None, 0
            for name in group:
                manifests[name].update(status='running', startup_seconds=startup if server is not None else reuse_startups.get(name))
                write_json(output / name / 'run.json', manifests[name])
            try:
                for name, task_id in paired_order(ids, group):
                    index = ids.index(task_id) + 1
                    if (name, task_id) in reuse_rows:
                        previous, row = reuse_rows[name, task_id]
                        archive = output / name / 'reused' / digest(str(previous.resolve()).encode())[:16]
                        if not archive.exists():
                            shutil.copytree(previous, archive)
                        prefix = archive.relative_to(output / name).as_posix()
                        reused_row = {**row, 'reused_from': str(previous), 'reuse_artifacts': prefix}
                        if row.get('raw_path'):
                            reused_row['raw_path'] = prefix + '/' + row['raw_path']
                        append_result(output / name / 'results.jsonl', reused_row)
                        continue
                    elapsed = time.monotonic()-started
                    cost = elapsed * args.quota_multiplier/3600
                    check = charged_estimate(pending_count, args.remaining_hours-cost, 0, task_seconds,
                                              args.quota_multiplier, args.campaign_spent_hours+cost,
                                              campaign_allocation_hours=allocation)
                    if not check['fits']:
                        raise RuntimeError('Batch checkpointed: measured time no longer fits the quota reserve')
                    destination = output / name
                    write_json(output / 'active-task.json', {'status': 'running', 'candidate': name,
                               'task_id': task_id, 'started_monotonic': time.monotonic()})
                    evaluator = make_evaluator(destination / 'candidate', data_dir,
                                               destination / 'official' / f'{index:04d}', registry, adapters, args.sandbox)
                    task_started = time.monotonic()
                    try:
                        raw = await measured_task(evaluator, tasks[task_id], index, len(ids))
                    except Exception as error:
                        raw = {'resolved': False, 'duration_seconds': time.monotonic()-task_started,
                               'error': f'{type(error).__name__}: {error}', 'artifact_kind': 'incomplete_run'}
                    finally:
                        evaluator.docker.cleanup_all()
                    duration = time.monotonic()-task_started
                    raw['host_duration_seconds'] = duration
                    if finite(raw.get('duration_seconds')):
                        raw['duration_seconds'] = max(raw['duration_seconds'], duration)
                    row = persist_task(destination, index, raw, task_id)
                    if raw.get('artifact_kind') == 'test_fixture':
                        manifests[name]['artifact_kind'] = 'test_fixture'
                    task_times[name] += duration
                    pending_count -= 1
                    task_seconds = max(task_seconds, duration)
                    batch['execution_order'].append([name, task_id])
                    write_json(output / 'batch.json', batch)
                    write_json(output / 'active-task.json', {'status': 'idle'})
                    print(f'{name} {task_id}: {row["status"]} ({duration:.1f}s)', flush=True)
            finally:
                if server is not None:
                    server.stop(); server = None
        batch.update(status='complete', artifact_kind=('actual_run' if all(m['artifact_kind'] == 'actual_run' for m in manifests.values()) else 'test_fixture'))
        for name in names:
            manifests[name]['status'] = 'complete'
    except BaseException as error:
        batch.update(status='incomplete', error=f'{type(error).__name__}: {error}')
        for name in names:
            manifests[name].update(status='incomplete', error=batch['error'])
        raise
    finally:
        try:
            if server is not None:
                server.stop()
        finally:
            batch['wall_seconds'] = time.monotonic()-started
            batch['charged_gpu_hours'] = batch['wall_seconds'] * args.quota_multiplier / 3600
            batch['campaign_charged_to_checkpoint_hours'] = args.campaign_spent_hours+batch['charged_gpu_hours']
            write_json(output / 'batch.json', batch)
            for name in names:
                # Shared startup is reported for projection; charge only the batch wall clock.
                manifests[name]['wall_seconds'] = None
                manifests[name]['task_wall_seconds'] = task_times[name]
                manifests[name]['quota_note'] = 'See batch.json for full shared-session cost; do not sum candidate projections.'
                write_json(output / name / 'run.json', manifests[name])
            try:
                for name in names:
                    write_json(output / name / 'report.json', report(output / name))
                if len(names) == 2:
                    write_json(output / 'comparison.json', compare(output / names[0], output / names[1]))
            except Exception as error:
                write_json(output / 'reporting-warning.json', {'warning': str(error), 'raw_artifacts_preserved': True})
            finally:
                export_archive(output, output.with_suffix('.zip'))
                print('Export complete. Download the archive and END THE KAGGLE GPU SESSION; stopping vLLM does not stop billing.', flush=True)
    return batch


def run_batch(args):
    return asyncio.run(batch_evaluate(args))
