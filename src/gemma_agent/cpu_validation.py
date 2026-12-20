"""Manual CPU validation orchestration. Never starts a model or changes a grader."""

import json
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .watchdog import supervise


FIXTURES = r'''
import json, sys, unittest
from pathlib import Path
suite = unittest.defaultTestLoader.discover('tests')
result = unittest.TextTestRunner(verbosity=2).run(suite)
Path(sys.argv[1]).write_text(json.dumps({'artifact_kind':'test_fixture', 'tests':result.testsRun,
    'failures':len(result.failures), 'errors':len(result.errors), 'skipped':len(result.skipped),
    'passed':result.wasSuccessful() and not result.skipped}))
raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
'''


def read_record(path):
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(value, dict):
            raise ValueError('Expected a JSON object')
        return value, None
    except (OSError, ValueError) as error:
        return None, f'{type(error).__name__}: {error}'[:2000]


def control_row(task, control, outcome, error=None):
    """A successful diagnostic process does not imply healthy grading."""
    row = {'task_id': task, 'status': 'missing', 'healthy': None, 'error': error,
           'empty': None, 'reference': None, 'environment_status': None}
    if control is None:
        if outcome.get('stop_reason'):
            row['status'] = 'blocked'
        return row
    from .evidence import require_strict_evidence
    try:
        require_strict_evidence(control)
    except ValueError as invalid:
        row.update(status='failed', error=str(invalid))
        return row
    row['environment_status'] = (control.get('environments') or {}).get(task, {}).get('status')
    if (control.get('input_identity') or {}).get('environment_profile_identity'):
        row['environment_profile_identity'] = control['input_identity']['environment_profile_identity']
    records = control.get('records')
    health = (control.get('tasks') or {}).get(task, {}).get('healthy')
    if not isinstance(records, list):
        row.update(status='failed', error='Malformed control records')
        return row
    for condition in ('empty', 'reference'):
        matches = [r for r in records if isinstance(r, dict) and r.get('instance_id') == task
                   and r.get('condition') == condition]
        row[condition] = matches[0] if len(matches) == 1 else None
    environment = (control.get('environments') or {}).get(task, {})
    complete = (control.get('status') == 'complete' and row['empty'] is not None
                and row['reference'] is not None and not outcome.get('stop_reason')
                and outcome.get('exit_code') in (0, 1) and outcome.get('cleanup_complete') is True)
    if complete and type(health) is bool:
        empty, reference = row['empty'], row['reference']
        computed = (empty.get('resolved') is False and type(empty.get('test_exit_code')) is int
                    and empty['test_exit_code'] > 0 and reference.get('resolved') is True
                    and type(reference.get('test_exit_code')) is int and reference['test_exit_code'] == 0)
        if row.get('environment_profile_identity'):
            computed = computed and all(c.get('preparation_complete') is True for c in (empty,reference))
        if computed != health:
            row.update(status='failed', error='Control health contradicts the raw conditions')
            return row
        row.update(status='healthy' if health else 'unhealthy', healthy=health)
        if environment.get('status') != 'complete' or environment.get('cleanup_complete') is not True:
            row.update(status='failed', error='Environment probe failed or cleanup is unverified')
    else:
        row.update(status='failed', error=error or control.get('error') or 'Incomplete controls or subprocess cleanup')
    return row


def write_health_report(output, result):
    from .experiments import write_json
    output = Path(output)
    rows = list(result['tasks'].values())
    from .evidence import require_strict_evidence
    for row in rows:
        try:
            require_strict_evidence(row)
        except ValueError as invalid:
            row.update(status='failed', healthy=False, error=str(invalid))
    scope_name = result.get('control_scope', {}).get('name')
    expected = len(result['control_scope']['task_ids']) if scope_name in (
        'a31_holdout_health','a31_probe_health','a31_shelledit_health','a31_challenger_health') else 10
    ready = (result.get('status') == 'complete' and result.get('fixtures', {}).get('passed') is True
             and len(rows)==expected and all(r['status'] == 'healthy' and r.get('healthy') is True for r in rows))
    result['grading_healthy'] = ready
    health={'artifact_kind':'grading_health_report','expected_tasks':len(rows),'grading_healthy':ready,
        'tasks':rows,'fixtures':result.get('fixtures',{})}
    if result.get('control_scope'):
        health['control_scope']=result['control_scope']
    if result.get('regrade_policy'):
        from .cpu_regrade_policy import require_regrade_scope
        health['regrade_policy_identity']=result['regrade_policy']['identity']
        try:
            require_regrade_scope(health,result['regrade_policy'])
            replay_ready=result.get('status')=='complete'
        except ValueError:
            replay_ready=False
        result['saved_patch_regrading_ready']=replay_ready
        health['saved_patch_regrading_ready']=replay_ready
    write_json(output / 'diagnostic.json', result)
    write_json(output / 'task-health.json',health)
    text = ['# CPU grading validation', '',
            f"Execution status: {result['status']}. Grading healthy: {ready}.", '',
            '| Task | Status | Empty exit | Reference exit | Environment |',
            '| --- | --- | --- | --- | --- |']
    for row in rows:
        text.append(f"| {row['task_id']} | {row['status']} | {(row.get('empty') or {}).get('test_exit_code', 'unknown')} "
                    f"| {(row.get('reference') or {}).get('test_exit_code', 'unknown')} | {row.get('environment_status') or 'unknown'} |")
    text += ['', 'All scheduled control tasks appear in the report.']
    if result.get('control_scope', {}).get('name') == 'a31_holdout_health':
        from .a31_improvement import HOLDOUT_PREFLIGHT_TASKS
        text += [f'This report covers health checks on {len(HOLDOUT_PREFLIGHT_TASKS)} holdout and reserve tasks.']
    elif result.get('control_scope') and scope_name not in ('a31_probe_health','a31_shelledit_health','a31_challenger_health'):
        scope=result['control_scope']
        panel_rows=[]
        for task in scope['panel_task_ids']:
            if task in result['tasks']:
                panel_rows.append(dict(result['tasks'][task],evidence='current_cpu_controls'))
            else:
                panel_rows.append({'task_id':task,'status':'blocked' if task=='requests_6757' else 'historical_only',
                    'healthy':None,'evidence':'preserved_initial_panel',
                    'error':result.get('preserved_blocker',{}).get('reason') if task=='requests_6757' else
                        'Outside this CPU stage. Earlier control and generation evidence remains preserved.'})
        write_json(output/'development-panel-health.json',{'artifact_kind':'development_panel_health',
            'control_scope':scope,'current_control_tasks':10,'expected_panel_tasks':20,
            'current_controls_healthy':ready,'promotion_eligible':False,'tasks':panel_rows,
            'blocker_snapshot_verified':result.get('blocker_snapshot_verified',False)})
        text += ['This stage checks the ten unused development tasks. The separate twenty-row panel report',
                 'retains earlier tasks as historical evidence and Requests 6757 as blocked.',
                 'Saved-patch regrading is disabled for this stage.']
    if result.get('regrade_policy'):
        text += ['The approved CPU scope validates nine tasks and retains Requests 6757 as a documented blocked task.',
            f"Saved-patch replay gate {result.get('saved_patch_regrading_ready',False)}. Full strict gate {ready}."]
    if result.get('environment_mode') == 'local_profile':
        text += ['Local preparation uses recorded dependency locks and the organizer workspace recipe.',
                 'Results carry local environment identities. Saved-patch regrades retain their original generation identities.']
    else:
        text += ['The official default environment was used.']
    text += ['Inspect environment.json and grading.log for each failing task before selecting a correction.', '']
    for row in rows:
        if row.get('findings'):
            text += [f"## {row['task_id']}", '', *['- '+finding for finding in row['findings']], '']
    (output / 'task-health.md').write_text('\n'.join(text), encoding='utf-8')
    draft = output / 'organizer-diagnostic-draft.md'
    if not ready:
        draft.write_text('\n'.join([
            '# Draft: public reference grading failures in subprocess sandbox', '',
            'This is a local draft; it has not been posted.',
            'The attached task-health report lists every task, including blocked or unexecuted tasks.',
            'Reproduction: use the recorded Python image, pinned organizer wheels, competition dataset,',
            'and grade-controls --capture-environment --require-healthy for each affected task.',
            'Each task uses a separate environment probe and fresh official empty/reference sandboxes.',
            'No grader source, grading tests, package aliases or candidate bytes were modified.',
            'Please confirm the supported dependency and src-layout preparation for this backend.',
            'See input identities, environment.json, subprocess logs and official grading.log in this archive.', '',
            *[f"- {r['task_id']}: {r['status']}; empty={(r.get('empty') or {}).get('test_exit_code', 'unknown')}; "
              f"reference={(r.get('reference') or {}).get('test_exit_code', 'unknown')}; "
              + '; '.join(r.get('findings',[]) or [r.get('error') or 'See raw grading logs']) for r in rows], '']), encoding='utf-8')
    elif draft.exists():
        draft.unlink()
    if result.get('baseline') and not result.get('control_scope'):
        baseline = result['baseline']['tasks']
        comparison = [{'task_id':r['task_id'], 'baseline_healthy':baseline[r['task_id']]['healthy'],
                       'current_status':r['status'], 'current_healthy':r.get('healthy'),
                       'environment_profile_identity':r.get('environment_profile_identity')} for r in rows]
        previous = result.get('previous_attempt_baseline')
        if previous:
            for item in comparison:
                item['previous_attempt_status'] = previous['tasks'][item['task_id']]['status']
        write_json(output/'before-after.json', {'artifact_kind':'local_control_comparison','tasks':comparison})
        markdown = ['# Local CPU control comparison', '', '| Task | Original baseline | Version 2 | Current |', '| --- | --- | --- | --- |']
        markdown.extend(f"| {r['task_id']} | {'healthy' if r['baseline_healthy'] else 'unhealthy'} | {r.get('previous_attempt_status','unknown')} | {r['current_status']} |" for r in comparison)
        (output/'before-after.md').write_text('\n'.join(markdown)+'\n', encoding='utf-8')
    if 'regrades' in result:
        write_json(output/'saved-patch-regrades.json', {'artifact_kind':'saved_patch_regrade_report',
            'status':result.get('regrade_status','pending'),'records':result['regrades']})
        if result.get('regrade_policy'):
            comparison={'artifact_kind':'partial_control_saved_patch_comparison','promotion_eligible':False,
                'regrade_policy_identity':result['regrade_policy']['identity'],'candidates':{}}
            for candidate in ('A','B'):
                ids=[i for i in result['regrade_policy']['saved_patch_ids'] if i.startswith(candidate+'-')]
                values=[result['regrades'].get(i,{}) for i in ids]
                comparison['candidates'][candidate]={'expected':len(ids),
                    'completed':sum(v.get('status')=='complete' for v in values),
                    'verified_resolutions':sum(v.get('status')=='complete' and v.get('resolved') is True for v in values),
                    'unresolved':sum(v.get('status')=='complete' and v.get('resolved') is False for v in values),
                    'unknown':sum(v.get('status')!='complete' or type(v.get('resolved')) is not bool for v in values)}
            write_json(output/'saved-patch-comparison.json',comparison)


def task_findings(controls):
    """Summarize observed setup/import errors without changing grading decisions."""
    findings = []
    for path in sorted(Path(controls).glob('*environment/environment.json')):
        record, error = read_record(path)
        if error:
            findings.append(error)
            continue
        for item in record.get('findings', []):
            findings.append(item['kind'] + ': ' + str(item.get('package') or item.get('origin') or 'see environment.json'))
    for path in sorted(Path(controls).glob('*/grading.log')):
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size-32000))
            content = stream.read(32000).decode(errors='replace')
        for error in re.findall(r"(?:ModuleNotFoundError: [^\r\n]+|AttributeError: module [^\r\n]+)", content):
            findings.append(path.parent.name + ': ' + error[:500])
    return sorted(set(findings))[:30]


def run_cpu_validation(root, data_dir, wheelhouse, output, *, started_monotonic, panel,
                       dataset_sha256, install_script, export_dir, wheelhouse_hashes=None, workflow_seconds=7200,
                       repair_inputs=None, supplemental_roots=None, requests_diagnostic=False,
                       certificate_capture=False,regrade_policy=None,control_task_ids=None,
                       regrade_saved_patches=True,a31_holdout=False,a31_probe=False,a31_shelledit=False,
                       a31_challengers=False):
    """Bound setup, fixtures and controls; always export, including interrupted work."""
    from .config import file_digest
    from .experiments import export_archive, load_experiment, write_json

    root, data_dir, wheelhouse, output, export_dir = map(Path, (root, data_dir, wheelhouse, output, export_dir))
    if len(panel.get('initial', [])) != 10 or len(set(panel['initial'])) != 10:
        raise ValueError('Expected the frozen ten-task initial panel')
    if type(workflow_seconds) not in (int, float) or not 120 < workflow_seconds <= 7200:
        raise ValueError('Workflow limit must include the two-minute export reserve')
    if requests_diagnostic and (workflow_seconds>3600 or not repair_inputs):
        raise ValueError('Requests diagnostics require pinned profiles and at most sixty minutes')
    if certificate_capture and (requests_diagnostic or workflow_seconds>1200 or not repair_inputs):
        raise ValueError('Certificate capture requires pinned inputs and at most twenty minutes')
    if regrade_policy and (requests_diagnostic or certificate_capture or not repair_inputs):
        raise ValueError('Nine-task CPU policy requires the profile validation workflow')
    selected_tasks=panel['initial']
    a31_pilot = a31_probe or a31_shelledit
    a31_preflight = a31_pilot or a31_holdout or a31_challengers
    if sum((a31_probe, a31_shelledit, a31_holdout, a31_challengers)) > 1:
        raise ValueError('Choose one A31 CPU control scope')
    if control_task_ids is not None:
        if a31_challengers:
            if (not control_task_ids or len(set(control_task_ids)) != len(control_task_ids)
                    or not set(control_task_ids) <= set(panel['groups']) - {'requests_6757'}):
                raise ValueError('Challenger controls require distinct known unblocked tasks')
            selected_tasks = list(control_task_ids)
        elif a31_pilot:
            from .a31_improvement import PROBE_TASKS, SHELLEDIT_TASKS
            selected_tasks = SHELLEDIT_TASKS if a31_shelledit else PROBE_TASKS
            if control_task_ids != selected_tasks or not set(selected_tasks) <= set(panel['development']):
                raise ValueError('CPU pilot controls require the six frozen development tasks')
        elif a31_holdout:
            from .a31_improvement import HOLDOUT_PREFLIGHT_TASKS, select_holdout
            select_holdout(panel,{})
            if control_task_ids != HOLDOUT_PREFLIGHT_TASKS:
                raise ValueError('CPU holdout task order differs from the frozen panel')
            selected_tasks=HOLDOUT_PREFLIGHT_TASKS
        else:
            from .development_preflight import validate_control_selection
            selected_tasks=validate_control_selection(panel,control_task_ids)
        if requests_diagnostic or certificate_capture or regrade_policy or not repair_inputs or regrade_saved_patches:
            raise ValueError('Development preflight requires pinned profiles and disabled saved-patch regrading')
    elif a31_preflight:
        raise ValueError('A31 CPU preflight requires its frozen task list')
    control_candidate = root/'campaign'/('A31' if a31_preflight else 'A')
    if not 0 <= time.monotonic() - started_monotonic:
        raise ValueError('Invalid workflow start time')
    output.mkdir(parents=True, exist_ok=False)
    export_dir.mkdir(parents=True, exist_ok=True)
    result = {'artifact_kind': 'diagnostic_run', 'status': 'incomplete', 'accelerator': 'cpu',
        'model_started': False, 'fixtures': {}, 'stages': {}, 'corrections_applied': [],
        'tasks': {t: {'task_id': t, 'status': 'not_run', 'healthy': None} for t in selected_tasks}}
    if control_task_ids is not None:
        result.update(artifact_kind='development_cpu_preflight',promotion_eligible=False,
            control_scope={'name':'unused_development_tasks','task_ids':selected_tasks,
                'panel_task_ids':panel['development'],'historical_task_ids':panel['initial'],
                'blocked_tasks':['requests_6757'],'saved_patch_regrading':False})
    if a31_holdout:
        result.update(artifact_kind='a31_holdout_cpu_preflight',
            control_scope={'name':'a31_holdout_health','task_ids':selected_tasks,
                'dataset_sha256':dataset_sha256,'saved_patch_regrading':False})
    if a31_probe:
        result.update(artifact_kind='a31_probe_cpu_preflight',
            control_scope={'name':'a31_probe_health','task_ids':selected_tasks,
                'dataset_sha256':dataset_sha256,'saved_patch_regrading':False})
    if a31_shelledit:
        result.update(artifact_kind='a31_shelledit_cpu_preflight',
            control_scope={'name':'a31_shelledit_health','task_ids':selected_tasks,
                'dataset_sha256':dataset_sha256,'saved_patch_regrading':False})
    if a31_challengers:
        result.update(artifact_kind='a31_challenger_cpu_preflight',
            control_scope={'name':'a31_challenger_health','task_ids':selected_tasks,
                'dataset_sha256':dataset_sha256,'saved_patch_regrading':False})
    if repair_inputs:
        result.update(environment_mode='local_profile', baseline=repair_inputs['baseline'],
            regrade_status='pending_controls' if regrade_saved_patches else 'not_scheduled',
            regrades={r['id']:{'status':'not_run'} for r in repair_inputs['replays']} if regrade_saved_patches else {})
        result['previous_attempt_baseline'] = repair_inputs.get('previous_attempt_baseline')
    if certificate_capture:
        result.update(artifact_kind='certificate_capture_run',certificate_capture={'status':'not_run'})
        for row in result['tasks'].values():
            row.update(status='historical_only',error='Evidence-only capture. Fresh strict controls remain pending')
    deadline = started_monotonic + workflow_seconds - 120
    env = dict(os.environ, PYTHONPATH=str(root / 'toolkit/src'), PYTHONDONTWRITEBYTECODE='1',
               GEMMA_CPU_DATA_DIR=str(data_dir))
    def execute(name, command, cap):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Overall workflow deadline; remaining tasks deferred')
        print('CPU validation:', name, flush=True)
        worker_started = time.monotonic()
        with (output / (name + '.log')).open('w', encoding='utf-8') as log:
            outcome = supervise(command, env=env, heartbeat=output/'no-agent-heartbeat',
                overall_seconds=min(cap, remaining), stdout=log, stderr=subprocess.STDOUT)
        result['stages'][name] = outcome
        if a31_pilot:
            outcome['elapsed_seconds'] = time.monotonic()-worker_started
        write_json(output / 'diagnostic.json', result)
        return outcome
    def clean(outcome):
        return outcome['exit_code'] == 0 and not outcome['stop_reason'] and outcome['cleanup_complete']
    try:
        policy=None
        if regrade_policy:
            from .cpu_regrade_policy import load_regrade_policy
            policy=load_regrade_policy(regrade_policy)
            result['regrade_policy']=policy
            write_json(output/'regrade-policy.json',policy)
        if file_digest(data_dir / 'tasks.jsonl') != dataset_sha256:
            raise ValueError('Competition task dataset differs from frozen initial-panel evidence')
        if wheelhouse_hashes is not None:
            current = {}
            for wheel in sorted(wheelhouse.glob('*.whl')):
                if deadline <= time.monotonic():
                    raise TimeoutError('Overall workflow deadline during input verification')
                current[wheel.name] = file_digest(wheel)
            if current != wheelhouse_hashes:
                raise ValueError('Wheelhouse bytes differ from verified organizer v31 evidence')
            write_json(output/'verified-inputs.json', {'dataset_sha256': dataset_sha256,
                'wheelhouse_sha256': current, 'environment_corrections': []})
        write_json(output / 'panels.json', panel)
        if control_task_ids is not None and not a31_preflight:
            preflight_receipt=root/'toolkit/docs/development_preflight_inputs.json'
            (output/'development-preflight-inputs.json').write_bytes(preflight_receipt.read_bytes())
        if repair_inputs:
            write_json(output/'repair-inputs.json',repair_inputs)
            for source in repair_inputs.get('private_sources', []):
                receipt = source['manifest_file']
                path = Path(supplemental_roots[source['label']])/receipt['filename']
                if path.stat().st_size!=receipt['size'] or file_digest(path)!=receipt['sha256']:
                    raise ValueError('Locked wheel manifest differs from the verified private input')
                preserved=output/'input-manifests'/source['label']/receipt['filename']
                preserved.parent.mkdir(parents=True,exist_ok=True)
                preserved.write_bytes(path.read_bytes())
                if not (output/receipt['filename']).exists():
                    (output/receipt['filename']).write_bytes(path.read_bytes())
        # All package installation occurs in a supervised child. No online resolution.
        prolog = ('from pathlib import Path\nimport json, time\nimport torch\n'
                  "assert not torch.cuda.is_available(), 'Switch Accelerator to None'\n"
                  f'ROOT=Path({str(root)!r})\nDATA_DIR=Path({str(data_dir)!r})\n'
                  f'WHEELHOUSE=Path({str(wheelhouse)!r})\nARTIFACTS=Path({str(output)!r})\n')
        installed = execute('install', [sys.executable, '-B', '-c', prolog + install_script], 900)
        if not clean(installed):
            raise RuntimeError('Pinned offline installation failed or exceeded its deadline; inspect install.log')
        import importlib
        importlib.invalidate_caches()
        experiment=load_experiment(root / 'campaign/experiment.json')
        if a31_preflight:
            from .a31_improvement import BASE_IDENTITY
            if experiment['candidates']['A31']['identity'] != BASE_IDENTITY:
                raise ValueError('A31 CPU preflight requires the scored A31 control')
        elif control_task_ids is not None:
            inputs=json.loads(preflight_receipt.read_text())
            if (inputs['control_task_ids']!=selected_tasks or inputs['dataset_sha256']!=dataset_sha256
                    or any(experiment['candidates'][name]['identity']!=identity
                        for name,identity in inputs['candidate_identities'].items())):
                raise ValueError('Development preflight scope or frozen candidates changed')
        # Recompute split solely to reject changed task identities; never select a new panel.
        from .preparation import read_tasks, split_tasks
        if split_tasks(read_tasks(data_dir/'tasks.jsonl'), panel['smoke'], seed=42) != panel:
            raise ValueError('Mounted task identities do not match the frozen split')
        fixture_code = f'import os\nos.chdir({str(root / "toolkit")!r})\n' + FIXTURES
        fixture_outcome = execute('linux-fixtures', [sys.executable, '-B', '-c', fixture_code,
                                  str(output/'linux-fixtures.json')], 300)
        fixtures, error = read_record(output/'linux-fixtures.json')
        result['fixtures'] = fixtures or {'passed': False, 'error': error}
        if not clean(fixture_outcome) or result['fixtures'].get('passed') is not True:
            raise RuntimeError('Current Linux fixtures failed or were skipped')
        if a31_shelledit or a31_challengers:
            from .a31_improvement import SHELLEDIT
            from .contracts import validate_shelledit_contract
            if a31_shelledit and experiment.get('scope') != SHELLEDIT:
                raise ValueError('ShellEdit CPU preflight requires its frozen experiment')
            contract = execute('compiler-and-helpers',[sys.executable,'-B','-m','gemma_agent',
                'contract-check','--experiment',str(root/'campaign/experiment.json'),
                '--data-dir',str(data_dir),'--output',str(output/'contracts')],180)
            if not clean(contract):
                raise RuntimeError('Official compiler or transport checks failed')
            contracts, error = read_record(output/'contracts/contracts.json')
            if error:
                raise ValueError(error)
            if a31_shelledit:
                validate_shelledit_contract(contracts, {name: item['identity']
                    for name,item in experiment['candidates'].items()})
        if control_task_ids is not None:
            from .cpu_regrade_policy import load_regrade_policy,verify_known_blocker
            blocker_policy=load_regrade_policy(root/'toolkit/docs/cpu_regrade_policy.json')
            verify_known_blocker(data_dir,blocker_policy)
            result['preserved_blocker']=blocker_policy['blocked_evidence']
            result['blocker_snapshot_verified']=True
        if policy:
            from .cpu_regrade_policy import verify_known_blocker
            verify_known_blocker(data_dir,policy)
            result['tasks']['requests_6757'].update(status='blocked',healthy=None,
                known_blocker_policy_identity=policy['identity'],
                error=policy['blocked_evidence']['reason'])
        catalog = output/'dependency-catalog.json'
        profiles = {}
        if repair_inputs:
            from .environment_profiles import load_catalog
            roots = {'competition':str(data_dir/'wheels'), **dict(supplemental_roots or {})}
            if set(roots) != set(repair_inputs['wheel_inventories']):
                raise ValueError('Required supplemental wheel sources are missing')
            source_config = output/'catalog-sources.json'
            write_json(source_config, {'roots':roots,'inventories':repair_inputs['wheel_inventories']})
            catalog_outcome = execute('dependency-catalog', [sys.executable,'-B','-m','gemma_agent',
                'build-environment-catalog','--sources',str(source_config),'--output',str(catalog)], 180)
            if not clean(catalog_outcome):
                raise RuntimeError('Offline wheel catalog failed. Inspect dependency-catalog.log')
            load_catalog(catalog)
        if certificate_capture:
            from .certificate_diagnostics import validate_certificate_capture
            inputs = json.loads((root/'toolkit/docs/certificate_capture_inputs.json').read_text(encoding='utf-8'))
            write_json(output/'capture-inputs.json',inputs)
            captured = output/'certificates'
            code = ('import asyncio; from gemma_agent.certificate_diagnostics import capture_snapshot_certificates; '
                f'asyncio.run(capture_snapshot_certificates({str(root/"campaign/A")!r},{str(data_dir)!r},{str(captured)!r}))')
            outcome = execute('snapshot-certificates',[sys.executable,'-B','-c',code],120)
            record,error = read_record(captured/'certificate-evidence.json')
            result['certificate_capture'] = record or {'status':'failed','error':error}
            if not clean(outcome):
                raise RuntimeError('Certificate worker failed, timed out or has unverified cleanup')
            result['certificate_comparison'] = validate_certificate_capture(record,inputs)
            result['status'] = 'complete'
            return result
        if requests_diagnostic:
            from .requests_diagnostic import diagnose_requests
            result['artifact_kind'] = 'requests_diagnostic_run'
            result['targeted_diagnostic'] = diagnose_requests(root/'campaign/A',data_dir,catalog,
                output/'requests',explore_certificate_time=True,deadline=deadline,
                fixtures=result['fixtures'],export_dir=False)
            for task,row in result['tasks'].items():
                strict = result['targeted_diagnostic']['conditions'].get(task+'-strict')
                row.update(strict or {'status':'historical_only','healthy':None,
                    'error':'Outside this targeted diagnostic. Fresh ten-task strict validation remains pending'})
            result['status'] = result['targeted_diagnostic']['status']
            return result
        priority = ['fastapi_14583', 'httpx_3672']
        if repair_inputs:
            priority = ['fastapi_15588', 'httpx_3672']
        order = selected_tasks if control_task_ids is not None else priority + [t for t in panel['initial'] if t not in priority]
        for task in order:
            if policy and task in policy['blocked_tasks']:
                continue
            if deadline <= time.monotonic():
                raise TimeoutError('Overall workflow deadline; remaining tasks deferred')
            controls = output/'controls'/task
            controls.parent.mkdir(exist_ok=True)
            task_deadline = min(deadline, time.monotonic()+840)
            profile_path = None
            if repair_inputs:
                from .environment_profiles import load_profile
                group = panel['groups'][task]
                key = hashlib.sha256(json.dumps(group).encode()).hexdigest()[:24]
                profile_dir = output/'profiles'/key
                profile_path = profile_dir/'profile.json'
                if not profile_path.exists():
                    prepared = execute('profile-'+key, [sys.executable,'-B','-m','gemma_agent',
                        'prepare-environment-profile','--agent-dir',str(control_candidate),
                        '--data-dir',str(data_dir),'--task-id',task,'--catalog',str(catalog),
                        '--output',str(profile_dir)], max(.1, task_deadline-time.monotonic()))
                    if not prepared['cleanup_complete']:
                        raise RuntimeError('Profile preparation cleanup unverified')
                    if not clean(prepared):
                        failed_profile, failure = read_record(profile_path)
                        result['tasks'][task].update(status='blocked', error=failure or (failed_profile or {}).get('error') or 'Profile worker failed')
                        write_health_report(output, result)
                        continue
                profile, error = read_record(profile_path)
                if not profile or profile.get('status') != 'complete':
                    result['tasks'][task].update(status='blocked', error=error or (profile or {}).get('error','Profile incomplete'))
                    write_health_report(output, result)
                    continue
                load_profile(profile_path)
                profiles[task] = profile_path
                if task_deadline <= time.monotonic():
                    result['tasks'][task].update(status='blocked', error='Task preparation deadline exceeded')
                    write_health_report(output, result)
                    continue
            result['tasks'][task]['status'] = 'running'
            write_health_report(output, result)
            command = [sys.executable, '-B', '-m', 'gemma_agent', 'grade-controls',
                '--agent-dir', str(control_candidate), '--data-dir', str(data_dir),
                '--task-id', task, '--output', str(controls), '--capture-environment', '--require-healthy']
            if profile_path:
                command.extend(['--environment-profile',str(profile_path)])
            outcome = execute(task, command, max(.1, task_deadline-time.monotonic()))
            control, error = read_record(controls/'controls.json')
            result['tasks'][task] = control_row(task, control, outcome, error)
            if profile_path and result['tasks'][task]['environment_status'] == 'complete':
                result['corrections_applied'].append({'task_id':task,
                    'environment_profile_identity':result['tasks'][task].get('environment_profile_identity')})
            result['tasks'][task]['findings'] = task_findings(controls)
            write_health_report(output, result)
            if not outcome['cleanup_complete']:
                raise RuntimeError('Subprocess cleanup unverified; remaining tasks deferred')
        result['status'] = 'complete' if all(r['status'] in ('healthy','unhealthy')
            or policy and r.get('known_blocker_policy_identity')==policy['identity']
            for r in result['tasks'].values()) else 'incomplete'
        write_health_report(output, result)
        if repair_inputs and regrade_saved_patches:
            if result['grading_healthy'] or result.get('saved_patch_regrading_ready'):
                result['regrade_status'] = 'incomplete'
                for saved in repair_inputs['replays']:
                    replay_input = output/'replay-inputs'/(saved['id']+'.json')
                    replay_input.parent.mkdir(exist_ok=True)
                    write_json(replay_input, saved)
                    target = output/'regrades'/saved['id']
                    target.parent.mkdir(exist_ok=True)
                    command = [sys.executable,'-B','-m','gemma_agent','regrade-saved-patch',
                        '--agent-dir',str(root/'campaign'/saved['candidate']), '--data-dir',str(data_dir),
                        '--record',str(replay_input),'--environment-profile',str(profiles[saved['task_id']]),
                        '--health-report',str(output/'task-health.json'),'--output',str(target)]
                    if policy:
                        command.extend(['--regrade-policy',str(output/'regrade-policy.json')])
                    outcome = execute('regrade-'+saved['id'], command, 420)
                    record, error = read_record(target/'regrade.json')
                    result['regrades'][saved['id']] = record or {'status':'blocked','error':error}
                    if not outcome['cleanup_complete']:
                        raise RuntimeError('Saved-patch subprocess cleanup unverified')
                    write_health_report(output, result)
                result['regrade_status'] = 'complete' if all(r['status']=='complete' for r in result['regrades'].values()) else 'incomplete'
            else:
                result['regrade_status'] = 'blocked_by_controls'
    except (Exception, KeyboardInterrupt) as error:
        result['error'] = f'{type(error).__name__}: {error}'[:4000]
        print(result['error'], flush=True)
    finally:
        for row in result['tasks'].values():
            if row['status'] in ('not_run', 'running'):
                row.update(status='blocked', error=result.get('error', 'Task not executed'))
        result['elapsed_seconds'] = time.monotonic() - started_monotonic
        if certificate_capture and result['certificate_capture'].get('status')=='not_run':
            result['certificate_capture'].update(status='blocked',error=result.get('error') or 'Capture not executed')
        if repair_inputs:
            if result.get('regrade_status') == 'pending_controls':
                result['regrade_status'] = 'blocked_by_controls'
            for record in result['regrades'].values():
                if record.get('status') == 'not_run':
                    record.update(status='blocked', error=result.get('error') or 'Ten healthy controls and remaining workflow time are required')
        write_health_report(output, result)
        if certificate_capture:
            from .certificate_diagnostics import write_certificate_report
            write_certificate_report(output,result)
        prefix = 'gemma-a31-holdout-cpu-' if a31_holdout else ('gemma-development-cpu-' if control_task_ids is not None else ('gemma-cpu-nine-task-' if regrade_policy else ('gemma-certificate-evidence-' if certificate_capture else (
            'gemma-requests-diagnostics-' if requests_diagnostic else (
            'gemma-cpu-repair-' if repair_inputs else 'gemma-cpu-validation-')))))
        if a31_probe:
            prefix = 'gemma-a31-probe-cpu-'
        if a31_shelledit:
            prefix = 'gemma-a31-shelledit-cpu-'
        if a31_challengers:
            prefix = 'gemma-a31-challenger-cpu-'
        archive = export_dir / (prefix + time.strftime('%Y%m%d-%H%M%S') + '-' + str(time.time_ns()) + '.zip')
        export_archive(output, archive)
        print('DOWNLOAD:', archive, flush=True)
        print('DOWNLOAD:', archive.with_suffix('.manifest.json'), flush=True)
        print('End the notebook session after downloading BOTH files. No model was started.', flush=True)
    return result
