"""Bounded CPU investigation of the two remaining Requests controls."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .cpu_validation import FIXTURES, control_row, read_record
from .experiments import export_archive, write_json
from .watchdog import supervise


TASKS = ('requests_6644','requests_6757')


def log_tail(path):
    with Path(path).open('rb') as stream:
        stream.seek(max(0,Path(path).stat().st_size-30000))
        return stream.read(30000).decode('utf-8',errors='replace')


def test_counts(directory):
    """Keep missing pytest summaries unknown and preserve every original log."""
    counts = {}
    for condition in ('empty','reference'):
        paths = list(Path(directory).glob('*-'+condition+'/grading.log'))
        text = log_tail(paths[0]) if len(paths)==1 else ''
        summaries = [line for line in text.splitlines() if re.search(r'\d+ (?:passed|failed|error)',line)]
        last = summaries[-1] if summaries else ''
        counts[condition] = {key:int(value) for value,key in re.findall(
            r'(\d+) (passed|failed|skipped|xfailed|xpassed|errors?)\b',last)} if last else None
    return counts


def write_diagnostic_report(output, result):
    write_json(Path(output)/'requests-diagnostic.json',result)
    rows = ['# Requests CPU diagnostic','',
        'The strict control results and certificate-time experiment have separate eligibility.', '',
        '| Task and condition | Status | Empty exit | Reference exit | Test counts |',
        '| --- | --- | --- | --- | --- |']
    for name,row in result['conditions'].items():
        rows.append(f"| {name} | {row['status']} | {(row.get('empty') or {}).get('test_exit_code','unknown')} | "
            f"{(row.get('reference') or {}).get('test_exit_code','unknown')} | {row.get('test_counts') or 'unknown'} |")
    rows += ['', 'The version 3 eight healthy pairs remain historical evidence.',
        'Fresh strict controls for all ten tasks require supported resolutions for both Requests blockers.',
        'Exploratory results are ineligible for health gates, saved-patch replay and promotion.',
        'Full-panel validation, saved-patch regrading and the GPU proposal remain gated.', '']
    (Path(output)/'requests-comparison.md').write_text('\n'.join(rows),encoding='utf-8')
    draft = ['# Organizer diagnostic draft','',
        'This draft records the local Requests reproduction and remains unposted.',
        'Python 3.12 and the repository-declared Requests pytest pin were retained.',
        'The official manager, verifier arguments, tests and JUnit acceptance checks were retained.',
        'The exploratory environment additionally suppressed certificate validity-period checks.',
        'No certificate-specific staff approval has been established for that overlay.', '',
        'Please identify an official certificate-fixture remedy or supported preparation policy.',
        'Please confirm the old pinned pytest compatibility requirement for the public Requests snapshots.', '',
        *rows[3:], '', '## Snapshot certificate evidence','',
        json.dumps(result.get('certificate_comparison',{'status':'unknown'}),indent=2), '',
        '## Comparison interpretation','',json.dumps(result.get('certificate_effect',{'status':'unknown'}),indent=2), '']
    (Path(output)/'organizer-diagnostic-draft.md').write_text('\n'.join(draft),encoding='utf-8')


def certificate_comparison(capture, previous):
    if not capture or capture.get('status') not in ('complete','partial'):
        return {'status':'unknown','error':(capture or {}).get('error','Snapshot evidence unavailable')}
    actual = {c['path']:c for c in capture['evidence']['certificates']}
    return {'status':capture['status'],'snapshot_identities':capture['snapshot_identities'],
        'utc_time':capture['evidence']['utc_time'],'python':capture['evidence']['python'],
        'openssl':capture['evidence']['openssl'], 'certificates':[
            {k:v for k,v in c.items() if k!='public_pem'} for c in actual.values()],
        'upstream_comparison':[{'path':p['path'],'url':p['url'],'upstream_sha256':p['sha256'],
            'snapshot_sha256':actual.get(p['path'],{}).get('sha256'),
            'matches':actual[p['path']]['sha256']==p['sha256'] if actual.get(p['path'],{}).get('sha256') else None}
            for p in previous]}


def certificate_effect(strict, exploratory, matched):
    if not matched or strict.get('status') not in ('healthy','unhealthy') or exploratory.get('status')!='complete':
        return {'status':'unknown','reason':'Complete matched strict and exploratory controls are required'}
    strict_reference, exploratory_reference = strict['reference'],exploratory['reference']
    removed = (strict_reference['resolved'] is False and exploratory_reference['resolved'] is True
        and strict.get('reference_certificate_expiry_failure') is True)
    return {'status':'matched_comparison','reference_failure_removed':removed,
        'interpretation':'Expiry suppression removed the observed expiry failure in this matched local experiment' if removed
            else 'The comparison does not establish removal of the reference failure',
        'strict_test_counts':strict.get('test_counts'),'exploratory_test_counts':exploratory.get('test_counts'),
        'strict_failures':strict.get('test_failures'),'exploratory_failures':exploratory.get('test_failures'),
        'health_gate_eligible':False,'promotion_eligible':False,'official_remedy_status':'unresolved'}


def diagnose_requests(agent_dir,data_dir,catalog,output,explore_certificate_time=False, *,
                      deadline=None, fixtures=None, export_dir=None):
    """CLI runs fixtures first. Notebook supplies its already verified current fixtures."""
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    deadline = min(deadline or started+3480,started+3480)
    env = dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]),PYTHONDONTWRITEBYTECODE='1')
    result = {'artifact_kind':'requests_diagnostic_run','status':'incomplete','fixtures':fixtures or {},
        'model_started':False,'accelerator':'cpu','stages':{},
        'limits':{'workflow_seconds':3600,'export_reserve_seconds':120,
            'preparation_control_pair_seconds':840,'grading_timeout_seconds':300},
        'conditions':{name:{'status':'not_run'} for name in (
            'requests_6644-strict','requests_6757-strict',
            *(['requests_6757-exploratory'] if explore_certificate_time else []))},
        'full_panel_validation':'blocked_pending_supported_requests_resolutions',
        'saved_patch_regrades':'blocked','gpu_proposal':'blocked'}
    def execute(name,command,cap):
        remaining = deadline-time.monotonic()
        if remaining<=0:
            raise TimeoutError('Requests diagnostic deadline reached; export reserve begins')
        print('Requests diagnostic',name,flush=True)
        with (output/(name+'.log')).open('w',encoding='utf-8') as log:
            outcome = supervise(command,env=env,heartbeat=output/'no-agent-heartbeat',
                overall_seconds=min(cap,remaining),stdout=log,stderr=subprocess.STDOUT)
        result['stages'][name] = outcome
        write_diagnostic_report(output,result)
        if outcome.get('cleanup_complete') is not True:
            raise RuntimeError('Worker cleanup unverified. Remaining work deferred')
        return outcome
    def clean(outcome):
        return outcome.get('exit_code')==0 and not outcome.get('stop_reason')
    try:
        if fixtures is None:
            toolkit = Path(__file__).resolve().parents[2]
            code = f'import os\nos.chdir({str(toolkit)!r})\n'+FIXTURES
            check = execute('linux-fixtures',[sys.executable,'-B','-c',code,str(output/'linux-fixtures.json')],300)
            result['fixtures'], error = read_record(output/'linux-fixtures.json')
            if not clean(check):
                raise RuntimeError(error or 'Current Linux fixtures failed')
        if not result['fixtures'] or result['fixtures'].get('passed') is not True:
            raise ValueError('Current Linux fixtures must pass before Requests controls')
        from .environment_profiles import load_catalog, load_profile
        catalog_record = load_catalog(catalog)
        result['catalog_identity'] = catalog_record['identity']
        evidence_path = Path(__file__).resolve().parents[2]/'docs/requests_diagnostic_inputs.json'
        inputs = json.loads(evidence_path.read_text(encoding='utf-8'))
        write_json(output/'diagnostic-inputs.json',inputs)
        from .config import file_digest, validate
        result['diagnostic_sources'] = {name:file_digest(Path(__file__).with_name(name)) for name in
            ('requests_diagnostic.py','certificate_diagnostics.py','local_preparation.py','official.py')}
        if file_digest(Path(data_dir)/'tasks.jsonl') != inputs['dataset_sha256']:
            raise ValueError('Diagnostic competition dataset identity differs')
        result['candidate_identity'] = validate(agent_dir)['identity']
        if result['candidate_identity'] != inputs['control_candidate_identity']:
            raise ValueError('Frozen control candidate differs')
        for task in TASKS:
            task_deadline = min(deadline,time.monotonic()+840)
            if task=='requests_6757':
                code = ('import asyncio; from gemma_agent.certificate_diagnostics import capture_snapshot_certificates; '
                    f'asyncio.run(capture_snapshot_certificates({str(agent_dir)!r},{str(data_dir)!r},{str(output/"certificates")!r}))')
                execute('snapshot-certificates',[sys.executable,'-B','-c',code],min(120,task_deadline-time.monotonic()))
                capture,_ = read_record(output/'certificates/certificate-evidence.json')
                result['certificate_comparison'] = certificate_comparison(capture,inputs['upstream_certificates'])
            profile_dir = output/'profiles'/task
            command = [sys.executable,'-B','-m','gemma_agent','prepare-environment-profile',
                '--agent-dir',str(agent_dir),'--data-dir',str(data_dir),'--catalog',str(catalog),
                '--task-id',task,'--output',str(profile_dir)]
            prepared = execute('profile-'+task,command,max(.1,task_deadline-time.monotonic()))
            if not clean(prepared):
                failed,error = read_record(profile_dir/'profile.json')
                result['conditions'][task+'-strict'].update(status='blocked',
                    error=error or (failed or {}).get('error') or 'Profile preparation or pinned pytest runtime failed')
                continue
            profile_path = profile_dir/'profile.json'
            profile,_ = load_profile(profile_path)
            if task=='requests_6644':
                py = [w for w in profile['wheels'] if w['name']=='py']
                if len(py)!=1 or py[0]['version']!='1.11.0':
                    raise ValueError('Requests 6644 requires exactly the attested py 1.11.0 wheel')
                result['py_distribution'] = {k:py[0][k] for k in ('name','version','sha256','metadata_sha256')}
            conditions = ['strict','exploratory'] if task=='requests_6757' and explore_certificate_time else ['strict']
            pair_inputs = []
            for condition in conditions:
                pair_deadline = task_deadline if condition=='strict' else min(deadline,time.monotonic()+840)
                destination = output/condition/task
                options = {'capture_environment':True,'environment_profile':str(profile_path)}
                if task=='requests_6757':
                    options['certificate_diagnostic'] = condition
                code = ('import asyncio; from gemma_agent.official import grade_controls; '
                    f'asyncio.run(grade_controls({str(agent_dir)!r},{str(data_dir)!r},{str(destination)!r},[{task!r}],**{options!r}))')
                outcome = execute(task+'-'+condition,[sys.executable,'-B','-c',code],max(.1,pair_deadline-time.monotonic()))
                filename = 'exploratory-controls.json' if condition=='exploratory' else 'controls.json'
                control,error = read_record(destination/filename)
                if condition=='strict':
                    row = control_row(task,control,outcome,error)
                else:
                    records = (control or {}).get('records',[])
                    valid_pair = (len(records)==2 and all(sum(r.get('condition')==key for r in records)==1
                        for key in ('empty','reference')) and all(r.get('preparation_complete') is True
                        and type(r.get('resolved')) is bool for r in records))
                    row = {'artifact_kind':'exploratory_certificate_control','health_gate_eligible':False,
                        'promotion_eligible':False,'certificate_time_policy':'ignore_validity_period',
                        'status':'complete' if clean(outcome) and (control or {}).get('status')=='complete' and valid_pair else 'failed',
                        'error':error or (control or {}).get('error')}
                    for key in ('empty','reference'):
                        matches = [r for r in records if r.get('condition')==key]
                        row[key] = matches[0] if len(matches)==1 else None
                row.update(profile_identity=profile['identity'],test_counts=test_counts(destination))
                row['test_failures'] = {}
                for key in ('empty','reference'):
                    logs = list(destination.glob('*-'+key+'/grading.log'))
                    row['test_failures'][key] = re.findall(r'^(?:FAILED|ERROR) [^\r\n]+',
                        log_tail(logs[0]),re.MULTILINE)[:30] if len(logs)==1 else None
                reference_logs = list(destination.glob('*-reference/grading.log'))
                row['reference_certificate_expiry_failure'] = (bool(re.search(
                    r'CERTIFICATE_EXPIRED|certificate has expired',log_tail(reference_logs[0]),re.IGNORECASE))
                    if len(reference_logs)==1 else None)
                result['conditions'][task+'-'+condition] = row
                if task=='requests_6757' and control:
                    # Remove the explicitly different policy fields before matching the shared inputs.
                    shared = {k:v for k,v in control['input_identity'].items() if k not in (
                        'environment_identities','certificate_time_policy','health_gate_eligible','promotion_eligible')}
                    verifiers = sorted({r.get('official_verifier_sha256') for r in control['records']
                        if r.get('official_verifier_sha256')})
                    pair_inputs.append((shared,verifiers))
                write_diagnostic_report(output,result)
            if task=='requests_6757' and explore_certificate_time:
                matched = len(pair_inputs)==2 and pair_inputs[0]==pair_inputs[1] and bool(pair_inputs[0][1])
                result['matched_certificate_inputs'] = matched
                result['certificate_effect'] = certificate_effect(result['conditions'][task+'-strict'],
                    result['conditions'][task+'-exploratory'],matched)
        result['status'] = 'complete' if all(r['status'] in ('healthy','unhealthy','complete')
            for r in result['conditions'].values()) else 'incomplete'
    except (Exception,KeyboardInterrupt) as error:
        result['error'] = f'{type(error).__name__}: {error}'[:4000]
    finally:
        for row in result['conditions'].values():
            if row['status']=='not_run':
                row.update(status='blocked',error=result.get('error') or 'Prerequisite preparation failed')
        result['elapsed_seconds'] = time.monotonic()-started
        write_diagnostic_report(output,result)
        if export_dir is not False:
            target = Path(export_dir or output.parent)/('gemma-requests-diagnostics-'+str(time.time_ns())+'.zip')
            export_archive(output,target)
            print('DOWNLOAD',target,'AND',target.with_suffix('.manifest.json'),flush=True)
            print('Download both files, then end the CPU session.',flush=True)
    return result
