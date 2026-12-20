"""Frozen nine-task GPU scope, environment validation and live budget checks."""

import json
import math
from pathlib import Path
import time

from .config import file_digest, load_yaml, safe_path, validate
from .continuation import ledger_cost
from .environment_profiles import canonical_digest,load_profile
from .experiments import candidate_budget, charged_estimate


CONFIRMATION_TASKS = [
    'fastapi_15588', 'httpx_3672', 'fastapi_14583', 'fastapi_15661',
    'requests_6644', 'requests_7205', 'rich_3105', 'rich_3130', 'rich_3278',
]
CONFIRMATION_IDENTITIES = {
    'A': '3951a9dc0ac570e75dfa07fd5d1c3a51fd77884b24846540ad870f328eaf628b',
    'D2': '3612c6cf8e2c68ea87eafb564a7f4f4d16a038511551e3b51be8a7b982956310',
}
MODEL_NAMES = {'A':'gemma-4-12b-it-qat-w4a16-ct', 'A31':'gemma-4-31b-it-qat-w4a16-ct'}
MODEL_IDENTITIES = {'A':CONFIRMATION_IDENTITIES['A'],
    'A31':'3e301caec5d5047328b950dbf6be36652d5106c2971d629faf4b997c27c4fd04'}
MODEL_PILOT_TASKS = ['requests_6644', 'rich_3130', 'rich_3278', 'httpx_3672']
MODEL_EXTENSION_TASKS = [task for task in CONFIRMATION_TASKS if task not in MODEL_PILOT_TASKS]
TASK_BUDGET_CANDIDATES = ['A31', 'A31-5m']
TASK_BUDGET_TASKS = ['fastapi_14459', 'requests_7309', 'rich_3472', 'rich_3535']
TASK_BUDGET_PLAN = {'startup_before_cell': 300, 'target_host_preflight': 1200,
    'model_startup': 600, 'candidate_evaluation_seconds': {'A31': 360, 'A31-5m': 420},
    'export': 120}


def validate_task_budget_candidates(sources):
    if set(sources) != set(TASK_BUDGET_CANDIDATES):
        raise ValueError('Task-budget pilot requires the frozen A31 pair')
    base, longer = (validate(sources[name]) for name in TASK_BUDGET_CANDIDATES)
    if base['identity'] != MODEL_IDENTITIES['A31']:
        raise ValueError('Task-budget baseline must be frozen four-minute A31')
    if (longer['model'] != base['model']
            or longer['evaluation'] != candidate_budget({'scope': 'task_budget_pilot'}, 'A31-5m')
            or load_yaml(sources['A31-5m'], 'eval_config.yaml') != {
                'evaluation': longer['evaluation']}
            or {k: v for k, v in longer['files'].items() if k != 'eval_config.yaml'}
            != {k: v for k, v in base['files'].items() if k != 'eval_config.yaml'}):
        raise ValueError('A31-5m may change only the agent time limit')


def candidate_models(scope):
    if scope['scope']=='nine_task_model_comparison':
        return scope['candidate_models']
    return {name:scope['model'] for name in candidate_order(scope)}


def model_inputs(scope):
    if scope['scope']=='nine_task_model_comparison':
        return scope['model_inputs']
    return {name:scope['model_input'] for name in candidate_order(scope)}


def startup_forecast(scope):
    planning=scope.get('planning_seconds',{})
    if scope['scope']=='nine_task_model_comparison':
        return sum(planning['model_startups'].values())
    return planning.get('model_startup',1200)


def validate_model_candidates(sources,scope):
    configs={name:load_yaml(sources[name],'agent.yaml') for name in ('A','A31')}
    for name,config in configs.items():
        if config.pop('model')!=MODEL_NAMES[name]:
            raise ValueError('Model candidate declares an unexpected model')
    if configs['A']!=configs['A31']:
        raise ValueError('A31 changed configuration beyond the declared model')
    files={name:{path:digest for path,digest in validate(sources[name])['files'].items()
        if path!='agent.yaml'} for name in ('A','A31')}
    if files['A']!=files['A31']:
        raise ValueError('A31 changed files outside the model declaration')
    for name in ('A','A31'):
        if validate(sources[name])['identity']!=scope['candidate_identities'][name]:
            raise ValueError('Frozen model candidate identity changed')


def candidate_order(scope):
    return scope.get('candidate_order',['A','B'])


def execution_order(scope):
    names=candidate_order(scope)
    if scope['scope']=='nine_task_model_comparison':
        return [(name,task) for name in scope['model_order'] for task in scope['active_task_ids']]
    order=[]
    for index,task in enumerate(scope['active_task_ids']):
        if len(names)==2:
            rotated=names if index%2==0 else list(reversed(names))
        else:
            offset=index%len(names)
            rotated=names[offset:]+names[:offset]
        order.extend((name,task) for name in rotated)
    return order


def load_scope(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    return validate_scope(value)


def validate_scope(value):
    if value.get('identity') != canonical_digest({k:v for k,v in value.items() if k!='identity'}):
        raise ValueError('GPU scope identity differs')
    active = value.get('active_task_ids',[])
    frozen = json.loads((Path(__file__).resolve().parents[2]/'docs/cpu_validation_inputs.json').read_text())
    if value.get('scope') == 'task_budget_pilot':
        return validate_task_budget_scope(value, frozen)
    from .a31_improvement import SCOPES, validate_scope as validate_a31_scope
    if value.get('scope') in SCOPES:
        return validate_a31_scope(value, frozen)
    from .challengers import SCOPES as CHALLENGER_SCOPES, validate_scope as validate_challenger_scope
    if value.get('scope') in CHALLENGER_SCOPES:
        return validate_challenger_scope(value, frozen)
    screening=value.get('scope')=='workflow_screen'
    confirmation=value.get('scope')=='nine_task_confirmation'
    model_comparison=value.get('scope')=='nine_task_model_comparison'
    model_pilot=model_comparison and value.get('comparison_phase')=='pilot'
    model_extension=model_comparison and value.get('comparison_phase')=='extension'
    names=candidate_order(value)
    unscheduled=value.get('not_scheduled_task_ids',[])
    expected_names=['B','C2','D2'] if screening else ['A','B']
    expected_active=(['fastapi_15588','httpx_3672','requests_7205','rich_3278']
        if screening else active)
    allowed_allocations=(5,) if screening else (8,11)
    if confirmation:
        expected_names=['A','D2']
        expected_active=CONFIRMATION_TASKS
        allowed_allocations=(7,)
    if model_comparison:
        expected_names=['A','A31']
        expected_active=CONFIRMATION_TASKS
        allowed_allocations=(8,)
        if model_pilot:
            expected_active=MODEL_PILOT_TASKS
            allowed_allocations=(8,8.25,9.25)
        if model_extension:
            expected_active=MODEL_EXTENSION_TASKS
            allowed_allocations=(5,)
    expected_count=5 if model_extension else (4 if screening or model_pilot else 9)
    if (value.get('scope') not in ('nine_task_gpu_comparison','workflow_screen','nine_task_confirmation','nine_task_model_comparison')
            or len(active)!=expected_count or len(set(active))!=len(active)
            or value.get('blocked_tasks')!=['requests_6757'] or len(value.get('task_ids',[]))!=10
            or len(set(unscheduled))!=len(unscheduled)
            or set(active)&set(unscheduled) or 'requests_6757' in active+unscheduled
            or set(value['task_ids'])!=set(active)|set(unscheduled)|{'requests_6757'}
            or names!=expected_names or active!=expected_active
            or (not model_pilot and not model_extension and active[:2]!=['fastapi_15588','httpx_3672'])
            or set(value.get('candidate_identities',{}))!=set(names)
            or value.get('task_ids')!=frozen['panel']['initial'] or value.get('dataset_sha256')!=frozen['dataset_sha256']
            or value.get('campaign_allocation_hours') not in allowed_allocations
            or value.get('quota_multiplier')!=2
            or value.get('working_allocation_hours')!=round(value['campaign_allocation_hours']*.8,12)
            or value.get('reserved_hours')!=round(value['campaign_allocation_hours']*.2,12)
            or value.get('seed')!=42 or value.get('model')!='gemma-4-12b-it-qat-w4a16-ct'):
        raise ValueError('GPU scope differs from the approved comparison')
    if screening and (len(unscheduled)!=5 or value.get('expected_new_generations')!=12
            or value.get('expected_reused_generations')!=0):
        raise ValueError('Workflow screening matrix differs from its approved scope')
    if confirmation and (unscheduled or value.get('candidate_identities')!=CONFIRMATION_IDENTITIES
            or value.get('expected_new_generations')!=18 or value.get('expected_reused_generations')!=0
            or value.get('whole_evaluation_watchdog_seconds')!=660
            or value.get('stage')!='d2-confirmation'):
        raise ValueError('D2 confirmation differs from its frozen candidates or fresh matrix')
    if model_comparison:
        expected_inputs={name:'google/gemma-4/Other/'+model+'/2' for name,model in MODEL_NAMES.items()}
        expected_unscheduled=set(value['task_ids'])-set(expected_active)-{'requests_6757'}
        expected_startups={'A31':600 if model_extension else 1200,'A':300 if model_pilot or model_extension else 600}
        if (set(unscheduled)!=expected_unscheduled or value['candidate_identities']!=MODEL_IDENTITIES
                or value.get('candidate_models')!=MODEL_NAMES or value.get('model_inputs')!=expected_inputs
                or value.get('model_order')!=['A31','A'] or value.get('stage')!='model-comparison'
                or value.get('expected_new_generations')!=2*len(expected_active) or value.get('expected_reused_generations')!=0
                or value.get('whole_evaluation_watchdog_seconds')!=660
                or value.get('planning_seconds',{}).get('model_startups')!=expected_startups
                or value.get('planning_seconds',{}).get('model_switch')!=120):
            raise ValueError('Model comparison differs from the approved frozen matrix')
    if model_extension and (value.get('combined_report_pilot_generations')!=8
            or value.get('combined_report_total_generations')!=18
            or any(len(value.get(key,''))!=64 for key in ('pilot_archive_sha256','pilot_receipt_identity'))):
        raise ValueError('Extension requires the frozen eight-outcome pilot receipt')
    if model_extension and value.get('allocation_approval',{}).get('user_answer')!='Approve five charged hours':
        raise ValueError('The extension requires its recorded five-hour approval')
    if value['campaign_allocation_hours']==11 and value.get('allocation_approval',{}).get('user_answer')!='Approve 11 hours total':
        raise ValueError('The expanded allowance requires its recorded user approval')
    if value['campaign_allocation_hours']==8.25 and value.get('allocation_approval',{}).get('user_answer')!='Approve 8.25 hours total':
        raise ValueError('The pilot allowance requires its recorded user approval')
    if value['campaign_allocation_hours']==9.25 and value.get('allocation_approval',{}).get('user_answer')!='Approve 9.25 hours total and prepare retry':
        raise ValueError('The retry allowance requires its recorded user approval')
    return value


def validate_task_budget_scope(scope, frozen):
    panel = frozen['panel']
    model = MODEL_NAMES['A31']
    identities = scope.get('candidate_identities', {})
    receipt = scope.get('cpu_evidence', {})
    snapshots = receipt.get('task_snapshots', {})
    allowance = (scope.get('campaign_allocation_hours'), scope.get('working_allocation_hours'),
                 scope.get('reserved_hours'))
    retry = scope.get('retry')
    if retry:
        parent_path = Path(__file__).resolve().parents[2]/'docs/task_budget_pilot_scope.json'
        parent = json.loads(parent_path.read_text(encoding='utf-8'))
        changed_keys = {'identity', 'campaign_allocation_hours', 'working_allocation_hours',
                        'reserved_hours', 'retry'}
        background = retry.get('background_retry')
        expected_allowance = (9, 7.2, 1.8) if background else (5, 4, 1)
        if (allowance != expected_allowance
                or retry.get('approval') != 'Session stopped. Approve 5 hours'
                or (background and (background.get('approval') != 'Approve 9 hours and run in the background'
                                    or background.get('prior_notebook_version') != 4))
                or retry.get('parent_scope_policy_identity') != parent['identity']
                or any(len(retry.get(name,'')) != 64 for name in
                       ('parent_archive_sha256', 'parent_manifest_sha256'))
                or {k:v for k,v in scope.items() if k not in changed_keys}
                   != {k:v for k,v in parent.items() if k not in changed_keys}):
            raise ValueError('Task-budget retry differs from the approved continuation')
    elif allowance != (4, 3.2, .8):
        raise ValueError('Task-budget pilot requires its original four-hour allowance')
    if (scope.get('candidate_order') != TASK_BUDGET_CANDIDATES
            or scope.get('active_task_ids') != TASK_BUDGET_TASKS
            or scope.get('task_ids') != panel['development']
            or scope.get('not_scheduled_task_ids') != [task for task in panel['development']
                if task not in TASK_BUDGET_TASKS and task != 'requests_6757']
            or scope.get('blocked_tasks') != ['requests_6757'] or not scope.get('blocked_evidence')
            or scope.get('dataset_sha256') != frozen['dataset_sha256']
            or set(identities) != set(TASK_BUDGET_CANDIDATES)
            or identities['A31'] != MODEL_IDENTITIES['A31']
            or identities['A31-5m'] == identities['A31']
            or scope.get('model') != model or scope.get('model_input') != 'google/gemma-4/Other/'+model+'/2'
            or scope.get('planning_seconds') != TASK_BUDGET_PLAN
            or scope.get('stage') != 'task-budget-pilot' or scope.get('panel') != 'task_budget_pilot'
            or scope.get('seed') != 42 or scope.get('quota_multiplier') != 2
            or scope.get('expected_new_generations') != 8 or scope.get('expected_reused_generations') != 0
            or scope.get('whole_evaluation_watchdog_seconds') != 660
            or set(snapshots) != set(TASK_BUDGET_TASKS)
            or any(len(receipt.get(key, '')) != 64 for key in ('archive_sha256','manifest_sha256',
                'preparation_identity'))):
        raise ValueError('Task-budget pilot differs from the selected scope')
    return scope


def task_budget_prior_usage(retry, snapshot):
    """Calculate the notebook carryover from the recorded account readings."""
    def used_at(reading):
        if reading.get('quota_refresh_time') != retry['quota_refresh_time']:
            raise ValueError('Reconcile the prior pilot charge across quota periods')
        value = reading.get('gpu_quota', {}).get('time_used', '')
        if not isinstance(value, str) or not value.endswith('s'):
            raise ValueError('Invalid account usage duration')
        seconds = float(value[:-1])
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid account usage duration')
        return seconds

    account_used = used_at(snapshot['raw'])
    cutoff = retry.get('notebook_stop_observation')
    pilot_upper_bound = account_used
    if cutoff is not None:
        if (cutoff.get('source') != 'Kaggle MCP get_accelerator_quota'
                or not cutoff.get('user_attribution') or not cutoff.get('submission_id')
                or not retry['failed_checkpoint_epoch'] <= cutoff['checked_at_epoch'] <= snapshot['checked_at_epoch']):
            raise ValueError('Invalid notebook stop observation')
        pilot_upper_bound = used_at(cutoff['raw'])
    baseline = retry['account_baseline_used_seconds']
    if not math.isfinite(baseline) or not 0 <= baseline < pilot_upper_bound <= account_used:
        raise ValueError('Account readings cannot establish prior notebook usage')
    prior_spent = pilot_upper_bound - baseline
    background = retry.get('background_retry')
    if background:
        if cutoff is None:
            raise ValueError('Background retry requires the original notebook stop record')
        before = background['before_manual_run']
        after = background['after_manual_run']
        before_used, after_used = used_at(before['raw']), used_at(after['raw'])
        if (not cutoff['checked_at_epoch'] <= before['checked_at_epoch'] < after['checked_at_epoch'] <= snapshot['checked_at_epoch']
                or not pilot_upper_bound <= before_used < after_used <= account_used + .001):
            raise ValueError('Background retry requires the completed manual run usage')
        prior_spent += after_used - before_used
    return prior_spent / 3600


def validate_task_budget_carryover(scope, snapshot):
    retry = scope.get('retry')
    if not retry:
        return
    carryover = snapshot.get('scope_carryover_charged_hours')
    if (snapshot.get('audited_continuation') != retry
            or type(carryover) not in (int, float)
            or not math.isclose(carryover, task_budget_prior_usage(retry, snapshot), rel_tol=0, abs_tol=1e-9)):
        raise ValueError('Task-budget retry must carry the prior account usage forward')


def budget_check(ledger_path,count,*,startup_seconds=0,setup_seconds=0,task_seconds=360,now=None):
    ledger = json.loads(Path(ledger_path).read_text(encoding='utf-8'))
    now = time.time() if now is None else now
    snapshot = ledger['confirmed_account_quota_snapshot']
    spent = ledger_cost(ledger,now)
    remaining = snapshot['remaining_charged_hours'] - max(0,now-snapshot['checked_at_epoch'])*2/3600
    allocation=ledger['campaign_allocation_hours']
    from .challengers import SCOPES as CHALLENGER_SCOPES
    scope_id = snapshot.get('scope_id', '')
    challenger_allocation = (type(allocation) in (int, float) and 0 < allocation <= 20
        and any(ledger.get('stage') == scope.replace('_', '-')
                and scope_id == scope+'-'+ledger.get('scope_policy_identity', '')[:12]
                for scope in CHALLENGER_SCOPES)
        and snapshot.get('scope_policy_identity') == ledger.get('scope_policy_identity'))
    if (allocation not in (4,5,5.25,6.25,7,8,8.25,9,9.25,11) and not challenger_allocation
            or ledger['quota_multiplier']!=2):
        raise ValueError('GPU ledger differs from the selected allowance')
    if snapshot.get('campaign_allocation_hours', 8) != allocation:
        raise ValueError('Quota receipt differs from the approved total allowance')
    estimate = charged_estimate(count,remaining,startup_seconds,task_seconds,2,spent,
        setup_seconds=setup_seconds+120,campaign_allocation_hours=allocation)
    estimate.update(estimated_scope_spent_hours=spent,total_estimated_charged_hours=spent+estimate['projected_charged_hours'],
        account_quota_basis='Conservative elapsed-time estimate')
    if not estimate['fits']:
        raise RuntimeError('GPU work deferred to preserve the selected quota reserve: '+str(estimate))
    return estimate


def load_environment_bundle(path,scope):
    path = Path(path)
    bundle = json.loads(path.read_text(encoding='utf-8'))
    if (bundle.get('identity')!=canonical_digest({k:v for k,v in bundle.items() if k!='identity'})
            or bundle.get('status')!='pass' or bundle.get('scope_policy_identity')!=scope['identity']
            or set(bundle.get('profiles',{}))!=set(scope['active_task_ids'])
            or set(bundle.get('controls',{}))!=set(scope['active_task_ids'])
            or set(bundle.get('agent_contracts',{}))!=set(candidate_order(scope))):
        raise ValueError('GPU environment bundle is incomplete or changed')
    required = [bundle['health_path'],bundle['contracts_path'],
        *bundle['profiles'].values(),*bundle['controls'].values(),*bundle['agent_contracts'].values()]
    if not set(required).issubset(bundle.get('files',{})):
        raise ValueError('GPU environment references an unhashed artifact')
    for name,checksum in bundle['files'].items():
        if file_digest(safe_path(path.parent,name))!=checksum:
            raise ValueError('GPU environment artifact differs: '+name)
    health = json.loads(safe_path(path.parent,bundle['health_path']).read_text())
    from .cpu_validation import control_row
    from .evidence import require_strict_evidence
    require_strict_evidence(health)
    if health.get('fixtures',{}).get('passed') is not True or health['fixtures'].get('skipped')!=0:
        raise ValueError('Current target-host Linux fixtures must pass')
    rows = health.get('tasks',[])
    if (len(rows)!=len(scope['active_task_ids']) or {r.get('task_id') for r in rows}!=set(scope['active_task_ids'])
            or any(r.get('status')!='healthy' for r in rows)):
        raise ValueError('Target-host health report must contain every scheduled healthy task')
    from .prepared_evaluation import prepared_evaluation
    import inspect
    actual_adapter_sha256=file_digest(Path(inspect.getfile(inspect.unwrap(prepared_evaluation))))
    version=bundle.get('adapter_fingerprint_version',1)
    if version not in (1,2) or (version==2 and bundle['adapter_sha256']!=actual_adapter_sha256):
        raise ValueError('Agent preparation adapter changed')
    if version==1 and (len(bundle.get('adapter_sha256',''))!=64
            or any(character not in '0123456789abcdef' for character in bundle['adapter_sha256'])):
        raise ValueError('Agent preparation adapter changed')
    contracts = json.loads(safe_path(path.parent,bundle['contracts_path']).read_text())
    if (contracts.get('status')!='pass' or contracts.get('artifact_kind')!='official_contract_check'
            or set(contracts.get('candidate_identities',[]))!=set(scope['candidate_identities'].values())):
        raise ValueError('Official compiler and helper transport checks must pass')
    from .a31_improvement import SHELLEDIT
    if scope['scope'] == SHELLEDIT:
        from .contracts import validate_shelledit_contract
        validate_shelledit_contract(contracts, scope['candidate_identities'])
    for name in candidate_order(scope):
        fixture = json.loads(safe_path(path.parent,bundle['agent_contracts'][name]).read_text())
        if (fixture.get('status')!='pass' or fixture.get('artifact_kind')!='test_fixture'
                or fixture.get('prompt_provenance_excluded') is not True
                or fixture.get('model_calls')!=0 or not fixture['agent_preparation'].get('agent_complete')
                or fixture['agent_preparation'].get('adapter_sha256')!=actual_adapter_sha256
                or fixture['agent_preparation']['agent_runner_sha256']!=scope['agent_runner_sha256']):
            raise ValueError('Official agent preparation transport contract failed')
    for task,relative in bundle['profiles'].items():
        profile,_ = load_profile(safe_path(path.parent,relative))
        frozen = json.loads((Path(__file__).resolve().parents[2]/'docs/cpu_validation_inputs.json').read_text())
        if [profile['repo'],profile['base_commit']]!=frozen['panel']['groups'][task]:
            raise ValueError('Task profile belongs to another snapshot')
        if scope['scope'] == 'task_budget_pilot':
            receipt = scope['cpu_evidence']
            if (profile['snapshot_identities'] != receipt['task_snapshots'][task]
                    or profile['preparation_identity'] != receipt['preparation_identity']):
                raise ValueError('Task preparation differs from the verified CPU run')
        if scope['scope'] == SHELLEDIT:
            lock = {wheel['filename']:wheel['sha256'] for wheel in profile['wheels']}
            if canonical_digest(lock) != scope['cpu_preflight_receipt']['wheel_lock_hashes'][task]:
                raise ValueError('ShellEdit dependency lock differs from the verified CPU run')
        control = json.loads(safe_path(path.parent,bundle['controls'][task]).read_text())
        row = control_row(task,control,{'exit_code':0,'stop_reason':None,'cleanup_complete':True})
        if (row['status']!='healthy' or profile['identity']!=row['environment_profile_identity']
                or profile['dataset_sha256']!=scope['dataset_sha256']
                or any(row[k]['official_verifier_sha256']!=scope['official_verifier_sha256'] for k in ('empty','reference'))):
            raise ValueError('GPU task lacks matching healthy strict controls: '+task)
    return bundle
