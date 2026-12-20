"""Frozen A31 variants and the gates for a deadline-scoped scored trial."""

from copy import deepcopy
import json
from pathlib import Path
import shutil

import yaml

from .config import file_digest, load_yaml, validate
from .environment_profiles import canonical_digest
from .experiments import BUDGET, write_json
from .preparation import write_candidate_text


SCREEN = 'a31_repair_screen'
HOLDOUT = 'a31_repair_holdout'
PROBE = 'a31_repair_probe'
PROBE_RETRY = 'a31_repair_probe_retry'
PROBE_VALIDATED = 'a31_repair_probe_validated'
SHELLEDIT = 'a31_shelledit'
PROBE_SCOPES = (PROBE, PROBE_RETRY, PROBE_VALIDATED)
SCOPES = (SCREEN, HOLDOUT, *PROBE_SCOPES, SHELLEDIT)
MEASURED_PREFLIGHT_SCOPES = (PROBE_VALIDATED, SHELLEDIT)
CANDIDATES = ['A31', 'A31-Focus', 'A31-1024']
PROBE_CANDIDATES = ['A31', 'A31-Probe']
PROBE_TASKS = ['fastapi_14962', 'requests_7328', 'rich_3535', 'requests_7427',
               'rich_4076', 'fastapi_15588']
SHELLEDIT_CANDIDATES = ['A31', 'A31-ShellEdit']
SHELLEDIT_TASKS = ['fastapi_14583', 'requests_7328', 'rich_3278',
                   'requests_7309', 'httpx_3672', 'rich_3535']
SCREEN_TASKS = ['fastapi_14459', 'rich_3472', 'httpx_3672', 'requests_7309',
    'fastapi_14609', 'rich_3777']
HOLDOUT_TASKS = ['fastapi_12942', 'rich_2943', 'fastapi_14297', 'requests_7433',
    'rich_3521', 'fastapi_14616', 'rich_4006', 'fastapi_15785']
RESERVES = {'fastapi': ['fastapi_13537', 'fastapi_14099'], 'requests': ['requests_7315'],
    'rich': ['rich_3043', 'rich_3063']}
HOLDOUT_PREFLIGHT_TASKS = HOLDOUT_TASKS + [task for tasks in RESERVES.values() for task in tasks]
ADDITIONAL_FASTAPI_RESERVES = ('fastapi_14360', 'fastapi_14419')
RECOVERY_ARCHIVE_SHA256 = '2a2dc2c717464abe348ff3697e4f5b68afeabeb770d1b045affa50dc58d6df32'
REPAIR_INPUTS_FILE = 'development_cpu_repair_inputs.json'
RECOVERY_REPAIR_INPUTS_FILE = 'a31_holdout_cpu_repair_inputs.json'
HOLDOUT_RECOVERY = {
    'task_id':'fastapi_15785',
    'requirement':'pytest-timeout>=2.4.0',
    'requirement_source':'pyproject.toml:dependency-groups.tests',
    'filename':'pytest_timeout-2.4.0-py3-none-any.whl',
    'version':'2.4.0',
    'size':14382,
    'sha256':'c42667e5cdadb151aeb5b26d114aff6bdf5a907f176a007a30b940d3d865b5c2',
    'license':'MIT',
    'license_sha256':'1e66470a1b2dbf6395b236bb2c14a4fbd563812101447558d317d2cd4281cece',
    'metadata_url':'https://pypi.org/pypi/pytest-timeout/2.4.0/json',
    'url':'https://files.pythonhosted.org/packages/fa/b6/3127540ecdf1464a00e5a01ee60a1b09175f6913f0644ac748494d9c4b21/pytest_timeout-2.4.0-py3-none-any.whl',
}
BASE_IDENTITY = '3e301caec5d5047328b950dbf6be36652d5106c2971d629faf4b997c27c4fd04'
BASE_ZIP_SHA256 = '0f6117414643536f9ee9a2bcdd456aa41aafc6b2412090c4582aff49e35bd644'
MODEL = 'gemma-4-31b-it-qat-w4a16-ct'
MODEL_INPUT = f'google/gemma-4/Other/{MODEL}/2'
SCORED_TRIAL_LIMIT = 11 * 3600
OLD_EDIT_GUIDANCE = 'Aim to begin editing in the first half.'
EDIT_GUIDANCE = ('After at most six exploratory calls, identify the likely change site and the '
    'requested behavior. Make the smallest justified implementation edit. If one fact is still '
    'missing, use one targeted lookup to settle it. Aim for the first implementation edit within '
    '90 seconds.')
PROBE_GUIDANCE = (
    'When the issue gives a concrete input and expected behavior, use run_command for one short '
    'inline Python assertion or one targeted existing test before editing. For example: '
    'timeout 15s python3 -c \'from package import parse; assert parse("sample") == "expected"\'. '
    'Use the observed failure and the nearby source to choose the edit. '
    'If there is no cheap check, the '
    'check cannot reproduce the symptom, or it fails during setup, proceed from source. '
    'Use run_command to create any necessary temporary reproducer under /tmp. Use write_file for '
    'workspace files.\n   '
)
RECHECK_GUIDANCE = (
    'Rerun the same check after the edit if it reproduced the symptom. '
    'Check a nearby behavior too when the issue calls for preserving it. '
    'Verify syntax of changed Python files'
)
NATIVE_EDIT_GUIDANCE = 'Use edit_file for focused replacements and write_file for necessary new\n   implementation files.'
SHELLEDIT_BEFORE = "def label():\n    return 'café\\\\folder'\n"
SHELLEDIT_AFTER = "def label():\n    return 'café\\\\directory'\n"
SHELLEDIT_COMMAND = f"""python3 - <<'PY' && git --no-pager diff -- module.py
from pathlib import Path

path = Path("module.py")
old = {SHELLEDIT_BEFORE!r}.encode("utf-8")
new = {SHELLEDIT_AFTER!r}.encode("utf-8")
data = path.read_bytes()
start = data.find(old)
if not old or start < 0 or data.find(old, start + 1) >= 0:
    raise SystemExit("Expected exactly one match. File unchanged.")
path.write_bytes(data[:start] + new + data[start + len(old):])
PY"""
SHELLEDIT_GUIDANCE = (
    'Use run_command for a focused replacement in an existing file. Adapt the path and '
    'Python string literals to the exact source. Escape backslashes and use \\n for line breaks. '
    'Pass this as the command argument:\n\n' + SHELLEDIT_COMMAND +
    '\n\n   Use write_file for necessary new implementation files.'
)
NATIVE_EDIT_YAML = (b'Use edit_file for focused replacements and write_file\\\r\n'
                    b'  \\ for necessary new\\n   implementation files.')


def shelledit_agent_yaml(source):
    """Preserve the scored bytes around the two edited YAML fragments."""
    tool_line = b'\r\n- edit_file\r\n'
    if source.count(NATIVE_EDIT_YAML) != 1 or source.count(tool_line) != 1:
        raise ValueError('Scored A31 YAML editing fragments changed')
    escaped = json.dumps(SHELLEDIT_GUIDANCE, ensure_ascii=False)[1:-1].encode('utf-8')
    return source.replace(NATIVE_EDIT_YAML, escaped).replace(tool_line, b'\r\n')


def holdout_recovery_inputs(original):
    inputs = deepcopy(original)
    wheel = {key:HOLDOUT_RECOVERY[key] for key in ('size','sha256')}
    label = 'declared-pytest'
    source, = (source for source in inputs['bundled_sources'] if source['label'] == label)
    source['files'][HOLDOUT_RECOVERY['filename']] = wheel
    inputs['wheel_inventories'][label][HOLDOUT_RECOVERY['filename']] = wheel
    inputs['holdout_recovery'] = deepcopy(HOLDOUT_RECOVERY)
    return inputs


def variant_config(baseline, name):
    config = deepcopy(baseline)
    if name == 'A31-Focus':
        if config['instruction'].count(OLD_EDIT_GUIDANCE) != 1:
            raise ValueError('The scored A31 editing instruction differs')
        config['instruction'] = config['instruction'].replace(OLD_EDIT_GUIDANCE, EDIT_GUIDANCE)
    if name == 'A31-1024':
        config['generate_content_config']['thinking_config']['thinking_budget'] = 1024
    if name == 'A31-Probe':
        config['instruction'] = config['instruction'].replace(
            '3. Use edit_file', '3. ' + PROBE_GUIDANCE + 'Use edit_file', 1).replace(
            '4. Verify syntax of changed Python files', '4. ' + RECHECK_GUIDANCE, 1)
    if name == 'A31-ShellEdit':
        if config['instruction'].count(NATIVE_EDIT_GUIDANCE) != 1 or config['tools'].count('edit_file') != 1:
            raise ValueError('The scored A31 editing instruction or tool list differs')
        config['instruction'] = config['instruction'].replace(NATIVE_EDIT_GUIDANCE, SHELLEDIT_GUIDANCE)
        config['tools'].remove('edit_file')
    return config


def validate_candidates(sources):
    names = set(sources)
    if names not in (set(CANDIDATES), set(PROBE_CANDIDATES), set(SHELLEDIT_CANDIDATES),
                     {'A31', 'A31-Focus'}, {'A31', 'A31-1024'}):
        raise ValueError('A31 repair experiment requires the declared candidates')
    baseline = validate(sources['A31'])
    if baseline['identity'] != BASE_IDENTITY:
        raise ValueError('The control differs from the scored A31 candidate')
    config = load_yaml(sources['A31'], 'agent.yaml')
    files = {path: digest for path, digest in baseline['files'].items() if path != 'agent.yaml'}
    for name in names - {'A31'}:
        candidate = validate(sources[name])
        if ({path: digest for path, digest in candidate['files'].items() if path != 'agent.yaml'} != files
                or load_yaml(sources[name], 'agent.yaml') != variant_config(config, name)):
            raise ValueError(f'{name} differs from its single declared change')
        if (name == 'A31-ShellEdit' and (Path(sources[name])/'agent.yaml').read_bytes()
                != shelledit_agent_yaml((Path(sources['A31'])/'agent.yaml').read_bytes())):
            raise ValueError('A31-ShellEdit changed unrelated agent YAML bytes')


def freeze_candidates(source, scored_zip, output, *, names=CANDIDATES):
    source, output = Path(source), Path(output)
    if validate(source)['identity'] != BASE_IDENTITY or file_digest(scored_zip) != BASE_ZIP_SHA256:
        raise ValueError('Scored A31 source or ZIP changed')
    import zipfile
    with zipfile.ZipFile(scored_zip) as archive:
        files = validate(source)['files']
        if len(archive.namelist()) != len(files) or set(archive.namelist()) != set(files):
            raise ValueError('Scored A31 file inventory differs')
        if any(archive.read(name) != (source/name).read_bytes() for name in files):
            raise ValueError('Scored A31 file bytes differ')
    output.mkdir(parents=True, exist_ok=False)
    config = load_yaml(source, 'agent.yaml')
    sources = {}
    for name in names:
        target = output/name
        shutil.copytree(source, target)
        if name == 'A31-ShellEdit':
            agent_path = target/'agent.yaml'
            agent_path.write_bytes(shelledit_agent_yaml(agent_path.read_bytes()))
        elif name != 'A31':
            write_candidate_text(target/'agent.yaml', yaml.safe_dump(variant_config(config, name), sort_keys=False))
        sources[name] = target
    validate_candidates(sources)
    return {name: validate(path)['identity'] for name, path in sources.items()}


def select_holdout(panel, health, *, additional_reserves=()):
    groups = panel['groups']
    additional_reserves = tuple(additional_reserves)
    if additional_reserves != ADDITIONAL_FASTAPI_RESERVES[:len(additional_reserves)]:
        raise ValueError('Additional FastAPI reserves must follow the approved order')
    candidates = set(HOLDOUT_PREFLIGHT_TASKS).union(additional_reserves)
    development = {tuple(groups[task]) for task in panel['development_pool']}
    if (candidates - set(panel['holdout']) or any(tuple(groups[task]) in development for task in candidates)
            or len({tuple(groups[task]) for task in candidates}) != len(candidates)):
        raise ValueError('A31 holdout and reserves must use frozen independent repository snapshots')
    selected, substitutions = [], []
    for task in HOLDOUT_TASKS:
        if health.get(task) == 'healthy':
            selected.append(task)
            continue
        repo = task.split('_', 1)[0]
        reserves = RESERVES[repo] + (list(additional_reserves) if repo == 'fastapi' else [])
        reserve = next((item for item in reserves if item not in selected
            and health.get(item) == 'healthy'), None)
        substitutions.append({'primary': task, 'status': health.get(task, 'missing'), 'replacement': reserve})
        if reserve:
            selected.append(reserve)
    return selected, substitutions


def verified_reserve_order(cpu):
    records = cpu.get('additional_reserve_receipts', [])
    order = [row['task_id'] for row in records]
    if not order:
        return []
    if (tuple(order) != ADDITIONAL_FASTAPI_RESERVES[:len(order)]
            or cpu['archive_sha256'] != RECOVERY_ARCHIVE_SHA256
            or cpu['repair_inputs_file'] != RECOVERY_REPAIR_INPUTS_FILE):
        raise ValueError('Additional reserve evidence differs from the approved CPU recovery run or order')
    for index, row in enumerate(records):
        if (row['status'] not in ('healthy', 'unhealthy', 'blocked')
                or row['status'] != cpu['health'].get(row['task_id'])
                or row.get('original_cpu_archive_sha256') != cpu['archive_sha256']
                or row.get('preceding_reserve_archive_sha256') != (records[index-1]['archive_sha256'] if index else None)
                or any(row.get(key) != cpu[key] for key in
                       ('dataset_sha256', 'official_verifier_sha256', 'repair_inputs_identity'))
                or any(len(row.get(key, '')) != 64 for key in ('archive_sha256', 'manifest_sha256'))
                or (row['status'] == 'healthy' and
                    (index != len(records)-1 or len(row.get('environment_profile_identity') or '') != 64))):
            raise ValueError('Additional FastAPI reserve evidence is missing, inconsistent or out of sequence')
    return order


def phase_allowance(phase):
    return {PROBE:(5.25, 4.2, 1.05, 1800),
            PROBE_RETRY:(6.25, 5, 1.25, 2400),
            PROBE_VALIDATED:(6.25, 5, 1.25, 1500),
            SHELLEDIT:(5, 4, 1, 1500),
            SCREEN:(7, 5.6, 1.4, 1800),
            HOLDOUT:(7, 5.6, 1.4, 2700)}[phase]


def make_scope(phase, template, frozen, identities, *, cpu_receipt=None, screen_receipt=None,
               preflight_receipt=None):
    if phase not in SCOPES:
        raise ValueError('Unknown A31 repair phase')
    panel = frozen['panel']
    if phase == SCREEN:
        names = CANDIDATES
        active = SCREEN_TASKS
        task_ids = panel['development']
    elif phase in (*PROBE_SCOPES, SHELLEDIT):
        names, active = (SHELLEDIT_CANDIDATES, SHELLEDIT_TASKS) if phase == SHELLEDIT else (PROBE_CANDIDATES, PROBE_TASKS)
        task_ids = panel['development']
    else:
        if not cpu_receipt or not screen_receipt:
            raise ValueError('Holdout needs verified CPU health and a frozen screening winner')
        names = ['A31', screen_receipt['winner']]
        active, _ = select_holdout(panel, cpu_receipt['health'], additional_reserves=verified_reserve_order(cpu_receipt))
        task_ids = [*panel['holdout'], 'requests_6757']
    scope = {key: template[key] for key in ('artifact_kind', 'seed', 'blocked_tasks', 'blocked_evidence',
        'dataset_sha256', 'model', 'model_input', 'official_verifier_sha256', 'agent_runner_sha256',
        'quota_multiplier', 'whole_evaluation_watchdog_seconds')}
    allocation, working, reserve, setup = phase_allowance(phase)
    scope.update(scope=phase, stage=phase.replace('_', '-'), panel=phase, task_ids=task_ids,
        active_task_ids=active, candidate_order=names, candidate_identities={n: identities[n] for n in names},
        not_scheduled_task_ids=[task for task in task_ids if task not in active and task != 'requests_6757'],
        campaign_allocation_hours=allocation, working_allocation_hours=working, reserved_hours=reserve,
        expected_new_generations=len(active)*len(names), expected_reused_generations=0,
        export_prefix='gemma-'+phase.replace('_', '-'), planning_seconds={'startup_before_cell': 300,
            'target_host_preflight': setup, 'model_startup': 600,
            'per_evaluation': 360, 'export': 120})
    if phase == HOLDOUT:
        scope.update(cpu_receipt=cpu_receipt, screen_receipt=screen_receipt)
    if phase in MEASURED_PREFLIGHT_SCOPES:
        if not preflight_receipt:
            raise ValueError('A31 pilot requires verified CPU preparation evidence')
        scope['cpu_preflight_receipt'] = preflight_receipt
        scope['planning_seconds']['preflight_step_seconds'] = preflight_receipt['step_seconds']
    scope['identity'] = canonical_digest(scope)
    validate_scope(scope, frozen)
    return scope


def validate_scope(scope, frozen):
    from .gpu_scope import TASK_BUDGET_PLAN

    phase = scope['scope']
    names = scope['candidate_order']
    identities = scope['candidate_identities']
    panel = frozen['panel']
    if phase == SCREEN:
        if names != CANDIDATES:
            raise ValueError('A31 screening candidate order differs')
        expected_active, task_ids = SCREEN_TASKS, panel['development']
    elif phase in PROBE_SCOPES:
        if names != PROBE_CANDIDATES or not set(PROBE_TASKS).issubset(panel['development']):
            raise ValueError('A31-Probe requires the frozen pair and six development tasks')
        expected_active, task_ids = PROBE_TASKS, panel['development']
    elif phase == SHELLEDIT:
        if names != SHELLEDIT_CANDIDATES or not set(SHELLEDIT_TASKS).issubset(panel['development']):
            raise ValueError('A31-ShellEdit requires the frozen pair and six development tasks')
        expected_active, task_ids = SHELLEDIT_TASKS, panel['development']
    elif phase == HOLDOUT:
        screen, cpu = scope['screen_receipt'], scope['cpu_receipt']
        additional = verified_reserve_order(cpu)
        if (names not in [['A31', name] for name in CANDIDATES[1:]]
                or screen.get('winner') != names[1] or screen.get('winner_identity') != identities[names[1]]
                or screen.get('baseline_identity') != BASE_IDENTITY
                or screen.get('decision') != 'confirm_on_holdout'
                or cpu.get('dataset_sha256') != frozen['dataset_sha256']
                or cpu.get('official_verifier_sha256') != scope['official_verifier_sha256']
                or cpu.get('repair_inputs_file') not in (REPAIR_INPUTS_FILE, RECOVERY_REPAIR_INPUTS_FILE)
                or len(cpu.get('repair_inputs_identity', '')) != 64
                or set(cpu.get('health', {})) != set(HOLDOUT_PREFLIGHT_TASKS).union(additional)
                or any(len(receipt.get(key, '')) != 64 for receipt in (screen, cpu)
                    for key in ('archive_sha256', 'manifest_sha256'))):
            raise ValueError('A31 holdout receipts do not match the frozen candidates or inputs')
        expected_active, substitutions = select_holdout(panel, cpu['health'], additional_reserves=additional)
        if (len(expected_active) != 8 or cpu.get('substitutions') != substitutions
                or cpu.get('selected') != expected_active
                or any(row.get('snapshot') != panel['groups'][row['task_id']]
                       for row in cpu.get('additional_reserve_receipts', []))):
            raise ValueError('A31 holdout requires eight healthy pairs and recorded substitutions')
        task_ids = [*panel['holdout'], 'requests_6757']
    else:
        raise ValueError('Unknown A31 repair scope')
    expected_planning = {key: TASK_BUDGET_PLAN[key] for key in ('startup_before_cell', 'model_startup', 'export')}
    allocation, working, reserve, setup = phase_allowance(phase)
    expected_planning.update(per_evaluation=360, target_host_preflight=setup)
    if phase in MEASURED_PREFLIGHT_SCOPES:
        receipt = scope['cpu_preflight_receipt']
        steps = receipt['step_seconds']
        locks = receipt['wheel_lock_hashes']
        hashes = ('archive_sha256', 'manifest_sha256', 'repair_inputs_identity')
        if phase == PROBE_VALIDATED:
            hashes += ('previous_gpu_archive_sha256',)
        def sha256(value):
            return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)
        required = {'physical-accelerator-check','install','accelerator-check','linux-fixtures',
                    'dependency-catalog','compiler-and-helpers', *('agent-setup-'+n for n in names),
                    *(stage+'-'+task for task in expected_active for stage in ('profile','controls'))}
        if (receipt['task_ids'] != expected_active or receipt['dataset_sha256'] != frozen['dataset_sha256']
                or receipt['official_verifier_sha256'] != scope['official_verifier_sha256']
                or set(locks) != set(expected_active) or not all(map(sha256, locks.values()))
                or set(steps) != required or any(type(seconds) is not int or seconds <= 0 for seconds in steps.values())
                or sum(steps.values()) > setup or not all(sha256(receipt.get(key)) for key in hashes)):
            raise ValueError('A31 pilot requires six verified CPU grading pairs and a measured preflight forecast')
        expected_planning['preflight_step_seconds'] = steps
    if (scope.get('identity') != canonical_digest({k: v for k, v in scope.items() if k != 'identity'})
            or scope.get('dataset_sha256') != frozen['dataset_sha256']
            or scope.get('active_task_ids') != expected_active or scope.get('task_ids') != task_ids
            or scope.get('not_scheduled_task_ids') != [task for task in task_ids
                if task not in expected_active and task != 'requests_6757']
            or scope.get('blocked_tasks') != ['requests_6757'] or not scope.get('blocked_evidence')
            or set(identities) != set(names) or len(set(identities.values())) != len(names)
            or identities['A31'] != BASE_IDENTITY
            or scope.get('seed') != 42 or scope.get('model') != MODEL or scope.get('model_input') != MODEL_INPUT
            or scope.get('stage') != phase.replace('_', '-') or scope.get('panel') != phase
            or scope.get('quota_multiplier') != 2 or scope.get('campaign_allocation_hours') != allocation
            or scope.get('working_allocation_hours') != working or scope.get('reserved_hours') != reserve
            or scope.get('whole_evaluation_watchdog_seconds') != 660
            or scope.get('planning_seconds') != expected_planning
            or scope.get('expected_new_generations') != len(names)*len(expected_active)
            or scope.get('expected_reused_generations') != 0):
        raise ValueError('A31 repair experiment differs from the frozen matrix or budget')
    return scope


def write_experiment(path, scope):
    path = Path(path)
    stage = {'candidates': scope['candidate_order'], 'task_ids': scope['active_task_ids'],
        'panel': scope['panel'], 'expected_reused_results': 0,
        'expected_new_evaluations': scope['expected_new_generations']}
    write_json(path, {'schema_version': 1, 'seed': 42, 'scope': scope['scope'], 'evaluation': BUDGET,
        'candidates': {name: {'path': f'candidates/{name}', 'identity': identity}
            for name, identity in scope['candidate_identities'].items()},
        'stages': {scope['stage']: stage}})


def recommendation(scope, reports, comparisons, *, complete, actual):
    phase = scope['scope']
    names = scope['candidate_order']
    values = {name: comparisons['A31-vs-'+name] for name in names[1:]}
    selected = None
    decision = 'incomplete'
    pilot = phase in (*PROBE_SCOPES, SHELLEDIT)
    if complete and actual and (not pilot or all(
            value['infrastructure_failures'] == 0 for value in values.values())):
        decision = 'retain_a31'
        if phase == SCREEN:
            eligible = [name for name, value in values.items() if value['solve_gain'] >= 1]
            if eligible:
                selected = min(eligible, key=lambda name: (-values[name]['solve_gain'],
                    len(values[name]['regressions']), reports[name]['task_seconds'], name != 'A31-Focus'))
                decision = 'confirm_on_holdout'
        elif phase in PROBE_SCOPES:
            if values['A31-Probe']['solve_gain'] >= 2:
                selected = 'A31-Probe'
                decision = 'confirm_on_holdout'
        elif phase == SHELLEDIT:
            name = names[1]
            comparison = values[name]
            gain = comparison['solve_gain']
            projection = comparison['projected_official_seconds']
            decision = 'review'
            if gain == 1:
                selected, decision = name, 'seek_confirmation'
            elif gain >= 2 and projection is not None and projection < SCORED_TRIAL_LIMIT:
                selected, decision = name, 'request_scoring_permission'
        else:
            name = names[1]
            comparison = values[name]
            projection = comparison['projected_official_seconds']
            losses = len(comparison['regressions'])
            if (comparison['solve_gain'] >= (2 if losses else 1)
                    and projection is not None and projection < SCORED_TRIAL_LIMIT):
                selected = name
                decision = 'scored_trial'
    stress = {}
    for name, report in reports.items():
        start, task = report['startup_seconds'], report['competition_max_task_seconds']
        stress[name] = start + 150*task if start is not None and task is not None else None
    return {'artifact_kind':phase+'_decision', 'decision':decision, 'recommended_candidate':selected,
        'scope_policy_identity':scope['identity'], 'promotion_eligible':False,
        'actual_model_run':actual, 'status':'complete' if complete and (not pilot or decision != 'incomplete') else 'incomplete',
        'verified_solve_gains':{name:value['solve_gain'] for name,value in values.items()},
        'stress_projection_150_seconds':stress,
        'basis':{
            SCREEN: 'Positive net matched repairs, then fewer losses, evaluation time and Focus.',
            PROBE: 'At least two net verified repairs across six complete fresh pairs with no infrastructure failures.',
            PROBE_RETRY: 'At least two net verified repairs across six complete fresh pairs with no infrastructure failures.',
            PROBE_VALIDATED: 'At least two net verified repairs across six complete fresh pairs with no infrastructure failures.',
            SHELLEDIT: 'Two or more net verified repairs and a conservative 120-task runtime projection below '
                       'eleven hours support a scoring permission request. One net repair supports confirmation. '
                       'Other outcomes call for review.',
            HOLDOUT: 'At least one net gain without losses or two net gains with losses, '
                     'and a conservative 120-task runtime projection below eleven hours.',
        }[phase]}
