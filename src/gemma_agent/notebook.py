"""Build a self-contained, unexecuted notebook; never contact Kaggle APIs."""

import base64
import io
import json
import lzma
from pathlib import Path
import zipfile

from .config import digest, safe_path
from .experiments import load_experiment, write_json


INSTALL = r'''import glob, importlib, os, shutil, subprocess, sys
os.environ.update(TRANSFORMERS_NO_TF='1', TRANSFORMERS_NO_FLAX='1', TRANSFORMERS_OFFLINE='1',
    VLLM_NO_USAGE_STATS='1', VLLM_WORKER_MULTIPROC_METHOD='spawn', VLLM_ENGINE_READY_TIMEOUT_S='1200',
    VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS='1', NCCL_DEBUG='WARN', LITELLM_LOCAL_MODEL_COST_MAP='True',
    LITELLM_TELEMETRY='False', LITELLM_LOG='WARNING', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
    OTEL_SDK_DISABLED='true', OTEL_PYTHON_DISABLED='true', PYTHONDONTWRITEBYTECODE='1')
os.environ.setdefault('OPENAI_API_KEY', 'EMPTY')
os.environ.setdefault('LOCAL_API_KEY', 'EMPTY')
assert sys.version_info[:2] == (3, 12), 'Use the official Python 3.12 image'
assert (DATA_DIR / 'tasks.jsonl').is_file() and (DATA_DIR / 'snapshots').is_dir()
assert WHEELHOUSE.is_dir()
inventory = json.loads((ROOT / 'toolkit/docs/wheelhouse_inventory.json').read_text())
for item in inventory['files']:
    file = WHEELHOUSE / item['name']
    assert file.is_file() and file.stat().st_size == int(item['total_bytes']), f'Wrong pinned wheelhouse input: {file.name}'
for pattern in ('/usr/local/lib/python*/dist-packages/*cutlass*.pth', '/usr/local/lib/python*/site-packages/*cutlass*.pth'):
    for pth in glob.glob(pattern):
        Path(pth).unlink(missing_ok=True)
wheel_dir = Path('/tmp/gemma-campaign-wheelhouse')
wheel_dir.mkdir(exist_ok=True)
for wheel in sorted(WHEELHOUSE.glob('*.whl')):
    if 'cutlass' in wheel.name.lower():
        continue
    name = wheel.name.replace('cu128', '+cu128') if 'cu128' in wheel.name and '+' not in wheel.name else wheel.name
    target = wheel_dir / name
    if not target.exists():
        target.symlink_to(wheel)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--force-reinstall',
                *map(str, sorted(wheel_dir.glob('*.whl')))], check=True)
importlib.invalidate_caches()
sys.path.insert(0, str(ROOT / 'toolkit/src'))
from gemma_agent.config import file_digest
from gemma_agent.official import require_versions
require_versions()
ARTIFACTS.mkdir(parents=True, exist_ok=True)
(ARTIFACTS / 'wheelhouse.sha256.json').write_text(json.dumps({p.name: file_digest(p) for p in sorted(WHEELHOUSE.glob('*.whl'))}, indent=2))
def cli(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'toolkit/src'), PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable, '-B', '-m', 'gemma_agent', *map(str, args)], env=env, check=True)
print('Pinned packages installed; no model started.')
'''


def pack_bundle(files, artifact_kind):
    """Compress the whole archive so repeated candidate and fixture files share a dictionary."""
    manifest = {'artifact_kind': artifact_kind,
                'files': {name: digest(data) for name, data in sorted(files.items())}}
    members = dict(files)
    members['bundle.manifest.json'] = json.dumps(manifest, sort_keys=True).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_STORED) as archive:
        for name, data in sorted(members.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    return lzma.compress(buffer.getvalue(), preset=9)


def bundle_bootstrap(payload, root, message):
    return '''import base64, hashlib, io, json, lzma, time, zipfile
from pathlib import Path, PurePosixPath
if 'SESSION_STARTED' not in globals():
    SESSION_STARTED = time.monotonic()
''' + f'ROOT = Path({root!r})\nBUNDLE = {base64.b64encode(payload).decode()!r}\nBUNDLE_SHA256 = {digest(payload)!r}\n' + '''
packed = base64.b64decode(BUNDLE, validate=True)
assert hashlib.sha256(packed).hexdigest() == BUNDLE_SHA256
decoder = lzma.LZMADecompressor()
data = decoder.decompress(packed, max_length=100 * 1024 * 1024 + 1)
assert decoder.eof and not decoder.unused_data and len(data) <= 100 * 1024 * 1024
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    manifest = json.loads(archive.read('bundle.manifest.json'))
    names = archive.namelist()
    assert len(names) == len(set(names))
    assert set(names) == set(manifest['files']) | {'bundle.manifest.json'}
    for name, checksum in manifest['files'].items():
        relative = PurePosixPath(name)
        assert not relative.is_absolute() and '..' not in relative.parts and ':' not in name and chr(92) not in name
        content = archive.read(name)
        assert hashlib.sha256(content).hexdigest() == checksum, name
        target = ROOT.joinpath(*relative.parts)
        assert not any(p.is_symlink() for p in (target, *target.parents))
        if target.exists():
            assert target.read_bytes() == content, f'Existing bundle differs: {name}'
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
''' + f'print({message!r}, BUNDLE_SHA256)\n'


def build_runner(experiment, output):
    experiment, output = Path(experiment).resolve(), Path(output).resolve()
    spec = load_experiment(experiment)
    project = Path(__file__).resolve().parents[2]
    files = {}
    for directory in ('src/gemma_agent', 'tests', 'docs', 'submission', 'experiments/campaign/control-source'):
        for file in sorted((project / directory).rglob('*')):
            if file.is_file() and '__pycache__' not in file.parts:
                files['toolkit/' + file.relative_to(project).as_posix()] = file.read_bytes()
    files['toolkit/requirements-kaggle.txt'] = (project / 'requirements-kaggle.txt').read_bytes()
    files['toolkit/experiments/phased-workflow.md'] = (project / 'experiments/phased-workflow.md').read_bytes()
    # Store paths in the bundle independently of the local checkout location.
    bundled = json.loads(json.dumps(spec))
    for name, item in spec['candidates'].items():
        source = safe_path(experiment.parent, item['path'])
        for file in sorted(source.rglob('*')):
            if file.is_file():
                files[f'campaign/{name}/' + file.relative_to(source).as_posix()] = file.read_bytes()
        bundled['candidates'][name]['path'] = name
    files['campaign/experiment.json'] = (json.dumps(bundled, indent=2) + '\n').encode()
    for filename in ('experiment.json','workflow-screen-experiment.json',
                     'd2-confirmation-experiment.json','model-comparison-experiment.json',
                     'model-pilot-experiment.json','model-extension-experiment.json','task-budget-pilot-experiment.json'):
        fixture_path=project/'experiments/campaign'/filename
        if not fixture_path.is_file():
            continue
        catalog=load_experiment(fixture_path)
        for name,item in catalog['candidates'].items():
            source=safe_path(fixture_path.parent,item['path'])
            for file in sorted(source.rglob('*')):
                if file.is_file():
                    key=f'toolkit/experiments/campaign/candidates/{name}/'+file.relative_to(source).as_posix()
                    content=file.read_bytes()
                    if key in files and files[key]!=content:
                        raise ValueError('Frozen fixture candidate files differ')
                    files[key]=content
            item['path']='candidates/'+name
        files['toolkit/experiments/campaign/'+filename]=(json.dumps(catalog,indent=2)+'\n').encode()
    for name in ('evidence.json', 'README.md', 'status.json'):
        path = experiment.parent / name
        if path.is_file():
            files['campaign/' + name] = path.read_bytes()
    payload = pack_bundle(files, 'prepared_experiment')
    cells = []
    def add(kind, source):
        cell = {'cell_type': kind, 'id': f'cell-{len(cells):02d}', 'metadata': {}, 'source': source}
        if kind == 'code':
            compile(source, '<prepared-notebook>', 'exec')
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)
    add('markdown', '''# Measured Gemma repair campaign — manual execution

This local notebook has not been executed. No Kaggle version or submission is created by this toolkit.

1. Import into the official Python 3.12 Kaggle GPU environment, Internet OFF.
2. Attach competition data, organizer wheelhouse **version 31**, and official model **version 2** inputs. No toolkit dataset is needed.
3. Confirm current **charged** account quota and the accelerator's charge multiplier. Enter them below. Budget: 12 charged hours; schedule at most 9.6.
4. Run contract checks and empty/reference grading controls before inference. Failures remain in denominators.
5. Run one stage at a time: `screen-ab`, `screen-cd`, `initial`, `development`, required `repeat`, `model-initial`, optional winning `model-development` and `model-control`, required `repeat-31b`, `holdout`. Later stages require earlier complete artifacts. Preserve the frozen split and candidates.
6. Download the experiment export, then **end the Kaggle GPU session**. Stopping vLLM alone does not stop billing.

Model work and snapshots stay on Kaggle. Reference patches and grading tests are host-only official-grader inputs. Fixture checks are never competition solves.
''')
    add('code', bundle_bootstrap(payload, '/kaggle/working/gemma-prepared', 'Embedded bundle verified:'))
    add('code', '''DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
WHEELHOUSE = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
MODEL_ROOT = Path('/kaggle/input/models/google/gemma-4/other')
ARTIFACTS = Path('/kaggle/working/gemma-campaign')
EXPERIMENT = ROOT / 'campaign/experiment.json'
STAGE = 'screen-ab'
REMAINING_CHARGED_HOURS = None  # Confirm on the account quota page each time this cell runs.
QUOTA_MULTIPLIER = None  # Confirm this accelerator's charge multiplier; never assumed.
PRIOR_SESSION_CHARGED_HOURS = None  # Enter 0 for a new campaign; include ALL previous sessions and kernel restarts.
SESSION_PRE_CELL_SECONDS = None  # GPU-session startup/billing time before the first code cell.
assert REMAINING_CHARGED_HOURS is not None and REMAINING_CHARGED_HOURS > 0
assert QUOTA_MULTIPLIER is not None and QUOTA_MULTIPLIER > 0
assert PRIOR_SESSION_CHARGED_HOURS is not None and PRIOR_SESSION_CHARGED_HOURS >= 0
assert SESSION_PRE_CELL_SECONDS is not None and SESSION_PRE_CELL_SECONDS >= 0
QUOTA_CONFIRMED_AT = time.monotonic()
print('Keep these settings and downloaded prior artifacts when resuming.')
''')
    add('code', INSTALL)
    add('code', '''# Freeze identities only. Full development issues are exported to host artifacts for inspection.
from gemma_agent.preparation import read_tasks, split_tasks
from gemma_agent.experiments import write_json, charged_estimate, load_experiment
tasks = read_tasks(DATA_DIR / 'tasks.jsonl')
SPLIT = ARTIFACTS / 'panels.json'
expected = split_tasks(tasks, ['fastapi_15661', 'fastapi_15588'], seed=42)
if SPLIT.exists():
    assert json.loads(SPLIT.read_text()) == expected, 'Mounted data differs from frozen split'
else:
    write_json(SPLIT, expected)
load_experiment(EXPERIMENT)
issues = {t['instance_id']: t['problem_statement'] for t in tasks if t['instance_id'] in expected['smoke']}
write_json(ARTIFACTS / 'development-issues.json', issues)
cli('doctor', '--agent-dir', ROOT / 'campaign/A', '--data-dir', DATA_DIR,
    '--model-path', MODEL_ROOT / 'gemma-4-12b-it-qat-w4a16-ct/2', '--wheelhouse', WHEELHOUSE, '--runtime')
''')
    add('code', '''# No model startup: official compiler/skill transport and grading controls.
def current_cost():
    return PRIOR_SESSION_CHARGED_HOURS + (SESSION_PRE_CELL_SECONDS + time.monotonic() - SESSION_STARTED) * QUOTA_MULTIPLIER / 3600
def current_remaining():
    return REMAINING_CHARGED_HOURS - (time.monotonic() - QUOTA_CONFIRMED_AT) * QUOTA_MULTIPLIER / 3600
estimate = charged_estimate(4, current_remaining(), 6 * 300, 420, QUOTA_MULTIPLIER, current_cost())
assert estimate['fits'], f'Control stage deferred: {estimate}'
linux_checks = ARTIFACTS / 'linux-fixture-checks.json'
if not linux_checks.exists() or json.loads(linux_checks.read_text()).get('exit_code') != 0:
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'toolkit/src'), PYTHONDONTWRITEBYTECODE='1')
    checked = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
        cwd=ROOT / 'toolkit', env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    (ARTIFACTS / 'linux-fixture-checks.log').write_text(checked.stdout)
    write_json(linux_checks, {'artifact_kind': 'test_fixture', 'exit_code': checked.returncode})
    print(checked.stdout)
assert json.loads(linux_checks.read_text())['exit_code'] == 0, 'Fix contract fixtures before inference'
CONTRACTS = ARTIFACTS / 'contracts'
if not (CONTRACTS / 'contracts.json').exists():
    cli('contract-check', '--experiment', EXPERIMENT, '--data-dir', DATA_DIR, '--output', CONTRACTS)
assert json.loads((CONTRACTS / 'contracts.json').read_text())['status'] == 'pass'
CONTROLS = ARTIFACTS / 'grading-controls'
if not (CONTROLS / 'controls.json').exists():
    cli('grade-controls', '--agent-dir', ROOT / 'campaign/A', '--data-dir', DATA_DIR, '--output', CONTROLS,
        '--task-id', 'fastapi_15661', '--task-id', 'fastapi_15588')
controls = json.loads((CONTROLS / 'controls.json').read_text())
assert controls['status'] == 'complete'
print('Task health (unhealthy tasks remain in all panels):', controls['tasks'])
''')
    add('code', '''# Emit the concrete matrix from previous complete results, then validate its identities.
from gemma_agent.campaign import plan_stage
PLANNED = ARTIFACTS / 'plans' / STAGE
RUNS = ARTIFACTS / 'runs'
if not PLANNED.exists():
    plan_stage(EXPERIMENT, STAGE, RUNS, PLANNED, SPLIT)
STAGE_EXPERIMENT = PLANNED / 'experiment.json'
stage_spec = load_experiment(STAGE_EXPERIMENT)
stage_contracts = PLANNED / 'contracts'
if not (stage_contracts / 'contracts.json').exists():
    cli('contract-check', '--experiment', STAGE_EXPERIMENT, '--data-dir', DATA_DIR, '--output', stage_contracts)
TIMINGS = [p for p in RUNS.glob('*/*') if (p / 'run.json').is_file()]
arguments = ['batch-evaluate', '--experiment', STAGE_EXPERIMENT, '--stage', STAGE,
    '--data-dir', DATA_DIR, '--model-root', MODEL_ROOT, '--split', SPLIT,
    '--output', RUNS / STAGE, '--contracts', stage_contracts / 'contracts.json',
    '--remaining-hours', current_remaining(), '--quota-multiplier', QUOTA_MULTIPLIER,
    '--campaign-spent-hours', current_cost()]
for timing in TIMINGS:
    arguments += ['--timing-run', timing]
if stage_spec.get('promotion'):
    arguments += ['--promotion', PLANNED / stage_spec['promotion']]
try:
    cli(*arguments)
finally:
    write_json(ARTIFACTS / 'session-checkpoint.json', {'artifact_kind': 'session_checkpoint',
        'charged_hours_to_checkpoint': current_cost(), 'quota_multiplier': QUOTA_MULTIPLIER,
        'note': 'Includes unpack/setup/controls/inference/grading/idle to checkpoint; billing continues until GPU session ends.'})
''')
    add('code', '''# Finalize only after the frozen holdout pair. This never submits to Kaggle.
if STAGE == 'holdout' and (RUNS / 'holdout/batch.json').exists():
    from gemma_agent.campaign import finalize
    decision = finalize(RUNS, ARTIFACTS / 'winning-candidate')
    write_json(ARTIFACTS / 'final-comparison.json', decision)
    print('Promotion:', decision['eligible_for_promotion'])
''')
    add('code', '''# Always run this export cell, including after interruption or a deferred stage.
from gemma_agent.experiments import export_archive
EXPORT = Path('/kaggle/working') / ('gemma-experiment-' + time.strftime('%Y%m%d-%H%M%S') + '.zip')
write_json(ARTIFACTS / 'session-checkpoint.json', {'artifact_kind': 'session_checkpoint',
    'charged_hours_to_checkpoint': current_cost(), 'quota_multiplier': QUOTA_MULTIPLIER,
    'remaining_account_charged_hours': current_remaining(), 'status': 'checkpoint',
    'note': 'Finalize account billing after stopping the GPU session; this is cost through export only.'})
export_archive(ARTIFACTS, EXPORT)
print('DOWNLOAD:', EXPORT)
print('END THE KAGGLE GPU SESSION NOW. vLLM shutdown does not stop billing.')
''')
    add('markdown', '''Promotion remains pending until complete official measurements support it. A nonempty patch or explicit submission is a diagnostic, not a solve.

For a completed 20-task comparison with exactly one solve gain, use the seed-43 `repeat` stage on the added subset. Freeze the development winner before the single holdout comparison. Negative holdout gain blocks promotion; do not tune on holdout failures. Use `compare --repeat BASE CAND --holdout BASE CAND --freeze-dir ...` only with actual matching evidence.

If a batch does not fit quota, download the checkpoint and defer it. Keep failed tasks and full planned panel sizes. Stand-in models and fixture tests do not count as competition results. Later model or holdout stages may remain pending within the 12-hour allocation.
''')
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'gemma_campaign': {'artifact_kind': 'prepared_experiment', 'bundle_sha256': digest(payload)}}, 'cells': cells}
    if output.exists():
        raise ValueError('Prepared notebook output already exists')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, notebook)
    return {'output': str(output), 'bundle_sha256': digest(payload), 'embedded_files': len(files),
            'candidate_identities': {n: c['identity'] for n, c in spec['candidates'].items()},
            'artifact_kind': 'prepared_experiment', 'executed': False}
