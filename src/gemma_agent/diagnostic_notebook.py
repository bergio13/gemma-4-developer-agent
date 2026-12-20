"""Prepare an unexecuted, self-contained ten-task CPU validation notebook."""

import hashlib
import json
from pathlib import Path
import tempfile

from .notebook import INSTALL, build_runner


DIAGNOSE = '''# CPU only: fastapi_14583 and httpx_3672 first, then the remaining frozen panel.
from gemma_agent.cpu_validation import run_cpu_validation
result = run_cpu_validation(ROOT, DATA_DIR, WHEELHOUSE, CPU_VALIDATION_OUTPUT,
    started_monotonic=SESSION_STARTED, panel=FROZEN_PANEL, dataset_sha256=DATASET_SHA256,
    install_script=PINNED_INSTALL, wheelhouse_hashes=WHEELHOUSE_HASHES, export_dir=Path('/kaggle/working'))
print('Execution:', result['status'], 'Grading healthy:', result['grading_healthy'])
'''


def build_diagnostic(experiment, output, *, enforce_upload_limit=True):
    output = Path(output)
    if output.exists():
        raise ValueError('Diagnostic notebook output must be new')
    project = Path(__file__).resolve().parents[2]
    frozen = json.loads((project/'docs/cpu_validation_inputs.json').read_text(encoding='utf-8'))
    panel = frozen['panel']
    if hashlib.sha256(json.dumps(panel, sort_keys=True).encode()).hexdigest() != frozen['panel_identity']:
        raise ValueError('Frozen initial panel differs from verified historical evidence')
    if len(panel['initial']) != 10 or panel['seed'] != 42:
        raise ValueError('Expected the frozen ten-task initial panel, seed 42')
    dataset_sha256 = frozen['dataset_sha256']
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)/'base.ipynb'
        build_runner(experiment, base)
        notebook = json.loads(base.read_text(encoding='utf-8'))
    bootstrap = notebook['cells'][1]['source'].replace('/kaggle/working/gemma-prepared', '/kaggle/working/gemma-cpu-validation-prepared')
    settings = '''import sys
sys.path.insert(0, str(ROOT / 'toolkit/src'))
from gemma_agent.continuation import find_competition_data, find_wheelhouse
DATA_DIR = find_competition_data('/kaggle/input')
WHEELHOUSE = find_wheelhouse('/kaggle/input', json.loads((ROOT / 'toolkit/docs/wheelhouse_inventory.json').read_text()))
if 'CPU_VALIDATION_OUTPUT' not in globals():
    CPU_VALIDATION_OUTPUT = Path('/kaggle/working') / ('gemma-cpu-validation-' + str(time.time_ns()))
print('CPU validation only. Competition:', DATA_DIR, 'wheelhouse:', WHEELHOUSE)
print('Results:', CPU_VALIDATION_OUTPUT)
'''
    settings += (f'FROZEN_PANEL = {panel!r}\nDATASET_SHA256 = {dataset_sha256!r}\n'
                 f'PINNED_INSTALL = {INSTALL!r}\nWHEELHOUSE_HASHES = {frozen["wheelhouse_sha256"]!r}\n')
    sources = [('markdown', '''# CPU grading validation: frozen ten-task initial panel

1. Keep **Accelerator: None**, **Internet: Off**. Attach competition data and
   organizer wheelhouse **v31**. No model input or code upload is needed.
2. Run all cells. The notebook installs pinned packages offline, runs current
   Linux fixtures and checks all ten tasks with the unchanged official grader.
3. Download **both** `gemma-cpu-validation-*.zip` and its matching `.manifest.json`
   printed at the end. Put them in the project folder, then **end the session**.

The two previously failing tasks run first. Unhealthy controls do not stop other
tasks. Read `task-health.md` in the export: execution completion and grading health
are separate. There is no model server, agent execution or GPU continuation.

Limits: two hours from the first code cell, including installation and idle time;
two minutes reserved for export; at most fourteen minutes per task control pair
including its separate environment probe. Interruption exports partial results.
These process deadlines do not end the Kaggle session. Existing results are
immutable; rerunning the last cell preserves them and refuses to overwrite them.
'''), ('code', bootstrap), ('code', settings), ('code', DIAGNOSE)]
    notebook['cells'] = []
    for index, (kind, source) in enumerate(sources):
        cell = {'cell_type': kind, 'id': f'cpu-validation-{index:02d}', 'metadata': {}, 'source': source}
        if kind == 'code':
            compile(source, '<cpu-validation>', 'exec')
            cell.update(execution_count=None, outputs=[])
        notebook['cells'].append(cell)
    notebook['metadata']['gemma_campaign'].update(artifact_kind='prepared_diagnostic', accelerator='cpu',
        model_execution=False, task_ids=panel['initial'], dataset_sha256=dataset_sha256)
    serialized = json.dumps(notebook, indent=2)+'\n'
    if enforce_upload_limit and len(serialized.encode()) >= 1_000_000:
        raise ValueError('Diagnostic notebook exceeds Kaggle source limit')
    for cell in json.loads(serialized)['cells']:
        if cell['cell_type'] == 'code':
            compile(cell['source'], '<final-cpu-validation>', 'exec')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(serialized.encode())
    return {'artifact_kind': 'prepared_diagnostic', 'executed': False, 'output': str(output),
        'source_bytes': len(serialized.encode()), 'source_sha256': hashlib.sha256(serialized.encode()).hexdigest(),
        'accelerator': 'cpu', 'model_execution': False, 'task_ids': panel['initial']}
