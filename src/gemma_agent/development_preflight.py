"""Prepare manual CPU controls for the unused half of the frozen development panel."""

import hashlib
import json
from pathlib import Path
import tempfile

from .cpu_repair_notebook import build_cpu_repair


def validate_control_selection(panel, task_ids):
    expected=[task for task in panel['development'] if task not in panel['initial']]
    if (len(panel['development'])!=20 or len(set(panel['development']))!=20
            or len(expected)!=10 or list(task_ids)!=expected
            or set(expected)&set(panel['holdout'])):
        raise ValueError('Control selection must match the ten unused frozen development tasks in order')
    return expected


def build_development_preflight(experiment, output, *, repair_inputs_file=None):
    output=Path(output)
    if output.exists():
        raise ValueError('Development preflight notebook output is immutable')
    project=Path(__file__).resolve().parents[2]
    frozen=json.loads((project/'docs/cpu_validation_inputs.json').read_text())
    inputs=json.loads((project/'docs/development_preflight_inputs.json').read_text())
    selected=validate_control_selection(frozen['panel'],inputs['control_task_ids'])
    if inputs['panel_identity']!=frozen['panel_identity'] or inputs['dataset_sha256']!=frozen['dataset_sha256']:
        raise ValueError('Development preflight inputs differ from the frozen panel')
    with tempfile.TemporaryDirectory() as temporary:
        base=Path(temporary)/'base.ipynb'
        build_cpu_repair(experiment,base,inputs_file=repair_inputs_file)
        notebook=json.loads(base.read_text(encoding='utf-8'))
    notebook['cells'][0]['source']='''# CPU grading checks for ten unused development tasks

1. Keep **Accelerator None** and **Internet Off**. All pinned inputs are attached.
2. Choose **Run All**. The notebook verifies the embedded toolkit and frozen
   candidates, installs the pinned tools, runs the current Linux checks and
   prepares fresh official empty/reference grading controls for ten new tasks.
3. Download **both** `gemma-development-cpu-*.zip` and the matching
   `.manifest.json` printed at the end. Put both in the project folder.
4. End the CPU session after downloading both files.

All settings are filled. This CPU notebook has no expiring GPU quota receipt.
Allow up to two hours, including setup and idle time, with two minutes reserved
for export. Each task has fourteen minutes for preparation, probes and its
control pair. The official grading timeout remains 300 seconds.

Failed or blocked tasks remain visible while later tasks continue. Interruption
exports partial work. Existing output directories are preserved on reruns.
The export includes ten current control rows and a twenty-row development-panel
report. Earlier tasks remain historical, and Requests 6757 stays blocked with
its recorded snapshot checked again. Current controls require new evidence.

A and A31 stay frozen. This stage runs no model generations or saved-patch
regrades. A GPU comparison requires its own approved compute allowance.
'''
    for cell in notebook['cells'][1:]:
        cell['source']=cell['source'].replace('/kaggle/working/gemma-cpu-repair-v3-prepared',
            '/kaggle/working/gemma-development-cpu-prepared').replace('CPU_REPAIR_OUTPUT','DEVELOPMENT_CPU_OUTPUT').replace(
            "'gemma-cpu-repair-'","'gemma-development-cpu-'")
    notebook['cells'][-1]['source']='''from gemma_agent.cpu_validation import run_cpu_validation
PREFLIGHT_INPUTS = json.loads((ROOT / 'toolkit/docs/development_preflight_inputs.json').read_text())
result = run_cpu_validation(ROOT, DATA_DIR, WHEELHOUSE, DEVELOPMENT_CPU_OUTPUT,
    started_monotonic=SESSION_STARTED, panel=FROZEN_PANEL, dataset_sha256=DATASET_SHA256,
    install_script=PINNED_INSTALL, wheelhouse_hashes=WHEELHOUSE_HASHES,
    repair_inputs=REPAIR_INPUTS, supplemental_roots=SUPPLEMENTAL_ROOTS,
    control_task_ids=PREFLIGHT_INPUTS['control_task_ids'], regrade_saved_patches=False,
    workflow_seconds=7200, export_dir=Path('/kaggle/working'))
print('CPU controls', result['status'], 'Healthy', result['grading_healthy'])
print('Download both files printed above, then end the CPU session.')
'''
    if repair_inputs_file:
        for cell in notebook['cells']:
            cell['source']=cell['source'].replace('/kaggle/working/gemma-development-cpu-prepared',
                '/kaggle/working/gemma-development-cpu-repair-prepared')
        notebook['cells'][0]['source']=notebook['cells'][0]['source'].replace(
            '# CPU grading checks for ten unused development tasks',
            '# Corrected CPU dependency preparation and ten fresh control pairs')
        notebook['cells'][0]['source']+='\nThe supplemental repair wheels and updated test-group preparation are pinned.\nAll ten control pairs run fresh under this preparation identity.\n'
    notebook['metadata']['gemma_campaign'].update(artifact_kind='prepared_development_cpu_preflight',
        task_ids=selected,expected_tasks=10,development_panel_tasks=20,
        conditional_saved_patch_regrades=0,model_execution=False,workflow_seconds=7200,
        frozen_candidate_identities=inputs['candidate_identities'])
    if repair_inputs_file:
        notebook['metadata']['gemma_campaign']['repair_inputs_file']=Path(repair_inputs_file).name
    serialized=(json.dumps(notebook,indent=2)+'\n').encode()
    if len(serialized)>=1_000_000:
        raise ValueError('Development CPU notebook exceeds Kaggle upload limit')
    for cell in json.loads(serialized)['cells']:
        if cell['cell_type']=='code':
            compile(cell['source'],'<final development CPU notebook>','exec')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_bytes(serialized)
    return {'artifact_kind':'prepared_development_cpu_preflight','executed':False,
        'source_bytes':len(serialized),'source_sha256':hashlib.sha256(serialized).hexdigest(),
        'bundle_sha256':notebook['metadata']['gemma_campaign']['bundle_sha256'],
        'output':str(output),'accelerator':'cpu','model_execution':False,
        'task_ids':selected,'workflow_seconds':7200,'saved_patch_regrades':0}
