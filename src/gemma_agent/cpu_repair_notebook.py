"""Prepare the manual Kaggle CPU repair stage with pinned public wheel inputs."""

import ast
import base64
import hashlib
import io
import json
import lzma
from pathlib import Path
import tempfile
import zipfile

from .diagnostic_notebook import build_diagnostic
from .notebook import bundle_bootstrap, pack_bundle


def find_supplemental_roots(input_root, repair_inputs):
    root = Path(input_root)
    found = {}
    for source in repair_inputs['public_sources'] + repair_inputs.get('private_sources', []):
        owner, slug = source['ref'].split('/')
        candidates = (root/'datasets'/owner/slug, root/slug)
        matches = [path for path in candidates if all((path/name).is_file()
            and (path/name).stat().st_size == record['size'] for name,record in source['files'].items())]
        if len(matches) != 1:
            raise ValueError(f'Attach pinned wheel dataset {source["ref"]}, version {source["version"]}')
        found[source['label']] = str(matches[0])
    return found


def build_cpu_repair(experiment, output, *, inputs_file=None, extra_files=None):
    output = Path(output)
    if output.exists():
        raise ValueError('CPU repair notebook output is immutable')
    with tempfile.TemporaryDirectory() as temporary:
        intermediate = Path(temporary)/'base.ipynb'
        build_diagnostic(experiment, intermediate, enforce_upload_limit=False)
        notebook = json.loads(intermediate.read_text(encoding='utf-8'))
    notebook['cells'][0]['source'] = '''# CPU repair of the frozen ten-task evaluation panel

1. Keep **Accelerator None** and **Internet Off**. The competition, organizer
   wheelhouse v31, supplemental datasets v1 and private locked-wheel input are attached.
2. Run all cells. Every dependency choice is recorded in a snapshot profile.
   The report compares all ten tasks against the verified November 7 baseline.
3. Download both `gemma-cpu-repair-*.zip` and its matching `.manifest.json`, place
   them in the project folder, and end the CPU session.

The workflow allows two hours from the first code cell, with two minutes reserved
for export. Each task has fourteen minutes for profile preparation and controls.
Failed or unresolved profiles remain visible in the report. All ten healthy
controls and current Linux fixtures are required before the eight historical
A/B patches can be regraded during the remaining time.

Pinned test-runner startup, assertion rewriting and JUnit probes run before controls.
An incompatible pinned runner receives a blocked record for organizer review.
These are local calibration results with recorded environment identities.
Competition packaging uses the supported agent configuration, prompts and skills.
Existing result directories are immutable. Download the export before restarting.
'''
    bootstrap = notebook['cells'][1]
    tree = ast.parse(bootstrap['source'])
    original_bundle = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                           and any(isinstance(t,ast.Name) and t.id=='BUNDLE' for t in n.targets))
    with zipfile.ZipFile(io.BytesIO(lzma.decompress(base64.b64decode(original_bundle)))) as archive:
        files = {name:archive.read(name) for name in archive.namelist() if name!='bundle.manifest.json'}
    if extra_files:
        if files.keys() & extra_files.keys():
            raise ValueError('Extra files conflict with the embedded toolkit')
        files.update(extra_files)
    project = Path(__file__).resolve().parents[2]
    inputs_path=Path(inputs_file).resolve() if inputs_file else project/'docs/cpu_repair_inputs.json'
    if inputs_path.parent!=project/'docs':
        raise ValueError('Repair inputs must be included in the bundled docs directory')
    inputs = json.loads(inputs_path.read_text(encoding='utf-8'))
    for source in inputs.get('bundled_sources', []):
        for filename, expected in source['files'].items():
            choices = (project/'notebooks/resources/cpu-repair'/filename, project/'resources/cpu-repair'/filename)
            path = next((p for p in choices if p.is_file()),None)
            if path is None:
                raise ValueError('Repository-declared upstream wheel is missing')
            content = path.read_bytes()
            if len(content)!=expected['size'] or hashlib.sha256(content).hexdigest()!=expected['sha256']:
                raise ValueError('Bundled wheel identity differs')
            files['toolkit/resources/cpu-repair/'+filename] = content
    payload = pack_bundle(files, 'prepared_cpu_repair')
    bootstrap['source'] = bundle_bootstrap(payload, '/kaggle/working/gemma-cpu-repair-v3-prepared',
                                           'CPU repair bundle verified')
    settings = notebook['cells'][2]
    settings['source'] = settings['source'].replace('CPU_VALIDATION_OUTPUT', 'CPU_REPAIR_OUTPUT').replace(
        "'gemma-cpu-validation-'", "'gemma-cpu-repair-'")
    settings['source'] += '''
from gemma_agent.cpu_repair_notebook import find_supplemental_roots
REPAIR_INPUTS = json.loads((ROOT / 'toolkit/docs/cpu_repair_inputs.json').read_text())
SUPPLEMENTAL_ROOTS = find_supplemental_roots('/kaggle/input', REPAIR_INPUTS)
for source in REPAIR_INPUTS.get('bundled_sources', []):
    SUPPLEMENTAL_ROOTS[source['label']] = str(ROOT / 'toolkit/resources/cpu-repair')
print('Pinned supplemental wheel inputs:', SUPPLEMENTAL_ROOTS)
'''
    settings['source']=settings['source'].replace('toolkit/docs/cpu_repair_inputs.json',
        'toolkit/docs/'+inputs_path.name)
    notebook['cells'][-1]['source'] = '''from gemma_agent.cpu_validation import run_cpu_validation
result = run_cpu_validation(ROOT, DATA_DIR, WHEELHOUSE, CPU_REPAIR_OUTPUT,
    started_monotonic=SESSION_STARTED, panel=FROZEN_PANEL, dataset_sha256=DATASET_SHA256,
    install_script=PINNED_INSTALL, wheelhouse_hashes=WHEELHOUSE_HASHES,
    repair_inputs=REPAIR_INPUTS, supplemental_roots=SUPPLEMENTAL_ROOTS,
    export_dir=Path('/kaggle/working'))
print('Controls:', result['status'], 'Healthy:', result['grading_healthy'])
print('Historical patch regrades:', result.get('regrade_status'))
'''
    notebook['metadata']['gemma_campaign'].update(artifact_kind='prepared_cpu_repair',
        environment_mode='local_profile', conditional_saved_patch_regrades=8,
        bundle_sha256=hashlib.sha256(payload).hexdigest())
    serialized = json.dumps(notebook, indent=2)+'\n'
    if len(serialized.encode()) >= 1_000_000:
        raise ValueError('CPU repair notebook exceeds the Kaggle source limit')
    for cell in json.loads(serialized)['cells']:
        if cell['cell_type']=='code':
            compile(cell['source'],'<final CPU repair notebook>','exec')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(serialized.encode())
    return {'artifact_kind':'prepared_cpu_repair','executed':False,'model_execution':False,
        'source_bytes':len(serialized.encode()),'source_sha256':hashlib.sha256(serialized.encode()).hexdigest(),
        'output':str(output),'expected_tasks':10,'conditional_saved_patch_regrades':8}
