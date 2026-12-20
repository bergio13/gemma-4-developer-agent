"""Read-only checks for a private CPU-only QuickSave round trip."""

import hashlib
import json


OFFICIAL_IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
WHEELHOUSE = 'metric/gemma-4-developer-agent-wheelhouse'
PINNED_WHEELHOUSE = WHEELHOUSE + '/31'


def _verify_import(source, remote_source, metadata, supplemental_sources, model_sources, machine_shape='None'):
    if len(source.encode('utf-8')) >= 1_000_000:
        raise ValueError('Notebook exceeds Kaggle upload limit')
    local = json.loads(source)
    remote = json.loads(remote_source)
    if local != remote:
        raise ValueError('Uploaded source differs from local notebook')
    gpu_enabled = machine_shape != 'None'
    if not metadata.is_private or metadata.enable_gpu != gpu_enabled or metadata.enable_tpu or metadata.enable_internet:
        raise ValueError('Notebook privacy, GPU, TPU or Internet settings differ')
    if metadata.machine_shape != machine_shape or metadata.docker_image != OFFICIAL_IMAGE:
        raise ValueError('Expected machine shape or official Python image differs')
    if set(metadata.competition_data_sources or []) != {'gemma-4-developer-agent'}:
        raise ValueError('Competition attachment differs')
    expected = {WHEELHOUSE:31, **{s['ref']:s['version'] for s in supplemental_sources}}
    returned = set()
    for value in metadata.dataset_data_sources or []:
        parts = value.split('/')
        ref = '/'.join(parts[:2])
        if len(parts) not in (2,3) or ref not in expected or (len(parts)==3 and parts[2] != str(expected[ref])):
            raise ValueError('Pinned dataset attachment differs')
        returned.add(ref)
    if returned != set(expected):
        raise ValueError('Wheelhouse attachment differs')
    if set(metadata.model_data_sources or []) != set(model_sources):
        raise ValueError('Pinned model attachment differs')
    return {'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
            'remote_source_sha256': hashlib.sha256(remote_source.encode()).hexdigest(),
            'canonical_notebook_sha256': hashlib.sha256(json.dumps(local, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
            'source_verified': True, 'verification': 'complete parsed notebook equality; Kaggle reformats JSON',
            'byte_identical': source == remote_source,
            'private': True, 'gpu_enabled': gpu_enabled, 'tpu_enabled': False, 'internet_enabled': False,
            'model_execution': None if gpu_enabled else False,
            'diagnostic_execution': 'background_run_requested' if gpu_enabled else 'pending_manual_execution'}


def verify_cpu_import(source, remote_source, metadata, supplemental_sources=()):
    return _verify_import(source,remote_source,metadata,supplemental_sources,())


def verify_gpu_import(source, remote_source, metadata, supplemental_sources=(),model_sources=None,*,machine_shape='None'):
    model = 'google/gemma-4/Other/gemma-4-12b-it-qat-w4a16-ct/2'
    return _verify_import(source,remote_source,metadata,supplemental_sources,
        (model,) if model_sources is None else model_sources,machine_shape)
