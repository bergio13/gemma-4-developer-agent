"""Standard-library restoration and honest accounting for a separate allowance."""

import base64
import hashlib
import io
import json
import lzma
import math
from pathlib import Path, PurePosixPath
import stat
import time
import zipfile


OMITTED_EXPORTS = {f'runs/{stage}{suffix}' for stage in ('screen-ab', 'screen-cd')
                   for suffix in ('.zip', '.manifest.json')}


def find_competition_data(input_root):
    """Accept Kaggle's current and legacy competition mount layouts."""
    root = Path(input_root)
    candidates = [root / 'competitions/gemma-4-developer-agent', root / 'gemma-4-developer-agent']
    found = [p for p in candidates if (p / 'tasks.jsonl').is_file() and (p / 'snapshots').is_dir()]
    if not found:
        raise FileNotFoundError('Competition data is not mounted: attach gemma-4-developer-agent '
                                'using Add Input, then restart the session. Checked: '
                                + ', '.join(map(str, candidates)))
    hashes = {hashlib.sha256((p / 'tasks.jsonl').read_bytes()).hexdigest() for p in found}
    if len(hashes) != 1:
        raise ValueError('The two competition input mounts have different task datasets')
    return found[0]


def find_wheelhouse(input_root, inventory):
    """Find the pinned wheelhouse under Kaggle's two mount layouts."""
    root = Path(input_root)
    candidates = [root / 'datasets/metric/gemma-4-developer-agent-wheelhouse',
                  root / 'gemma-4-developer-agent-wheelhouse']
    files = inventory.get('files', [])
    if not files:
        raise ValueError('Wheelhouse inventory is empty')
    for path in candidates:
        if all((path / item['name']).is_file()
               and (path / item['name']).stat().st_size == int(item['total_bytes']) for item in files):
            return path
    raise FileNotFoundError('Pinned wheelhouse v31 is not mounted or differs from the recorded inventory. '
                            'Attach it using Add Input and restart the session. Checked: '
                            + ', '.join(map(str, candidates)))


def retry_quota_snapshot(quota, checked_at, scope):
    """Carry account-quota usage forward when refreshing the same retry scope."""
    gpu = quota['gpu_quota']
    def seconds(value):
        if not isinstance(value, str) or not value.endswith('s'):
            raise ValueError('Invalid Kaggle quota duration')
        result = float(value[:-1])
        if not math.isfinite(result) or result < 0:
            raise ValueError('Invalid Kaggle quota duration')
        return result
    used = seconds(gpu['time_used'])
    total = seconds(gpu['total_time_allowed'])
    reserved = seconds(gpu.get('time_reserved', '0s'))
    if (quota.get('quota_refresh_time') != scope['quota_refresh_time']
            or used < scope['account_used_seconds_at_scope_start']):
        raise ValueError('Account quota reset or decreased; reconcile retry spending before refreshing')
    remaining = (total - used - reserved) / 3600
    if remaining <= 0:
        raise ValueError('No remaining Kaggle GPU quota')
    return {'artifact_kind': 'confirmed_account_quota_snapshot', 'source': 'Kaggle MCP get_accelerator_quota',
            'checked_at_epoch': checked_at, 'remaining_charged_hours': remaining,
            'quota_multiplier': 2, 'scope_id': scope['scope_id'],
            'scope_carryover_charged_hours': (used - scope['account_used_seconds_at_scope_start']) / 3600,
            'prior_initial_attempt_account_delta_hours': scope['prior_initial_attempt_account_delta_hours'],
            'scope_baseline_account_used_seconds': scope['account_used_seconds_at_scope_start'],
            'raw': quota}


def write_record(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def pack_evidence(archive_path):
    """Keep canonical evidence; omit only the four duplicate derived exports."""
    archive_path = Path(archive_path)
    original = json.loads(archive_path.with_suffix('.manifest.json').read_text(encoding='utf-8'))
    data = archive_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != original['archive_sha256']:
        raise ValueError('Historical archive hash mismatch')
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(buffer, 'w') as packed:
        if len(source.namelist()) != len(set(source.namelist())) or set(source.namelist()) != set(original['files']):
            raise ValueError('Historical archive inventory mismatch')
        if not OMITTED_EXPORTS <= set(source.namelist()):
            raise ValueError('Expected historical batch exports are missing')
        for name, checksum in sorted(original['files'].items()):
            content = source.read(name)
            if hashlib.sha256(content).hexdigest() != checksum:
                raise ValueError(f'Historical member hash mismatch: {name}')
            if name not in OMITTED_EXPORTS:
                info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                packed.writestr(info, content)
    transport = buffer.getvalue()
    manifest = {'artifact_kind': 'verified_resume_subset', 'source_manifest': original,
                'omitted_derived_exports': sorted(OMITTED_EXPORTS),
                'files': {n: h for n, h in original['files'].items() if n not in OMITTED_EXPORTS},
                'transport_sha256': hashlib.sha256(transport).hexdigest()}
    return base64.b64encode(lzma.compress(transport)).decode('ascii'), manifest


def restore_evidence(payload, manifest, destination):
    decoder = lzma.LZMADecompressor()
    data = decoder.decompress(base64.b64decode(payload, validate=True), max_length=100 * 1024 * 1024 + 1)
    if not decoder.eof or len(data) > 100 * 1024 * 1024 or decoder.unused_data:
        raise ValueError('Resume bundle exceeds bounds or has trailing data')
    if hashlib.sha256(data).hexdigest() != manifest['transport_sha256']:
        raise ValueError('Resume transport hash mismatch')
    destination = Path(destination)
    pending = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(manifest['files']):
            raise ValueError('Resume inventory differs from manifest')
        if sum(item.file_size for item in archive.infolist()) > 100 * 1024 * 1024:
            raise ValueError('Expanded resume bundle exceeds bounds')
        for name, checksum in manifest['files'].items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or '..' in relative.parts or ':' in name or '\\' in name:
                raise ValueError('Unsafe resume path')
            if stat.S_ISLNK(archive.getinfo(name).external_attr >> 16):
                raise ValueError('Resume symlinks are forbidden')
            content = archive.read(name)
            if hashlib.sha256(content).hexdigest() != checksum:
                raise ValueError(f'Resume member hash mismatch: {name}')
            target = destination.joinpath(*relative.parts)
            if any(p.is_symlink() for p in (target, *target.parents)):
                raise ValueError('Resume target contains a symlink')
            if target.exists():
                if target.read_bytes() != content:
                    raise ValueError(f'Existing evidence differs: {name}')
            else:
                pending.append((target, content))
        for target, content in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    return len(names)


def open_ledger(path, started_at, quota_snapshot, allocation=4, multiplier=2, startup_allowance=300,
                snapshot_anchored=False, carryover_hours=0):
    """An existing start survives kernel restarts; old campaign spending stays unknown."""
    path = Path(path)
    if (any(type(v) not in (int, float) or not math.isfinite(v)
            for v in (started_at, allocation, multiplier, startup_allowance))
            or allocation <= 0 or multiplier <= 0 or startup_allowance < 0):
        raise ValueError('Continuation timing and budget must be finite and positive')
    scope_id = quota_snapshot.get('scope_id', 'initial-panel-continuation')
    carryover = quota_snapshot.get('scope_carryover_charged_hours', 0) if snapshot_anchored else carryover_hours
    if (type(carryover) not in (int, float) or not math.isfinite(carryover) or carryover < 0):
        raise ValueError('Continuation carryover must be finite and nonnegative')
    if snapshot_anchored:
        anchor = quota_snapshot.get('checked_at_epoch')
        if type(anchor) not in (int, float) or not math.isfinite(anchor) or anchor > started_at:
            raise ValueError('A confirmed quota snapshot must predate GPU-session work')
        started_at = anchor
        startup_allowance = 0
    if path.exists():
        ledger = json.loads(path.read_text(encoding='utf-8'))
        if (ledger.get('artifact_kind') != 'continuation_budget_ledger'
                or ledger.get('campaign_allocation_hours') != allocation
                or ledger.get('quota_multiplier') != multiplier
                or ledger.get('ledger_id') != scope_id):
            raise ValueError('Existing continuation ledger has a different budget')
        return ledger
    ledger = {'artifact_kind': 'continuation_budget_ledger', 'ledger_id': scope_id,
              'stage': 'initial', 'campaign_allocation_hours': allocation,
              'working_allocation_hours': round(allocation * .8, 12), 'quota_multiplier': multiplier,
              'started_at_epoch': started_at, 'startup_allowance_seconds': startup_allowance,
              'cost_basis': ('Conservative wall time since confirmed account snapshot; includes GPU-off time'
                             if snapshot_anchored else 'Conservative host wall time plus startup allowance; not final account billing'),
              'carryover_charged_hours': carryover,
              'historical_campaign_charged_hours': None, 'historical_reported_checkpoint_hours': 2.231463023397222,
              'confirmed_account_quota_snapshot': quota_snapshot,
              'prior_initial_attempt_account_delta_hours': quota_snapshot.get('prior_initial_attempt_account_delta_hours'),
              'confirmed_account_quota_change_hours': None, 'status': 'prepared'}
    write_record(path, ledger)
    return ledger


def ledger_cost(ledger, now=None):
    elapsed = (time.time() if now is None else now) - ledger['started_at_epoch']
    if elapsed < 0:
        raise ValueError('Clock precedes continuation start')
    return ledger.get('carryover_charged_hours', 0) + (elapsed + ledger['startup_allowance_seconds']) * ledger['quota_multiplier'] / 3600


def retry_preflight(ledger, quota_snapshot, projected_hours, now=None):
    """Check the retry allowance before installing packages or starting a model."""
    now = time.time() if now is None else now
    age = now - quota_snapshot['checked_at_epoch']
    if age < 0 or age >= 3600:
        raise ValueError('Quota snapshot is stale: stop the GPU and request a refresh')
    spent = ledger_cost(ledger, now)
    account_remaining = quota_snapshot['remaining_charged_hours'] - age * ledger['quota_multiplier'] / 3600
    allowance = min(ledger['working_allocation_hours'] - spent, account_remaining * .8)
    if not math.isfinite(projected_hours) or projected_hours <= 0 or projected_hours >= allowance:
        raise ValueError('Retry does not fit the reserved budget: stop the GPU and request a quota refresh')
    return {'projected_charged_hours': projected_hours, 'estimated_scope_spent_hours': spent,
            'allowance_charged_hours': allowance, 'quota_age_seconds': age}


def controls_match(record, input_identity):
    return record.get('status') == 'complete' and record.get('input_identity') == input_identity


def checkpoint_ledger(path, ledger, status):
    ledger.update(status=status, checkpoint_at_epoch=time.time(),
                  estimated_charged_hours_to_checkpoint=ledger_cost(ledger))
    write_record(path, ledger)
    return ledger
