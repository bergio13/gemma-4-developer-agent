"""User-approved CPU replay scope with one explicitly retained benchmark blocker."""

import json
from pathlib import Path

from .environment_profiles import canonical_digest
from .evidence import require_strict_evidence


def load_regrade_policy(path):
    policy=json.loads(Path(path).read_text(encoding='utf-8'))
    identity=canonical_digest({k:v for k,v in policy.items() if k!='identity'})
    frozen=Path(__file__).resolve().parents[2]/'docs'
    panel=json.loads((frozen/'cpu_validation_inputs.json').read_text(encoding='utf-8'))
    replays=json.loads((frozen/'cpu_repair_inputs.json').read_text(encoding='utf-8'))['replays']
    evidence=json.loads((frozen/'certificate_capture_inputs.json').read_text(encoding='utf-8'))
    if (policy.get('identity')!=identity or policy.get('scope')!='cpu_controls_and_saved_patch_regrading'
            or policy.get('user_approved') is not True or policy.get('blocked_tasks')!=['requests_6757']
            or policy.get('task_ids')!=panel['panel']['initial']
            or policy.get('dataset_sha256')!=panel['dataset_sha256']
            or policy.get('official_verifier_sha256')!=evidence['completed_diagnostic']['official_verifier_sha256']
            or policy.get('blocked_evidence',{}).get('snapshot_identities')!=evidence['snapshot_identities']
            or policy.get('gpu_execution_authorized') is not False
            or policy.get('strict_ten_task_gate_satisfied') is not False
            or policy.get('saved_patch_ids')!=sorted(r['id'] for r in replays)
            or policy.get('saved_patch_identities')!={r['id']:canonical_digest(r) for r in replays}):
        raise ValueError('CPU regrade policy differs from the approved nine-task scope')
    require_strict_evidence(policy)
    return policy


def verify_known_blocker(data_dir,policy):
    from .config import file_digest
    from swegemma.deduplication import resolve_task_snapshot_paths
    from swegemma.models import load_tasks

    data_dir=Path(data_dir)
    if file_digest(data_dir/'tasks.jsonl')!=policy['dataset_sha256']:
        raise ValueError('Known-blocker dataset differs from the approved policy')
    task=next(t for t in load_tasks(data_dir/'tasks.jsonl') if t.instance_id=='requests_6757')
    paths=resolve_task_snapshot_paths(data_dir/'snapshots',task.instance_id,task.repo)
    identity=[file_digest(p) if p else None for p in paths]
    evidence=policy['blocked_evidence']
    if (identity!=evidence['snapshot_identities'] or task.repo!=evidence['repo']
            or task.base_commit!=evidence['base_commit']):
        raise ValueError('Known-blocker snapshot changed. Review the policy before continuing')


def require_regrade_scope(health,policy,saved=None):
    """Require nine fresh strict pairs and retain the tenth task as blocked."""
    require_strict_evidence(health)
    rows=health.get('tasks',[])
    if not isinstance(rows,list) or any(not isinstance(r,dict) for r in rows):
        raise ValueError('Malformed CPU control rows')
    if (health.get('expected_tasks')!=10 or len(rows)!=10
            or len({r.get('task_id') for r in rows})!=10
            or {r.get('task_id') for r in rows}!=set(policy['task_ids'])
            or health.get('grading_healthy') is not False
            or health.get('regrade_policy_identity')!=policy['identity']
            or health.get('fixtures',{}).get('passed') is not True
            or health.get('fixtures',{}).get('skipped')!=0):
        raise ValueError('CPU replay requires complete nine-task controls under the approved policy')
    for row in rows:
        if row['task_id']=='requests_6757':
            if row.get('status')!='blocked' or row.get('known_blocker_policy_identity')!=policy['identity']:
                raise ValueError('Requests 6757 must retain its documented blocked status')
            continue
        empty,reference=row.get('empty') or {},row.get('reference') or {}
        if (row.get('status')!='healthy' or row.get('healthy') is not True
                or row.get('environment_status')!='complete' or not row.get('environment_profile_identity')
                or empty.get('resolved') is not False or type(empty.get('test_exit_code')) is not int
                or empty['test_exit_code']<=0 or reference.get('resolved') is not True
                or type(reference.get('test_exit_code')) is not int or reference['test_exit_code']!=0
                or any(r.get('preparation_complete') is not True
                       or r.get('instance_id')!=row['task_id']
                       or r.get('official_verifier_sha256')!=policy['official_verifier_sha256']
                       for r in (empty,reference))):
            raise ValueError('Every other task requires a fresh healthy strict pair before CPU replay')
    if saved and (saved.get('id') not in policy['saved_patch_ids'] or saved.get('task_id') in policy['blocked_tasks']
            or canonical_digest(saved)!=policy['saved_patch_identities'].get(saved.get('id'))):
        raise ValueError('Saved patch is outside the approved CPU replay scope')
