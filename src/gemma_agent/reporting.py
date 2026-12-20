"""Strict result parsing, inclusive denominators and matched comparisons."""

from collections import Counter
import json
import math
from pathlib import Path
import statistics

from .traces import diagnostics, finite
from .evidence import require_strict_evidence


def expected_agent_budget_stop(row):
    """Recognize official call/turn limits while retaining other reported failures."""
    if row.get('grading_error') or row.get('setup_failure'):
        return None
    error = row.get('agent_error') or row.get('error') or row.get('error_message')
    if not isinstance(error,str):
        return None
    for key in ('error','error_message','unattributed_error'):
        if row.get(key) and row[key]!=error:
            return None
    text=error.strip().lower()
    for prefix,reason in (('agent exceeded tool call budget','tool_calls'),
                          ('agent exceeded turns budget','turns')):
        if text.startswith(prefix):
            return reason
    return None


def normalize_result(raw, task_id):
    if hasattr(raw, "model_dump"):
        from .official import result_dict
        raw = result_dict(raw)
    if not isinstance(raw, dict):
        raise ValueError("Official task result must be an object")
    require_strict_evidence(raw)
    resolved = raw.get("resolved")
    duration = raw.get("duration_seconds")
    patch = raw.get("agent_patch", "")
    patch_known = 'agent_patch' in raw
    if type(resolved) is not bool:
        raise ValueError("resolved must be a boolean")
    fixture_resolution = resolved if raw.get('artifact_kind') == 'test_fixture' else None
    if fixture_resolution is not None:
        resolved = False
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
        raise ValueError("duration_seconds must be finite and nonnegative")
    if patch is None:
        patch = ""
    if not isinstance(patch, str):
        raise ValueError("agent_patch must be a string")
    agent_error = raw.get('agent_error')
    grading_error = raw.get('grading_error')
    official_error = raw.get('error', raw.get('error_message'))
    error = official_error or agent_error or grading_error or ""
    if not isinstance(error, str):
        error = json.dumps(error, default=str)
    text = ' '.join(str(e) for e in (error, agent_error, grading_error) if e).lower()
    timeout = bool(raw.get("timed_out", False)) or any(t in text for t in ("timeout", "timed out", "time limit"))
    setup = any(t in text for t in ("setup", "snapshot", "wheel", "container", "bootstrap", "environment"))
    status = "solved" if resolved else ("timeout" if timeout else (
        "setup_failure" if setup else ("runtime_error" if error else ("empty_patch" if not patch.strip() else "unresolved"))))
    budget_stop=expected_agent_budget_stop(raw)
    if status=='runtime_error' and budget_stop:
        status='budget_exhausted'
    trace = diagnostics(raw.get('trace'), complete=raw.get('trace_complete') is True)
    if trace['explicit_submission'] is False and patch.strip():
        trace['fallback_extraction'] = True
    agent_timeout = (any(t in str(agent_error).lower() for t in ('timeout', 'timed out', 'time limit'))
                     if 'agent_error' in raw else (False if resolved else None))
    grading_timeout = (any(t in str(grading_error).lower() for t in ('timeout', 'timed out', 'time limit'))
                       if 'grading_error' in raw else None)
    return {"instance_id": task_id, "resolved": resolved, "duration_seconds": float(duration),
            "status": status, "empty_patch": not bool(patch.strip()) if patch_known else None, "timeout": timeout,
            'agent_timeout': agent_timeout, 'grading_timeout': grading_timeout,
            "setup_failure": setup, "error": error[:4000], "tool_calls": raw.get("tool_calls"),
            "tool_errors": raw.get("tool_errors"), "patch_chars": len(patch) if patch_known else None,
            "test_exit_code": raw.get("test_exit_code"), 'grading_exit_code': raw.get('test_exit_code'),
            'agent_error': agent_error, 'grading_error': grading_error,
            'agent_budget_exhaustion':budget_stop,
            'unattributed_error': official_error if official_error not in (agent_error, grading_error) else None,
            'eligible_patch_chars': len(patch) if patch_known else None, 'trace_diagnostics': trace,
            'phase_timings': raw.get('phase_timings'),
            'artifact_kind': raw.get('artifact_kind', 'unknown'), 'fixture_reported_resolution': fixture_resolution,
            **{key:raw[key] for key in ('scope_policy_identity','environment_bundle_identity',
                'environment_profile_identity','preparation_identity','model','model_input_identity') if key in raw}}


def blocked_tasks(metadata):
    blocked = metadata.get('blocked_tasks',{})
    if blocked:
        if (metadata.get('artifact_kind') not in ('partial_scope_actual_run','test_fixture')
                or not metadata.get('scope_policy_identity') or not metadata.get('environment_bundle_identity')
                or set(blocked)!={'requests_6757'} or not set(blocked).issubset(metadata['task_ids'])):
            raise ValueError('Invalid partial-panel blocked task policy')
    return blocked


def not_scheduled_tasks(metadata):
    values=metadata.get('not_scheduled_task_ids',[])
    if not isinstance(values,list) or len(values)!=len(set(values)):
        raise ValueError('Unscheduled tasks must be distinct')
    blocked=blocked_tasks(metadata)
    expected=set(metadata['task_ids'])
    if not set(values)<=expected or set(values)&set(blocked):
        raise ValueError('Unscheduled and blocked tasks overlap or are unknown')
    active=metadata.get('active_task_ids')
    if active is not None and (not isinstance(active,list) or len(active)!=len(set(active))
            or set(active)!=expected-set(blocked)-set(values)):
        raise ValueError('Scheduled, unscheduled and blocked tasks must partition the panel')
    if values and (metadata.get('artifact_kind') not in ('partial_scope_actual_run','test_fixture')
            or not metadata.get('scope_policy_identity') or not metadata.get('environment_bundle_identity')):
        raise ValueError('Unscheduled tasks require an identified partial experiment')
    return values


def read_run(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    require_strict_evidence(metadata)
    expected = metadata.get("task_ids")
    if not isinstance(expected, list) or not expected or len(set(expected)) != len(expected):
        raise ValueError("Run manifest must contain distinct expected task IDs")
    blocked = blocked_tasks(metadata)
    unscheduled=not_scheduled_tasks(metadata)
    records, malformed = {}, []
    path = directory / "results.jsonl"
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines() if path.exists() else [], 1):
        try:
            row = json.loads(line)
            require_strict_evidence(row)
            if not isinstance(row, dict) or row.get("instance_id") not in expected:
                raise ValueError("Unexpected or missing task ID")
            task_id = row["instance_id"]
            if task_id in blocked or task_id in unscheduled:
                raise ValueError('Only scheduled tasks can carry generation results')
            if row.get('artifact_kind')=='partial_scope_actual_run' or blocked:
                if (not blocked or row.get('scope_policy_identity')!=metadata.get('scope_policy_identity')
                        or row.get('environment_bundle_identity')!=metadata.get('environment_bundle_identity')):
                    raise ValueError('Partial-panel result identity differs from the run manifest')
            if task_id in records:
                raise ValueError("Duplicate task result")
            if metadata.get('comparison_kind')=='model_size' and any(
                    row.get(key)!=metadata.get(key) for key in ('model','model_input_identity')):
                raise ValueError('Task result belongs to another model input')
            if type(row.get("resolved")) is not bool or row.get("status") not in {
                "solved", "timeout", "setup_failure", "runtime_error", "budget_exhausted", "empty_patch", "unresolved", "malformed_result"}:
                raise ValueError("Malformed result fields")
            duration = row.get("duration_seconds")
            if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
                raise ValueError("Invalid duration")
            if row["resolved"] != (row["status"] == "solved"):
                raise ValueError("Contradictory solved status")
            budget_stop=expected_agent_budget_stop(row)
            if row['status']=='runtime_error' and budget_stop:
                row.update(original_status='runtime_error',status='budget_exhausted',
                    agent_budget_exhaustion=budget_stop)
            records[task_id] = row
        except (ValueError, TypeError) as error:
            malformed.append({"line": number, "error": str(error)})
    return metadata, records, malformed


def report(directory):
    metadata, records, malformed = read_run(directory)
    statuses = Counter(r["status"] for r in records.values())
    blocked = blocked_tasks(metadata)
    unscheduled=not_scheduled_tasks(metadata)
    if blocked:
        statuses['blocked'] = len(blocked)
    if unscheduled:
        statuses['not_scheduled']=len(unscheduled)
    durations = [r["duration_seconds"] for r in records.values()]
    missing = sorted(set(metadata["task_ids"]) - records.keys() - blocked.keys()-set(unscheduled))
    total = len(metadata["task_ids"])
    active = total-len(blocked)-len(unscheduled)
    from .challengers import SCOPES as CHALLENGER_SCOPES
    solve_rate_denominator=active if unscheduled or metadata.get('comparison_kind') in CHALLENGER_SCOPES else total
    verified = sum(r["resolved"] for r in records.values())
    known_tool_errors = [r["tool_errors"] for r in records.values() if type(r.get("tool_errors")) is int]
    trace_metrics, warnings = {}, []
    for key in ('explicit_submission', 'fallback_extraction', 'failed_replacements',
                'repeated_searches_reads', 'status_checks', 'helper_invocations', 'repair_skill_loads',
                'recovery_edit_attempts','recovery_edit_successes','reasoning_tokens'):
        known = [r.get('trace_diagnostics', {}).get(key) for r in records.values()]
        values = [v for v in known if type(v) in (bool, int, float)]
        trace_metrics[key] = {'total': sum(values) if values else None, 'unknown_tasks': len(records)-len(values)}
    for task, row in records.items():
        warnings.extend(f'{task}: {w}' for w in row.get('trace_diagnostics', {}).get('parsing_warnings', []))
    phases = [r.get('phase_timings') or {} for r in records.values()]
    inference = [p.get('competition_task_seconds') for p in phases]
    measured_phases = len(inference) == active and all(finite(t) for t in inference)
    competition_max = max(inference) if measured_phases and inference else (max(durations) if durations else None)
    wall = metadata.get('wall_seconds')
    multiplier = metadata.get('quota_multiplier')
    return {"tasks": total, "completed": len(records), "verified_solves": verified,
            'active_tasks':active,'blocked_tasks':blocked,'not_scheduled_task_ids':unscheduled,
            'active_solve_rate':verified/active if active else None,
            'task_rows':[records.get(task) or {'instance_id':task,'resolved':None,
                'status':'blocked' if task in blocked else ('not_scheduled' if task in unscheduled else 'pending'),
                'duration_seconds':None,
                'reason':blocked.get(task)} for task in metadata['task_ids']],
            'model': metadata.get('model'),
            "solve_rate": verified/solve_rate_denominator if solve_rate_denominator else None,
            'solve_rate_denominator':solve_rate_denominator,
            "statuses": dict(statuses), "missing": missing,
            "malformed_lines": malformed, "empty_patches": sum(bool(r.get("empty_patch")) for r in records.values()),
            'empty_patch_unknown_tasks': sum(r.get('empty_patch') is None for r in records.values()),
            "timeouts": sum(bool(r.get("timeout")) for r in records.values()),
            "setup_failures": sum(bool(r.get("setup_failure")) for r in records.values()),
            'agent_budget_exhaustions':sum(bool(expected_agent_budget_stop(r)) for r in records.values()),
            "tool_errors": sum(known_tool_errors) if known_tool_errors else None,
            "tool_error_tasks_unknown": len(records) - len(known_tool_errors),
            "task_seconds": sum(durations), "mean_task_seconds": statistics.mean(durations) if durations else None,
            "max_task_seconds": max(durations) if durations else None,
            "startup_seconds": metadata.get("startup_seconds"),
            'quota_wall_seconds': wall, 'quota_multiplier': multiplier,
            'charged_gpu_hours': wall * multiplier / 3600 if finite(wall) and finite(multiplier) else None,
            'competition_max_task_seconds': competition_max,
            'competition_timing_basis': 'measured setup + inference' if measured_phases else 'total task time: conservative upper bound including grading',
            'trace_metrics': trace_metrics, 'parsing_warnings': warnings,
            'agent_error_tasks': sum(bool(r.get('agent_error')) for r in records.values()),
            'grading_error_tasks': sum(bool(r.get('grading_error')) for r in records.values()),
            'unattributed_error_tasks': sum(bool(r.get('unattributed_error')) for r in records.values()),
            "run_status": metadata.get("status"), "run_error": metadata.get("error"),
            "tool_error_note": "Counts use official result fields when provided; inspect official traces for complete tool failures."}


def compare(baseline_dir, candidate_dir, official_tasks=120, runtime_limit_seconds=12 * 3600,
            repeat=None, holdout=None, scope_policy=None):
    if official_tasks < 1 or runtime_limit_seconds <= 0:
        raise ValueError("Runtime projection requires a positive task count and time limit")
    base, left, malformed_left = read_run(baseline_dir)
    candidate, right, malformed_right = read_run(candidate_dir)
    model_comparison=False
    budget_pilot=False
    shelledit=False
    challengers=False
    if scope_policy is not None:
        from .a31_improvement import SHELLEDIT
        from .challengers import SCOPES as CHALLENGER_SCOPES
        from .experiments import candidate_budget
        from .gpu_scope import candidate_models, candidate_order, load_scope, model_inputs, validate_scope
        policy=validate_scope(scope_policy) if isinstance(scope_policy,dict) else load_scope(scope_policy)
        model_comparison=policy['scope']=='nine_task_model_comparison'
        budget_pilot=policy['scope']=='task_budget_pilot'
        shelledit=policy['scope']==SHELLEDIT
        challengers=policy['scope'] in CHALLENGER_SCOPES
        if not (model_comparison or budget_pilot or shelledit or challengers):
            raise ValueError('Unsupported explicit comparison policy')
        kind='model_size' if model_comparison else ('task_budget' if budget_pilot else SHELLEDIT)
        if challengers:
            kind = policy['scope']
            by_identity = {identity: name for name, identity in policy['candidate_identities'].items()}
            names = [by_identity.get(run.get('identity')) for run in (base, candidate)]
            if None in names or len(set(names)) != 2:
                raise ValueError('Challenger comparison requires two distinct frozen candidates')
        else:
            names = candidate_order(policy)
        for name,metadata in zip(names, (base, candidate)):
            if (metadata.get('identity')!=policy['candidate_identities'][name]
                    or metadata.get('model')!=candidate_models(policy)[name]
                    or metadata.get('model_input_reference')!=model_inputs(policy)[name]
                    or metadata.get('scope_policy_identity')!=policy['identity']
                    or metadata.get('comparison_kind')!=kind
                    or metadata.get('task_ids')!=policy['task_ids']
                    or not metadata.get('model_input_identity')):
                raise ValueError('Comparison manifest differs from the frozen policy')
            if (budget_pilot or shelledit or challengers) and (metadata.get('evaluation')!=candidate_budget(policy,name)
                    or metadata.get('comparison_seed')!=policy['seed']
                    or metadata.get('active_task_ids')!=policy['active_task_ids']
                    or metadata.get('dataset_sha256')!=policy['dataset_sha256']
                    or metadata.get('official_verifier_sha256')!=policy['official_verifier_sha256']
                    or metadata.get('agent_runner_sha256')!=policy['agent_runner_sha256']
                    or set(metadata.get('task_environment_profiles',{}))!=set(policy['active_task_ids'])):
                raise ValueError('Pilot comparison manifest differs from the frozen conditions')
        if model_comparison and base['model_input_identity']==candidate['model_input_identity']:
            raise ValueError('Distinct model inputs require distinct recorded identities')
    if set(base["task_ids"]) != set(candidate["task_ids"]):
        raise ValueError("Candidates must have identical planned task IDs")
    for key in ("evaluation", "dataset_sha256", "versions", "sandbox", 'comparison_seed'):
        if (budget_pilot or challengers) and key=='evaluation':
            continue
        if key == 'comparison_seed' and key not in base and key not in candidate:
            continue  # Historical files remain readable, but cannot qualify for promotion.
        if key not in base or base[key] != candidate.get(key):
            raise ValueError(f"Unmatched evaluation conditions: {key}")
    for key in ('scope_policy_identity','environment_bundle_identity','task_environment_profiles','blocked_tasks',
                'model_input_identity','active_task_ids','not_scheduled_task_ids'):
        if model_comparison and key=='model_input_identity':
            continue
        if key in base or key in candidate:
            if key not in base or base[key]!=candidate.get(key):
                raise ValueError(f'Unmatched environment or scope: {key}')
    if malformed_left or malformed_right:
        raise ValueError("Malformed result lines must be resolved before comparison")
    gained, regressed = [], []
    matched_only = budget_pilot or shelledit or challengers or base.get('panel') in ('a31_repair_screen', 'a31_repair_holdout')
    for task_id in sorted(base["task_ids"]):
        if matched_only and (task_id not in left or task_id not in right):
            continue
        before = left.get(task_id, {}).get("resolved", False)
        after = right.get(task_id, {}).get("resolved", False)
        if after and not before:
            gained.append(task_id)
        if before and not after:
            regressed.append(task_id)
    a, b = report(baseline_dir), report(candidate_dir)
    complete = (a["completed"] == a["active_tasks"] and b["completed"] == b["active_tasks"]
                and base.get("status") == "complete" and candidate.get("status") == "complete")
    # Conservative projection: measured slowest task includes setup, inference and verification.
    projection = (candidate['startup_seconds'] + official_tasks * b['competition_max_task_seconds']
                  if finite(candidate.get('startup_seconds')) and b['competition_max_task_seconds'] is not None else None)
    infrastructure = sum(bool(row.get('setup_failure') or row.get('status') in
                         ('setup_failure', 'runtime_error', 'malformed_result')
                         or (matched_only and not budget_pilot and (
                             row.get('grading_timeout') or row.get('grading_error')
                             or row.get('unattributed_error') and not expected_agent_budget_stop(row))))
                         for row in [*left.values(), *right.values()])
    initial = candidate.get('initial_task_ids')
    added = sorted(set(candidate['task_ids']) - set(initial)) if isinstance(initial, list) else None
    added_gain = (sum(right.get(t, {}).get('resolved', False) - left.get(t, {}).get('resolved', False) for t in added)
                  if added is not None else None)
    gain = b['verified_solves'] - a['verified_solves']
    larger_dev = candidate.get('panel') == 'development' and b['tasks'] == 20 and bool(added)
    actual = all(m.get('artifact_kind') == 'actual_run' for m in (base, candidate))
    contracts = all(m.get('official_validated') is True and m.get('contracts_passed') is True for m in (base, candidate))
    repeat_ok = gain != 1
    repeat_result = None
    if gain == 1 and repeat:
        repeat_result = compare(*repeat, official_tasks=official_tasks)
        rb, _, _ = read_run(repeat[0]); rc, _, _ = read_run(repeat[1])
        repeat_ok = (repeat_result['complete'] and repeat_result['solve_gain'] > 0
                     and set(repeat_result['task_ids']) == set(added or [])
                     and rb.get('comparison_seed') == rc.get('comparison_seed') == 43
                     and rb.get('parent_identity') == base.get('identity')
                     and rc.get('parent_identity') == candidate.get('identity')
                     and all(rb.get(k) == base.get(k) and rc.get(k) == candidate.get(k)
                             for k in ('evaluation', 'dataset_sha256', 'versions', 'sandbox'))
                     and repeat_result['infrastructure_failures'] == 0
                     and all(m.get('artifact_kind') == 'actual_run' and m.get('contracts_passed') is True for m in (rb, rc)))
    qualified = (complete and larger_dev and actual and contracts and base.get('comparison_seed') == candidate.get('comparison_seed') == 42
                 and infrastructure == 0 and gain > 0 and added_gain is not None and added_gain >= 0
                 and repeat_ok and projection is not None and projection < runtime_limit_seconds)
    holdout_ok, holdout_result = False, None
    if qualified and holdout:
        holdout_result = compare(*holdout, official_tasks=official_tasks)
        hb, _, _ = read_run(holdout[0]); hc, _, _ = read_run(holdout[1])
        frozen_holdout = candidate.get('holdout_task_ids')
        holdout_ok = (holdout_result['complete'] and holdout_result['solve_gain'] >= 0
                      and holdout_result['infrastructure_failures'] == 0 and hb.get('panel') == hc.get('panel') == 'holdout'
                      and hb.get('identity') == base.get('identity') and hc.get('identity') == candidate.get('identity')
                      and all(hb.get(k) == base.get(k) and hc.get(k) == candidate.get(k)
                              for k in ('evaluation', 'dataset_sha256', 'versions', 'sandbox', 'comparison_seed'))
                      and bool(frozen_holdout) and set(holdout_result['task_ids']) == set(frozen_holdout)
                      and all(m.get('artifact_kind') == 'actual_run' and m.get('contracts_passed') is True for m in (hb, hc))
                      and holdout_result['projected_official_seconds'] is not None
                      and holdout_result['projected_official_seconds'] < runtime_limit_seconds)
    promoted = qualified and holdout_ok
    return {"baseline": str(Path(baseline_dir).resolve()), "candidate": str(Path(candidate_dir).resolve()),
            'blocked_tasks':a['blocked_tasks'],'active_tasks':a['active_tasks'],
            'baseline_identity': base.get('identity'),
            "candidate_identity": candidate.get("identity"), "task_ids": sorted(base["task_ids"]),
            'holdout_task_ids': candidate.get('holdout_task_ids'),
            "gains": gained, "regressions": regressed,
            "solve_gain": b["verified_solves"] - a["verified_solves"],
            "timing_gain_seconds": a["task_seconds"] - b["task_seconds"],
            "total_timing_gain_seconds": (a["task_seconds"] + (a["startup_seconds"] or 0)
                                          - b["task_seconds"] - (b["startup_seconds"] or 0)),
            "baseline_report": a, "candidate_report": b, "complete": complete,
            "projected_official_seconds": projection, "official_task_count": official_tasks,
            'official_task_count_basis':'caller-supplied projection assumption',
            'partial_panel':bool(a['blocked_tasks'] or a['not_scheduled_task_ids']),
            "eligible_for_promotion": promoted,
            'development_qualified': qualified, 'new_subset_gain': added_gain,
            'repeat_required': gain == 1, 'repeat_supported': repeat_ok, 'repeat_comparison': repeat_result,
            'holdout_supported': holdout_ok, 'holdout_comparison': holdout_result,
            'infrastructure_failures': infrastructure,
            'competition_timing_basis': b['competition_timing_basis'],
            'comparison_kind':kind if scope_policy is not None else 'workflow',
            **({'model_order':policy['model_order'],
                'comparison_limitations':['One sequential 31B-then-12B comparison can include model-order effects.']}
                if model_comparison else {}),
            'promotion_rule': '20 matched development tasks; positive gain; no added-subset regression; supported seed-43 close repeat; actual official runs and contracts; runtime below 12h; frozen holdout with no net regression.'}
