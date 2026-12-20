"""Read pinned legacy/ATIF traces without inferring missing observations as zero."""

from collections import Counter
import json
import math
from pathlib import Path
import re

METRICS = ('explicit_submission', 'fallback_extraction', 'first_implementation_edit_seconds',
           'first_verification_seconds', 'failed_replacements', 'repeated_searches_reads',
           'status_checks', 'helper_invocations', 'repair_skill_loads',
           'recovery_edit_attempts','recovery_edit_successes','model_usage', 'reasoning_tokens')


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def events(document):
    if not isinstance(document, dict):
        raise ValueError('Trace is not an object')
    if str(document.get('schema_version', '')).startswith('ATIF-v1.7'):
        if not isinstance(document.get('steps'), list):
            raise ValueError('ATIF trace has no step list')
        result = []
        for step in document['steps']:
            extra = step.get('extra') or {}
            usage = step.get('metrics')
            for call in step.get('tool_calls', []):
                meta = call.get('extra') or {}
                result.append({'type': 'tool_call', 'tool': call['function_name'],
                               'args': call.get('arguments', {}),
                               'elapsed_s': meta.get('elapsed_s', extra.get('elapsed_s')),
                               'usage': meta.get('usage', usage), 'id': call.get('tool_call_id')})
                usage = None
            obs = step.get('observation')
            if obs:
                meta = obs.get('extra') or {}
                result.append({'type': 'tool_response', 'tool': meta.get('tool_name'),
                               'id': obs.get('tool_call_id'), 'result': obs.get('content'),
                               'elapsed_s': meta.get('elapsed_s', extra.get('elapsed_s'))})
            if usage:
                result.append({'type': 'usage', 'usage': usage})
        return result
    if isinstance(document.get('entries'), list):
        if any(not isinstance(e, dict) or 'type' not in e for e in document['entries']):
            raise ValueError('Malformed legacy trace entry')
        return document['entries']
    raise ValueError('Unsupported trace format; raw artifact retained')


def diagnostics(document=None, *, path=None, complete=False):
    metrics = dict.fromkeys(METRICS)
    metrics['parsing_warnings'] = []
    try:
        if path is not None:
            document = json.loads(Path(path).read_text(encoding='utf-8'))
        if document is None:
            raise ValueError('Trace unavailable')
        entries = events(document)
        calls, pending, repeated, usage = [], {}, Counter(), Counter()
        failed, successful_edits, verification = [], [], []
        edit_calls, edit_responses = 0, 0
        recovery_calls,recovery_responses,recovery_successes=0,0,0
        recovery_unknown=False
        latest = None
        for event in entries:
            if not isinstance(event, dict):
                raise ValueError('Malformed trace event')
            for key, value in (event.get('usage') or {}).items():
                if finite(value):
                    usage[key] += value
            name = event.get('tool')
            if event.get('type') == 'tool_call':
                args = event.get('args') or {}
                if not isinstance(args, dict):
                    raise ValueError('Tool arguments are not an object')
                calls.append(event)
                latest = event
                if event.get('id'):
                    pending[event['id']] = event
                payload = json.dumps(args, sort_keys=True)
                if name == 'edit_file':
                    edit_calls += 1
                if (name=='run_skill_script' and args.get('skill_name')=='repair-tools'
                        and args.get('args',[])[:1]==['replace-lines']):
                    recovery_calls+=1
                if name in ('read_file', 'search_similar_code') or (name == 'run_command' and re.search(r'\b(rg|grep|sed|cat)\b', payload)) or (name == 'run_skill_script' and re.search(r'"(search|show)"', payload)):
                    repeated[(name, payload)] += 1
                if (name == 'run_command' and re.search(r'\b(pytest|unittest|py_compile|compileall)\b|compile\(', payload)) or (name == 'run_skill_script' and re.search(r'"(test|syntax)"', payload)):
                    verification.append(event.get('elapsed_s'))
            elif event.get('type') == 'tool_response':
                call = pending.pop(event.get('id'), None) or latest
                if call and (not name or name == call.get('tool')):
                    response = event.get('result')
                    text = json.dumps(response).lower()
                    decoded = response
                    if isinstance(response, str):
                        try:
                            decoded = json.loads(response)
                        except ValueError:
                            pass
                    status = decoded.get('status') if isinstance(decoded, dict) else None
                    call_args=call.get('args',{})
                    if (call.get('tool')=='run_skill_script' and call_args.get('skill_name')=='repair-tools'
                            and call_args.get('args',[])[:1]==['replace-lines']):
                        recovery_responses+=1
                        try:
                            if not isinstance(decoded,dict):
                                raise ValueError('Recovery response is not an object')
                            if status=='error' or decoded.get('exit_code',0)!=0:
                                continue
                            content=json.loads(decoded['stdout'])
                            if not isinstance(content,dict) or type(content.get('changed')) is not bool:
                                if decoded.get('status')=='error' or content.get('error'):
                                    continue
                                raise ValueError('Recovery edit result lacks a changed flag')
                            successful=(content['changed'] and status in ('success','ok')
                                and decoded.get('exit_code',0)==0)
                            path_text=str(call_args['args'][call_args['args'].index('--path')+1]).replace('\\','/')
                            if successful and not re.search(r'(^|/)(tests?|testing)/|test_.*\.py|_test\.py$|(^|/)(conftest\.py|pyproject\.toml|setup\.cfg|pytest\.ini|tox\.ini)$',path_text):
                                recovery_successes+=1
                                successful_edits.append(call.get('elapsed_s'))
                        except (ValueError,KeyError,TypeError,IndexError,AttributeError) as error:
                            recovery_unknown=True
                            metrics['parsing_warnings'].append('Recovery edit evidence is incomplete: '+str(error))
                    if call.get('tool') == 'edit_file':
                        edit_responses += 1
                        if status == 'error' or re.search(r'not found|no match|multiple matches|ambiguous|replacement failed|failed to', text):
                            failed.append(call)
                    if call.get('tool') in ('edit_file', 'write_file') and (status == 'ok' or (status is None and re.search(r'success|edited|replaced|applied', text))):
                        args = call.get('args', {})
                        path_text = str(args.get('filepath', args.get('path', args.get('file_path', '')))).replace('\\', '/')
                        if path_text and not re.search(r'(^|/)(tests?|testing)/|test_.*\.py|_test\.py$|(^|/)(conftest\.py|pyproject\.toml|setup\.cfg|pytest\.ini|tox\.ini)$', path_text):
                            successful_edits.append(call.get('elapsed_s'))
        if complete:
            metrics.update(explicit_submission=any(e.get('tool') == 'submit_patch' for e in calls),
                           status_checks=sum(e.get('tool') == 'get_status' for e in calls),
                           helper_invocations=sum(e.get('tool') == 'run_skill_script' for e in calls),
                           repair_skill_loads=sum(e.get('tool')=='load_skill'
                               and e.get('args',{}).get('skill_name')=='repair-tools' for e in calls),
                           recovery_edit_attempts=recovery_calls,
                           recovery_edit_successes=recovery_successes,
                           failed_replacements=len(failed),
                           repeated_searches_reads=sum(max(0, n-1) for n in repeated.values()))
            metrics['fallback_extraction'] = False if metrics['explicit_submission'] else None
        elif any(e.get('tool') == 'submit_patch' for e in calls):
            metrics['explicit_submission'] = True
        known_edits=[t for t in successful_edits if finite(t)]
        metrics['first_implementation_edit_seconds'] = min(known_edits) if known_edits else None
        if recovery_responses<recovery_calls or recovery_unknown:
            metrics['recovery_edit_successes']=None
            metrics['first_implementation_edit_seconds']=None
            metrics['parsing_warnings'].append('Recovery success or first-edit timing remains unknown')
        metrics['first_verification_seconds'] = next((t for t in verification if finite(t)), None)
        metrics['model_usage'] = dict(usage) or None
        metrics['reasoning_tokens'] = next((usage[k] for k in ('thoughts_token_count', 'reasoning_tokens', 'thought_tokens') if k in usage), None)
        if not complete:
            metrics['parsing_warnings'].append('Trace completeness unknown: absent calls and failure counts remain unknown')
        if edit_responses < edit_calls:
            metrics['failed_replacements'] = None
            metrics['parsing_warnings'].append('Native edit responses are missing; replacement failure count is unknown')
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        metrics = {**dict.fromkeys(METRICS), 'parsing_warnings': [str(error)]}
    return metrics
