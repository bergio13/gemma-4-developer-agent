"""Development-only observation and verification of the reviewer handoff."""

from contextlib import contextmanager
import time
from unittest.mock import patch

from .challengers import AUTHOR, REVIEWER
from .experiments import write_json
from .local_preparation import prepared_verification
from .official import result_dict


async def capture_author_patch(sandbox, protected_paths):
    from swegemma.harness.verification import strip_protected_files_from_patch

    # Match the official fallback extraction, using a temporary index so the
    # reviewer's view of the repository and the normal index are undisturbed.
    result = await sandbox.exec_async("""
cd /workspace || exit 1
index_dir=$(mktemp -d) || exit 1
trap 'rm -f "$index_dir/index" "$index_dir/index.lock"; rmdir "$index_dir"' EXIT
export GIT_INDEX_FILE="$index_dir/index"
base=$(git rev-parse --verify _swegemma_baseline 2>/dev/null || git rev-parse HEAD) || exit 1
git read-tree "$base" && git add -N -- . && git --no-pager diff --binary "$base" --
""", timeout=5)
    if result.exit_code:
        raise RuntimeError(f'Author diff capture failed with exit {result.exit_code}')
    return strip_protected_files_from_patch(result.stdout or '', extra_protected_paths=protected_paths)


def attach_observer(agent, record, capture):
    children = {child.name: child for child in agent.sub_agents}
    if list(children) != [AUTHOR, REVIEWER]:
        raise ValueError('Unexpected compiled review stages')
    started = None

    async def begin_author(callback_context):
        nonlocal started
        if started is None:
            started = time.monotonic()

    async def begin_review(callback_context):
        if record['activated']:
            return
        record.update(activated=True, handoff_seconds=time.monotonic() - started)
        try:
            record['author_patch'] = await capture()
        except Exception as error:
            record['capture_error'] = f'{type(error).__name__}: {error}'

    for name, callback in ((AUTHOR, begin_author), (REVIEWER, begin_review)):
        child = children[name]
        if child.before_agent_callback is not None:
            raise ValueError('Review observer would replace an existing callback')
        child.before_agent_callback = callback


@contextmanager
def observe_handoff(task):
    from swegemma.harness import agent_runner as runner

    original = runner.compile_submission
    record = {'activated': False, 'handoff_seconds': None, 'author_patch': None}

    def compile_observed(*args, **kwargs):
        agent = original(*args, **kwargs)
        sandbox = kwargs['code_executor'].sandbox
        capture = lambda: capture_author_patch(sandbox, list(getattr(task, 'test_files', None) or ()))
        attach_observer(agent, record, capture)
        return agent

    with patch.object(runner, 'compile_submission', compile_observed):
        yield record


async def smoke_handoff(agent, context):
    """Exercise the real ADK workflow and tools with deterministic model responses."""
    from google.adk.models.lite_llm import LiteLlm
    from google.adk.models.llm_response import LlmResponse
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    if any(getattr(tool, '__name__', '') == 'submit_patch' for tool in agent.sub_agents[0].tools):
        raise ValueError('The author can finalize the patch')
    fixture_issue = 'Make anchor return 2.'
    observed = {'activated': False}
    attach_observer(agent, observed, lambda: capture_author_patch(context.sandbox, []))
    edit = types.FunctionCall(name='edit_file', args={
        'filepath': 'module.py', 'old_string': '    return 1', 'new_string': '    return 2'})
    submit = types.FunctionCall(name='submit_patch', args={})
    replies = iter([types.Part(function_call=edit), types.Part(text='Changed module.py.'),
                    types.Part(function_call=submit), types.Part(text='Submitted module.py.')])
    calls = []

    async def scripted(model, request, stream=False):
        calls.append(observed['activated'])
        if len(calls) == 3 and not any(
                part.text and fixture_issue in part.text
                for content in request.contents for part in (content.parts or [])):
            raise ValueError('The reviewer did not receive the original issue')
        yield LlmResponse(content=types.Content(role='model', parts=[next(replies)]))

    runner = InMemoryRunner(agent=agent)
    session = await runner.session_service.create_session(app_name=runner.app_name, user_id='fixture')
    context.start_agent_session()
    try:
        with patch.object(LiteLlm, 'generate_content_async', scripted):
            async for _ in runner.run_async(user_id='fixture', session_id=session.id,
                new_message=types.Content(role='user', parts=[types.Part(text=fixture_issue)])):
                pass
    finally:
        context.stop_agent_session()
    if (calls != [False, False, True, True] or not context.patch_submitted
            or '+    return 2' not in (observed.get('author_patch') or '')
            or '+    return 2' not in (context.submitted_patch or '')):
        raise ValueError(f'Review handoff did not preserve the author edit: {observed}, {calls}')
    return {'author_edited': True, 'reviewer_received_issue': True, 'reviewer_submitted': True,
            'handoff_capture': True, 'real_model_calls': 0}


async def grade_handoff(evaluator, task, data_dir, profile_path, output, observed, final):
    from swegemma.deduplication import resolve_task_snapshot_paths
    from swegemma.harness.verification import verify_task

    author = observed.pop('author_patch')
    record = dict(observed, task_id=task.instance_id, author_resolved=None,
                  final_resolved=bool(final['resolved']))
    elapsed = time.perf_counter()
    try:
        if author is None:
            return record
        (output/'author.patch').write_bytes(author.encode())
        if not author.strip():
            record.update(author_resolved=False, grading_basis='healthy empty control')
        elif author.strip() == (final.get('agent_patch') or '').strip():
            record.update(author_resolved=record['final_resolved'], grading_basis='identical final patch')
        else:
            destination = output/'author-verification'
            destination.mkdir()
            paths = resolve_task_snapshot_paths(data_dir/'snapshots', task.instance_id, task.repo)
            with prepared_verification(evaluator, task, profile_path, destination) as verified:
                result = result_dict(await verify_task(evaluator.docker, evaluator.config, task, paths[0],
                    base_snapshot_path=paths[1], patch_path=paths[2], agent_patch=author,
                    start_time=time.perf_counter()))
            write_json(destination/'raw.json', result)
            if not verified['complete']:
                raise RuntimeError('Author verification did not complete preparation')
            if result.get('test_exit_code') is None:
                raise RuntimeError('Author verification did not return a test exit code')
            record.update(author_resolved=bool(result['resolved']), grading_basis='fresh official verification')
        return record
    except Exception as error:
        record['grading_error'] = f'{type(error).__name__}: {error}'
        return record
    finally:
        record['grading_seconds'] = time.perf_counter() - elapsed
        write_json(output/'review-comparison.json', record)
