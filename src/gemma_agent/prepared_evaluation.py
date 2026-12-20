"""Scoped preparation through the official agent and verifier setup interfaces."""

from contextlib import contextmanager
import json
from pathlib import Path
import time

from .config import file_digest
from .experiments import write_json
from .local_preparation import apply_profile, prepared_verification


@contextmanager
def prepared_evaluation(evaluator, task, profile_path, destination):
    import swegemma.harness.agent_runner as runner

    original = runner.install_test_dependencies
    if getattr(original, '_local_profile_adapter', False) is True:
        raise RuntimeError('Nested agent preparation adapters are unsupported')
    destination = Path(destination)
    (destination/'verification').mkdir(parents=True,exist_ok=True)
    attempts = []
    record = {'agent_attempts':attempts, 'agent_runner_sha256':file_digest(Path(runner.__file__)),
              'adapter_sha256':file_digest(Path(__file__))}
    def prepare(manager, sandbox_id, repo='', **kwargs):
        if manager is not evaluator.docker or repo != task.repo:
            raise ValueError('Unexpected agent preparation target')
        target = destination / f'agent-preparation-{len(attempts)+1:02d}'
        item = {'status':'incomplete'}
        attempts.append(item)
        started = time.perf_counter()
        try:
            item.update(apply_profile(manager, sandbox_id, task, evaluator.config, profile_path, target))
        except BaseException as error:
            item.update(status='failed',error=f'{type(error).__name__}: {error}')
            raise
        finally:
            item['elapsed_seconds'] = time.perf_counter()-started
            item['phase'] = 'agent_setup'
            write_json(destination/'evaluation-preparation.json',record)
    prepare._local_profile_adapter = True
    try:
        with prepared_verification(evaluator,task,profile_path,destination/'verification') as verification:
            record['verification'] = verification
            runner.install_test_dependencies = prepare
            yield record
    finally:
        runner.install_test_dependencies = original
        record['agent_complete'] = len(attempts)==1 and attempts[0].get('status')=='complete'
        write_json(destination/'evaluation-preparation.json',record)


async def agent_setup_contract(agent_dir,data_dir,task_id,profile_path,output):
    from unittest.mock import patch
    from swegemma.deduplication import resolve_task_snapshot_paths
    from swegemma.models import load_tasks
    from swegemma.harness import agent_runner as runner
    from .official import make_evaluator,require_versions

    output,data_dir = Path(output),Path(data_dir)
    output.mkdir(parents=True,exist_ok=False)
    require_versions()
    task = next(t for t in load_tasks(data_dir/'tasks.jsonl') if t.instance_id==task_id)
    evaluator = make_evaluator(agent_dir,data_dir,output,{},None)
    paths = resolve_task_snapshot_paths(data_dir/'snapshots',task_id,task.repo)
    record = {'artifact_kind':'test_fixture','status':'incomplete','model_calls':0}
    sentinel = 'fixture_stop_before_first_model_call'
    try:
        from types import SimpleNamespace
        prompt_task = SimpleNamespace(repo=task.repo,base_commit=task.base_commit,
            problem_statement='setup fixture issue',hints_text='',patch='PRIVATE_REFERENCE_SENTINEL',
            test_patch='PRIVATE_TEST_SENTINEL')
        prompt = runner.build_agent_prompt(prompt_task,evaluator.config)
        if 'PRIVATE_REFERENCE_SENTINEL' in prompt or 'PRIVATE_TEST_SENTINEL' in prompt:
            raise ValueError('Reference material reached the model-facing prompt')
        record['prompt_provenance_excluded'] = True
        with prepared_evaluation(evaluator,task,profile_path,output) as prepared:
            with patch.object(runner,'compile_submission',side_effect=RuntimeError(sentinel)) as compile_call:
                try:
                    _,error,_ = await runner.run_agent_sandbox(evaluator.docker,evaluator.config,task,paths[0],
                        base_snapshot_path=paths[1],patch_path=paths[2])
                except RuntimeError as stopped:
                    if str(stopped)!=sentinel: raise
                    error = sentinel
            if not compile_call.called or sentinel not in str(error):
                raise ValueError('Official agent setup did not reach the model-free contract boundary')
        if not prepared['agent_complete']:
            raise ValueError('Agent setup transport failed')
        record.update(status='pass',agent_preparation=prepared)
    finally:
        evaluator.docker.cleanup_all()
        write_json(output/'agent-setup-contract.json',record)
    return record
