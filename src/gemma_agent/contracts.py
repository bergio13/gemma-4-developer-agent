"""Manual Kaggle contract checks using the real compiler and skill transport."""

import json
from pathlib import Path
import shlex
import time
from types import SimpleNamespace

from .config import TOOLS, digest, load_yaml, validate
from .experiments import write_json
from .official import make_evaluator, require_versions, validate_official


async def check_candidate(source, data_dir, destination, sandbox='subprocess', *, check_thinking=False,
                          shelledit_pilot=False):
    from adk_submission import compile_submission
    from google.adk.models.lite_llm import LiteLlm
    from swegemma.context import SwegemmaContext
    from swegemma.harness.agent_runner import _wrap_skill_toolset_tools
    from swegemma.sandbox import AdkSandboxCodeExecutor, sandbox_exec, sandbox_start, sandbox_stop

    info = validate(source)
    limits, generation = validate_official(source)
    registry = {info['model']: LiteLlm(model='openai/' + info['model'])}
    evaluator = make_evaluator(source, data_dir, destination, registry, None, sandbox)
    sandbox_id = await sandbox_start(evaluator.docker)
    records = []
    try:
        declared = load_yaml(source, 'agent.yaml')
        fixture = """from pathlib import Path
import subprocess
Path('module.py').write_text('def anchor():\\n    return 1\\n')
Path('.github').mkdir(exist_ok=True)
Path('.github/task.yml').write_text('anchor: yes\\n')
Path('test_fixture.py').write_text('def test_fixture():\\n    assert True\\n')
Path('test_timeout_fixture.py').write_text("import subprocess, sys, time\\ndef test_timeout():\\n    subprocess.Popen([sys.executable, '-c', \\\"import time; time.sleep(2); open('leaked.txt','w').write('leak')\\\"])\\n    time.sleep(20)\\n")
"""
        if shelledit_pilot and 'edit_file' not in declared['tools']:
            from .a31_improvement import SHELLEDIT_BEFORE
            fixture += f"with Path('module.py').open('ab') as file: file.write({SHELLEDIT_BEFORE.encode()!r})\n"
        fixture += """subprocess.run(['git','init','-q'],check=True)
subprocess.run(['git','-c','user.name=Fixture','-c','user.email=fixture@example.invalid','add','.'],check=True)
subprocess.run(['git','-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qm','fixture'],check=True)
"""
        setup = await sandbox_exec(evaluator.docker, sandbox_id, 'cd /workspace && python3 -c ' + shlex.quote(fixture))
        if setup.exit_code != 0:
            raise RuntimeError('Contract fixture setup failed: ' + setup.stderr)
        cwd = await sandbox_exec(evaluator.docker, sandbox_id, 'cd /workspace && pwd')
        root = cwd.stdout.strip()
        context = SwegemmaContext(docker_manager=evaluator.docker, container_id=sandbox_id,
            problem_statement='Contract fixture only', repo='test/contract', budget=evaluator.config.budget,
            harness=evaluator.config.harness)
        executor = AdkSandboxCodeExecutor(sandbox=context.sandbox, timeout_seconds=60,
                                         start_time=time.perf_counter(), max_time_minutes=4)
        agent = compile_submission(submission_dir=Path(source), tool_registry=context.create_tools(),
            model_registry=registry, code_executor=executor, script_timeout=60, limits=limits,
            generation_constraints=generation, adapter_manifest=None)
        if declared.get('agent_class') == 'SequentialAgent':
            from .review_evaluation import smoke_handoff

            evidence = await smoke_handoff(agent, context)
            return {'identity': info['identity'], 'compilation': 'pass', 'transport': 'pass',
                    'review_handoff': evidence, 'calls': []}
        thinking_request = None
        if check_thinking:
            thinking_request = await capture_thinking_request(agent, source)
        shelledit = None
        if shelledit_pilot:
            tools = {item.__name__: item for item in agent.tools if callable(item)}
            if list(tools) != declared['tools'] or agent.instruction != declared['instruction']:
                raise RuntimeError('Compiled instruction or tool declarations changed')
            shelledit = {'declared_harness_tools': list(tools)}
        _wrap_skill_toolset_tools(agent)
        skill_tools = {}
        for item in agent.tools:
            if hasattr(item, 'get_tools'):
                skill_tools.update({tool.name: tool for tool in await item.get_tools()})
        if not declared.get('skills'):
            return {'identity': info['identity'], 'compilation': 'pass', 'transport': 'not_applicable', 'calls': []}
        tool_context = SimpleNamespace(invocation_id='contract-check', agent_name=agent.name, state={},
                                       _invocation_context=SimpleNamespace(agent=agent))
        from .retrieval_pilot import SKILL_PATH
        if declared['skills'] == [SKILL_PATH]:
            from .retrieval_pilot import check_transport

            result = {'identity': info['identity'], 'compilation': 'pass', 'transport': 'pass',
                      'source_location': await check_transport(skill_tools, tool_context, root),
                      'calls': []}
            if thinking_request is not None:
                result['thinking_request'] = thinking_request
            write_json(destination / 'transport.json', result)
            return result
        loaded = await skill_tools['load_skill'].run_async(args={'skill_name': 'repair-tools'}, tool_context=tool_context)
        if loaded.get('error'):
            raise RuntimeError(str(loaded))
        async def call(command, *args, expected_timeout=False):
            payload = {'skill_name': 'repair-tools', 'file_path': 'scripts/toolkit.py',
                       'args': [command, '--root', root, *map(str, args)]}
            result = await skill_tools['run_skill_script'].run_async(args=payload, tool_context=tool_context)
            records.append({'command': command, 'response': result})
            write_json(destination / 'transport.json', {'artifact_kind': 'test_fixture', 'calls': records})
            if result.get('error') or (result.get('status') == 'error' and not expected_timeout):
                raise RuntimeError(f'Skill transport failed: {command}: {result}')
            stdout = result.get('stdout', '')
            try:
                parsed = json.loads(stdout.strip())
            except (ValueError, TypeError) as error:
                raise RuntimeError(f'Skill did not return JSON: {command}: {result}') from error
            if parsed.get('error') or parsed.get('errors') or (parsed.get('exit_code', 0) != 0 and not expected_timeout):
                raise RuntimeError(f'Helper contract failed: {command}: {parsed}')
            if expected_timeout and parsed.get('timed_out') is not True:
                raise RuntimeError('Timeout fixture did not time out')
            return parsed
        found = await call('search', '--term', 'anchor')
        if not {'.github/task.yml', 'module.py'} <= {h['path'] for h in found['matches']}:
            raise RuntimeError('Search transport missed hidden or Python source')
        await call('symbols', '--path', 'module.py', '--term', 'anchor')
        if (Path(source) / 'skills/repair-tools/scripts/editing.py').exists():
            window = await call('show', '--path', 'module.py', '--start', 1, '--end', 2)
            await call('replace-lines', '--path', 'module.py', '--start', 2, '--end', 2,
                       '--sha256', window['sha256'], '--text', '    return 2\n')
        await call('syntax', '--path', 'module.py')
        await call('test', '--target', 'test_fixture.py', '--timeout', 15)
        await call('test', '--target', 'test_timeout_fixture.py', '--timeout', .5, expected_timeout=True)
        cleanup = await sandbox_exec(evaluator.docker, sandbox_id,
            'cd /workspace && python3 -c ' + shlex.quote("import time; from pathlib import Path; time.sleep(2.2); assert not Path('leaked.txt').exists()"))
        if cleanup.exit_code != 0:
            raise RuntimeError('Timed-out helper left a child process running')
        await call('inspect')
        result = {'identity': info['identity'], 'compilation': 'pass', 'transport': 'pass', 'calls': records}
        if thinking_request is not None:
            result['thinking_request'] = thinking_request
        if shelledit is not None:
            if 'edit_file' not in tools:
                shelledit['shell_edit'] = await exercise_shell_edit(agent.instruction, tools['run_command'],
                    tool_context, evaluator.docker, sandbox_id)
            result.update(shelledit)
        return result
    finally:
        await sandbox_stop(evaluator.docker, sandbox_id)
        evaluator.docker.cleanup_all()


async def exercise_shell_edit(instruction, run_command, tool_context, docker, sandbox_id):
    from google.adk.tools import FunctionTool
    from swegemma.sandbox import sandbox_exec
    from .a31_improvement import SHELLEDIT_AFTER, SHELLEDIT_BEFORE, SHELLEDIT_COMMAND

    if instruction.count(SHELLEDIT_COMMAND) != 1:
        raise RuntimeError('Exact shell edit example is missing from the compiled instruction')
    anchor = b'def anchor():\n    return 1\n'
    old, new = SHELLEDIT_BEFORE.encode(), SHELLEDIT_AFTER.encode()
    tool = FunctionTool(run_command)
    for label, initial, expected in (('unique', old, new), ('missing', b'', b''), ('ambiguous', old*2, old*2)):
        if label != 'unique':
            reset = f"from pathlib import Path; Path('module.py').write_bytes({anchor + initial!r})"
            setup = await sandbox_exec(docker, sandbox_id, 'cd /workspace && python3 -c ' + shlex.quote(reset))
            if setup.exit_code != 0:
                raise RuntimeError(f'Shell edit fixture setup failed: {setup.stderr}')
        outcome = await tool.run_async(args={'command':SHELLEDIT_COMMAND}, tool_context=tool_context)
        if label == 'unique':
            diff = outcome.get('stdout', '')
            passed = (outcome.get('status') == 'ok' and 'diff --git a/module.py b/module.py' in diff
                      and '-' + SHELLEDIT_BEFORE.splitlines()[1] in diff
                      and '+' + SHELLEDIT_AFTER.splitlines()[1] in diff)
        else:
            passed = (outcome.get('status') == 'error' and outcome.get('error_type') == 'CommandError'
                      and 'File unchanged.' in outcome.get('error_message', ''))
        content = await sandbox_exec(docker, sandbox_id, 'cd /workspace && sha256sum module.py')
        if not passed or content.exit_code != 0 or content.stdout.split()[:1] != [digest(anchor + expected)]:
            raise RuntimeError(f'Shell edit transport fixture failed for the {label} replacement')
    return {'unique_replacement': True, 'diff_printed': True,
            'missing_unchanged': True, 'ambiguous_unchanged': True}


def validate_shelledit_contract(record, identities):
    checks = {check.get('identity'): check for check in record.get('checks', [])}
    if (record.get('artifact_kind') != 'official_contract_check' or record.get('status') != 'pass'
            or sorted(record.get('candidate_identities', [])) != sorted(identities.values()) or len(checks) != 2):
        raise ValueError('ShellEdit official controls are incomplete')
    baseline = checks.get(identities['A31'], {})
    variant = checks.get(identities['A31-ShellEdit'], {})
    expected_thinking = {'seed': 42, 'thinking_token_budget': 2048, 'enable_thinking': True}
    if (any(check.get('compilation') != 'pass' or check.get('transport') != 'pass'
            or check.get('thinking_request') != expected_thinking for check in (baseline, variant))
            or baseline.get('declared_harness_tools') != list(TOOLS)
            or variant.get('declared_harness_tools') != [tool for tool in TOOLS if tool != 'edit_file']
            or variant.get('shell_edit') != {'unique_replacement': True, 'diff_printed': True,
                'missing_unchanged': True, 'ambiguous_unchanged': True}):
        raise ValueError('ShellEdit compiler, thinking or command transport controls failed')


async def capture_thinking_request(agent, source):
    """Intercept the compiled model at the client boundary without generating tokens."""
    from unittest.mock import patch
    from google.adk.models.llm_request import LlmRequest
    from google.genai import types

    class RequestCaptured(Exception):
        pass

    captured = {}
    async def capture(_client, **kwargs):
        extra = kwargs.get('extra_body') or {}
        captured.update(seed=kwargs.get('seed'), thinking_token_budget=extra.get('thinking_token_budget'),
            enable_thinking=(extra.get('chat_template_kwargs') or {}).get('enable_thinking'))
        raise RequestCaptured

    model = agent.model
    request = LlmRequest(model=model.model,
        contents=[types.Content(role='user', parts=[types.Part(text='Model request contract')])])
    with patch.object(type(model.llm_client), 'acompletion', new=capture):
        try:
            async for _ in model.generate_content_async(request):
                pass
        except RequestCaptured:
            pass
    config = load_yaml(source, 'agent.yaml')['generate_content_config']
    expected = {'seed': config['seed'], 'enable_thinking':True,
        'thinking_token_budget':config['thinking_config']['thinking_budget']}
    if captured != expected:
        raise ValueError(f'Compiled model request differs from the frozen thinking configuration: {captured}')
    return captured


async def contracts(spec, base, data_dir, output, sandbox='subprocess'):
    output = Path(output)
    if output.exists():
        raise ValueError('Contract output is immutable')
    require_versions()
    output.mkdir(parents=True)
    result = {'artifact_kind': 'official_contract_check', 'status': 'incomplete',
              'candidate_identities': [], 'checks': []}
    try:
        from .a31_improvement import SCOPES, SHELLEDIT, validate_candidates
        shelledit = spec.get('scope') == SHELLEDIT
        if shelledit:
            validate_candidates({name: Path(base)/item['path'] for name, item in spec['candidates'].items()})
        for name, item in spec['candidates'].items():
            target = output / name; target.mkdir()
            extra = {'check_thinking':True} if spec.get('scope') in SCOPES else {}
            if shelledit:
                extra['shelledit_pilot'] = True
            record = await check_candidate(Path(base) / item['path'], data_dir, target, sandbox, **extra)
            result['checks'].append(record)
            result['candidate_identities'].append(record['identity'])
        result['status'] = 'pass'
        if shelledit:
            validate_shelledit_contract(result, {name: item['identity'] for name, item in spec['candidates'].items()})
    except BaseException as error:
        result.update(status='fail', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        write_json(output / 'contracts.json', result)
    return result
