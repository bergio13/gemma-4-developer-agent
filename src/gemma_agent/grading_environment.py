"""Bounded, observational probes in a separate official diagnostic sandbox."""

import asyncio
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time


PROBE = r'''
import hashlib, importlib.util, importlib.metadata, json, pathlib, sys, sysconfig, tomllib
root = pathlib.Path.cwd().resolve()
def location(value):
    if not value: return {'path': value, 'in_workspace': False}
    p = pathlib.Path(value).resolve()
    return {'path': str(p), 'in_workspace': p.is_relative_to(root)}
result = {'python': sys.version, 'executable': sys.executable, 'workspace': str(root),
          'sys_path': sys.path[:40], 'site_packages': sysconfig.get_path('purelib'),
          'layout': {}, 'metadata': {}, 'packages': {}, 'workspace_packages': []}
names = {'inline_snapshot', 'httpx', 'fastapi', 'requests', 'rich'}
for parent in (root, root / 'src'):
    if parent.is_dir():
        entries = sorted(parent.iterdir(), key=lambda p: p.name)[:150]
        result['layout'][str(parent.relative_to(root))] = [p.name for p in entries]
        for p in entries:
            if p.is_dir() and (p / '__init__.py').is_file() and p.name.isidentifier():
                names.add(p.name)
                result['workspace_packages'].append(p.name)
for filename in ('pyproject.toml', 'setup.cfg', 'setup.py', 'requirements.txt', 'requirements-test.txt',
                 'requirements-tests.txt', 'requirements-dev.txt', 'poetry.lock'):
    p = root / filename
    if p.is_file() and not p.is_symlink():
        size = p.stat().st_size
        raw = p.open('rb').read(2*1024*1024 if filename == 'poetry.lock' else 24576)
        item = {'size': size, 'prefix_sha256': hashlib.sha256(raw).hexdigest(), 'truncated': size > len(raw)}
        if filename in ('pyproject.toml', 'poetry.lock') and not item['truncated']:
            try:
                data = tomllib.loads(raw.decode())
                item['project'] = data.get('project', {})
                item['build_system'] = data.get('build-system', {})
                item['setuptools'] = data.get('tool', {}).get('setuptools', {})
                item['poetry'] = data.get('tool', {}).get('poetry', {})
                if filename == 'poetry.lock':
                    item['locked_packages'] = [{'name':p['name'],'version':p['version']}
                        for p in data.get('package', []) if p['name'].lower() in
                        ('pygments','markdown-it-py','pytest','pytest-httpbin','inline-snapshot','dirty-equals')]
                project = data.get('project', {}).get('name', '').replace('-', '_')
                if project.isidentifier(): names.add(project)
            except (ValueError, UnicodeError) as error: item['error'] = str(error)[:1000]
        else:
            item['text'] = raw.decode(errors='replace')[:8000]
        result['metadata'][filename] = item
for name in sorted(names)[:30]:
    try:
        spec = importlib.util.find_spec(name)
        item = {'found': spec is not None, 'origin': location(spec.origin) if spec else None}
        try: item['version'] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: item['version'] = None
        result['packages'][name] = item
    except Exception as error: result['packages'][name] = {'error': str(error)[:1000]}
print(json.dumps(result, ensure_ascii=True, default=str))
'''


def parse_probe(execution, limit=60000):
    """Never turn malformed or timed-out evidence into a successful probe."""
    stdout = execution.stdout or ''
    stderr = execution.stderr or ''
    record = {'exit_code': execution.exit_code, 'stderr': stderr[:4000],
              'stdout': stdout[:limit], 'truncated': len(stdout) > limit or len(stderr) > 4000}
    try:
        if execution.exit_code != 0 or len(stdout) > limit:
            raise ValueError('Probe failed, timed out, or exceeded its output bound')
        data = json.loads(stdout)
        if (not isinstance(data, dict) or not isinstance(data.get('packages'), dict)
                or not isinstance(data.get('workspace'), str) or not isinstance(data.get('sys_path'), list)
                or not isinstance(data.get('metadata'), dict) or not isinstance(data.get('python'), str)):
            raise ValueError('Unsupported environment probe format')
        record.update(status='complete', data=data)
    except (ValueError, TypeError) as error:
        record.update(status='failed', error=str(error))
    return record


async def capture_environment(agent_dir, data_dir, destination, task, paths, sandbox, environment_profile=None):
    """Mirror only official baseline preparation; never patch the grading runtime."""
    from .official import make_evaluator, versions
    from .config import file_digest
    from .experiments import write_json
    from swegemma.harness import container_setup as setup
    from swegemma.sandbox import sandbox_start, sandbox_stop

    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    evaluator = make_evaluator(agent_dir, data_dir, destination, {}, None, sandbox)
    manager = evaluator.docker
    record = {'artifact_kind': 'environment_diagnostic', 'status': 'incomplete',
              'task_id': task.instance_id, 'sandbox': sandbox, 'host_python': sys.version,
              'versions': versions(), 'setup_steps': [], 'commands': [], 'commands_omitted': 0,
              'official_code_modified': False, 'corrections_applied': [], 'cleanup_complete': False}
    original_exec = manager.exec
    sandbox_id = None
    def observed_exec(*args, **kwargs):
        result = original_exec(*args, **kwargs)
        if len(record['commands']) < 80:
            command = args[1] if len(args) > 1 else kwargs.get('command', '')
            record['commands'].append({'command': str(command)[:2000], 'exit_code': result.exit_code,
                'stdout': (result.stdout or '')[:2000], 'stderr': (result.stderr or '')[:2000],
                'truncated': any(len(str(s or '')) > 2000 for s in (command, result.stdout, result.stderr))})
        else:
            record['commands_omitted'] += 1
        return result
    try:
        wheels = setup.resolve_wheels_dir(evaluator.config)
        script = setup.resolve_sandbox_setup_script(evaluator.config)
        record['resolved_inputs'] = {'wheels': str(wheels) if wheels else None,
            'setup_script': str(script) if script else None,
            'setup_sha256': file_digest(script) if script else None,
            'wheel_inventory': [{'name': p.name, 'size': p.stat().st_size, 'sha256': file_digest(p)}
                                for p in sorted(wheels.glob('*.whl'))[:500]] if wheels else []}
        record['official_setup_source_sha256'] = hashlib.sha256(Path(setup.__file__).read_bytes()).hexdigest()
        record['backend_source_sha256'] = hashlib.sha256(Path(sys.modules[type(manager).__module__].__file__).read_bytes()).hexdigest()
        sandbox_id = await sandbox_start(manager)
        # This instance belongs only to the probe. Fresh instances perform verification.
        manager.exec = observed_exec
        steps = [
            ('setup_container_wheels', setup.setup_container_wheels, (manager, sandbox_id, evaluator.config), {}),
            ('extract_snapshot', setup.extract_snapshot, (manager, sandbox_id, paths[0]),
             {'base_snapshot_path': paths[1], 'patch_path': paths[2]}),
            ('setup_synthetic_hardware', setup.setup_synthetic_hardware, (manager, sandbox_id), {}),
            ('setup_git_exclude', setup.setup_git_exclude, (manager, sandbox_id), {}),
            ('install_editable_package', setup.install_editable_package, (manager, sandbox_id), {}),
            ('install_test_dependencies', setup.install_test_dependencies, (manager, sandbox_id, task.repo),
             {'fast_path': True, 'config': evaluator.config}),
            ('setup_workspace_test_config', setup.setup_workspace_test_config, (manager, sandbox_id), {'repo': task.repo}),
            ('setup_baseline_commit', setup.setup_baseline_commit, (manager, sandbox_id, 'eval_baseline'), {}),
        ]
        for name, function, args, kwargs in steps:
            started = time.monotonic()
            if environment_profile and name == 'install_test_dependencies':
                from .local_preparation import apply_profile
                await asyncio.to_thread(apply_profile, manager, sandbox_id, task, evaluator.config,
                                        environment_profile, destination/'local-preparation')
            else:
                await asyncio.to_thread(function, *args, **kwargs)
            record['setup_steps'].append({'name': name, 'elapsed_seconds': time.monotonic()-started,
                'command_count': len(record['commands']),
                'subprocess_skip_in_pinned_source': name in ('install_editable_package', 'install_test_dependencies')
                                                  and type(manager).__name__ in ('SubprocessManager', 'SubprocessSandbox')})
            write_json(destination / 'environment.json', record)
        execution = await asyncio.to_thread(manager.exec, sandbox_id,
            'cd /workspace && PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -c ' + shlex.quote(PROBE), timeout=15)
        record['probe'] = parse_probe(execution)
        record['status'] = record['probe']['status']
        if environment_profile:
            from .environment_profiles import load_profile
            profile, _ = load_profile(environment_profile, task)
            record['environment_profile_identity'] = profile['identity']
            record['corrections_applied'] = ['locked test dependencies', 'organizer workspace preparation']
        record['findings'] = environment_findings(record)
    except Exception as error:
        record.update(status='failed', error=f'{type(error).__name__}: {error}'[:2000])
    finally:
        manager.exec = original_exec
        try:
            if sandbox_id is not None:
                await sandbox_stop(manager, sandbox_id)
        finally:
            try:
                manager.cleanup_all()
                record['cleanup_complete'] = True
            finally:
                write_json(destination / 'environment.json', record)
    return record


def environment_findings(record):
    findings = []
    data = record.get('probe', {}).get('data', {})
    for name, item in data.get('packages', {}).items():
        if item.get('found') is False:
            findings.append({'kind': 'missing_import', 'package': name})
        elif name in data.get('workspace_packages', []) and (item.get('origin') or {}).get('in_workspace') is False:
            findings.append({'kind': 'workspace_package_shadowed', 'package': name,
                             'origin': item['origin']['path']})
    inputs = record.get('resolved_inputs', {})
    if not inputs.get('setup_script'):
        findings.append({'kind': 'official_setup_script_unavailable'})
    if not inputs.get('wheel_inventory'):
        findings.append({'kind': 'task_wheels_unavailable'})
    failed = [i for i, c in enumerate(record.get('commands', [])) if c['exit_code'] != 0]
    if failed:
        findings.append({'kind': 'nonzero_diagnostic_commands', 'command_indexes': failed})
    return findings


def environment_identity(record):
    """Exclude transient sandbox names and timings from the observed identity."""
    if record.get('status') != 'complete':
        return None
    probe = record['probe']['data']
    descriptor = {'versions': record['versions'], 'python': probe['python'],
        'resolved_inputs': record['resolved_inputs'], 'packages': probe['packages'],
        'sys_path': probe['sys_path'], 'metadata': probe['metadata'],
        'setup_source': record['official_setup_source_sha256'],
        'backend_source': record['backend_source_sha256']}
    workspace = probe['workspace']
    sandbox_root = workspace.rsplit('/', 1)[0] if '/' in workspace else str(Path(workspace).parent)
    def normalize(value):
        if isinstance(value, str):
            return value.replace(workspace, '<workspace>').replace(sandbox_root, '<sandbox>')
        if isinstance(value, list):
            return [normalize(v) for v in value]
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        return value
    serialized = json.dumps(normalize(descriptor), sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()
