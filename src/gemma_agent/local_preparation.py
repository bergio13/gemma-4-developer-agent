"""Scoped setup adapter for separately labelled local CPU controls."""

from contextlib import contextmanager
import json
from pathlib import Path
import shlex

from .config import file_digest
from .environment_profiles import SETUP_SHA256, load_profile, read_metadata, wheel_path
from .experiments import write_json
from .grading_environment import PROBE, parse_probe


def require_workspace_imports(probe, modules):
    if probe.get('status') != 'complete':
        raise ValueError('Actual sandbox import probe failed')
    packages = probe['data']['packages']
    for name in modules:
        item = packages.get(name, {})
        if item.get('found') is not True or (item.get('origin') or {}).get('in_workspace') is not True:
            raise ValueError(f'Workspace source is not active for {name}')
    for name, item in packages.items():
        if name not in modules and name not in probe['data'].get('workspace_packages', []):
            if (item.get('origin') or {}).get('in_workspace') is True:
                raise ValueError(f'Unrelated dependency is shadowed by workspace source: {name}')


def replace_workspace_paths(venv, workspace, source_roots):
    """Replace only the organizer-owned path file in this isolated environment."""
    import os
    import sysconfig
    import tempfile
    venv, workspace = Path(venv).resolve(), Path(workspace).resolve()
    site = Path(sysconfig.get_path('purelib')).resolve()
    if not site.is_relative_to(venv):
        raise ValueError('Path installation targets a different interpreter')
    roots = [(workspace / relative).resolve() for relative in source_roots]
    if not roots or any(not path.is_relative_to(workspace) or not path.is_dir() for path in roots):
        raise ValueError('Invalid package-parent source root')
    descriptor, temporary = tempfile.mkstemp(prefix='.workspace_paths-', dir=site)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write('\n'.join(map(str, roots)) + '\n')
        os.replace(temporary, site / 'workspace_paths.pth')
    finally:
        Path(temporary).unlink(missing_ok=True)
    return list(map(str, roots))


def attest_installed_dependencies(expected, venv):
    """Check each installed distribution's own metadata, excluding vendored copies."""
    import hashlib
    import importlib.metadata
    from pathlib import Path
    venv = Path(venv).resolve()
    actual = {}
    for name, item in expected.items():
        distribution = importlib.metadata.distribution(name)
        files = [path for path in (distribution.files or [])
                 if len(path.parts) == 2 and path.parts[0].endswith('.dist-info') and path.name == 'METADATA']
        assert len(files) == 1, name
        metadata_path = Path(distribution.locate_file(files[0])).resolve()
        assert metadata_path.is_relative_to(venv), name
        checksum = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
        assert distribution.version == item['version'] and checksum == item['metadata_sha256'], name
        actual[name] = {'version':distribution.version,'metadata_sha256':checksum,'path':str(metadata_path)}
    return actual


def apply_profile(manager, sandbox_id, task, config, profile_path, destination, *, preflight=False):
    import inspect
    from swegemma.harness.container_setup import resolve_sandbox_setup_script

    profile, catalog = load_profile(profile_path, task, allow_preflight=preflight)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    record = {'artifact_kind': 'local_environment_preparation', 'status': 'incomplete',
              'profile_identity': profile['identity'], 'commands': [], 'probe': None}
    write_json(destination/'preparation.json', record)
    try:
        if type(manager).__name__ not in ('SubprocessManager', 'SubprocessSandbox'):
            raise ValueError('Local profiles require the official subprocess manager class')
        known = manager.sandboxes[sandbox_id]
        workspace = Path(known['workspace']).resolve()
        root = Path(known['root']).resolve()
        venv = Path(known['venv']).resolve()
        if not workspace.is_relative_to(root) or not venv.is_relative_to(root):
            raise ValueError('Sandbox paths escape their official root')
        actual_metadata = read_metadata(workspace, test_files=profile['metadata'].get('test_dependency_targets'))
        if actual_metadata['files'] != profile['metadata']['files']:
            raise ValueError('Workspace dependency declarations differ from the frozen profile')
        script = resolve_sandbox_setup_script(config)
        if script is None or file_digest(script) != SETUP_SHA256:
            raise ValueError('Organizer preparation source identity differs')
        def command(label, text, timeout=60):
            result = manager.exec(sandbox_id, text, timeout=timeout)
            record['commands'].append({'label': label, 'exit_code': result.exit_code,
                'stdout': (result.stdout or '')[-20000:], 'stderr': (result.stderr or '')[-20000:]})
            write_json(destination/'preparation.json', record)
            if result.exit_code != 0:
                raise ValueError(f'Local preparation command failed: {label}')
            return result
        guard = ('import pathlib,sys,sysconfig; '
                 f'root=pathlib.Path({str(root)!r}).resolve(); '
                 'assert pathlib.Path(sys.prefix).resolve().is_relative_to(root); '
                 'assert pathlib.Path(sysconfig.get_path("purelib")).resolve().is_relative_to(root); '
                 'assert sys.version_info[:2] == (3,12)')
        command('isolated interpreter', 'python3 -c '+shlex.quote(guard), 15)
        requirements = Path(known['tmp'])/('local-profile-'+profile['identity'][:12]+'.txt')
        lines = []
        for wheel in profile['wheels']:
            lines.append(wheel_path(catalog, wheel).as_uri()+' --hash=sha256:'+wheel['sha256'])
        requirements.write_text('\n'.join(lines)+'\n', encoding='utf-8')
        install = ['python3','-m','pip','install','--no-index','--no-deps','--require-hashes',
                   '--ignore-installed','--no-compile','-r',str(requirements)]
        offline = 'PIP_NO_INDEX=1 PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 '
        command('locked dependencies', offline+shlex.join(install))
        # The organizer path routine accepts an explicit workspace and writes into
        # the active interpreter's site-packages directory.
        recipe = ('import pathlib,runpy; '
                  f'ns=runpy.run_path({str(script)!r},run_name="local_organizer_setup"); '
                  f'ns["execute_fast_path"](repo={task.repo!r},workspace=pathlib.Path("/workspace")); '
                  'from pathlib import Path; '
                  f'exec({inspect.getsource(replace_workspace_paths)!r}); '
                  f'print(replace_workspace_paths({str(venv)!r},"/workspace",{profile["metadata"]["source_roots"]!r}))')
        command('organizer workspace preparation', offline+'python3 -c '+shlex.quote(recipe))
        record['source_roots'] = profile['metadata']['source_roots']
        expected = {w['name']:{'version':w['version'],'metadata_sha256':w['metadata_sha256']} for w in profile['wheels']}
        attest = ('import json; '+f'exec({inspect.getsource(attest_installed_dependencies)!r}); '+
                  f'print(json.dumps(attest_installed_dependencies({expected!r},{str(venv)!r})))')
        attestation = command('installed dependency attestation','python3 -s -c '+shlex.quote(attest),15)
        record['installed_dependencies'] = json.loads(attestation.stdout)
        probed = command('actual workspace import origins',
            'cd /workspace && PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -c '+shlex.quote(PROBE), 15)
        record['probe'] = parse_probe(probed)
        require_workspace_imports(record['probe'], profile['metadata']['own_modules'])
        if 'fastapi' in profile['metadata']['own_modules']:
            command('unrelated Requests package import',
                'cd /workspace && PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -c '+
                shlex.quote('import requests.adapters; print(requests.adapters.__file__)'), 15)
        record.update(status='complete', workspace_modules=profile['metadata']['own_modules'])
    except Exception as error:
        record.update(status='failed', error=f'{type(error).__name__}: {error}'[:4000])
        raise
    finally:
        write_json(destination/'preparation.json', record)
    return record


def probe_runtime(manager, sandbox_id, destination):
    """Check actual pytest startup, assertion rewriting and JUnit outside the repository."""
    import xml.etree.ElementTree as ET
    known = manager.sandboxes[sandbox_id]
    directory = Path(known['tmp']) / 'runtime-probe'
    directory.mkdir(exist_ok=False)
    test = directory / 'test_runtime.py'
    test.write_text('def test_runtime():\n    value = 1\n    assert value == 1\n', encoding='utf-8')
    junit = directory / 'junit.xml'
    command = ('cd /workspace && PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 python3 -s -m pytest '+
        shlex.quote(str(test))+' --junitxml='+shlex.quote(str(junit))+
        ' -p no:anyio -o timeout=0 -o python_classes="Test* *Test" -q')
    result = manager.exec(sandbox_id, command, timeout=60)
    record = {'artifact_kind':'test_fixture','exit_code':result.exit_code,
        'stdout':(result.stdout or '')[-20000:], 'stderr':(result.stderr or '')[-20000:], 'passed':False}
    try:
        if result.exit_code != 0:
            raise ValueError('Pinned pytest startup or assertion rewriting failed')
        tree = ET.parse(junit)
        cases = tree.findall('.//testcase')
        if len(cases) != 1 or any(tree.findall('.//'+tag) for tag in ('error','failure','skipped')):
            raise ValueError('Synthetic runtime probe produced invalid JUnit results')
        record['passed'] = True
    except (ValueError, OSError, ET.ParseError) as error:
        record['error'] = str(error)
    write_json(Path(destination)/'runtime-probe.json', record)
    if not record['passed']:
        raise ValueError(record.get('error', 'Pinned pytest runtime is incompatible'))
    return record


@contextmanager
def prepared_verification(evaluator, task, profile_path, destination, *, after_prepare=None):
    """Scope the setup binding to one CPU worker and restore it even on failure."""
    import swegemma.harness.verification as verification

    profile, _ = load_profile(profile_path, task)
    original = verification.install_test_dependencies
    if getattr(original, '_local_profile_adapter', False) is True:
        raise RuntimeError('Nested local preparation adapters are unsupported')
    attempts = []
    def prepare(manager, sandbox_id, repo='', **kwargs):
        if manager is not evaluator.docker or repo != task.repo:
            raise ValueError('Preparation adapter received an unexpected sandbox or repository')
        target = Path(destination)/f'preparation-{len(attempts)+1:02d}'
        attempts.append({'status':'incomplete','path':str(target)})
        import time
        started = time.perf_counter()
        try:
            attempts[-1] = apply_profile(manager, sandbox_id, task, evaluator.config, profile_path, target)
            if after_prepare is not None:
                attempts[-1]['certificate_diagnostic'] = after_prepare(manager, sandbox_id, target)
        except BaseException as error:
            attempts[-1] = {'status':'failed','error':str(error),'path':str(target)}
            raise
        finally:
            attempts[-1]['elapsed_seconds'] = time.perf_counter()-started
            attempts[-1]['phase'] = 'verification_setup'
    prepare._local_profile_adapter = True
    verification.install_test_dependencies = prepare
    record = {'profile_identity':profile['identity'], 'official_verifier_sha256':file_digest(Path(verification.__file__)),
              'attempts':attempts}
    try:
        yield record
    finally:
        verification.install_test_dependencies = original
        record['complete'] = len(attempts) == 2 and all(a['status']=='complete' for a in attempts)
        write_json(Path(destination)/'local-preparation.json', record)
