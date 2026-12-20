"""Metadata-backed, offline dependency profiles for local CPU calibration."""

import ast
import configparser
from email.parser import BytesParser
import hashlib
from functools import lru_cache
from importlib import metadata as installed_metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import tomllib
from urllib.parse import unquote, urlparse
import zipfile

from .config import file_digest


SETUP_SHA256 = '0263995ade90f83c8efa0ab5c7c9b7629696f39bc75274d58fc27ab774568409'
EXECUTION_PLUGINS = {'pytest', 'pytest-httpbin', 'pytest-mock', 'pytest-timeout'}
PREPARATION_POLICY = 'package-parent-paths-and-dependency-groups-v4'


def preparation_identity():
    return canonical_digest({'policy': PREPARATION_POLICY, 'sources': {
        name: file_digest(Path(__file__).with_name(name)) for name in
        ('environment_profiles.py', 'repository_metadata.py', 'local_preparation.py', 'environment_audit.py')}})


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=1)
def host_environment():
    distributions = {}
    for distribution in installed_metadata.distributions():
        text = distribution.read_text('METADATA')
        record = {'name':distribution.metadata.get('Name'), 'version':distribution.version,
                  'metadata_sha256':hashlib.sha256(text.encode()).hexdigest() if text is not None else None}
        distributions[canonical_digest(record)] = record
    return {'python':sys.version, 'platform':platform.platform(),
            'locale':{k:os.environ.get(k) for k in ('LANG','LC_ALL','TZ')},
            'distributions':sorted(distributions.values(),key=lambda r:(r['name'] or '',r['version'] or '',r['metadata_sha256'] or ''))}


def normalized(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def poetry_allows(constraint, version):
    """Translate Poetry's bounded caret/tilde syntax, then use packaging."""
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version
    for alternative in constraint.split('||'):
        alternative = alternative.strip()
        if alternative in ('', '*'):
            return True
        if alternative.startswith(('^', '~')) and not alternative.startswith('~='):
            operator, lower = alternative[0], alternative[1:]
            release = list(Version(lower).release)
            if len(release) > 3:
                raise ValueError('Unsupported Poetry release precision')
            if operator == '^':
                position = next((i for i, n in enumerate(release) if n), len(release)-1)
            else:
                position = 1 if len(release) > 1 else 0
            upper = release[:position+1]
            upper[position] += 1
            alternative = '>='+lower+',<'+'.'.join(map(str,upper))
        elif alternative.startswith('=') and not alternative.startswith('=='):
            alternative = '='+alternative
        elif alternative[0].isdigit():
            alternative = '=='+alternative
        alternative = re.sub(r'(?<=[\d*])\s+(?=[<>!=~])', ',', alternative)
        if SpecifierSet(alternative).contains(version, prereleases=True):
            return True
    return False


def wheel_record(path, source, target_version='3.12.13', compatible_tags=None):
    from packaging.specifiers import SpecifierSet
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename

    path = Path(path)
    name, version, _, tags = parse_wheel_filename(path.name)
    supported = set(sys_tags()) if compatible_tags is None else set(compatible_tags)
    with zipfile.ZipFile(path) as archive:
        metadata_names = [n for n in archive.namelist()
                          if n.count('/') == 1 and n.endswith('.dist-info/METADATA')]
        if len(metadata_names) != 1 or archive.getinfo(metadata_names[0]).file_size > 2*1024*1024:
            raise ValueError(f'Invalid or oversized wheel metadata for {path.name}')
        metadata_bytes = archive.read(metadata_names[0])
        metadata = BytesParser().parsebytes(metadata_bytes)
        from packaging.version import Version
        if normalized(metadata.get('Name','')) != normalized(str(name)) or Version(metadata.get('Version','0')) != version:
            raise ValueError(f'Wheel filename and metadata identities differ for {path.name}')
        requires_python = metadata.get('Requires-Python', '')
        metadata_directory = metadata_names[0].rsplit('/', 1)[0] + '/'
        license_files = [n for n in archive.namelist() if n.startswith(metadata_directory) and
                         any(k in n.lower().split('/')[-1] for k in ('license', 'copying'))][:10]
        licence = metadata.get('License-Expression') or metadata.get('License')
        classifiers = [v for v in metadata.get_all('Classifier', []) if v.startswith('License ::')]
        license_evidence = {'expression': (licence or '')[:2000], 'classifiers': classifiers,
                            'files': license_files}
        if not licence and not classifiers and not license_files:
            raise ValueError(f'Wheel has no upstream licence provenance: {path.name}')
        modules = set()
        for entry in archive.namelist():
            top = entry.split('/')[0]
            if top.isidentifier() and '/' in entry and not top.endswith(('_dist_info', '_data')):
                modules.add(top)
            elif '/' not in entry and entry.endswith('.py') and entry[:-3].isidentifier():
                modules.add(entry[:-3])
    return {'name': normalized(str(name)), 'version': str(version), 'filename': path.name,
            'source': source, 'sha256': file_digest(path), 'size': path.stat().st_size,
            'metadata_sha256':hashlib.sha256(metadata_bytes).hexdigest(),
            'tags': sorted(map(str, tags)), 'requires_python': requires_python,
            'compatible': bool(tags & supported) and (not requires_python or SpecifierSet(requires_python).contains(target_version)),
            'requires_dist': metadata.get_all('Requires-Dist', []), 'modules': sorted(modules),
            'licence': license_evidence}


def catalog_identity(catalog):
    return canonical_digest({k: v for k, v in catalog.items() if k not in ('identity', 'source_roots')})


def build_catalog(sources, inventories, output, target_version='3.12.13'):
    """Inspect only explicitly inventoried wheels, including incompatible evidence."""
    from .experiments import write_json
    output = Path(output)
    if output.exists():
        raise ValueError('Catalog output is immutable')
    records = []
    for label, directory in sources.items():
        directory = Path(directory).resolve()
        expected = inventories[label]
        actual = {p.name for p in directory.glob('*.whl')}
        if actual != set(expected):
            raise ValueError(f'Wheel inventory differs for {label}')
        for filename, expected_record in sorted(expected.items()):
            if Path(filename).name != filename or not filename.endswith('.whl'):
                raise ValueError('Unsafe catalog wheel filename')
            path = directory/filename
            if path.stat().st_size != expected_record['size']:
                raise ValueError(f'Wheel size differs for {filename}')
            record = wheel_record(path, label, target_version)
            if expected_record.get('sha256') and record['sha256'] != expected_record['sha256']:
                raise ValueError(f'Wheel bytes differ for {filename}')
            records.append(record)
    catalog = {'schema_version': 1, 'artifact_kind': 'local_dependency_catalog',
        'target_python': target_version, 'wheels': records,
        'host_environment':host_environment(),
        'source_roots': {k: str(Path(v).resolve()) for k, v in sources.items()}}
    catalog['identity'] = catalog_identity(catalog)
    write_json(output, catalog)
    return catalog


def load_catalog(path):
    catalog = json.loads(Path(path).read_text(encoding='utf-8'))
    if catalog.get('identity') != catalog_identity(catalog):
        raise ValueError('Dependency catalog identity differs')
    if catalog.get('host_environment') != host_environment():
        raise ValueError('Inherited host environment differs from the frozen catalog')
    return catalog


def wheel_path(catalog, record):
    root = Path(catalog['source_roots'][record['source']]).resolve()
    filename = record['filename']
    if Path(filename).name != filename:
        raise ValueError('Unsafe wheel path')
    path = (root/filename).resolve()
    if not path.is_relative_to(root) or file_digest(path) != record['sha256']:
        raise ValueError(f'Locked wheel identity differs for {filename}')
    return path


def read_metadata(workspace, test_files=None):
    """Read repository declarations, selected lock fields and static import names."""
    workspace = Path(workspace).resolve()
    result = {'files': {}, 'requirements': [], 'locked_versions': {}, 'imports': [],
              'own_names': [], 'own_modules': [], 'python_constraint': None, 'requested_extras': []}
    def read(relative):
        path = (workspace/relative).resolve()
        if not path.is_relative_to(workspace) or path.is_symlink() or path.stat().st_size > 2*1024*1024:
            raise ValueError(f'Unsafe or oversized repository metadata: {relative}')
        content = path.read_text(encoding='utf-8')
        result['files'][path.relative_to(workspace).as_posix()] = file_digest(path)
        return content
    def requirement(value, source, role, syntax='pep440', group=None):
        if value.strip():
            result['requirements'].append({'requirement': value.strip(), 'source': source,
                                           'role': role, 'syntax': syntax, 'group': group})
    data = {}
    pyproject = workspace/'pyproject.toml'
    if pyproject.is_file():
        data = tomllib.loads(read('pyproject.toml'))
        project = data.get('project', {})
        poetry = data.get('tool', {}).get('poetry', {})
        name = project.get('name') or poetry.get('name')
        if project.get('requires-python'):
            result['python_constraint'] = {'syntax':'pep440','value':project['requires-python']}
        elif isinstance(poetry.get('dependencies', {}).get('python'), str):
            result['python_constraint'] = {'syntax':'poetry','value':poetry['dependencies']['python']}
        if name:
            result['own_names'].append(normalized(name))
        for value in project.get('dependencies', []):
            requirement(value, 'pyproject.toml:project.dependencies', 'runtime')
        for group, values in project.get('optional-dependencies', {}).items():
            for value in values:
                requirement(value, f'pyproject.toml:project.optional-dependencies.{group}', 'optional', group=group)
        from .repository_metadata import dependency_group_requirements
        for value,group,included_by in dependency_group_requirements(data.get('dependency-groups',{})):
            requirement(value,f'pyproject.toml:dependency-groups.{group}','test',group=group)
            result['requirements'][-1]['included_by']=included_by
        for value in data.get('build-system', {}).get('requires', []):
            requirement(value, 'pyproject.toml:build-system.requires', 'build')
        def poetry_values(values, source, role):
            for name, constraint in values.items():
                if name == 'python':
                    continue
                variants = constraint if isinstance(constraint,list) else [constraint]
                for variant in variants:
                    details = variant if isinstance(variant,dict) else {'version':variant}
                    dependency_name = name
                    if details.get('extras'):
                        dependency_name += '['+','.join(details['extras'])+']'
                    requirement(dependency_name+' '+str(details.get('version','*')), source,
                                'optional' if details.get('optional') else role, 'poetry')
                    result['requirements'][-1].update(python=details.get('python'),marker=details.get('markers'),
                        external_source=any(k in details for k in ('git','path','url')))
        poetry_values(poetry.get('dependencies', {}), 'pyproject.toml:tool.poetry.dependencies', 'runtime')
        poetry_values(poetry.get('dev-dependencies', {}), 'pyproject.toml:tool.poetry.dev-dependencies', 'test')
        for group, item in poetry.get('group', {}).items():
            poetry_values(item.get('dependencies', {}), f'pyproject.toml:tool.poetry.group.{group}', 'test')
        for extra, dependencies in poetry.get('extras', {}).items():
            for item in result['requirements']:
                if item['requirement'].split(' ', 1)[0] in dependencies:
                    item.setdefault('extras', []).append(extra)
    if (workspace/'poetry.lock').is_file():
        lock = tomllib.loads(read('poetry.lock'))
        for package in lock.get('package', []):
            name = normalized(package['name'])
            result['locked_versions'].setdefault(name, []).append(package['version'])
    if (workspace/'setup.cfg').is_file():
        config = configparser.ConfigParser(interpolation=None)
        config.read_string(read('setup.cfg'))
        if not result['own_names'] and config.has_option('metadata', 'name'):
            result['own_names'].append(normalized(config.get('metadata', 'name')))
        for section, option, role in (('options', 'install_requires', 'runtime'), ('options', 'setup_requires', 'build')):
            for value in config.get(section, option, fallback='').splitlines():
                requirement(value, f'setup.cfg:{section}.{option}', role)
        if config.has_section('options.extras_require'):
            for group, values in config.items('options.extras_require'):
                for value in values.splitlines():
                    requirement(value, f'setup.cfg:options.extras_require.{group}', 'optional', group=group)
    from .repository_metadata import package_layout, scan_imports, static_setup
    setup = {}
    if (workspace/'setup.py').is_file():
        setup = static_setup(read('setup.py'))
        if not result['own_names'] and setup.get('name'):
            result['own_names'].append(normalized(setup['name']))
        if not any(item['role'] == 'runtime' for item in result['requirements']):
            if 'install_requires' in setup.get('unresolved', []):
                raise ValueError('Unresolved static setup.py install_requires')
            for value in setup.get('install_requires', []):
                requirement(value, 'setup.py:install_requires', 'runtime')
        for group, values in setup.get('extras_require', {}).items():
            for value in values:
                requirement(value, f'setup.py:extras_require.{group}', 'optional', group=group)
        if not result['python_constraint'] and setup.get('python_requires'):
            result['python_constraint'] = {'syntax': 'pep440', 'value': setup['python_requires']}
    seen = set()
    def requirements_file(relative):
        path = (workspace/relative).resolve()
        if path in seen:
            return
        seen.add(path)
        content = read(path.relative_to(workspace))
        for line in content.splitlines():
            line = line.strip()
            if line.startswith(('-r ', '--requirement ')):
                requirements_file((path.parent/line.split(None, 1)[1]).relative_to(workspace))
            elif re.fullmatch(r'(?:-e |--editable )?\.\[[a-zA-Z0-9_,.-]+\]', line):
                result['requested_extras'].extend(line.split('[', 1)[1].rstrip(']').split(','))
            elif line and not line.startswith(('#', '-')):
                requirement(line.split(' #', 1)[0], path.relative_to(workspace).as_posix(), 'test')
    for path in sorted(workspace.glob('*requirements*.txt')):
        requirements_file(path.relative_to(workspace))
    project_name = next(iter(result['own_names']), '')
    result['source_roots'], result['own_modules'] = package_layout(workspace, project_name, data, setup)
    result['imports'], result['import_evidence'] = scan_imports(workspace, test_files, result['source_roots'])
    result['test_dependency_targets'] = sorted(set(test_files)) if test_files is not None else None
    result['requested_extras'] = sorted(set(result['requested_extras']))
    if not result['own_names']:
        result['own_names'] = [normalized(n) for n in result['own_modules']]
    return result


def selected_requirements(metadata, catalog, *, allow_missing=False):
    from packaging.markers import default_environment
    from packaging.requirements import Requirement

    environment = default_environment()
    environment.update(python_version='3.12', python_full_version=catalog['target_python'], extra='',
        sys_platform='linux', os_name='posix', platform_system='Linux', platform_machine='x86_64',
        implementation_name='cpython', platform_python_implementation='CPython', implementation_version=catalog['target_python'])
    python = metadata.get('python_constraint')
    if python:
        from packaging.specifiers import SpecifierSet
        compatible = (poetry_allows(python['value'],catalog['target_python']) if python['syntax']=='poetry'
                      else SpecifierSet(python['value']).contains(catalog['target_python']))
        if not compatible:
            raise ValueError('Repository Python requirement excludes the recorded Python 3.12 interpreter')
    roots, provenance, ignored = [], [], []
    candidates = [w for w in catalog['wheels'] if w['compatible']]
    for item in metadata['requirements']:
        if item['role'] == 'build':
            ignored.append(dict(item, reason='Organizer path injection activates workspace source directly'))
            continue
        if item.get('python') and not poetry_allows(item['python'],catalog['target_python']):
            ignored.append(item)
            continue
        if item.get('marker'):
            from packaging.markers import Marker
            if not Marker(item['marker']).evaluate(environment):
                ignored.append(item)
                continue
        value = item['requirement']
        if item['syntax'] == 'poetry':
            name, constraint = value.split(' ', 1)
            base_name = Requirement(name).name
            available = [w for w in candidates if w['name'] == normalized(base_name)]
            if constraint not in ('', '*'):
                available = [w for w in available if poetry_allows(constraint, w['version'])]
            # Pip receives the declaration-backed admissible versions as an index filter.
            value = name
        else:
            available = None
        req = Requirement(value)
        name = normalized(req.name)
        imported = any(set(w['modules']) & set(metadata['imports']) for w in candidates if w['name'] == name)
        if name.replace('-', '_') in metadata['imports']:
            imported = True
        activated = item.get('group') in metadata.get('requested_extras', []) or bool(
            set(item.get('extras', [])) & set(metadata.get('requested_extras', [])))
        required = item['role'] == 'runtime' or name in EXECUTION_PLUGINS or imported or activated
        if name in metadata['own_names'] or not required or (req.marker and not req.marker.evaluate(environment)):
            ignored.append(dict(item, reason='Inactive marker, own package, or unrequested optional/deferred dependency'))
            continue
        if req.url or item.get('external_source'):
            raise ValueError(f'Non-wheel dependency is outside the offline catalog: {req.name}')
        if available is not None and not available and not allow_missing:
            raise ValueError(f'No compatible wheel satisfies {item["requirement"]} from {item["source"]}')
        roots.append(str(req))
        provenance.append(dict(item, name=name, allowed_versions=sorted({w['version'] for w in available}) if available is not None else None,
            selection_reason='runtime declaration' if item['role']=='runtime' else
                'execution plugin' if name in EXECUTION_PLUGINS else 'requested extra' if activated else 'required import evidence'))
    if not any(normalized(Requirement(r).name) == 'pytest' for r in roots):
        roots.append('pytest')
        provenance.append({'name':'pytest', 'role':'runner', 'source':'official Dockerfile.sandbox installs pytest',
                           'requirement':'pytest', 'allowed_versions':None})
    return sorted(set(roots)), provenance, ignored


def admissible_wheels(metadata, catalog, provenance):
    """Apply Poetry ranges and available committed lock versions before pip resolves."""
    choices = [w for w in catalog['wheels'] if w['compatible'] and w['name'] not in metadata['own_names']]
    for item in provenance:
        if item['allowed_versions'] is not None:
            choices = [w for w in choices if w['name'] != item['name'] or w['version'] in item['allowed_versions']]
    pins = {}
    for name, versions in metadata['locked_versions'].items():
        committed = set(versions)
        if len(committed) == 1:
            pins[name] = next(iter(committed))
            choices = [w for w in choices if w['name'] != name or w['version'] == pins[name]]
        elif len(committed) > 1:
            raise ValueError(f'Ambiguous committed dependency versions for {name}')
    return choices, pins


def profile_identity(profile):
    return canonical_digest({k: v for k, v in profile.items() if k not in ('identity', 'catalog_path')})


def load_profile(path, task=None, *, allow_preflight=False):
    profile = json.loads(Path(path).read_text(encoding='utf-8'))
    allowed = ('complete', 'preparing') if allow_preflight else ('complete',)
    if profile.get('status') not in allowed or profile.get('identity') != profile_identity(profile):
        raise ValueError('Environment profile is incomplete or changed')
    if profile.get('preparation_identity') != preparation_identity():
        raise ValueError('Environment preparation changed. Rebuild the profile and repeat controls')
    if not allow_preflight and (profile.get('runtime_probe_passed') is not True or profile.get('cleanup_complete') is not True):
        raise ValueError('Environment runtime preflight or cleanup is incomplete')
    if task and (profile['repo'], profile['base_commit']) != (task.repo, task.base_commit):
        raise ValueError('Environment profile belongs to a different repository snapshot')
    catalog = load_catalog(profile['catalog_path'])
    if profile['catalog_identity'] != catalog['identity']:
        raise ValueError('Environment profile catalog changed')
    for wheel in profile['wheels']:
        if wheel.get('compatible') is not True:
            raise ValueError('Environment profile contains an incompatible wheel')
        wheel_path(catalog, wheel)
    return profile, catalog


def stage_wheels(catalog, choices, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    staged = {}
    for record in sorted(choices, key=lambda r: (r['source'] != 'competition', r['source'], r['filename'])):
        name = record['filename']
        if name in staged:
            if staged[name]['sha256'] != record['sha256']:
                raise ValueError(f'Conflicting wheel bytes for {name}')
            continue
        shutil.copyfile(wheel_path(catalog, record), directory/name)
        staged[name] = record
    return staged


async def prepare_profile(agent_dir, data_dir, task_id, catalog_path, output):
    """Freeze one repository/base-commit profile without executing tests or a model."""
    import asyncio
    import shlex
    from .experiments import write_json
    from .official import make_evaluator, require_versions
    from swegemma.deduplication import resolve_task_snapshot_paths
    from swegemma.harness import container_setup as setup
    from swegemma.models import load_tasks, extract_test_files_from_patch
    from swegemma.sandbox import sandbox_start, sandbox_stop

    output, data_dir = Path(output), Path(data_dir)
    output.mkdir(parents=True, exist_ok=False)
    catalog = load_catalog(catalog_path)
    tasks = {t.instance_id: t for t in load_tasks(data_dir/'tasks.jsonl')}
    if task_id not in tasks:
        raise ValueError('Unknown profile task')
    task = tasks[task_id]
    versions = require_versions()
    evaluator = make_evaluator(agent_dir, data_dir, output, {}, None)
    manager = evaluator.docker
    sandbox_id = None
    profile = {'schema_version': 2, 'artifact_kind': 'local_environment_profile', 'status': 'incomplete',
        'repo': task.repo, 'base_commit': task.base_commit, 'catalog_path': str(Path(catalog_path).resolve()),
        'catalog_identity': catalog['identity'], 'target_python': catalog['target_python'],
        'dataset_sha256': file_digest(data_dir/'tasks.jsonl'), 'versions': versions, 'setup_sha256': SETUP_SHA256,
        'installation_policy': 'offline declared execution dependencies and organizer path injection',
        'preparation_identity': preparation_identity(), 'preparation_policy': PREPARATION_POLICY,
        'wheels': [], 'cleanup_complete': False}
    try:
        script = setup.resolve_sandbox_setup_script(evaluator.config)
        if script is None or file_digest(script) != SETUP_SHA256:
            raise ValueError('Organizer setup recipe differs from recorded source')
        paths = resolve_task_snapshot_paths(data_dir/'snapshots', task_id, task.repo)
        profile['snapshot_identities'] = [file_digest(p) if p else None for p in paths]
        sandbox_id = await sandbox_start(manager)
        await asyncio.to_thread(setup.setup_container_wheels, manager, sandbox_id, evaluator.config)
        await asyncio.to_thread(setup.extract_snapshot, manager, sandbox_id, paths[0],
                                base_snapshot_path=paths[1], patch_path=paths[2])
        location = manager.exec(sandbox_id, 'cd /workspace && pwd', timeout=15)
        if location.exit_code != 0:
            raise ValueError('Diagnostic workspace unavailable')
        workspace = Path(location.stdout.strip()).resolve()
        known = manager.sandboxes[sandbox_id]
        if workspace != Path(known['workspace']).resolve():
            raise ValueError('Workspace path differs from the official sandbox')
        targets = []
        for related in tasks.values():
            if (related.repo,related.base_commit)==(task.repo,task.base_commit):
                targets.extend(list(getattr(related,'test_files',None) or extract_test_files_from_patch(related.test_patch)))
        metadata = read_metadata(workspace, test_files=targets)
        profile['metadata'] = metadata
        write_json(output/'profile.json', profile)
        from .environment_audit import dependency_audit
        profile['dependency_audit'] = dependency_audit(metadata, catalog)
        write_json(output/'dependency-audit.json', profile['dependency_audit'])
        if any(issue.get('kind')=='missing_requirement_provenance' for issue in profile['dependency_audit']['issues']):
            raise ValueError('Required import lacks resolved dependency provenance. See dependency-audit.json')
        roots, provenance, ignored = selected_requirements(metadata, catalog)
        profile.update(requirement_provenance=provenance, excluded_requirements=ignored)
        choices, pins = admissible_wheels(metadata, catalog, provenance)
        profile['available_lock_pins'] = pins
        write_json(output/'profile.json', profile)
        index = Path(known['tmp'])/'profile-index'
        staged = stage_wheels(catalog, choices, index)
        requirements = Path(known['tmp'])/'profile-roots.txt'
        requirements.write_text('\n'.join(roots)+'\n', encoding='utf-8')
        report = Path(known['tmp'])/'resolver.json'
        command = ['python3', '-m', 'pip', 'install', '--dry-run', '--ignore-installed', '--no-index',
                   '--only-binary=:all:', '--find-links', str(index), '--report', str(report), '-r', str(requirements)]
        result = manager.exec(sandbox_id, 'PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 '+shlex.join(command), timeout=60)
        (output/'resolver.log').write_text((result.stdout or '')[-40000:]+'\n'+(result.stderr or '')[-40000:], encoding='utf-8')
        if result.exit_code != 0 or not report.is_file():
            raise ValueError('Offline dependency resolution failed. See resolver.log and requirement provenance')
        resolved = json.loads(report.read_text(encoding='utf-8'))
        if not isinstance(resolved.get('install'), list) or report.stat().st_size > 4*1024*1024:
            raise ValueError('Unsupported or oversized pip report')
        selected = []
        for item in resolved['install']:
            parsed = urlparse(item['download_info']['url'])
            filename = Path(unquote(parsed.path)).name
            if parsed.scheme != 'file' or filename not in staged:
                raise ValueError('Resolver selected a source outside the locked wheel index')
            chosen = dict(staged[filename])
            chosen['selection_provenance'] = {
                'direct': [p for p in provenance if p['name'] == chosen['name']],
                'committed_lock_version':pins.get(chosen['name']),
                'pip_requested':item.get('requested')}
            selected.append(chosen)
        from packaging.requirements import Requirement
        for wheel in selected:
            wheel['selection_provenance']['declared_by_wheels'] = [
                {'name':parent['name'],'sha256':parent['sha256'],'requirement':requirement}
                for parent in selected for requirement in parent['requires_dist']
                if normalized(Requirement(requirement).name) == wheel['name']]
        profile.update(status='preparing', wheels=sorted(selected, key=lambda w:w['name']))
        profile['identity'] = profile_identity(profile)
        write_json(output/'profile.json', profile)
        from .local_preparation import apply_profile, probe_runtime
        apply_profile(manager, sandbox_id, task, evaluator.config, output/'profile.json', output/'preflight-preparation', preflight=True)
        probe_runtime(manager, sandbox_id, output)
        profile['runtime_probe_passed'] = True
        profile['status'] = 'complete'
    except Exception as error:
        profile.update(status='failed', error=f'{type(error).__name__}: {error}'[:4000])
    finally:
        try:
            if sandbox_id is not None:
                await sandbox_stop(manager, sandbox_id)
        finally:
            manager.cleanup_all()
            profile['cleanup_complete'] = True
            profile['identity'] = profile_identity(profile)
            write_json(output/'profile.json', profile)
    return profile
