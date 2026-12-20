"""Read-only dependency coverage analysis of immutable diagnostic evidence."""

from collections import defaultdict
import json
from pathlib import Path

from .config import file_digest
from .environment_profiles import (admissible_wheels, canonical_digest, catalog_identity,
    normalized, poetry_allows, profile_identity, selected_requirements)


def dependency_audit(metadata, catalog):
    """Collect missing direct and transitive wheels before the authoritative pip solve."""
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.version import Version
    roots, provenance, ignored = selected_requirements(metadata, catalog, allow_missing=True)
    choices, pins = admissible_wheels(metadata, catalog, provenance)
    environment = default_environment()
    environment.update(python_version='3.12', python_full_version=catalog['target_python'],
                       sys_platform='linux', os_name='posix', platform_system='Linux', platform_machine='x86_64',
                       implementation_version=catalog['target_python'],extra='')
    constraints, sources, extras = defaultdict(set), defaultdict(set), defaultdict(set)
    pending = [(value, 'repository declaration') for value in roots]
    selected, expanded = {}, set()
    issues = []
    while pending:
        value, source = pending.pop(0)
        req = Requirement(value)
        name = normalized(req.name)
        if name in metadata['own_names']:
            continue
        if req.url:
            issues.append({'name':name,'reason':'non-wheel dependency','requirement':value})
            continue
        constraints[name].add(str(req.specifier))
        sources[name].add(source)
        extras[name].update(req.extras)
        available = [w for w in choices if w['name']==name and
            all(Requirement(name+specifier).specifier.contains(w['version'], prereleases=False)
                for specifier in constraints[name])]
        if not available:
            selected.pop(name, None)
            continue
        chosen = max(available, key=lambda w:Version(w['version']))
        selected[name] = chosen
        state = (name, chosen['sha256'], tuple(sorted(extras[name])))
        if state in expanded:
            continue
        expanded.add(state)
        if len(expanded)>1000:
            raise ValueError('Dependency closure exceeds its audit bound')
        for dependency in chosen['requires_dist']:
            child = Requirement(dependency)
            active = any(child.marker is None or child.marker.evaluate(dict(environment,extra=extra))
                         for extra in ({''}|extras[name]))
            if active:
                pending.append((str(Requirement(dependency.split(';',1)[0].strip())),
                                chosen['name']+'=='+chosen['version']))
    for name in sorted(constraints):
        if name not in selected:
            items = [p for p in provenance if p['name']==name]
            issues.append({'name':name,'constraints':sorted(constraints[name]),'locked_version':pins.get(name),
                'declarations':items,'sources':sorted(sources[name]),'reason':'missing or conflicting compatible wheel'})
    selected_modules={module for wheel in selected.values() for module in wheel.get('modules',[])}
    for module in sorted(set(metadata['imports'])-selected_modules-set(metadata.get('own_modules',[]))):
        providers={wheel['name'] for wheel in catalog['wheels'] if module in wheel.get('modules',[])
            and wheel['name'] not in metadata['own_names']}
        if providers and not providers&set(constraints):
            issues.append({'kind':'missing_requirement_provenance','name':module,'providers':sorted(providers),
                'reason':'Required import has no resolved declaration-backed dependency',
                'import_evidence':[item for item in metadata.get('import_evidence',[])
                    if item.get('required') and item.get('module','').split('.')[0]==module]})
    return {'artifact_kind':'dependency_coverage_audit', 'target_python':catalog['target_python'],
        'roots':roots, 'provenance':provenance, 'excluded':ignored, 'issues':issues,
        'selected_provisional':[{k:w[k] for k in ('name','version','filename','sha256','source')}
                                for w in sorted(selected.values(),key=lambda w:w['name'])],
        'resolution_status':'blocked' if issues else 'ready_for_pip_resolution',
        'resolver_required':True, 'legacy_import_evidence': 'import_evidence' not in metadata}


def validate_diagnostic(directory):
    """Require the original matching export, external manifest and file identities."""
    import zipfile
    directory = Path(directory).resolve()
    if any(p.is_symlink() for p in directory.rglob('*')):
        raise ValueError('Diagnostic evidence contains a symlink')
    actual = {p.relative_to(directory).as_posix():file_digest(p) for p in directory.rglob('*') if p.is_file()}
    for path in directory.parent.parent.glob('*.manifest.json'):
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if manifest.get('files') != actual:
            continue
        archive = path.with_name(path.name.removesuffix('.manifest.json')+'.zip')
        if not archive.is_file() or file_digest(archive)!=manifest.get('archive_sha256'):
            raise ValueError('Diagnostic archive identity differs')
        with zipfile.ZipFile(archive) as zipped:
            if len(zipped.namelist())!=len(actual) or set(zipped.namelist())!=set(actual):
                raise ValueError('Diagnostic archive members differ')
        catalog = json.loads((directory/'dependency-catalog.json').read_text(encoding='utf-8'))
        if catalog_identity(catalog)!=catalog['identity']:
            raise ValueError('Preserved catalog identity differs')
        profiles = []
        for profile_path in sorted((directory/'profiles').glob('*/profile.json')):
            profile = json.loads(profile_path.read_text(encoding='utf-8'))
            if profile_identity(profile)!=profile['identity'] or profile['catalog_identity']!=catalog['identity']:
                raise ValueError('Preserved profile identity differs')
            profiles.append(profile)
        health = json.loads((directory/'diagnostic.json').read_text(encoding='utf-8'))
        if len(health['tasks'])!=10 or len(profiles)!=10:
            raise ValueError('Audit requires the complete frozen ten-task evidence')
        return catalog, profiles, health, manifest['archive_sha256']
    raise ValueError('No matching immutable diagnostic export and manifest found')


def audit_environment_inputs(diagnostic_dir, output):
    from .experiments import write_json
    catalog, profiles, health, archive_sha = validate_diagnostic(diagnostic_dir)
    receipt = Path(__file__).resolve().parents[2]/'docs/cpu_repair_locked_wheels.json'
    enrichment = None
    if receipt.is_file():
        enrichment = json.loads(receipt.read_text(encoding='utf-8'))
        identity = enrichment.get('identity')
        if canonical_digest({k:v for k,v in enrichment.items() if k!='identity'})!=identity:
            raise ValueError('Public metadata inspection identity differs')
        if enrichment['source_archive_sha256']!=archive_sha:
            enrichment = None
        else:
            catalog = dict(catalog,wheels=catalog['wheels']+enrichment['wheels'])
    tasks = []
    for task, row in health['tasks'].items():
        group = json.loads((Path(diagnostic_dir)/'panels.json').read_text())['groups'][task]
        matches = [p for p in profiles if [p['repo'],p['base_commit']]==group]
        if len(matches)!=1:
            raise ValueError('Task profile group is ambiguous')
        profile = matches[0]
        metadata = profile['metadata']
        if enrichment:
            inspected = next(p for p in enrichment['snapshot_inspection']
                if (p['repo'],p['base_commit'])==(profile['repo'],profile['base_commit']))
            if any(inspected['metadata']['files'].get(name)!=sha for name,sha in metadata['files'].items()):
                raise ValueError('Public metadata differs from preserved snapshot declarations')
            metadata = inspected['metadata']
        audit = dependency_audit(metadata, catalog)
        tasks.append({'task_id':task,'repo':profile['repo'],'base_commit':profile['base_commit'],
                      'source_profile_identity':profile['identity'],'audit':audit})
    result = {'artifact_kind':'preserved_dependency_audit','source_archive_sha256':archive_sha,
        'expected_tasks':10,'tasks':tasks,'status':'complete','healthy_grading_claimed':False}
    result['public_inspection_identity'] = enrichment['identity'] if enrichment else None
    result['identity'] = canonical_digest(result)
    output = Path(output)
    if output.exists():
        raise ValueError('Audit output is immutable')
    write_json(output, result)
    return result
