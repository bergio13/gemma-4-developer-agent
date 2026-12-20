"""Build the A31-Direct source-location pilot from its frozen control."""

from pathlib import Path
import json
import shutil

import yaml

from .config import load_yaml, validate

RETRIEVE = 'A31-Retrieve'
DIRECT_IDENTITY = '4dfd965a3e97b03119168e6e71937c86145a9135f4b6cd72424ba14037540d39'
SKILL = 'source-location'
SCRIPT = 'scripts/locate.py'
SKILL_PATH = f'skills/{SKILL}'
ASSETS = Path(__file__).parent / 'assets' / SKILL
RETRIEVAL_INSTRUCTION = (
    'If the issue has no clear source path or a first bounded literal search '
    'does not identify a likely implementation, load the source-location skill '
    'and run it once with a compact query of issue terms. Use the returned line '
    'ranges for narrow reads and confirm the relevant caller before editing. '
    'If the results are weak, continue with targeted native tools.'
)


def build_candidate(direct_source: Path, destination: Path) -> Path:
    """Create a fresh source tree and retain the control's native tools and budget."""
    direct_source = Path(direct_source).resolve()
    destination = Path(destination)
    if destination.resolve().is_relative_to(direct_source):
        raise ValueError('Candidate destination must be outside the Direct source')
    if validate(direct_source)['identity'] != DIRECT_IDENTITY:
        raise ValueError('A31-Direct source differs from the frozen control')
    agent = load_yaml(direct_source, 'agent.yaml')
    first_edit = '\nAs soon as the intended behavior'
    if agent['instruction'].count(first_edit) != 1:
        raise ValueError('A31-Direct source-location instruction boundary changed')
    agent['instruction'] = agent['instruction'].replace(
        first_edit, f'\n{RETRIEVAL_INSTRUCTION}{first_edit}', 1)
    agent['skills'] = [SKILL_PATH]
    skill_files = {name: (ASSETS / name).read_bytes() for name in ('SKILL.md', SCRIPT)}

    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'agent.yaml').write_bytes(yaml.safe_dump(agent, sort_keys=False).encode('utf-8'))
    shutil.copyfile(direct_source / 'eval_config.yaml', destination / 'eval_config.yaml')
    for name, contents in skill_files.items():
        target = destination / SKILL_PATH / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)
    validate(destination)
    return destination


async def check_transport(skill_tools, tool_context, root):
    """Exercise the declared skill through the official sandbox transport."""
    loaded = await skill_tools['load_skill'].run_async(
        args={'skill_name': SKILL}, tool_context=tool_context)
    if loaded.get('skill_name') != SKILL or loaded.get('error'):
        raise RuntimeError(f'Source-location skill could not be loaded: {loaded}')
    payload = {'skill_name': SKILL, 'file_path': SCRIPT,
               'args': ['--root', root, '--query', 'def anchor module.py']}
    response = await skill_tools['run_skill_script'].run_async(args=payload, tool_context=tool_context)
    stdout = response.get('stdout', '')
    if response.get('status') != 'success' or not stdout or len(stdout.encode()) > 4201:
        raise RuntimeError(f'Source-location skill transport failed: {response}')
    parsed = json.loads(stdout)
    if not any(excerpt['path'] == 'module.py' and excerpt['start_line'] == 1
               and 'def anchor():' in excerpt['text'] for excerpt in parsed['excerpts']):
        raise RuntimeError('Source-location transport missed the fixture implementation')
    if any(excerpt['path'].startswith('.adk_exec_') for excerpt in parsed['excerpts']):
        raise RuntimeError('Source-location transport returned the tool wrapper')
    return {'loaded': True, 'script': SCRIPT, 'fixture_found': True, 'result': parsed}
