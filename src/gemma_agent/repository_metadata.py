"""Bounded static package-layout, setup declaration and import inspection."""

import ast
import operator
from pathlib import Path
import re


def target_python_condition(node):
    """Resolve simple version guards for the pinned Python 3.12.13 interpreter."""
    if not isinstance(node,ast.Compare) or len(node.ops)!=1:
        return None
    left=node.left
    version=(3,12,13,'final',0)
    if isinstance(left,ast.Subscript):
        if ast.unparse(left.value)!='sys.version_info':
            return None
        try:
            if isinstance(left.slice,ast.Slice):
                lower=ast.literal_eval(left.slice.lower) if left.slice.lower else None
                upper=ast.literal_eval(left.slice.upper) if left.slice.upper else None
                step=ast.literal_eval(left.slice.step) if left.slice.step else None
                version=version[slice(lower,upper,step)]
            else:
                version=version[ast.literal_eval(left.slice)]
        except (ValueError,TypeError,IndexError):
            return None
    elif ast.unparse(left)!='sys.version_info':
        return None
    operation={ast.Gt:operator.gt,ast.GtE:operator.ge,ast.Lt:operator.lt,
        ast.LtE:operator.le,ast.Eq:operator.eq,ast.NotEq:operator.ne}.get(type(node.ops[0]))
    if operation is None:
        return None
    try:
        return operation(version,ast.literal_eval(node.comparators[0]))
    except (ValueError,TypeError):
        return None


def dependency_group_requirements(groups):
    """Expand PEP 735 groups while retaining the declaring group and include path."""
    if not isinstance(groups,dict):
        raise ValueError('Dependency groups must be a table')
    normalized={}
    for name,items in groups.items():
        if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?',name):
            raise ValueError('Invalid dependency group name')
        key=re.sub(r'[-_.]+','-',name).lower()
        if key in normalized or not isinstance(items,list):
            raise ValueError('Ambiguous or malformed dependency group')
        normalized[key]=(name,items)
    result=[]
    def expand(name,parents):
        key=re.sub(r'[-_.]+','-',name).lower()
        if key in parents or key not in normalized or len(parents)>=32:
            raise ValueError('Missing or cyclic dependency group include')
        original,items=normalized[key]
        for item in items:
            if isinstance(item,str) and item.strip():
                result.append((item,original,list(parents)))
                if len(result)>4096:
                    raise ValueError('Dependency group expansion exceeds its bound')
            elif isinstance(item,dict) and set(item)=={'include-group'} and isinstance(item['include-group'],str):
                expand(item['include-group'],parents+[key])
            else:
                raise ValueError('Unsupported dependency group entry')
    for name in groups:
        expand(name,[])
    return result


def static_setup(source):
    """Resolve literal setup arguments without importing or executing setup.py."""
    tree = ast.parse(source)
    values = {}
    def literal(node):
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return literal(node.left) + literal(node.right)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [literal(item) for item in node.elts]
        if isinstance(node, ast.Dict):
            return {literal(k): literal(v) for k, v in zip(node.keys, node.values)}
        return ast.literal_eval(node)
    result = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = literal(node.value)
            except (ValueError, KeyError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = value
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            name = getattr(call.func, 'id', None) or getattr(call.func, 'attr', None)
            if name == 'setup':
                for keyword in call.keywords:
                    if keyword.arg in ('name', 'install_requires', 'extras_require', 'python_requires', 'package_dir', 'packages'):
                        try:
                            result[keyword.arg] = literal(keyword.value)
                        except (ValueError, KeyError, TypeError):
                            result.setdefault('unresolved', []).append(keyword.arg)
    return result


def package_layout(workspace, project_name, pyproject, setup):
    """Return package-parent paths, never the package directories themselves."""
    workspace = Path(workspace).resolve()
    roots = {}
    candidates = []
    setuptools = pyproject.get('tool', {}).get('setuptools', {})
    for mapping in (setuptools.get('package-dir', {}), setup.get('package_dir', {})):
        for package, value in mapping.items():
            parent = Path(value or '.')
            for _ in package.split('.') if package else []:
                parent = parent.parent
            candidates.append(parent.as_posix())
    for entry in pyproject.get('tool', {}).get('poetry', {}).get('packages', []):
        candidates.append(entry.get('from', '.'))
    candidates += ['.', 'src']
    declared = project_name.replace('-', '_').replace('.', '_') if project_name else None
    root_modules = {declared}
    for packages in (setuptools.get('packages', []), setup.get('packages', [])):
        if isinstance(packages, list):
            root_modules.update(package.split('.')[0] for package in packages)
        elif isinstance(packages, dict):
            candidates.extend(packages.get('find', {}).get('where', []))
    for entry in pyproject.get('tool', {}).get('poetry', {}).get('packages', []):
        root_modules.add(entry.get('include', '').split('/')[0])
    for relative in dict.fromkeys(candidates):
        parent = (workspace / relative).resolve()
        if not parent.is_relative_to(workspace) or parent.is_symlink():
            raise ValueError('Declared source root escapes the workspace')
        if not parent.is_dir():
            continue
        packages = [p.name for p in sorted(parent.iterdir())
                    if p.is_dir() and not p.is_symlink() and p.name.isidentifier()
                    and (p / '__init__.py').is_file()]
        if parent == workspace:
            packages = [name for name in packages if name in root_modules]
        else:
            packages = [name for name in packages if name not in ('tests', 'test', 'benchmarks')]
        if packages:
            roots[parent.relative_to(workspace).as_posix()] = packages
    if not roots:
        raise ValueError('No validated package-parent layout was found')
    return list(roots), sorted({module for modules in roots.values() for module in modules})


class ImportEvidence(ast.NodeVisitor):
    def __init__(self, filename, is_test):
        self.filename = filename
        self.is_test = is_test
        self.context = 'eager'
        self.records = []

    def scoped(self, nodes, context):
        previous = self.context
        self.context = context
        for node in nodes:
            self.visit(node)
        self.context = previous

    def visit_FunctionDef(self, node):
        self.scoped(node.body, self.context if self.context in ('typing', 'optional', 'inactive_python') else 'deferred')

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_If(self, node):
        typing = ast.unparse(node.test) in ('TYPE_CHECKING', 'typing.TYPE_CHECKING')
        active=target_python_condition(node.test)
        self.scoped(node.body, 'typing' if typing else 'inactive_python' if active is False else self.context)
        self.scoped(node.orelse, 'inactive_python' if active is True else self.context)

    def visit_Try(self, node):
        guarded = any(handler.type and any(isinstance(part, ast.Name) and
            part.id in ('ImportError', 'ModuleNotFoundError') for part in ast.walk(handler.type))
            for handler in node.handlers)
        self.scoped(node.body, 'optional' if guarded else self.context)
        for handler in node.handlers:
            self.scoped(handler.body, self.context)
        self.scoped(node.orelse + node.finalbody, self.context)

    def visit_Import(self, node):
        for alias in node.names:
            self.record(node, alias.name, 0)

    def visit_ImportFrom(self, node):
        self.record(node, node.module or '', node.level)
        for alias in node.names:
            if alias.name != '*':
                self.record(node, '.'.join(filter(None, (node.module, alias.name))), node.level)

    def record(self, node, module, level):
        required = self.context == 'eager' or (self.is_test and self.context == 'deferred')
        self.records.append({'file': self.filename, 'line': node.lineno, 'module': module,
            'level': level, 'context': self.context, 'selected_test': self.is_test,
            'required': required, 'reason': 'selected test or eager import' if required else self.context + ' import'})


def scan_imports(workspace, test_files, source_roots):
    workspace = Path(workspace).resolve()
    pending = []
    if test_files is None:
        pending = sorted(workspace.rglob('*.py'))
    else:
        for filename in sorted(set(test_files)):
            target = (workspace / filename).resolve()
            if not target.is_relative_to(workspace):
                raise ValueError('Dependency scan target escapes the workspace')
            pending.append(target)
            for parent in (target.parent, *target.parent.parents):
                if parent.is_relative_to(workspace):
                    pending.append(parent / 'conftest.py')
        pending.append(workspace / 'conftest.py')
    records, seen, size = [], set(), 0
    while pending:
        path = pending.pop(0)
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        relative = path.relative_to(workspace)
        if path.is_symlink() or any(p.startswith('.') or p in ('docs', 'examples', 'build', 'dist', 'venv') for p in relative.parts):
            continue
        size += path.stat().st_size
        if len(seen) > 8000 or size > 30*1024*1024:
            raise ValueError('Static dependency scan exceeds its bound')
        try:
            tree = ast.parse(path.read_text(encoding='utf-8'))
        except (SyntaxError, UnicodeError):
            continue
        is_test = relative.parts[0] in ('tests', 'test') or path.name == 'conftest.py'
        visitor = ImportEvidence(relative.as_posix(), is_test)
        visitor.visit(tree)
        records.extend(visitor.records)
        for item in visitor.records:
            if not item['required'] or test_files is None:
                continue
            module = item['module'].split('.') if item['module'] else []
            bases = [workspace / root for root in source_roots]
            if item['level']:
                base = path.parent
                for _ in range(item['level'] - 1):
                    base = base.parent
                bases = [base]
            for base in bases:
                candidate = base.joinpath(*module)
                for dependency in (candidate.with_suffix('.py'), candidate / '__init__.py'):
                    if dependency.is_file() and dependency.resolve().is_relative_to(workspace):
                        pending.append(dependency)
    imports = sorted({r['module'].split('.')[0] for r in records if r['required'] and not r['level'] and r['module']})
    return imports, records
