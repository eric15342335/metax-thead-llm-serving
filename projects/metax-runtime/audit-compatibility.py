"""Compare V4.1's direct torch operator references with pinned mcoplib source."""
import hashlib
import ast
import json
import re
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent

def sources(archive):
    with tarfile.open(root / archive) as tar:
        return {m.name.split('/', 1)[1]: tar.extractfile(m).read().decode('utf-8', errors='replace')
                for m in tar.getmembers() if m.isfile() and m.name.endswith(('.py', '.cu', '.cpp', '.h', '.cuh'))}

plugin = sources('plugin-7031727.tar.gz')
mcop = sources('mcoplib-1089e4b.tar.gz')
assert any('deepseek_v41' in p for p in plugin)
refs = {}
calls = {}
for path, source in plugin.items():
    if 'deepseek_v41/' in path:
        for namespace, name in re.findall(r'torch\.ops\.([A-Za-z_][\w]*)\.([A-Za-z_][\w]*)', source):
            refs.setdefault(f'{namespace}.{name}', []).append(path)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                symbol = ast.unparse(node.func)
                if symbol.startswith('torch.ops.'):
                    calls.setdefault(symbol.removeprefix('torch.ops.'), []).append({
                        'path': path, 'line': node.lineno, 'positional_args': len(node.args),
                        'keywords': [k.arg for k in node.keywords]})
schemas = {}
for path, source in mcop.items():
    if path.endswith('torch_bindings.cpp'):
        for match in re.finditer(r'ops\.def\(\s*((?:"(?:[^"\\]|\\.)*"\s*)+)\)', source):
            schema = ''.join(ast.literal_eval(s) for s in re.findall(r'"(?:[^"\\]|\\.)*"', match.group(1)))
            schemas.setdefault(schema.split('(', 1)[0], []).append({'path': path, 'schema': schema})
result = []
for symbol, callers in sorted(refs.items()):
    name = symbol.split('.', 1)[1]
    providers = [path for path, source in mcop.items()
                 if re.search(r'\b' + re.escape(name) + r'\b', source)]
    result.append({'symbol': symbol, 'callers': sorted(set(callers)), 'calls': calls.get(symbol, []),
                   'mcop_source_mentions': providers, 'candidate_schemas': schemas.get(name, [])})
report = {
    'scope': 'Static name presence only; not signature, ABI, numerical or GPU validation. Operators may be provided by other packages.',
    'mcop_commit': '1089e4bafb1096cc1faf41dc683b2d35ca577a15',
    'plugin_commit': '703172700abbd84143e530c7c4a723e06619327a',
    'mcop_declared_version': re.search(r'mcoplib_version\s*=\s*"([^"]+)"', mcop['setup.py']).group(1),
    'operators': result,
    'archive_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.tar.gz')},
}
assert report['mcop_declared_version'] == '0.4.15'
assert refs, 'No V4.1 operator references found'
(root / 'compatibility-static.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps({'direct_operator_count': len(result), 'names_absent_from_mcop': [r['symbol'] for r in result if not r['mcop_source_mentions']]}))
