"""Offline fault injection: partial response must resume without duplicate bytes."""
import ast
import hashlib
import threading
import time
from pathlib import Path
from unittest.mock import patch

source = Path('/root/deepseek-w8a8/scripts/download_w8a8.py')
tree = ast.parse(source.read_text())
definitions = ast.Module(body=[n for n in tree.body if isinstance(
    n, (ast.Import, ast.ImportFrom, ast.FunctionDef))], type_ignores=[])
scope = {}
exec(compile(definitions, str(source), 'exec'), scope)
root = Path('/root/deepseek-w8a8/retry-selfcheck')
model = root / 'model'
model.mkdir(parents=True, exist_ok=True)
payload = b'0123456789'
target = model / 'synthetic.safetensors'
target.write_bytes(payload[:2])
item = dict(name=target.name, size=len(payload), sha256=hashlib.sha256(payload).hexdigest(), revision='test')
scope.update(ROOT=root, MODEL=model, manifest={'repository': 'test/repo'}, mode='weights',
             stop=threading.Event(), lock=threading.Lock(), started=time.monotonic(),
             transferred=0, last_report=0.0, completed=[], files=[item])
calls = []


class Response:
    status_code = 206

    def __init__(self, offset, broken):
        self.offset, self.broken = offset, broken
        self.headers = {'Content-Range': f'bytes {offset}-9/10'}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, size):
        if self.broken:
            yield payload[2:4]
            raise scope['requests'].exceptions.ChunkedEncodingError('Injected interruption')
        yield payload[self.offset:]


def fake_get(url, **kwargs):
    value = kwargs['headers']['Range']
    calls.append(value)
    offset = int(value.split('=')[1].split('-')[0])
    return Response(offset, len(calls) == 1)


with patch.object(scope['requests'], 'get', fake_get):
    scope['fetch'](item)
assert calls == ['bytes=2-9', 'bytes=4-9'], calls
assert target.read_bytes() == payload
assert scope['completed'] == [target.name]
print('RETRY_FAULT_INJECTION_PASS: resumed at byte4; no duplicate bytes; SHA256 verified')
