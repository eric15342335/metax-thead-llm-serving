"""Pinned, resumable ModelScope downloads. Keeps every file; never cleans up."""
import concurrent.futures
import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlencode

import requests

ROOT = Path('/root/deepseek-w8a8')
MODEL = ROOT / 'model'
manifest = json.loads((ROOT / 'manifest.json').read_text())
mode = sys.argv[1]
assert mode in ('metadata', 'weights')
if mode == 'weights':
    if not json.loads((ROOT / 'control.json').read_text())['allow_download']:
        raise PermissionError('Downloads paused by user')
files = [f for f in manifest['files']
         if f['name'].endswith('.safetensors') == (mode == 'weights')]
stop = threading.Event()
lock = threading.Lock()
started = time.monotonic()
transferred = 0
last_report = 0.0
completed = []


def status(phase, **extra):
    global last_report
    elapsed = time.monotonic() - started
    data = dict(phase=phase, mode=mode, transferred_bytes=transferred,
                elapsed_seconds=elapsed, MiB_s=transferred / 1048576 / max(elapsed, 0.01),
                completed_files=completed, total_files=len(files), **extra)
    (ROOT / f'{mode}-status.json').write_text(json.dumps(data, indent=2))
    last_report = elapsed


def fetch(item):
    global transferred
    if stop.is_set():
        return
    name, size = item['name'], int(item['size'])
    assert Path(name).name == name and not name.startswith('.')
    assert len(item['sha256']) == 64
    path = MODEL / name
    assert path.resolve().parent == MODEL.resolve(), path
    offset = path.stat().st_size if path.exists() else 0
    assert offset <= size, f'Oversized existing file: {name}'
    digest = hashlib.sha256()
    if offset:
        with path.open('rb') as existing:
            for chunk in iter(lambda: existing.read(8 * 1048576), b''):
                digest.update(chunk)
    print(f'START {name} {offset}/{size}', flush=True)
    while offset < size:
        if stop.is_set():
            return
        end = min(offset + 32 * 1048576, size) - 1 if mode == 'weights' else size - 1
        url = ('https://www.modelscope.cn/api/v1/models/' + manifest['repository']
               + '/repo?' + urlencode({'Revision': item['revision'], 'FilePath': name}))
        for attempt in range(5):
            if stop.is_set():
                return
            headers = {'Accept-Encoding': 'identity'}
            ranged = mode == 'weights' or offset > 0
            if ranged:
                headers['Range'] = f'bytes={offset}-{end}'
            try:
                with requests.get(url, headers=headers, stream=True, timeout=(20, 60),
                                  proxies={'http': 'http://127.0.0.1:10809',
                                           'https': 'http://127.0.0.1:10809'}) as response:
                    response.raise_for_status()
                    if ranged:
                        expected = f'bytes {offset}-{end}/{size}'
                        if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                            raise ValueError(f'Invalid range response: {name}')
                    elif response.status_code != 200:
                        raise ValueError(f'Invalid response: {name}: {response.status_code}')
                    with path.open('ab') as output:
                        for chunk in response.iter_content(1048576):
                            if stop.is_set():
                                return
                            if offset + len(chunk) > end + 1:
                                raise ValueError(f'Excess range bytes: {name}')
                            output.write(chunk)
                            digest.update(chunk)
                            offset += len(chunk)
                            with lock:
                                transferred += len(chunk)
                                if time.monotonic() - started - last_report > 10:
                                    status('downloading')
                                    print(f'PROGRESS {transferred} bytes', flush=True)
                if offset != end + 1:
                    raise requests.ConnectionError(f'Incomplete range: {name}: {offset}/{end+1}')
                break
            except (requests.ConnectionError, requests.Timeout,
                    requests.exceptions.ChunkedEncodingError) as error:
                if offset == end + 1:
                    break  # All bytes received; final file SHA256 still must match.
                if attempt == 4:
                    stop.set()
                    raise
                print(f'RETRY {name} offset={offset} attempt={attempt+2}/5 {type(error).__name__}', flush=True)
                if stop.wait(2 ** attempt):
                    return
    assert digest.hexdigest() == item['sha256'], f'SHA256 mismatch: {name}'
    with lock:
        completed.append(name)
        status('downloading')
    print(f'VERIFIED {name} {size} {item["sha256"]}', flush=True)


MODEL.mkdir(parents=True, exist_ok=True)
try:
    with lock:
        status('starting')
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch, f) for f in files]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception:
                stop.set()
                raise
    assert len(completed) == len(files)
    with lock:
        status('verified')
except Exception as error:
    stop.set()
    with lock:
        status('failed', error=f'{type(error).__name__}: {str(error).split("?")[0]}')
    raise SystemExit(f'Download stopped: {type(error).__name__}: {str(error).split("?")[0]}')
