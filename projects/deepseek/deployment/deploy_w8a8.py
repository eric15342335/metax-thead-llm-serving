"""Download verified weights, serve with vendor vLLM, send one inference request."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path('/root/deepseek-w8a8')
server = None


def status(phase, **fields):
    data = dict(phase=phase, unix_time=time.time(), **fields)
    (ROOT / 'deployment-status.json').write_text(json.dumps(data, indent=2))
    print(json.dumps(data), flush=True)


try:
    assert json.loads((ROOT / 'metadata-status.json').read_text())['phase'] == 'verified'
    assert json.loads((ROOT / 'loader-config-result.json').read_text())['ok']
    if not json.loads((ROOT / 'control.json').read_text())['allow_download']:
        raise PermissionError('Downloads paused by user')
    status('downloading_weights')
    subprocess.run([sys.executable, str(ROOT / 'scripts/download_w8a8.py'), 'weights'], check=True)
    if not json.loads((ROOT / 'control.json').read_text())['allow_inference']:
        status('weights_ready_waiting_for_gpu')
        raise SystemExit(0)
    # Recheck immediately before launch, since the download can take hours.
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 8000))
    status('starting_inference')
    with (ROOT / 'logs/server.log').open('a') as log:
        server = subprocess.Popen(['/bin/bash', str(ROOT / 'scripts/serve_w8a8.sh')],
                                  stdout=log, stderr=subprocess.STDOUT,
                                  cwd=ROOT, start_new_session=True)
    status('loading_model', server_pid=server.pid)
    client = requests.Session()
    client.trust_env = False  # Loopback health/inference calls must stay on loopback.
    deadline = time.monotonic() + 7200
    while True:
        if server.poll() is not None:
            raise RuntimeError(f'vLLM exited with status {server.returncode}; see logs/server.log')
        try:
            ready = client.get('http://127.0.0.1:8000/health', timeout=3)
        except requests.ConnectionError:
            ready = None  # Expected while the model is loading.
        if ready is not None and ready.status_code == 200:
            break
        if time.monotonic() > deadline:
            raise TimeoutError('vLLM did not become ready within 2 hours')
        time.sleep(5)
    status('testing_inference', server_pid=server.pid)
    response = client.post('http://127.0.0.1:8000/v1/completions', json={
        'model': 'deepseek-v4-flash-w8a8',
        'prompt': 'Complete the arithmetic expression: 2 + 2 =',
        'max_tokens': 32, 'temperature': 0,
    }, timeout=180)
    response.raise_for_status()
    answer = response.json()
    (ROOT / 'inference-response.json').write_text(json.dumps(answer, indent=2))
    assert answer['usage']['completion_tokens'] > 0
    assert any(choice.get('text', '').strip() for choice in answer['choices'])
    status('serving', server_pid=server.pid, endpoint='http://127.0.0.1:8000',
           completion_tokens=answer['usage']['completion_tokens'])
    code = server.wait()
    if code:
        raise RuntimeError(f'vLLM exited with status {code}')
    status('server_exited', returncode=code)
except Exception as error:
    status('failed', error_type=type(error).__name__, error=str(error).split('?')[0])
    if server is not None and server.poll() is None:
        # Terminate only our own process group, never files or other services.
        import signal
        os.killpg(server.pid, signal.SIGTERM)
    raise SystemExit(1)
