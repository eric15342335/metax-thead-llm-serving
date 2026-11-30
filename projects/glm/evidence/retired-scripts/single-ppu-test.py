"""Authorized single-PPU allocation test; frozen launchers remain intact."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/root/glm-ppu-validation')
launcher = Path('/opt/glm-flash/resume-mhc-r4/default_resume_mhc_r4.py')
spec = importlib.util.spec_from_file_location('saved_launcher', launcher)
saved = importlib.util.module_from_spec(spec)
spec.loader.exec_module(saved)
module, contract, bundle, runtime, python = saved.baseline()
env = saved.environment(module, contract, runtime, os.environ)
for key in list(env):
    if 'CACHE' in key or key == 'TORCH_EXTENSIONS_DIR':
        env[key] = str(ROOT / 'caches' / key.lower())
env.update(HOME='/root', HF_HOME=str(ROOT / 'caches/huggingface'), TMPDIR=str(ROOT / 'tmp'))
(ROOT / 'tmp').mkdir(exist_ok=True)
command = saved.command(python, ROOT / 'models', '8000')
command[command.index('--tp-size') + 1] = '1'
command[command.index('--context-length') + 1] = '4096'
command[command.index('--host') + 1] = '127.0.0.1'
extra = command.index('--model-loader-extra-config')
command = command[:extra] + command[extra + 2:]
real_weights = '--real-weights' in sys.argv
if real_weights:
    assert json.loads((ROOT / 'download-complete.json').read_text())['all_sha256_verified'] is True
command += ['--load-format', 'safetensors' if real_weights else 'dummy', '--disable-cuda-graph', '--max-running-requests', '1']
assert command[command.index('--tp-size') + 1] == '1'
assert '--load-format' in command
(ROOT / ('real-ppu-command.json' if real_weights else 'single-ppu-command.json')).write_text(json.dumps({'command': command, 'dummy_weights': not real_weights}, indent=2))
print(json.dumps({'command': command, 'dummy_weights': not real_weights}), flush=True)
result = subprocess.run(command, env=env, cwd='/root', timeout=600)
if real_weights:
    log = (ROOT / 'real-test.log').read_text(errors='replace')
    (ROOT / 'real-test-result.json').write_text(json.dumps({'returncode': result.returncode, 'allocation_oom_seen': 'torch.OutOfMemoryError' in log, 'full_inference_validated': False}, indent=2))
raise SystemExit(result.returncode)
