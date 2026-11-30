#!/usr/bin/env bash
# Based on MetaX's TP8/BF16-KV DeepSeek-V4 deployment command.
# Conservative first inference: short context, eager execution, no speculation.
set -euo pipefail
cd /root/deepseek-w8a8
export TMPDIR=/root/.cache/tmp
export HF_HOME=/root/.cache/huggingface
export XDG_CACHE_HOME=/root/.cache
export TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor
export TRITON_CACHE_DIR=/root/.cache/triton
export CUDA_CACHE_PATH=/root/.cache/cuda
export TILELANG_CACHE_DIR=/root/.cache/tilelang
export TILELANG_CLEANUP_TEMP_FILES=0
export MACA_SMALL_PAGESIZE_ENABLE=1
mkdir -p "$TMPDIR" "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TILELANG_CACHE_DIR"
python - <<'PY'
import json
from pathlib import Path
p=Path('/root/deepseek-w8a8')
if not json.loads((p/'control.json').read_text())['allow_inference']:
    raise PermissionError('Inference paused by user')
assert json.loads((p/'metadata-status.json').read_text())['phase']=='verified'
assert json.loads((p/'weights-status.json').read_text())['phase']=='verified'
PY
exec vllm serve /root/deepseek-w8a8/model-ram-20261027-2118 \
  --served-model-name deepseek-v4-flash-w8a8 \
  --tensor-parallel-size 8 --distributed-executor-backend mp \
  --quantization compressed-tensors --dtype bfloat16 --kv-cache-dtype bfloat16 \
  --block-size 256 --gpu-memory-utilization 0.85 \
  --tokenizer-mode deepseek_v4 --trust-remote-code \
  --max-model-len 1048576 --max-num-seqs 4 --max-num-batched-tokens 4096 \
  --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}" --reasoning-parser deepseek_v4 --no-enable-prefix-caching --host 127.0.0.1 --port 8000
