#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/conda/bin:$PATH"
export MACA_SMALL_PAGESIZE_ENABLE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8
exec /opt/conda/bin/python -m sglang.launch_server \
  --model-path /root/deepseek-sglang/model-ram-0731 \
  --served-model-name deepseek-v4-flash-0731-w8a8 \
  --host 127.0.0.1 \
  --port 8000 \
  --tp 8 \
  --trust-remote-code \
  --enable-metrics \
  --reasoning-parser deepseek-v4 \
  --tool-call-parser deepseekv4 \
  --kv-cache-dtype bfloat16 \
  --context-length 1048576 \
  --mem-fraction-static 0.88 \
  --max-running-requests 384 \
  --chunked-prefill-size 4096 \
  --disable-prefill-cuda-graph \
  --dist-timeout 1800 \
  --watchdog-timeout 1800
