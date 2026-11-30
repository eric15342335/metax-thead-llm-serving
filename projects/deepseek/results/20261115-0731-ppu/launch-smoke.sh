#!/usr/bin/env bash
set -euo pipefail
cd /root/deepseek-ppu
until [ -r model-ram/RAM_STAGE_READY.json ]; do
    kill -0 8727
    sleep 15
done
kill -0 8727
source /usr/local/PPU_SDK/envsetup.sh cuda
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=/root/.cache/huggingface TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions
export SGLANG_SAIL_USE_ACEXT_CUDA=1 SGLANG_SAIL_DEEPGEMM_DENSE=0 SGLANG_SAIL_DEEPGEMM_MOE=0
set -x
exec python3 -B -m sglang.launch_server --model-path /root/deepseek-ppu/model-ram --served-model-name deepseek-v4-flash-0731-w8a8 --tp-size 4 --context-length 4096 --max-running-requests 1 --mem-fraction-static 0.90 --host 127.0.0.1 --port 8000 --trust-remote-code --quantization w8a8_int8 --dtype bfloat16 --kv-cache-dtype bfloat16 --disable-overlap-schedule --disable-custom-all-reduce --disable-shared-experts-fusion --disable-cuda-graph --moe-runner-backend acext --reasoning-parser deepseek-v4 --tool-call-parser deepseekv4 --enable-metrics --chunked-prefill-size 4096 --dist-timeout 1800 --watchdog-timeout 1800
