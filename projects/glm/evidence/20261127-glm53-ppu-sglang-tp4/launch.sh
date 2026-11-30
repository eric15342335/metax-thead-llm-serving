#!/usr/bin/env bash
set -euo pipefail

test -f "${PPU_SDK:-/usr/local/PPU_SDK}/envsetup.sh" && source "${PPU_SDK:-/usr/local/PPU_SDK}/envsetup.sh"
test -f "${PCCL_PATH:-/usr/local/pccl}/envsetup.sh" && source "${PCCL_PATH:-/usr/local/pccl}/envsetup.sh"
export UMD_PLATFORM_TYPE=1
export HGGC_DRIVER_CANDIDATE=UMD

mkdir -p /root/glm-ppu/logs /root/glm-ppu/caches /root/glm-ppu/tmp
export HF_HOME=/root/glm-ppu/caches/huggingface
export TRITON_CACHE_DIR=/root/glm-ppu/caches/triton
export TILELANG_CACHE_DIR=/root/glm-ppu/caches/tilelang
export SGLANG_JIT_CACHE_DIR=/root/glm-ppu/caches/sglang-jit
export TMPDIR=/root/glm-ppu/tmp
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0  # skip exhaustive 16384-shape precompile (~145 h on PPU); compile on demand

exec python3 -m sglang.launch_server \
  --model-path /root/glm-ppu/model-ram-glm53 \
  --served-model-name glm-5.3-flash-w8a8 \
  --host 0.0.0.0 \
  --port 8000 \
  --tp-size 4 \
  --trust-remote-code \
  --context-length 262144 \
  --quantization w8a8_int8 \
  --kv-cache-dtype bfloat16 \
  --attention-backend dsa \
  --dsa-prefill-backend tilelang \
  --dsa-decode-backend tilelang \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --disable-custom-all-reduce \
  --disable-shared-experts-fusion \
  --weight-loader-disable-mmap \
  --model-loader-extra-config '{"num_threads": 2}' \
  --mem-fraction-static 0.90 \
  --max-running-requests 128 \
  --cuda-graph-max-bs-decode 128 \
  --max-mamba-cache-size 256 \
  --enable-metrics
