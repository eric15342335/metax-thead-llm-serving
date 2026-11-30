#!/usr/bin/env bash
set -euo pipefail

test -f "${PPU_SDK:-/usr/local/PPU_SDK}/envsetup.sh" && source "${PPU_SDK:-/usr/local/PPU_SDK}/envsetup.sh"
test -f "${PCCL_PATH:-/usr/local/pccl}/envsetup.sh" && source "${PCCL_PATH:-/usr/local/pccl}/envsetup.sh"
export UMD_PLATFORM_TYPE=1
export HGGC_DRIVER_CANDIDATE=UMD

mkdir -p /root/glm-ppu-spec/logs /root/glm-ppu-spec/caches /root/glm-ppu-spec/tmp
export HF_HOME=/root/glm-ppu-spec/caches/huggingface
export TRITON_CACHE_DIR=/root/glm-ppu-spec/caches/triton
export TILELANG_CACHE_DIR=/root/glm-ppu-spec/caches/tilelang
export SGLANG_JIT_CACHE_DIR=/root/glm-ppu-spec/caches/sglang-jit
export TMPDIR=/root/glm-ppu-spec/tmp
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0  # skip exhaustive 16384-shape precompile (~145 h on PPU); compile on demand

exec python3 -m sglang.launch_server \
  --model-path /root/glm-ppu-spec/model-ram-glm53 \
  --served-model-name glm-5.3-flash-w8a8 \
  --host 0.0.0.0 \
  --port 8000 \
  --tp-size 4 \
  --trust-remote-code \
  --context-length 131072 \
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
  --max-running-requests 16 \
  --max-mamba-cache-size 80 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --disable-prefill-cuda-graph \
  --enable-metrics
