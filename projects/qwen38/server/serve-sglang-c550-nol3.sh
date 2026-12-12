#!/usr/bin/env bash
set -euo pipefail

# Qwen3.8-Flash-Next W8A8 INT8 under SGLang 0.5.21 on 4x MetaX C550 (64 GiB HBM, 699 GiB cgroup RAM).
# Tuned from GLM-5.3-Flash v3 SGLang profile; GLM/KDA/DSA/DSPARK/DCP/shared_ram_hicache flags dropped.
# Same as serve-sglang-c550.sh but without the HiCache L3 (file) storage backend: L2 (pinned RAM)
# stays on, only the --hicache-storage-backend tier is removed. /dev/shm/hicache-l3 filled the
# whole 699G tmpfs by 12 December 2026 from past runs' leftovers.

PROFILE_ENV=${PROFILE_ENV:-}
if [ -n "$PROFILE_ENV" ] && [ -f "$PROFILE_ENV" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$PROFILE_ENV"
  set +a
fi

MODEL_PATH=${MODEL_PATH:-/root/ram-qwen3.8-flash-next}
SERVED_NAME=${SERVED_NAME:-qwen3.8-flash-next}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
TP_SIZE=${TP_SIZE:-4}
EP_SIZE=${EP_SIZE:-1}

CONTEXT_LEN=${CONTEXT_LEN:-262144}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-64}
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-4096}
MAX_MAMBA=${MAX_MAMBA:-320}
CUDA_GRAPH_MAX_BS_DECODE=${CUDA_GRAPH_MAX_BS_DECODE:-}
CUDA_GRAPH_BS_DECODE=${CUDA_GRAPH_BS_DECODE:-"1 2 4 8 16 32 64"}
ENABLE_PRIORITY_SCHEDULING=${ENABLE_PRIORITY_SCHEDULING:-0}
KV_DTYPE=${KV_DTYPE:-fp8_e4m3}
SGLANG_QSA_USE_EXTERNAL_KERNEL=${SGLANG_QSA_USE_EXTERNAL_KERNEL:-0}

# HiCache L2 only now: 221 GiB staged weights + ~141 GB L2 (4*24 KV + 4*11.2 Mamba) + ~35 GiB
# runtime/PLE <= ~400 GiB of the 699 GiB cgroup. No L3 tier, so no /dev/shm usage from HiCache.
HICACHE=${HICACHE:-1}
HICACHE_SIZE_GB=${HICACHE_SIZE_GB:-24}

# Speculative decoding: 0 = off, 1 = NEXTN MTP (shipped inside checkpoint).
SPEC=${SPEC:-0}
ADAPTIVE_SPEC=${ADAPTIVE_SPEC:-0}
SPEC_STEPS=${SPEC_STEPS:-1}
SPEC_DRAFT_TOKENS=${SPEC_DRAFT_TOKENS:-2}
ADAPTIVE_SPEC_CFG=${ADAPTIVE_SPEC_CFG:-/root/qwen38/qwen3.8-flash-adaptive-spec.json}

LOG_DIR=${LOG_DIR:-/root/qwen38/logs}
mkdir -p "$LOG_DIR" /root/.cache/{tmp,huggingface,torchinductor,triton,cuda,tilelang}

ENV_ARGS=(
  NO_PROXY=127.0.0.1,localhost
  no_proxy=127.0.0.1,localhost
  PATH="/opt/conda/bin:$PATH"
  LD_LIBRARY_PATH="/opt/maca-3.10.1/ompi/lib:${LD_LIBRARY_PATH:-}"
  MACA_PATH=/opt/maca-3.10.1
  MACA_SMALL_PAGESIZE_ENABLE=1
  CUDA_HOME=/opt/maca/tools/cu-bridge
  MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
  SGLANG_GDN_CHUNK_H_NUM_STAGES=1
  SGLANG_QSA_USE_EXTERNAL_KERNEL="$SGLANG_QSA_USE_EXTERNAL_KERNEL"
  MX_ENABLE_FUSE_SILUMUL_QUANT=1
  TMPDIR=/root/.cache/tmp
  HF_HOME=/root/.cache/huggingface
  XDG_CACHE_HOME=/root/.cache
  TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor
  TRITON_CACHE_DIR=/root/.cache/triton
  CUDA_CACHE_PATH=/root/.cache/cuda
  TILELANG_CACHE_DIR=/root/.cache/tilelang
)

SGLANG_ARGS=(
  --model-path "$MODEL_PATH"
  --served-model-name "$SERVED_NAME"
  --tp "$TP_SIZE"
  --host "$HOST"
  --port "$PORT"
  --trust-remote-code
  --context-length "$CONTEXT_LEN"
  --mem-fraction-static "$GPU_MEM_UTIL"
  --max-running-requests "$MAX_NUM_SEQS"
  --chunked-prefill-size "$MAX_BATCHED_TOKENS"
  --kv-cache-dtype "$KV_DTYPE"
  --max-mamba-cache-size "$MAX_MAMBA"
  --mamba-ssm-dtype bfloat16
  --mamba-max-states-per-path 2
  --reasoning-parser qwen3
  --tool-call-parser qwen3_coder
  --default-chat-template-kwargs '{"enable_thinking":true}'
  --sampling-defaults model
  --enable-metrics
  --enable-metrics-for-all-schedulers
  --enable-cache-report
  --enable-request-time-stats-logging
  --enable-mfu-metrics
  --decode-log-interval 10
  --gc-warning-threshold-secs 0.5
  --soft-watchdog-timeout 60
  --log-requests
  --log-requests-level 1
  --uvicorn-access-log-exclude-prefixes /metrics /health
)

if [ "$HICACHE" = 1 ]; then
  SGLANG_ARGS+=(
    --enable-hierarchical-cache
    --hicache-size "$HICACHE_SIZE_GB"
    --hicache-host-memory-mode cache
    --hicache-write-policy write_through_selective
    --hicache-io-backend direct
  )
fi

if [ -n "$CUDA_GRAPH_MAX_BS_DECODE" ]; then
  SGLANG_ARGS+=(--cuda-graph-max-bs-decode "$CUDA_GRAPH_MAX_BS_DECODE")
else
  # shellcheck disable=SC2206
  SGLANG_ARGS+=(--cuda-graph-bs-decode $CUDA_GRAPH_BS_DECODE)
fi

if [ "$ENABLE_PRIORITY_SCHEDULING" = 1 ]; then
  SGLANG_ARGS+=(--enable-priority-scheduling --default-priority-value 0)
fi

if [ "$EP_SIZE" -gt 1 ]; then
  SGLANG_ARGS+=(--ep "$EP_SIZE")
fi

if [ "$SPEC" != 0 ]; then
  SGLANG_ARGS+=(
    --speculative-algorithm NEXTN
    --speculative-eagle-topk 1
    --speculative-num-steps "$SPEC_STEPS"
    --speculative-num-draft-tokens "$SPEC_DRAFT_TOKENS"
    --enable-linear-replayssm-spec
  )
  if [ "$ADAPTIVE_SPEC" = 1 ]; then
    SGLANG_ARGS+=(
      --speculative-adaptive
      --speculative-adaptive-config "$ADAPTIVE_SPEC_CFG"
    )
  fi
fi

STAMP=$(date +%Y%m%d-%H%M%S)
LOG_FILE="$LOG_DIR/sglang-ep${EP_SIZE}-spec${SPEC}-$STAMP.log"
echo "Starting SGLang (TP=$TP_SIZE, EP=$EP_SIZE, SPEC=$SPEC, KV=$KV_DTYPE, HICACHE=$HICACHE) -> $LOG_FILE"
exec env "${ENV_ARGS[@]}" /opt/conda/bin/python -m sglang.launch_server "${SGLANG_ARGS[@]}" "$@" 2>&1 | tee -a "$LOG_FILE"
