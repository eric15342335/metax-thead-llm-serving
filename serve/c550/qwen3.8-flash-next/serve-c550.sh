#!/usr/bin/env bash
set -euo pipefail

RAM=${1:-/root/ram-qwen3.8-flash-next}
SPEC=${SPEC:-0}
NUM_SPEC_TOKENS=${NUM_SPEC_TOKENS:-3}
PORT=${PORT:-8000}

test -f "$RAM/RAM_STAGE_READY.json"

export MACA_PATH=/opt/maca
export MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
export CUCC_PATH=/opt/maca/tools/cu-bridge
export CUDA_PATH=/opt/maca/tools/cu-bridge
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/mxshmem/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib
export PATH=/opt/conda/bin:/opt/maca/bin:/opt/maca/mxgpu_llvm/bin:/opt/maca/ompi/bin:/opt/maca/ucx/bin:/opt/mxdriver/bin:$PATH

export VLLM_PLUGINS=fl
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200
export VLLM_FL_FLAGOS_BLACKLIST_APPEND=clone,linear,mm,mul,addmm,index,index_put_,index_select,w8a8_dynamic_per_token_linear,copy_
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

ARGS=(
  "$RAM"
  --served-model-name qwen3.8-flash-next
  --host 127.0.0.1
  --port "$PORT"
  --tensor-parallel-size 4
  --trust-remote-code
  --dtype bfloat16
  --quantization compressed-tensors
  --kv-cache-dtype auto
  --max-model-len 65536
  --gpu-memory-utilization 0.90
  --max-num-seqs 256
  --max-num-batched-tokens 8192
  --enable-prefix-caching
  --engram-config "{\"cpu_offload\": true}"
  --mamba-cache-mode align
  --compilation-config "{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"cudagraph_capture_sizes\":[1,2,4,8,16,32,64,128,256],\"max_cudagraph_capture_size\":256}"
  --mm-encoder-attn-backend FLASH_ATTN
  --reasoning-parser qwen3
  --enable-auto-tool-choice
  --tool-call-parser qwen3_xml
  --default-chat-template-kwargs "{\"enable_thinking\": false}"
  --enable-force-include-usage
  --enable-tokenizer-info-endpoint
  --enable-per-request-metrics
  --enable-prompt-tokens-details
  --enable-mfu-metrics
)

if [ "$SPEC" != "0" ]; then
  ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$NUM_SPEC_TOKENS}")
fi

exec /opt/conda/bin/python -m vllm.entrypoints.cli.main serve "${ARGS[@]}"
