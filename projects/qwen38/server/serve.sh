#!/bin/bash
# Serve Qwen3.8-Flash-Next from a live RAM copy with the qwen38 vllm-sail runtime (PPU, TP4).
# Usage: serve.sh RAM_DIR [extra vllm serve flags; later flags override earlier ones]
# Copied to /root/qwen38/scripts/serve.sh on the server. See ../README.md for why each flag is set.
set -euo pipefail
O=/opt/qwen38-vllm-20261022
RAM=${1:?RAM dir}
test -f "$RAM/RAM_STAGE_READY.json"
eval "$(python3 -c "import json,shlex;print(\"\n\".join(f\"export {k}={shlex.quote(v)}\" for k,v in json.load(open(\"$O/isolated-env.json\")).items()))")"
export VLLM_PLUGINS=ppu VLLM_USE_DEEP_GEMM=1 VLLM_SAIL_DENSE_BACKEND=deepgemm VLLM_SAIL_MOE_BACKEND=deepgemm
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_SAIL_USE_PLA=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
# TRITON_ATTN: PyTorch flash SDPA on PPU hangs at the vision encoder's head_dim 72 (sdpa_repro.py).
# enable_thinking false: the chat template's own default; without it the qwen3 parser assumes
# thinking is on and returns non-thinking answers in `reasoning`. Clients may still send
# chat_template_kwargs {"enable_thinking": true} per request.
exec $O/venv/bin/vllm serve "$RAM" \
  --served-model-name Qwen3.8-Flash-Next --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 4 --trust-remote-code --max-model-len auto \
  --enable-prefix-caching --max-num-seqs 256 --gpu-memory-utilization 0.90 \
  --mm-encoder-attn-backend TRITON_ATTN \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --engram-config "{\"cpu_offload\": false, \"dp_shared_memory\": false}" "${@:2}"
