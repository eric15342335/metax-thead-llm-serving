#!/usr/bin/env bash
# TP4 acceptance profile; TP2 is the documented fallback after a TP4 failure.
set -euo pipefail
H3_ROOT=${H3_ROOT:-/root/minimax-h3}
RAM_MODEL_ROOT=${RAM_MODEL_ROOT:-$H3_ROOT/model-ram}
TP=${TP:-4}
case $TP in
    4) export CUDA_VISIBLE_DEVICES=0,1,2,3 ;;
    2) export CUDA_VISIBLE_DEVICES=0,1 ;;
    *) echo 'TP must be 4 or the TP2 fallback' >&2; exit 1 ;;
esac
test -r "$RAM_MODEL_ROOT/RAM_STAGE_READY.json"
keeper=$(awk '/"pid":/ {gsub(/,/, "", $2); print $2}' "$RAM_MODEL_ROOT/RAM_STAGE_READY.json")
kill -0 "$keeper"
source "$H3_ROOT/activate"
export MACA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VIDEO_SYNC_TIMEOUT=14400
exec vllm serve "$RAM_MODEL_ROOT/FL2VA" --omni --served-model-name minimax-h3 --host 127.0.0.1 --port 8091 \
    --trust-remote-code --num-gpus "$TP" --tensor-parallel-size "$TP" \
    --usp 1 --ring 1 --text-encoder-tp-size "$TP" --vae-patch-parallel-size "$TP" \
    --vae-parallel-mode tile --vae-use-tiling \
    --diffusion-attention-backend TORCH_SDPA \
    --enable-distributed-layerwise-offload --dlo-no-use-allgather --enforce-eager
