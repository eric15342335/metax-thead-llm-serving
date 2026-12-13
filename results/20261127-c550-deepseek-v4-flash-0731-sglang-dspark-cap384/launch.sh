#!/bin/bash
# T3 launch with --max-running-requests 384 (cuda graphs still capped at 128)
export PATH=/opt/conda/bin:$PATH
export MACA_SMALL_PAGESIZE_ENABLE=1
export SGLANG_DSV4_INDEX_CACHE_TYPE=int8
export SGLANG_DSPARK_KERNEL_SOFTMAX_TEMP=triton
export MX_DSV4_PAGED_MQA_LOGITS_BACKEND=maca_c
export MACA_PATH=/opt/maca
export MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
export CUDA_PATH=/opt/maca/tools/cu-bridge

setsid nohup /opt/conda/bin/python -m sglang.launch_server \
  --model-path /root/dspark-cap/model-ram-0731 \
  --served-model-name deepseek-v4-flash-0731-w8a8 \
  --host 127.0.0.1 --port 8000 \
  --tp 8 \
  --trust-remote-code \
  --kv-cache-dtype bfloat16 \
  --context-length 1048576 \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 4096 \
  --cuda-graph-max-bs 128 \
  --max-running-requests 384 \
  --reasoning-parser deepseek-v4 \
  --tool-call-parser deepseekv4 \
  --enable-metrics \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path /root/dspark-cap/model-ram-0731 \
  > /root/dspark-cap/logs/sglang-dspark-cap384.log 2>&1 < /dev/null &
