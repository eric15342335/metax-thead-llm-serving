#!/bin/sh
# Run A with the prefill CUDA graph left on (SGLang's default), to measure what
# --disable-prefill-cuda-graph costs in time to first token. Prefill graph batch
# sizes are capped to the decode list so capture time stays comparable.
setsid nohup env \
  PATH="/opt/conda/bin:$PATH" \
  MX_ENABLE_KDA_PROJECTION_FUSION=0 \
  MACA_SMALL_PAGESIZE_ENABLE=1 \
  /opt/conda/bin/python -m sglang.launch_server \
  --model-path /root/glm-spec/model-ram-glm53 \
  --served-model-name glm-5.3-flash-w8a8 \
  --host 127.0.0.1 --port 8000 --tp 8 --trust-remote-code --enable-metrics \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --kv-cache-dtype bfloat16 --mem-fraction-static 0.78 \
  --max-running-requests 128 --max-mamba-cache-size 132 \
  --mamba-ssm-dtype bfloat16 \
  --disable-radix-cache --chunked-prefill-size 4096 \
  --cuda-graph-bs 1 2 4 8 16 32 64 96 128 \
  --cuda-graph-bs-prefill 1 2 4 8 16 32 64 96 128 \
  --dsa-decode-backend tilelang --dsa-prefill-backend tilelang \
  --speculative-algorithm NEXTN --speculative-num-steps 2 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 3 \
  --enable-linear-replayssm-spec \
  > /root/glm-spec/logs/sglang-spec-mem078-mamba132-prefillgraph.log 2>&1 < /dev/null &
