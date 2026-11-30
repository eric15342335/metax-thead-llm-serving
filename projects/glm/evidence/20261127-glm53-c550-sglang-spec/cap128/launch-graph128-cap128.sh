#!/bin/sh
# Relaunch: graph256 script with mem-fraction 0.65, cuda-graph-max-bs 128, max-running-requests 128. Log to a new file.
setsid nohup env \
  PATH="/opt/conda/bin:$PATH" \
  MX_ENABLE_KDA_PROJECTION_FUSION=0 \
  MACA_SMALL_PAGESIZE_ENABLE=1 \
  /opt/conda/bin/python -m sglang.launch_server \
  --model-path /root/glm-spec/model-ram-glm53 \
  --served-model-name glm-5.3-flash-w8a8 \
  --host 127.0.0.1 --port 8000 --tp 8 --trust-remote-code --enable-metrics \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --kv-cache-dtype bfloat16 --mem-fraction-static 0.65 \
  --max-running-requests 128 --max-mamba-cache-size 264 \
  --disable-radix-cache --chunked-prefill-size 4096 \
  --disable-prefill-cuda-graph --cuda-graph-max-bs 128 \
  --dsa-decode-backend tilelang --dsa-prefill-backend tilelang \
  --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --enable-linear-replayssm-spec \
  > /root/glm-spec/logs/sglang-spec-graph128-cap128.log 2>&1 < /dev/null &
