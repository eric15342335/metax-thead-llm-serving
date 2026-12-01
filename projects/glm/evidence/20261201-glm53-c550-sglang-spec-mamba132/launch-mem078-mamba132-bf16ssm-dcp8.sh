#!/bin/sh
# Run A plus --dcp-size 8: shard the full-attention KV across the 8 ranks instead of
# replicating it, to see how far the single-request KV context reaches.
setsid nohup env \
  PATH="/opt/conda/bin:$PATH" \
  MX_ENABLE_KDA_PROJECTION_FUSION=0 \
  MACA_SMALL_PAGESIZE_ENABLE=1 \
  /opt/conda/bin/python -m sglang.launch_server \
  --model-path /root/glm-spec/model-ram-glm53 \
  --served-model-name glm-5.3-flash-w8a8 \
  --host 127.0.0.1 --port 8000 --tp 8 --dcp-size 8 --trust-remote-code --enable-metrics \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --kv-cache-dtype bfloat16 --mem-fraction-static 0.78 \
  --max-running-requests 128 --max-mamba-cache-size 132 \
  --mamba-ssm-dtype bfloat16 \
  --disable-radix-cache --chunked-prefill-size 4096 \
  --disable-prefill-cuda-graph \
  --cuda-graph-bs 1 2 4 8 16 32 64 96 128 \
  --dsa-decode-backend tilelang --dsa-prefill-backend tilelang \
  --speculative-algorithm NEXTN --speculative-num-steps 2 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 3 \
  --enable-linear-replayssm-spec \
  > /root/glm-spec/logs/sglang-spec-mem078-mamba132-dcp8.log 2>&1 < /dev/null &
