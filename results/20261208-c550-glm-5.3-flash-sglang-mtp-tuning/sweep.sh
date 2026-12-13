#!/bin/bash
# One MTP case: warmup wave at the top level, then the measured sweep. Usage: sweep.sh NAME
set -euo pipefail
R=/root/glm-mtp-20261208
name=$1
levels=${LEVELS:-1,2,4,8,12,16,24,32}
mkdir -p "$R/$name"
curl --noproxy '*' -fsS http://127.0.0.1:8000/get_server_info > "$R/$name/server-info.json"
cd /root/deepseek-w8a8/lib
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
P=/opt/conda/bin/python
$P bench_matrix.py --output "$R/$name/warm" --short-levels 32 --short-waves 1 \
  --short-min-requests 32 --short-max-output 512 --context-targets ""
$P bench_matrix.py --output "$R/$name/run" --short-levels "$levels" \
  --short-waves 2 --short-min-requests 16 --short-max-output 512 --context-targets ""
echo SWEEP_DONE "$name"
