#!/bin/bash
# Accuracy of one speculative setting: the profile arithmetic smoke, then a 128k-token
# retrieval prompt with three planted records. Usage: accuracy.sh NAME
set -uo pipefail
R=/root/glm-mtp-20261208
name=$1
cd /root/deepseek-w8a8
MODEL=glm-5.3-flash-w8a8-int8-v2-sglang ./dsctl.sh test
echo "SMOKE_RC=$?"
mkdir -p "$R/$name"
cd /root/deepseek-w8a8/lib
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
/opt/conda/bin/python bench_matrix.py --output "$R/$name/ctx" --short-levels "" \
  --context-source rfc9293.txt --context-targets 131072 --context-levels 1 \
  --context-requests 1 --context-max-output 256
echo "ACCURACY_DONE $name rc=$?"
