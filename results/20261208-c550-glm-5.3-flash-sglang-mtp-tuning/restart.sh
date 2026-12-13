#!/bin/bash
# Restart the GLM profile with one speculative-decoding variant. Usage: restart.sh TAG [EXTRA_ARGS...]
set -uo pipefail
R=/root/glm-mtp-20261208
tag=$1; shift
cd /root/deepseek-w8a8
export MODEL=glm-5.3-flash-w8a8-int8-v2-sglang
./dsctl.sh stop
EXTRA_ARGS="$*" ./dsctl.sh start
echo "RESTART_RC=$?"
