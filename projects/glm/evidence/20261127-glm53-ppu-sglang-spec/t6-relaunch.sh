#!/usr/bin/env bash
# Fix launch-spec.sh line break and relaunch the T6 server. Aborts if a server is already running.
set -euo pipefail
cd /root/glm-ppu-spec
if pgrep -f "python3 -m [s]glang.launch_server" >/dev/null; then echo "server running, abort"; exit 1; fi
python3 t6-fix.py
tail -n 4 launch-spec.sh | cat -A
bash -n launch-spec.sh
setsid nohup ./launch-spec.sh > logs/sglang-spec.log 2>&1 < /dev/null &
sleep 3
pgrep -af "python3 -m [s]glang.launch_server" | cut -c1-60
ps -o pid= -p 1629
