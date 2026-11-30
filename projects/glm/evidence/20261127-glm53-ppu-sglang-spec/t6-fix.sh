#!/usr/bin/env bash
# Relaunch T6 server after fixing a literal "\n" in launch-spec.sh. Keeps old logs.
set -euo pipefail
cd /root/glm-ppu-spec
pkill -f "python3 -m [s]glang.launch_server" || true
for i in $(seq 30); do pgrep -f "[s]glang" >/dev/null || break; sleep 2; done
pgrep -af "[s]glang" && { echo "sglang still alive, abort"; exit 1; }
mv logs/sglang-spec.log logs/sglang-spec-attempt4-bad-arg.log
python3 - <<'PY'
p = "launch-spec.sh"
s = open(p).read()
bad = "  --disable-prefill-cuda-graph \n  --enable-metrics"
assert bad in s, "pattern not found"
open(p, "w").write(s.replace(bad, "  --disable-prefill-cuda-graph \\n  --enable-metrics"))
PY
tail -n 3 launch-spec.sh
bash -n launch-spec.sh
setsid nohup ./launch-spec.sh > logs/sglang-spec.log 2>&1 < /dev/null &
sleep 3
pgrep -af "python3 -m [s]glang.launch_server" | cut -c1-60
ps -o pid= -p 1629
