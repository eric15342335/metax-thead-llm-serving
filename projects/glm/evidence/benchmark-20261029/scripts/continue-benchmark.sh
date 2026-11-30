#!/usr/bin/env bash
# After a successful baseline, restart only this server with a larger static pool.
set -euo pipefail
base=/root/glm-ppu-validation
bench=$base/benchmarks-20261029
baseline_pid=${1:?baseline PID required}
server_pid=${2:?baseline server PID required}
ram=${3:?verified RAM directory required}
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost

while kill -0 "$baseline_pid" 2>/dev/null; do sleep 30; done
jq -e '.phase == "complete"' "$bench/baseline-c1/status.json" > /dev/null
tr '\0' '\n' < "/proc/$server_pid/cmdline" | grep -Fxq 'sglang.launch_server'
tr '\0' '\n' < "/proc/$server_pid/cmdline" | grep -Fxq "$ram"
echo "Baseline complete; stopping server $server_pid $(date -Is)"
kill -TERM "$server_pid"
deadline=$((SECONDS + 180))
until ! kill -0 "$server_pid" 2>/dev/null &&
    ppu-smi --query-ppu=memory.used --format=csv,noheader,nounits |
        awk 'BEGIN {ok=1} {n++; if ($1 > 128) ok=0} END {exit !(n == 8 && ok)}'; do
    ((SECONDS < deadline)) || { echo 'STOP: server did not release PPUs'; exit 1; }
    sleep 5
done

nohup bash "$bench/start-benchmark-profile.sh" "$ram" 0.86 \
    > "$bench/profile-start.log" 2>&1 < /dev/null &
profile_pid=$!
echo "Starting benchmark profile PID=$profile_pid $(date -Is)"
deadline=$((SECONDS + 3600))
until curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:8000/health > /dev/null; do
    kill -0 "$profile_pid" 2>/dev/null || { echo 'STOP: profile exited'; exit 1; }
    ((SECONDS < deadline)) || { echo 'STOP: profile readiness timeout'; exit 1; }
    sleep 30
done
grep -q "'mem_fraction_static': 0.86" "$bench/profile-start.log"
curl --noproxy '*' -fsS --max-time 10 http://127.0.0.1:8000/metrics > "$bench/metrics-ready.prom"
python3 -B /opt/glm-flash/service/http_smoke.py --url http://127.0.0.1:8000 \
    --model model --output "$bench/profile-smoke.json"
echo "Benchmark profile ready $(date -Is)"
exec bash "$bench/run-sweep.sh"
