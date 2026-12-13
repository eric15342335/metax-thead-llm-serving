#!/usr/bin/env bash
# Stage a fresh RAM checkpoint after a restart, then run the benchmark profile.
set -euo pipefail
set -C
base=/root/glm-ppu-validation
bench=$base/benchmarks-20261029
ram=$base/model-ram-glm-$(date +%Y%m%d-%H%M%S)
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
nohup bash "$bench/start-benchmark-profile.sh" "$ram" 0.86 \
    > "$bench/profile-start.log" 2>&1 < /dev/null &
profile_pid=$!
echo "Starting PID=$profile_pid RAM=$ram $(date -Is)"
deadline=$((SECONDS + 7200))
until curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:8000/health > /dev/null; do
    kill -0 "$profile_pid" 2>/dev/null || { echo 'STOP: profile exited'; exit 1; }
    ((SECONDS < deadline)) || { echo 'STOP: readiness timeout'; exit 1; }
    sleep 30
done
grep -q "'mem_fraction_static': 0.86" "$bench/profile-start.log"
curl --noproxy '*' -fsS --max-time 10 http://127.0.0.1:8000/metrics > "$bench/metrics-ready.prom"
python3 -B /opt/glm-flash/service/http_smoke.py --url http://127.0.0.1:8000 \
    --model model --output "$bench/profile-smoke.json"
echo "Benchmark profile ready $(date -Is)"
exec bash "$bench/run-sweep.sh"
