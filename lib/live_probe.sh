#!/bin/bash
# Live read-only probe (run on the server, e.g. ssh HOST "bash -s OUT 60 5" < live_probe.sh) of the serving host: vLLM /metrics, PPU, cgroup, host views.
# Usage: live_probe.sh OUT_DIR [SECONDS] [STEP]
set -u
OUT=${1:?out dir}; DUR=${2:-60}; STEP=${3:-5}
mkdir -p "$OUT"; cd "$OUT"
CG=/sys/fs/cgroup
snap() {  # full snapshot with a label
  local L=$1
  date +%s.%N > "$L.time"
  curl -s -m10 http://127.0.0.1:8000/metrics > "$L.metrics"
  cat $CG/cpu.stat > "$L.cpu.stat"; cat $CG/memory.current > "$L.memory.current"
  cat $CG/memory.stat > "$L.memory.stat"; cat $CG/io.stat > "$L.io.stat" 2>/dev/null
  cat $CG/memory.pressure $CG/cpu.pressure $CG/io.pressure > "$L.pressure" 2>/dev/null
  cat /proc/net/dev > "$L.net.dev"
}
{ echo "host $(hostname)"; uname -r; nproc; cat $CG/cpu.max $CG/memory.max $CG/memory.high $CG/pids.max $CG/pids.current
  grep -E "MemTotal|MemAvailable" /proc/meminfo; cat /proc/loadavg; df -h /dev/shm /root; } > static.txt 2>&1
ppu-smi -q > ppu-smi-q.txt 2>&1
snap t0
end=$(( $(date +%s) + DUR ))
while [ "$(date +%s)" -lt "$end" ]; do
  t=$(date +%s.%N)
  m=$(curl -s -m5 http://127.0.0.1:8000/metrics | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)\{' | grep -v by_reason | awk '{printf "%s=%s ", $1, $2}')
  u=$(awk '/usage_usec/{print $2}' $CG/cpu.stat)
  echo "$t cpu_usage_usec=$u mem=$(cat $CG/memory.current) $m" >> samples.txt
  { echo "== $t"; ppu-smi; } >> ppu-smi.txt 2>&1
  sleep "$STEP"
done
snap t1
top -b -n1 -w 250 > top.txt
ps -eo pid,ppid,pcpu,pmem,rss,etime,comm --sort=-pcpu | head -40 > ps.txt
vmstat 1 5 > vmstat.txt
TERM=xterm-256color timeout 4 nvtop > nvtop.raw 2>&1 < /dev/null || true
echo DONE
