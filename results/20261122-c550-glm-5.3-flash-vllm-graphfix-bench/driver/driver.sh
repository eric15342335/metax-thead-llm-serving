set -u
cd /root/deepseek-w8a8
R=/root/bench-fix-20261122
echo "START $(date -Is)"
MODEL=glm-5.3-flash-w8a8 ./dsctl.sh test > "$R/test.log" 2>&1; echo "test rc=$?"
bash bench/tput/sweep.sh glm53-fix-20261122 1 2 4 8 16 32 64 128 256 384 > "$R/sweep.log" 2>&1; echo "sweep rc=$?"
curl -s http://127.0.0.1:8000/metrics > "$R/metrics-after-sweep.txt"
bash bench/glm-bench.sh > "$R/matrix.log" 2>&1; echo "matrix rc=$?"
curl -s http://127.0.0.1:8000/metrics > "$R/metrics-after-matrix.txt"
echo "DONE $(date -Is)"
