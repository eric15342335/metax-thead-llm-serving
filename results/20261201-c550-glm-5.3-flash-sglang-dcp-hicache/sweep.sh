# One concurrency sweep of the profile as the caller's environment configures it:
#   SPEC=0 GPU_MEM_UTIL=0.74 DCP_SIZE=8 bash results/sweep.sh nospec
# Warmup first, then levels 1 to 128 over two waves, the same two calls as the
# 1 December evidence folder, so the charts can overlay old and new runs.
set -u
cd /root/deepseek-w8a8
label=$1
out=results/sweep-$label
export MODEL=glm-5.3-flash-w8a8-int8-v2-sglang
mkdir -p "$out"
./dsctl.sh stop > /dev/null 2>&1
if ! ./dsctl.sh start > "$out/start.log" 2>&1; then
    echo "START FAILED $label"
    tail -n 8 "$out/start.log"
    exit 1
fi
./dsctl.sh test 2>&1 | tail -n 2
curl -s localhost:8000/get_server_info > "$out/server-info.json"
grep -oE "max_total_num_tokens=[0-9]+" "$(ls -t logs/sglang-*.log | head -1)" | head -1
(cd lib && /opt/conda/bin/python -u bench_matrix.py --output "../$out/warm" \
    --short-levels 128 --short-waves 1 --short-min-requests 128 \
    --short-max-output 512 --context-targets "") 2>&1 | tail -n 3
(cd lib && /opt/conda/bin/python -u bench_matrix.py --output "../$out/run" \
    --short-levels "${LEVELS:-1,8,32,64,128}" --short-waves 2 \
    --short-max-output 512 --context-targets "") 2>&1 | tail -n 12
echo "SWEEP $label EXIT=$?"
./dsctl.sh stop > /dev/null 2>&1
echo "SWEEP $label DONE"
