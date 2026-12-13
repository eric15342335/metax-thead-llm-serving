# GLM-5.3-Flash W8A8 speculative decoding on 8x C550, SGLang 0.5.19

## Conclusion

Halving the Mamba cache to 132 slots is the setting that makes speculative decoding fit.
With `--max-mamba-cache-size 132` the server starts at `--mem-fraction-static 0.78` and
serves every concurrency up to 128, including the C128 case that ran out of memory before.
No second memory attempt was needed; 0.80 was never tried.

Throughput at batch 1 is 85.9 tok/s against the 82.7 tok/s measured earlier on this image,
a 3.9% gain, and C128 reaches 1,891 tok/s. Accept length sits at 2.16-2.21 out of 3 draft
tokens at every concurrency, so acceptance does not fall off as the batch grows.

132 slots is the right number rather than a lucky one: peak Mamba occupancy at C128 was
0.97, and `--max-running-requests` is 128. The KV pool is the opposite story at 0.14 peak
token usage against 482,432 tokens, so there is room to cut `--mem-fraction-static` further.

BF16 SSM states cost nothing in acceptance and buy KV budget. Accept length is the same
either way (2.16-2.21 both ways, no consistent direction), while the BF16 run gets 482,432
KV tokens against 396,992 at float32, 21.5% more. Throughput is equal up to C8 and slightly
ahead with BF16 above it, by 4.9% at C128.

**Adaptive speculation was not measured.** This build refuses
`--speculative-adaptive` with `--speculative-num-steps 2`:
`ValueError: --speculative-num-steps=2 is not in the adaptive config candidate_steps [0, 1, 3, 5, 7]`.
Measuring it means moving to 3 steps, which changes two settings at once against run A, so
it is left for a decision.

## Results

512-token output cap, distinct prompt per request so nothing is served from a prefix cache,
one warmup wave at C128 before each sweep, requests measured per level = 2 x level (minimum 16).
Accept length is the run average, derived as generated tokens divided by the change in
`sglang:spec_verify_calls_total` across the case, not the last-batch `spec_accept_length` gauge.

![Output speed against concurrent clients, both runs](charts/concurrency.png)

Neither run preempted or retracted a request at any concurrency. Per-level tables in
[charts/tables.md](charts/tables.md), drawn by `lib/plot_bench.py`.

### Run A: BF16 SSM states (`--mamba-ssm-dtype bfloat16`)

`max_total_num_tokens` 482,432; 4.56 GB free per GPU after graph capture; peak Mamba
occupancy 0.97, peak KV token usage 0.14.

| Clients | Output tok/s | Accept length | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (s) | Requests |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 85.9 | 2.199 | 0.198 | 0.321 | 0.0111 | 16 |
| 8 | 415.2 | 2.192 | 0.868 | 1.035 | 0.0175 | 16 |
| 32 | 1038.9 | 2.202 | 0.909 | 1.102 | 0.0282 | 64 |
| 64 | 1398.6 | 2.164 | 0.517 | 0.647 | 0.0422 | 128 |
| 128 | 1890.6 | 2.209 | 0.805 | 0.982 | 0.0632 | 256 |

### Run C: float32 SSM states (flag omitted, engine default)

`max_total_num_tokens` 396,992; 4.56 GB free per GPU after graph capture; peak Mamba
occupancy 0.95, peak KV token usage 0.17.

| Clients | Output tok/s | Accept length | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (s) | Requests |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 85.9 | 2.219 | 0.192 | 0.216 | 0.0111 | 16 |
| 8 | 416.3 | 2.178 | 0.391 | 0.515 | 0.0177 | 16 |
| 32 | 1019.4 | 2.196 | 0.431 | 0.589 | 0.0297 | 64 |
| 64 | 1379.7 | 2.169 | 0.509 | 0.647 | 0.0436 | 128 |
| 128 | 1802.2 | 2.203 | 0.781 | 0.942 | 0.0684 | 256 |

Watch the TTFT columns before reading much into them. Each case times its own prompts from
a cold queue, so the C8 to C64 figures move around by more than the difference between the
two runs.

## Launch flags

Run A is [launch-mem078-mamba132-bf16ssm.sh](#launch-script-launch-mem078-mamba132-bf16ssmsh), run C is
[launch-mem078-mamba132-defaultssm.sh](#launch-script-launch-mem078-mamba132-defaultssmsh), and the
adaptive attempt that the engine refused is
[launch-mem078-mamba132-bf16ssm-adaptive.sh](#launch-script-launch-mem078-mamba132-bf16ssm-adaptivesh).
Run C is run A with `--mamba-ssm-dtype bfloat16` removed and nothing else changed.

Two more launches are kept here because the profile's comments rest on them.
[launch-mem078-mamba132-bf16ssm-dcp8.sh](#launch-script-launch-mem078-mamba132-bf16ssm-dcp8sh) is the first
`--dcp-size 8` attempt, which hung in prefill and led to
`projects/metax-runtime/patches/sglang-dcp-norope-kv.diff`.
[launch-mem078-mamba132-bf16ssm-prefillgraph.sh](#launch-script-launch-mem078-mamba132-bf16ssm-prefillgraphsh)
is the launch without `--disable-prefill-cuda-graph` that still resolved prefill to
`backend='disabled'`, which is why the profile leaves that flag out.

Both runs set `MX_ENABLE_KDA_PROJECTION_FUSION=0` and `MACA_SMALL_PAGESIZE_ENABLE=1`.
`MACA_DIRECT_DISPATCH` and `MACA_GRAPH_LAUNCH_MODE` were left unset. No run used
`--disable-cuda-graph`; decode graphs were captured at batch sizes 1, 2, 4, 8, 16, 32, 64,
96 and 128, and prefill graphs stayed off.

One point worth recording about the flags: `--enable-linear-replayssm-spec` forces
`--mamba-ssm-dtype float32` when that flag is not given, and says so in the log. An explicit
`--mamba-ssm-dtype bfloat16` still wins, which is what makes run A a real BF16 run. Confirmed
in each server log's `server_args` dump.

## Environment

MACA 3.10.1.11, kernel mode driver 3.8.30, 8x MetaX C550 at 65,536 MiB, Ubuntu 22.04.3,
SGLang 0.5.19+512ddff883.maca3.10.1.13 with sglang_kernel 0.4.6.post1 under
`/opt/conda` Python 3.12. The checkpoint folder is `glm-5.3-flash-w8a8-int8-v2`.

Weights were staged into RAM with `lib/ram_stage.py` and served from memfd symlinks under
`/root`; no model-file verification ran at any point. Staging reported READY for all 71
files in under 4 minutes, and the keeper stayed alive across all three server restarts.

## Tools

Tool git commit `c153759aff9bcd9c247167128bd37759e952ad03`.

Each sweep is two `lib/bench_matrix.py` calls, a warmup and then the measured run:

```
python bench_matrix.py --output <dir>/warm --short-levels 128 --short-waves 1 \
  --short-min-requests 128 --short-max-output 512 --context-targets ""
python bench_matrix.py --output <dir>/run --short-levels 1,8,32,64,128 --short-waves 2 \
  --short-max-output 512 --context-targets ""
```

Arithmetic was checked at temperature 0 before the sweeps: 1427 x 38, 9999 + 12345 and
144 / 12 all came back correct.

Raw per-request records, Prometheus snapshots, telemetry and server logs are under `raw/`,
which is git-ignored.

## Launch script launch-mem078-mamba132-bf16ssm.sh

```bash
#!/bin/sh
# Halve the Mamba cache (264 -> 132) with BF16 SSM states, NEXTN 2 steps / 3 draft
# tokens, an explicit decode graph list up to 128, and mem-fraction 0.78.
setsid nohup env \
  PATH="/opt/conda/bin:$PATH" \
  MX_ENABLE_KDA_PROJECTION_FUSION=0 \
  MACA_SMALL_PAGESIZE_ENABLE=1 \
  /opt/conda/bin/python -m sglang.launch_server \
  --model-path /root/glm-spec/model-ram-glm53 \
  --served-model-name glm-5.3-flash-w8a8 \
  --host 127.0.0.1 --port 8000 --tp 8 --trust-remote-code --enable-metrics \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --kv-cache-dtype bfloat16 --mem-fraction-static 0.78 \
  --max-running-requests 128 --max-mamba-cache-size 132 \
  --mamba-ssm-dtype bfloat16 \
  --disable-radix-cache --chunked-prefill-size 4096 \
  --disable-prefill-cuda-graph \
  --cuda-graph-bs 1 2 4 8 16 32 64 96 128 \
  --dsa-decode-backend tilelang --dsa-prefill-backend tilelang \
  --speculative-algorithm NEXTN --speculative-num-steps 2 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 3 \
  --enable-linear-replayssm-spec \
  > /root/glm-spec/logs/sglang-spec-mem078-mamba132.log 2>&1 < /dev/null &
```

## Launch script launch-mem078-mamba132-defaultssm.sh

```bash
#!/bin/sh
# Run A with the SSM-state dtype left at the engine default (no --mamba-ssm-dtype),
# to measure what BF16 SSM states cost in accept length.
setsid nohup env \
  PATH="/opt/conda/bin:$PATH" \
  MX_ENABLE_KDA_PROJECTION_FUSION=0 \
  MACA_SMALL_PAGESIZE_ENABLE=1 \
  /opt/conda/bin/python -m sglang.launch_server \
  --model-path /root/glm-spec/model-ram-glm53 \
  --served-model-name glm-5.3-flash-w8a8 \
  --host 127.0.0.1 --port 8000 --tp 8 --trust-remote-code --enable-metrics \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --kv-cache-dtype bfloat16 --mem-fraction-static 0.78 \
  --max-running-requests 128 --max-mamba-cache-size 132 \
  --disable-radix-cache --chunked-prefill-size 4096 \
  --disable-prefill-cuda-graph \
  --cuda-graph-bs 1 2 4 8 16 32 64 96 128 \
  --dsa-decode-backend tilelang --dsa-prefill-backend tilelang \
  --speculative-algorithm NEXTN --speculative-num-steps 2 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 3 \
  --enable-linear-replayssm-spec \
  > /root/glm-spec/logs/sglang-spec-mem078-mamba132-defaultssm.log 2>&1 < /dev/null &
```

## Launch script launch-mem078-mamba132-bf16ssm-adaptive.sh

```bash
#!/bin/sh
# Run A plus --speculative-adaptive: num_steps follows the measured acceptance rate.
setsid nohup env \
  PATH="/opt/conda/bin:$PATH" \
  MX_ENABLE_KDA_PROJECTION_FUSION=0 \
  MACA_SMALL_PAGESIZE_ENABLE=1 \
  /opt/conda/bin/python -m sglang.launch_server \
  --model-path /root/glm-spec/model-ram-glm53 \
  --served-model-name glm-5.3-flash-w8a8 \
  --host 127.0.0.1 --port 8000 --tp 8 --trust-remote-code --enable-metrics \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --kv-cache-dtype bfloat16 --mem-fraction-static 0.78 \
  --max-running-requests 128 --max-mamba-cache-size 132 \
  --mamba-ssm-dtype bfloat16 \
  --disable-radix-cache --chunked-prefill-size 4096 \
  --disable-prefill-cuda-graph \
  --cuda-graph-bs 1 2 4 8 16 32 64 96 128 \
  --dsa-decode-backend tilelang --dsa-prefill-backend tilelang \
  --speculative-algorithm NEXTN --speculative-num-steps 2 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 3 \
  --speculative-adaptive \
  --enable-linear-replayssm-spec \
  > /root/glm-spec/logs/sglang-spec-mem078-mamba132-adaptive.log 2>&1 < /dev/null &
```

## Launch script launch-mem078-mamba132-bf16ssm-dcp8.sh

```bash
#!/bin/sh
# Run A plus --dcp-size 8: shard the full-attention KV across the 8 ranks instead of
# replicating it, to see how far the single-request KV context reaches.
setsid nohup env \
  PATH="/opt/conda/bin:$PATH" \
  MX_ENABLE_KDA_PROJECTION_FUSION=0 \
  MACA_SMALL_PAGESIZE_ENABLE=1 \
  /opt/conda/bin/python -m sglang.launch_server \
  --model-path /root/glm-spec/model-ram-glm53 \
  --served-model-name glm-5.3-flash-w8a8 \
  --host 127.0.0.1 --port 8000 --tp 8 --dcp-size 8 --trust-remote-code --enable-metrics \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --kv-cache-dtype bfloat16 --mem-fraction-static 0.78 \
  --max-running-requests 128 --max-mamba-cache-size 132 \
  --mamba-ssm-dtype bfloat16 \
  --disable-radix-cache --chunked-prefill-size 4096 \
  --disable-prefill-cuda-graph \
  --cuda-graph-bs 1 2 4 8 16 32 64 96 128 \
  --dsa-decode-backend tilelang --dsa-prefill-backend tilelang \
  --speculative-algorithm NEXTN --speculative-num-steps 2 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 3 \
  --enable-linear-replayssm-spec \
  > /root/glm-spec/logs/sglang-spec-mem078-mamba132-dcp8.log 2>&1 < /dev/null &
```

## Launch script launch-mem078-mamba132-bf16ssm-prefillgraph.sh

```bash
#!/bin/sh
# Run A with the prefill CUDA graph left on (SGLang's default), to measure what
# --disable-prefill-cuda-graph costs in time to first token. Prefill graph batch
# sizes are capped to the decode list so capture time stays comparable.
setsid nohup env \
  PATH="/opt/conda/bin:$PATH" \
  MX_ENABLE_KDA_PROJECTION_FUSION=0 \
  MACA_SMALL_PAGESIZE_ENABLE=1 \
  /opt/conda/bin/python -m sglang.launch_server \
  --model-path /root/glm-spec/model-ram-glm53 \
  --served-model-name glm-5.3-flash-w8a8 \
  --host 127.0.0.1 --port 8000 --tp 8 --trust-remote-code --enable-metrics \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --kv-cache-dtype bfloat16 --mem-fraction-static 0.78 \
  --max-running-requests 128 --max-mamba-cache-size 132 \
  --mamba-ssm-dtype bfloat16 \
  --disable-radix-cache --chunked-prefill-size 4096 \
  --cuda-graph-bs 1 2 4 8 16 32 64 96 128 \
  --cuda-graph-bs-prefill 1 2 4 8 16 32 64 96 128 \
  --dsa-decode-backend tilelang --dsa-prefill-backend tilelang \
  --speculative-algorithm NEXTN --speculative-num-steps 2 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 3 \
  --enable-linear-replayssm-spec \
  > /root/glm-spec/logs/sglang-spec-mem078-mamba132-prefillgraph.log 2>&1 < /dev/null &
```
