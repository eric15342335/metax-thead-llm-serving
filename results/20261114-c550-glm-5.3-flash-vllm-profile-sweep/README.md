# GLM-5.3-Flash W8A8 profile and sweep, 14 November 2026

> Ran before the 22 November graph fix, with vLLM deriving the CUDA graph capture list from `MAX_NUM_SEQS`. The profile now pins `cudagraph_capture_sizes` to 10 entries, which changes batch-1 decode, startup time and KV capacity: see [glm53-flash-batch1-diagnosis-20261122](../20261122-c550-glm-5.3-flash-vllm-batch1-diagnosis/README.md). The server settings recorded here are superseded.

**Final state:** The profiler stalled. Config A completed concurrency 1–384, including the already-running 384 wave during closeout. Configurations B and C were not run, by the user’s decision.

## Observations

The previously authorized DeepSeek process termination had already occurred. Before starting, the controller reported no live vLLM server; `mx-smi` showed no GPU process and 858 MiB used on each C550, the documented idle baseline. DeepSeek RAM keeper PID 7788 remained READY.

`free -g` reported 1,646 GiB available; the container had 290 GiB used of its 1,399 GiB limit. The previously documented GLM checkpoint is approximately 329 GB. GLM staging started at 02:19:22 and reported READY at 02:22:25, 183 seconds later. Keeper PID 192392 holds the RAM copy. No model-file integrity verification was performed during staging or loading. Both keepers were alive at the last check.

The normal GLM profile started at 02:22:37 and was READY at 02:25:23. TP8, 131,072-token context and four sequences were configured. Eight sequential short requests used low reasoning effort and a 512-token cap. All reached the cap. Output throughput was **35.275 tok/s**, estimated TPOT p50 **27.501 ms**, p95 **27.589 ms**, and first generated text p50 **0.303 s**. The collector estimates TPOT from usage and streamed text events.

For comparison, the prior DeepSeek 0731 W8A8 graph baseline measured 62.91 tok/s and 15.556 ms TPOT p50. These are different models and runtime configurations. GLM's median was 1.77 times the DeepSeek median; this comparison does not isolate causes.

The graph profiler server became READY at 02:30:24. Its single profiled request produced 509 tokens and ended naturally, with estimated TPOT 38.842 ms. The API log said its profiler stopped successfully, but the `/stop_profile` HTTP request remained pending while engine workers processed traces. Eight compressed rank traces appeared under `/root/deepseek-w8a8/profiles/glm-batch1-20261114-graph/`; the only `profiler_out` file was one byte at 02:36. Repeated log line: `No available shared memory broadcast block found in 60 seconds.` Device attribution, collective counts, bandwidth and bottleneck ranking remain unverified. No eager profiling was attempted.

## Commands and evidence

Commands below ran on the host in `/root/deepseek-w8a8`, except where `cd` specifies otherwise. One initial profiler startup had a shell quoting error after a successful stop; the corrected command follows.

```bash
MODEL=glm-5.3-flash-w8a8 ./dsctl.sh status
MODEL=glm-5.3-flash-w8a8 ./dsctl.sh stage
MODEL=glm-5.3-flash-w8a8 ./dsctl.sh start
cd bench
python3 serving_sweep.py --dataset tput/b1.jsonl --output tput/glm-profile-baseline-20261114 --concurrency 1 --effort low --max-output-tokens 512
cd ..
./dsctl.sh stop
MODEL=glm-5.3-flash-w8a8 EXTRA_ARGS='--profiler-config.profiler=torch --profiler-config.torch_profiler_dir=/root/deepseek-w8a8/profiles/glm-batch1-20261114-graph --profiler-config.torch_profiler_with_stack=false' ./dsctl.sh start
cd bench
head -n 1 tput/b1.jsonl > tput/glm-profile-one-20261114.jsonl
curl --noproxy '*' -fsS --max-time 60 -X POST http://127.0.0.1:8000/start_profile
python3 serving_sweep.py --dataset tput/glm-profile-one-20261114.jsonl --output tput/glm-profile-graph-20261114 --concurrency 1 --effort low --max-output-tokens 512
curl --noproxy '*' -fsS --max-time 900 -X POST http://127.0.0.1:8000/stop_profile
```

Logs: `/root/deepseek-w8a8/logs/ram-stage-glm-5.3-flash-w8a8-20261114-021922.log`, `/root/deepseek-w8a8/logs/vllm-20261114-022237.log`, and `/root/deepseek-w8a8/logs/vllm-20261114-022813.log`. Completed benchmark raw records and their hashes are listed in `raw-files.sha256`. Traces are not included in the manifest because the profiler stop had not completed.

Tool SHA-256: `serving_sweep.py` `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b`; `dsctl.sh` `93488977cba10ebf1d8763ec07c9238456cdcbede932a524d696f2e266120e3f`; profile `579aa1cb6b45e0e2ee2707b7ccca173d7d9113013b6cbd40d6888ee202e85e25`.


## Config A sweep and closeout

The stalled profiler server was terminated before config A. Its RAM files were compared with the previously verified checkpoint before startup; all compared files matched. Config A used default graphs, no async scheduling, `MAX_NUM_SEQS=384`, and `MAX_MODEL_LEN=131072`. The server reported a GPU KV cache capacity of **884,429 tokens**, or 6.75 concurrent full-length requests. The active 384 wave finished during closeout; no further sweep was started.

| Concurrency | Output tok/s | TPOT p50 (ms) | TPOT p95 (ms) | First generated text p50 (ms) | Preemptions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11.63 | 84.62 | 84.62 | 647.34 | 0 |
| 2 | 22.12 | 88.40 | 88.48 | 1048.20 | 0 |
| 4 | 41.52 | 94.18 | 94.34 | 1147.33 | 0 |
| 8 | 78.26 | 99.87 | 100.05 | 1180.97 | 0 |
| 16 | 143.50 | 101.78 | 101.95 | 4966.84 | 0 |
| 32 | 301.91 | 101.58 | 101.73 | 2152.97 | 0 |
| 64 | 475.91 | 128.43 | 130.96 | 2821.09 | 0 |
| 128 | 734.80 | 167.55 | 170.39 | 2953.35 | 0 |
| 256 | 726.33 | 242.06 | 245.01 | 3968.15 | 0 |
| 384 | 909.33 | 234.39 | 237.14 | 4196.72 | 0 |

TPOT is estimated from streamed events and token usage; first generated text includes reasoning. Config A’s batch-1 TPOT p50 was 84.62 ms versus 27.50 ms for the earlier normal profile, approximately 3.08 times as high. The server log reported `Triton kernel JIT compilation during inference` for `_kpool_softmax_rotate_write_cache_kernel` and `_kpool_tail_seed_kernel` during the concurrency-2 wave and said compilation causes a latency spike. Graph capture took 94–95 seconds and about 1.18 GiB per worker. These observations do not establish the cause of the sustained batch-1 difference.

Commands, run on the host from `/root/deepseek-w8a8`:

```bash
MODEL=glm-5.3-flash-w8a8 MAX_NUM_SEQS=384 ./dsctl.sh start
bash bench/tput/sweep.sh glm53-a-20261114 1 2 4 8 16 32 64 128 256 384
MODEL=glm-5.3-flash-w8a8 ./dsctl.sh stop
```

For each concurrency `C`, the sweep used the first `C` lines of `bench/tput/tput-512.jsonl` and ran `python3 serving_sweep.py --dataset tput/wC.jsonl --output tput/glm53-a-20261114-wC --concurrency C --effort low --max-output-tokens 512` from `bench/`. Tool SHA-256: `bench/tput/sweep.sh` `1bcda6bc6567c0ed29c06548db9ca86dac6b956ea81d5b8f49bdd6401ca0e107`; `bench/serving_sweep.py` `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b`. Server log: `/root/deepseek-w8a8/logs/vllm-20261114-024407.log`. Summary JSON and metrics snapshots are in [sweep-a](sweep-a/); raw requests and telemetry remain on the host and their hashes are in `raw-files.sha256`.

On 14 November `lib/plot_bench.py` could not read this sweep folder because it expected a `manifest.json` from `bench_matrix.py`, so no chart was produced then. That attempt used `.venv-benchmark-checks/Scripts/python.exe lib/plot_bench.py`, the evidence `sweep-a/` input, the evidence folder as `--output`, and `--environment "GLM-5.3-Flash W8A8 INT8, 8x MetaX C550, TP8, BF16 KV, default graphs, no async, MAX_NUM_SEQS 384, MAX_MODEL_LEN 131072, 14 Nov 2026"`; its SHA-256 was `566a7b5ce9997d50d6bba7439132d5f93847361abd5b300023588815c40316b8`.

**Chart (22 November).** `plot_bench.py` now reads folders without a manifest when given the caps as flags. [concurrency.png](concurrency.png) ([SVG](concurrency.svg)) and [tables.md](tables.md) came from `plot_bench.py` SHA-256 `25c59d2990c16de43ecead1393c3d69622e5826d2c98867b86d4d5cf6784c82e` with `sweep-a --output . --short-max-output 512 --environment "GLM-5.3-Flash W8A8 INT8 (T-Head) · 8x MetaX C550, TP8 · Foretoken vLLM 0.30 / vLLM-MetaX, default CUDA graphs⏎Config A: MAX_NUM_SEQS 384, no async scheduling, 131K context, one request per client, reasoning effort low · 14 Nov 2026"` (⏎ is a line break). Per-request decode there is 1 / TPOT p50.

The GLM server stopped cleanly. All eight GPUs then reported 858 MiB used and no GPU processes. Both RAM keepers remained alive.
