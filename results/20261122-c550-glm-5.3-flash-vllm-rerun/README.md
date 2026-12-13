# GLM-5.3-Flash W8A8 on 8x MetaX C550, rerun, 22 November 2026

> Ran before the 22 November graph fix, with vLLM deriving the CUDA graph capture list from `MAX_NUM_SEQS`. The profile now pins `cudagraph_capture_sizes` to 10 entries, which changes batch-1 decode, startup time and KV capacity: see [glm53-flash-batch1-diagnosis-20261122](../20261122-c550-glm-5.3-flash-vllm-batch1-diagnosis/README.md). The server settings recorded here are superseded.

This run repeats two earlier benchmarks on a new instance (SSH port 32453, `inference-next-metax8--d0c50449cef2`): the 13 November context × concurrency matrix ([glm53-flash-tp8-20261113](../20261113-c550-glm-5.3-flash-vllm-tp8/README.md)) and the 14 November config A sweep ([glm53-flash-profile-sweep-20261114](../20261114-c550-glm-5.3-flash-vllm-profile-sweep/README.md)). Both reproduce. The batch-1 slowdown under `MAX_NUM_SEQS=384` (92 ms against 27 ms per token) comes back on fresh hardware, so the configuration causes it, not the 14 November instance.

Same checkpoint (`T-HEAD/GLM-5.3-Flash-Quant-W-INT8-PerChannel-A-INT8-PerToken`, revision `9f7ff65f…`), runtime pins, profile and benchmark tools as before. Hardware: 8 C550 (64 GiB each), MACA 3.8.2.6, KMD 3.8.30, 224 CPUs, 2 TB RAM.

## Results

### Matrix: `MAX_NUM_SEQS=4`, 131K context, default graphs

[concurrency.png](matrix/concurrency.png), [context.png](matrix/context.png), [tables.md](matrix/tables.md). Data in `bench-graph-matrix/`.

| Input | Concurrency | TTFT p50 (s), 13 Nov → 22 Nov | TPOT p50 (ms), 13 Nov → 22 Nov | Output tok/s, 13 Nov → 22 Nov | Records found |
|---|---:|---:|---:|---:|---:|
| short | 1 | 0.31 → 0.31 | 27.1 → 27.1 | 35.0 → 35 | n/a |
| short | 2 | 0.35 → 0.33 | 30.3 → 28.7 | 61.1 → 61 | n/a |
| short | 4 | 0.52 → 0.47 | 32.9 → 31.2 | 105.1 → 113 | n/a |
| 4K | 1 | 1.15 → 1.18 | 26.1 → 26.3 | 16.6 → 8 | 4/4 |
| 4K | 2 | 2.09 → 2.93 | 31.4 → 30.5 | 20.5 → 16 | 4/4 |
| 4K | 4 | 4.36 → 4.46 | 33.7 → 33.4 | 24.5 → 24 | 4/4 |
| 16K | 1 | 4.16 → 4.24 | 26.0 → 26.4 | 6.7 → 6 | 4/4 |
| 16K | 2 | 6.36 → 5.39 | 60.8 → 101.6 | 8.0 → 8 | 4/4 |
| 16K | 4 | 11.92 → 12.14 | 135.6 → 127.7 | 8.6 → 8 | 4/4 |
| 64K | 1 | 16.58 → 16.94 | 26.4 → 26.7 | 1.9 → 2 | 4/4 |
| 64K | 2 | 19.99 → 20.96 | 397.8 → 389.7 | 2.0 → 2 | 4/4 |
| 64K | 4 | 43.80 → 44.47 | 686.4 → 694.9 | 2.0 → 2 | 4/4 |
| 120K | 1 | 32.56 → 33.14 | 26.0 → 26.3 | 1.0 → 1 | 4/4 |
| 120K | 2 | 38.61 → 36.82 | 819.9 → 985.1 | 0.9 → 1 | 4/4 |
| 120K | 4 | 84.77 → 86.13 | 947.9 → 965.7 | 0.9 → 1 | 4/4 |

All 72 requests finished naturally, and all 48 long-input requests returned all three planted records. One request decodes at 26–27 ms per token at every input length, as before. Prefill and the contention between long prompts match within a few percent. TPOT at concurrency 2 and 4 with long inputs depends on how other requests' prefill chunks land in the same steps, so it moves more between runs.

The 4K concurrency-1 output rate halved because of one request. The first long prompt after startup took 11.0 s to its first token; the other three took 1.17–1.19 s. The server log shows Triton kernels compiling during that request (`fp8_mqa_logits_kernel`, `_kpool_softmax_rotate_write_cache_kernel`, `_kpool_tail_seed_kernel`, `BuildPrefillChunkMetadataKernel`, the `_topp_sb_*` sampler kernels, `l2norm_fwd_kernel2`), each flagged by vLLM's `jit_monitor` as "JIT compilation during inference". On 13 November the acceptance runs came before the matrix and had already compiled them.

### Config A sweep: `MAX_NUM_SEQS=384`, 131K context, default graphs, no async scheduling

[concurrency.png](sweep-a-chart/concurrency.png), [tables.md](sweep-a-chart/tables.md). Data in `sweep-a/short/`. One wave of C requests per level, 512-token cap, reasoning effort low. KV cache 884,429 tokens, the same as on 14 November.

| Concurrency | Output tok/s, 14 Nov → 22 Nov | TPOT p50 (ms), 14 Nov → 22 Nov | First text p50 (s), 14 Nov → 22 Nov | Preemptions |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 11.63 → 10.9 | 84.6 → 92.2 | 0.65 → 0.75 | 0 |
| 2 | 22.12 → 21 | 88.4 → 94.4 | 1.05 → 1.33 | 0 |
| 4 | 41.52 → 39 | 94.2 → 99.4 | 1.15 → 1.50 | 0 |
| 8 | 78.26 → 76 | 99.9 → 102.1 | 1.18 → 1.30 | 0 |
| 16 | 143.50 → 139 | 101.8 → 104.8 | 4.97 → 5.35 | 0 |
| 32 | 301.91 → 280 | 101.6 → 110.7 | 2.15 → 1.67 | 0 |
| 64 | 475.91 → 488 | 128.4 → 125.1 | 2.82 → 2.80 | 0 |
| 128 | 734.80 → 733 | 167.6 → 168.0 | 2.95 → 2.83 | 0 |
| 256 | 726.33 → 715 | 242.1 → 237.4 | 3.97 → 3.58 | 0 |
| 384 | 909.33 → 890 | 234.4 → 242.6 | 4.20 → 4.71 | 0 |

Throughput agrees within 8% at every level, and per-token time within 9%.

**Batch-1 slowdown.** One request takes 92.2 ms per token under config A and 27.1 ms under the 4-sequence profile, both on this instance and on the same day. The only setting that differs is `MAX_NUM_SEQS` (384 against 4). The server logs rule out two candidates:
- Both servers capture a CUDA graph for batch size 1. The capture sizes are `[1, 2, 4, 8]` against `[1, 2, 4, 8, 16, …, 512]`, with `FULL_AND_PIECEWISE` and `VLLM_USE_BREAKABLE_CUDAGRAPH=1` auto-enabled in both.
- Both use 4,096 batched tokens.

From 1 to 32 requests, per-token time rises only from 92 to 111 ms, so most of each step is a fixed cost that grows with `MAX_NUM_SEQS` rather than with the live batch. What that cost is remains an open question. A batch-1 test at `MAX_NUM_SEQS` 4, 32, 128 and 384 would show how it scales.

**Long first-token tail at 256 and 384 requests.** TTFT p95 is 122.8 s at 256 and 129.0 s at 384 (14 November: 123.7 and 124.3 s), while p50 stays under 5 s. About 5% of requests wait roughly one full request time before their first token. Preemptions are zero, and the KV cache has room for all of them. The cause is an open question.

## Procedure

Times are server clock (UTC+8).

1. **Access:** SSH through the PC's SOCKS proxy (127.0.0.1:10808) with the already-unlocked MSYS `ssh-agent` (PID 890), using the `/tmp/g/ssh` wrapper.
2. **Upload:** `bootstrap.sh` uploads at about 75 KB/s per SSH stream, but streams add up. It was stopped, and the runtime archives, MetaX wheels and the proxy binary (395 MB) went up as 12 MB chunks over 24 parallel `ssh 'cat > …'` streams, at about 1.8 MB/s in total. That took 9 minutes, against about 90 for one stream. The server joined the chunks, and each file's SHA-256 was compared with the PC copy before it was moved into place: all 8 matched. The chunks remain in `/root/glm53-cache/upload-parts/`. `bootstrap.sh` then skipped those files as identical.
3. **Packages:** the Huawei apt mirror refused connections. `server-packages.sh` ran with `APT_MIRROR=https://mirrors.ustc.edu.cn/ubuntu` and `ALLOW_DEPENDENCY_UPGRADES=1`. Before and after versions of the 194 changed packages are in [logs/apt-20261122/](logs/apt-20261122/); no MACA, MetaX or KMD package changed.
4. **Runtime:** `install-glm-runtime.sh` validated in 315 s (`logs/install-glm-runtime-20261122.out`, [runtime/VALIDATED.json](runtime/VALIDATED.json)).
5. **RAM stage:** `MODEL=glm-5.3-flash-w8a8 ./dsctl.sh stage` started at 06:04:22 and was READY before 06:07:53. Keeper PID 63391. No model-file verification.
6. **Matrix server:** `MODEL=glm-5.3-flash-w8a8 ./dsctl.sh start` was READY after 335 s, and `dsctl.sh test` passed (258). Then `bench/glm-bench.sh`, 06:13–06:27. Server log: [logs/vllm-20261122-060753.log](logs/vllm-20261122-060753.log).
7. **Config A server:** `./dsctl.sh stop`, then `MODEL=glm-5.3-flash-w8a8 MAX_NUM_SEQS=384 ./dsctl.sh start` was READY after 280 s, and the test passed. Then `bash bench/tput/sweep.sh glm53-a-20261122 1 2 4 8 16 32 64 128 256 384`, 06:33–06:46. Server log: [logs/vllm-20261122-062742.log](logs/vllm-20261122-062742.log).

Tool SHA-256:
- `glm-bench.sh` (run from [../glm53-flash-tp8-20261113/glm-bench.sh](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/glm/evidence/glm53-flash-tp8-20261113/glm-bench.sh)): `1ad5e7eba1c44c6302a06b7f52f99596ac583dc847b11e5b2b5b163e46d2eb6f`
- `serving_sweep.py`: `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b`
- `sweep.sh` ([../../../deepseek/results/20261113-0731-throughput-tuning/runs/sweep.sh](../20261113-c550-deepseek-v4-flash-0731-throughput-tuning/runs/sweep.sh)): `1bcda6bc6567c0ed29c06548db9ca86dac6b956ea81d5b8f49bdd6401ca0e107`
- `tput-512.jsonl`: `91aa08d4c28b808cb62eb82cd769410ce0ac8be9bf054f297deb940cec05b9ed`
- `rfc9293.txt`: `6d9ac8be4b0286f8c3d337addf442b2eb6a9b14e1366594ea7fbc273f93dc2d9`
- `prepare_context_cases.py`: `a3fd6a38657c92186a761abeaaa4382f8b43abaedd9324b48c7ba53d2b0de441`. This is the working copy; it differs from the 13 November `39946c10…` only by an `--exact-chat` option that `glm-bench.sh` does not pass.
- `plot_bench.py`, which made the charts and tables: `25c59d2990c16de43ecead1393c3d69622e5826d2c98867b86d4d5cf6784c82e`

The two chart environments:
- `matrix/`: `--short-max-output 256 --context-max-output 256 --environment "GLM-5.3-Flash W8A8 INT8 (T-Head) · 8x MetaX C550, TP8 · Foretoken vLLM 0.30 / vLLM-MetaX, default CUDA graphs⏎MAX_NUM_SEQS 4, 4,096 batched tokens, 131K context, prefix cache on, reasoning effort low · 22 Nov 2026 rerun"`
- `sweep-a-chart/`: `--short-max-output 512` and the same environment, with the second line `Config A: MAX_NUM_SEQS 384, no async scheduling, 131K context, one request per client, reasoning effort low · 22 Nov 2026 rerun`

⏎ is a line break.

Raw request records, Prometheus snapshots, telemetry and generated prompts are git-ignored. Their 105 SHA-256 lines are at the end of `../../raw-files.sha256`.

## State at the end

- The config A server (`MAX_NUM_SEQS=384`) is still serving on port 8000 of the instance.
- RAM keeper 63391 holds the GLM copy.
- `/root/glm53-runtime` is validated.
