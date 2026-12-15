# GLM-5.3-Flash TP8 int8 KV with L2 HiCache on SGLang 1.0.0

2026-12-15, 8 x C550, SGLang 1.0.0. Same day and engine as `results/20261215-c550-glm-5.3-flash-tp8-sglang100`, benchmarked against the live production server after it was switched from the morning's bfloat16 KV profile to the int8 KV profile with a 60 GB/rank L2 host cache. The server was not restarted for the benchmark.

Server settings (from `server-info.json`): `served_model_name` glm-5.3-flash-w8a8-int8-v2, `tp_size` 8, `ep_size` 1, `mem_fraction_static` 0.76, `max_running_requests` 64, `max_mamba_cache_size` 320, `context_length` 262144, `kv_cache_dtype` int8, `max_total_num_tokens` 850,688 (4.89 GB/rank KV), `page_size` 256, `chunked_prefill_size` 4096, `max_prefill_tokens` 16384, `speculative_algorithm` None (the 1.0.0 NEXTN shim patch is not applied, `SPEC=0`), prefill CUDA graphs disabled (`disable_prefill_cuda_graph` true), decode CUDA graphs bs 1-64 (1.3 GB), `hicache_size` 60 (write_through, direct IO; 6,525,440 host tokens = 37.9 GB/rank of L2), `attention_backend` dsa, DCP off (`dcp_size` 1). Weights served from the RAM copy under `/root/deepseek-w8a8/`.

Measured with `lib/bench_matrix.py` (manifest.json): `--output /root/deepseek-w8a8/results/20261215-c550-glm-5.3-flash-tp8-sglang100-int8-l2 --short-levels 1,2,4,8,16,32,64 --context-source rfc9293.txt --context-targets 32000 --context-levels 1,2,4 --context-requests 4`. Reasoning effort low, temperature 1.0, seed 42, 2 waves per level with at least 16 requests.

## Short prompts, 512-token answers

Every request hit the 512-token cap, so these runs measure decode of reasoning text. Per-client tok/s is aggregate output divided by concurrent clients.

| Clients | Requests | Output tok/s | Per client | TTFT p50 (s) | TPOT p50 (ms) | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 52.3 | 52.3 | 0.21 | 18.4 | 9.6 |
| 2 | 16 | 92.6 | 46.3 | 0.31 | 20.4 | 10.7 |
| 4 | 16 | 168.2 | 42.0 | 0.41 | 23.0 | 12.2 |
| 8 | 16 | 301.7 | 37.7 | 0.39 | 25.8 | 13.6 |
| 16 | 32 | 479.0 | 29.9 | 0.55 | 32.4 | 17.1 |
| 32 | 64 | 758.7 | 23.7 | 0.48 | 41.3 | 21.6 |
| 64 | 128 | 1,129.7 | 17.7 | 0.85 | 54.7 | 29.0 |

With the server's real 64-request admission cap this is the first c-sweep where c64 runs at true 64 concurrent: peak aggregate output reaches 1,130 tok/s, and TTFT p50 stays at 0.85 s (the morning bf16 run's c64 admitted 128 requests against a 155-slot mamba pool and queued their prefill, 17.45 s TTFT at 979 tok/s). Per-request decode is slower than the morning run from c4 up (TPOT 54.7 ms versus 33.6 ms at c64; 18.4 ms versus 18.2 ms at c1): the int8 KV read path costs decode speed under load, most of it appearing between c8 and c64.

## Long prompts, 32,010-token prompts, 256-token answers

Prompts are RFC 9293 text with three planted retrieval records, measured with the server's tokenizer (32,010 prompt tokens each). Four requests per case; every request finished and answered correctly.

| Clients | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Per-request tok/s | Latency p50 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.51 | 4.52 | 19.0 | 52.7 | 5.8 |
| 2 | 4.83 | 8.40 | 78.9 | 12.7 | 10.3 |
| 4 | 11.76 | 17.67 | 125.2 | 8.0 | 20.0 |

Single-client 32k prefill takes 4.5 s (about 7,100 prompt tokens/s), within 6% of the morning bf16 run (4.27 s) and the 0.5.21 int8 run (4.27 s equivalent); prefill is not hurt by the int8 KV or the disabled prefill graphs. Decode under long prompts is slower than the bf16 run at c2 and c4 (TPOT 78.9/125.2 ms against 49.8/107.3 ms), the same int8 decode cost the short sweep shows.

## L2 host cache behavior

The L2 write path worked and stayed lossless; the read path was never exercised by this workload. Across the run the server backed up 403,456 KV tokens to L2 (`hicache_backup_tokens_total` 32,000 before the first case to 435,456 after the last 32k case, a logical count every rank reports identically), ending with 435,456 of the 6,525,440-token host pool in use (`hicache_backup_bytes_total` 5.5 GB per rank). No tokens were dropped (`hicache_dropped_tokens_total` 0 for both `host_pressure` and `write_through_unbacked_eviction`). Because the bench prompts are all distinct and 850,688 L1 tokens never filled, nothing was re-read from the host: `prefill_effective_tokens_total` shows `host_hit` 0 and `storage_hit` 0 at every case (the constant 32,000 `device_hit` predates the benchmark, left in the radix tree by earlier traffic on this server). A prefix-repeat-after-L1-eviction case is still needed to measure the L2 hit path; the 13 December production profile runs on 718,784 L1 tokens where eviction reaches L2 in normal traffic.

## Context

- SGLang 1.0.0, bf16 KV, no L2, same workload, this morning (`results/20261215-c550-glm-5.3-flash-tp8-sglang100`): c1 53.8 tok/s, peak 979 tok/s at c32/c64, c64 TTFT p50 17.45 s (128 admitted), 32k TTFT 4.27 s. This run trades mid-sweep aggregate throughput (479/759 versus 553/964 tok/s at c16/c32) for the working 64-way admission and a 14x larger KV pool.
- SGLang 0.5.21 production baseline, 13 December (`results/20261213-c550-glm-5.3-flash-nospec-agentic`; int8 KV, 718,784 tokens, L2 60): its short c1-c64 sweep is the production baseline, but on the agentic profile with 96-token answers, so latencies are not comparable to this essay-512 sweep. Its c64 aggregate was 907 tok/s.
- Speculative decoding remains off: the 1.0.0 wheel's NEXTN draft worker does not import (`SPEC=0`, see `server.env`); on 0.5.21 MTP raised single-client decode from 58.2 to 83.6 tok/s (`results/20261213-c550-glm-5.3-flash-mtp-b1-64`).

Files: `manifest.json`, `server-info.json`, `ctx/`, `ctx-32000/`, `short/`, `telemetry.log`, `tables.md`, and the two charts. `run.yaml` holds the metadata.
