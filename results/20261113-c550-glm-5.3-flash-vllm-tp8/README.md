# GLM-5.3-Flash W8A8 on 8x MetaX C550, 13 November 2026

> Ran before the 22 November graph fix, with vLLM deriving the CUDA graph capture list from `MAX_NUM_SEQS`. The profile now pins `cudagraph_capture_sizes` to 10 entries, which changes batch-1 decode, startup time and KV capacity: see [glm53-flash-batch1-diagnosis-20261122](../20261122-c550-glm-5.3-flash-vllm-batch1-diagnosis/README.md). The server settings recorded here are superseded.

T-Head checkpoint `T-HEAD/GLM-5.3-Flash-Quant-W-INT8-PerChannel-A-INT8-PerToken` at revision `9f7ff65f…`, served from a RAM copy by `projects/deepseek/server/dsctl.sh` with profile `models/glm-5.3-flash-w8a8.env`. The runtime is Foretoken's patched vLLM 0.30.0.dev0 / vLLM-MetaX 0.29.0.dev0 in `/root/glm53-runtime` (`runtime/` holds its lock, manifest and install log). The instance was on SSH port 31468: 8 C550 GPUs (64 GiB each), MACA 3.8.2.6.

Server settings: TP8, DP1, BF16 activations with compressed-tensors W8A8, vLLM's default torch.compile and CUDA graph mode (FULL_AND_PIECEWISE), 131,072-token context, 4 sequences, 4,096 batched tokens, GPU memory utilization 0.85, prefix caching on (vLLM default), reasoning parser `glm47`.

## Benchmark matrix (graph mode)

`bench-graph-matrix/`, made by `glm-bench.sh` (SHA-256 `1ad5e7eb…`) with `lib/serving_sweep.py` (`34958326…`) and `lib/prepare_context_cases.py` (`39946c10…`). Streaming chat requests, reasoning effort low, temperature unset (server default), output capped at 256 tokens. Long inputs are RFC 9293 text with three planted records; each request starts with a distinct line, and each concurrency level has its own prompts, so the prefix cache never reuses a prompt. Short prompts ask for a 150-word explanation of one of 8 TCP topics. TPOT is estimated from token usage and the first and last streamed text events.

| Input | Concurrency | Prompt tokens | Output tokens (mean) | Finished naturally | Records found | TTFT p50 (s) | TTFT p95 (s) | TPOT p50 (ms) | Output tok/s | Input tok/s | Latency p50 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short | 1 | 24 | 218 | 8/8 | n/a | 0.31 | 0.34 | 27.1 | 35.0 | 3.8 | 6.2 |
| short | 2 | 24 | 212 | 8/8 | n/a | 0.35 | 0.56 | 30.3 | 61.1 | 6.9 | 6.6 |
| short | 4 | 24 | 219 | 8/8 | n/a | 0.52 | 0.60 | 32.9 | 105.1 | 11.4 | 7.6 |
| 4K | 1 | 4,106 | 34 | 4/4 | 4/4 | 1.15 | 1.19 | 26.1 | 16.6 | 2,003 | 2.0 |
| 4K | 2 | 4,106 | 34 | 4/4 | 4/4 | 2.09 | 2.40 | 31.4 | 20.5 | 2,479 | 3.3 |
| 4K | 4 | 4,106 | 34 | 4/4 | 4/4 | 4.36 | 4.51 | 33.7 | 24.5 | 2,960 | 5.5 |
| 16K | 1 | 16,080 | 34 | 4/4 | 4/4 | 4.16 | 4.17 | 26.0 | 6.7 | 3,186 | 5.1 |
| 16K | 2 | 16,080 | 36 | 4/4 | 4/4 | 6.36 | 7.76 | 60.8 | 8.0 | 3,594 | 8.9 |
| 16K | 4 | 16,080 | 36 | 4/4 | 4/4 | 11.92 | 15.39 | 135.6 | 8.6 | 3,824 | 16.6 |
| 64K | 1 | 64,076 | 34 | 4/4 | 4/4 | 16.58 | 16.61 | 26.4 | 1.9 | 3,663 | 17.5 |
| 64K | 2 | 64,076 | 34 | 4/4 | 4/4 | 19.99 | 31.37 | 397.8 | 2.0 | 3,783 | 33.6 |
| 64K | 4 | 64,076 | 34 | 4/4 | 4/4 | 43.80 | 64.20 | 686.4 | 2.0 | 3,806 | 66.6 |
| 120K | 1 | 119,611 | 33 | 4/4 | 4/4 | 32.56 | 32.61 | 26.0 | 1.0 | 3,581 | 33.5 |
| 120K | 2 | 119,611 | 31 | 4/4 | 4/4 | 38.61 | 61.86 | 819.9 | 0.9 | 3,628 | 64.0 |
| 120K | 4 | 119,611 | 32 | 4/4 | 4/4 | 84.77 | 127.28 | 947.9 | 0.9 | 3,603 | 114.3 |

Every request finished naturally, and all 60 long-input requests returned all three planted records. Decode costs 26 to 27 ms per token for one request at every input length from 24 to 119,611 tokens. Prefill runs at about 3,600 to 3,800 input tokens per second once inputs reach 16K, so long inputs at concurrency 2 and 4 wait for each other's prefill. Their decode steps also share batches with the other requests' 4,096-token prefill chunks, which is what raises their TPOT to 136 to 948 ms. Short prompts scale almost linearly: 105 output tok/s at concurrency 4.

Charts (made 22 November): [concurrency.png](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/glm/evidence/glm53-flash-tp8-20261113/concurrency.png) for the short prompts and [context.png](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/glm/evidence/glm53-flash-tp8-20261113/context.png) for the long inputs, with SVGs beside them and the same numbers in [tables.md](tables.md). Per-request decode there is 1 / TPOT p50. Command, from the workspace root with `.venv-benchmark-checks`: `lib/plot_bench.py` (SHA-256 `25c59d2990c16de43ecead1393c3d69622e5826d2c98867b86d4d5cf6784c82e`) `projects/glm/evidence/glm53-flash-tp8-20261113/bench-graph-matrix --output projects/glm/evidence/glm53-flash-tp8-20261113 --short-max-output 256 --context-max-output 256 --environment "GLM-5.3-Flash W8A8 INT8 (T-Head) · 8x MetaX C550, TP8 · Foretoken vLLM 0.30 / vLLM-MetaX, default CUDA graphs⏎MAX_NUM_SEQS 4, 4,096 batched tokens, 131K context, prefix cache on, reasoning effort low · 13 Nov 2026"` (⏎ is a line break).

`bench-graph-matrix-cache-invalid/` is an earlier run of the same matrix in which every concurrency level reused the same 4 prompts. Its long-input rows at concurrency 2 and 4 were served from the prefix cache (for example, 120K prompts finished in 2 to 4 s), so only its concurrency-1 and short rows are valid. They agree with the table above.

## Graph mode compared with eager

Same server settings, 128K context, 4 sequences. `scale-eager-128k/` and `scale-graph-128k/`, made by `glm-scale.sh`; short prompts are 4 TCP questions with a 256-token cap.

| Workload | Eager TTFT (s) | Graph TTFT (s) | Eager TPOT (ms) | Graph TPOT (ms) | Eager output tok/s | Graph output tok/s |
|---|---:|---:|---:|---:|---:|---:|
| short, concurrency 1 | 0.45 | 0.29 | 188.7 | 27.1 | 5.2 | 35.2 |
| short, concurrency 2 | 0.97 | 0.47 | 198.1 | 30.0 | 9.7 | 60.7 |
| short, concurrency 4 | 0.70 | 0.57 | 197.7 | 31.4 | 18.9 | 106.9 |
| 16K retrieval, concurrency 1 | 5.06 | 4.17 | 194.0 | 26.6 | 2.9 | 6.7 |
| 120K retrieval, concurrency 1 | 32.76 | 32.56 | 185.8 | 26.3 | 0.9 | 1.0 |

CUDA graphs cut decode time per token by about 7x. Prefill time is nearly unchanged.

## Graph crash isolation

4K context, 1 sequence, `vllm serve` started directly by `glm-graph-matrix.sh` (final version, SHA-256 `7615f989…`). Decode time per token is (time for 256 forced tokens − time for 64) / 192. Logs: `graph-20261113-122546/`, `graph-20261113-123813/`.

| Graphs | torch.compile | `MACA_DIRECT_DISPATCH=1` | `MACA_GRAPH_LAUNCH_MODE=5` | Result | Decode ms/token |
|---|---|---|---|---|---:|
| FULL_DECODE_ONLY | on | yes | yes | crash, illegal memory access in warmup | — |
| default | on | yes | yes | crash, illegal memory access in warmup | — |
| FULL_DECODE_ONLY | off | yes | yes | crash | — |
| none | on | yes | yes | `7006652` | not measured |
| FULL_DECODE_ONLY | on | no | no | `7006652` | 27.7 |
| default | on | no | no | `7006652` | 26.6 |
| FULL_DECODE_ONLY | on | yes | no | crash | — |
| FULL_DECODE_ONLY | on | no | yes | first wrote `7012652`, then corrected itself to `7006652` | 28.5 |
| none (eager) | off | yes | yes | `7006652` | 195.6 |
| none (eager) | off | no | no | `7006652` | 180.9 |

The profile therefore sets neither MACA variable. Foretoken's runtime image sets both.

## Acceptance

`accept-eager/` (eager, 4K, 1 sequence) and `accept-graph/` (graph mode, 128K, 4 sequences), made by `glm-accept.sh` at temperature 0 with reasoning effort low. Both returned `7006652` for 1234 × 5678 three times, the first 25 primes, and all three records from a 3,146-token prompt, and every returned logprob was finite. In graph mode the three arithmetic answers used 82, 58 and 64 completion tokens, so repeated temperature-0 requests are not bit-identical there; in eager mode all three used 58.
