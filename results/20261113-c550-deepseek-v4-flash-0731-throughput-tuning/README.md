# DeepSeek 0731 throughput tuning

Date: 13 November 2026 (Asia/Shanghai). Instance: SSH port 31468, eight MetaX C550 64 GB GPUs, MetaX vLLM 0.28.0, model `deepseek-v4-flash-0731-w8a8`, TP8, context 1,048,576, served from the RAM copy.

Result: the profile now uses `GPU_MEM_UTIL=0.90`, `MAX_NUM_SEQS=384` and `--async-scheduling`. Aggregate output rose from 2,948 tok/s (old profile, best level) to 3,753 tok/s at 384 concurrent requests, +27%, with no preemptions.

## Workload and tool

- `runs/tput-512.jsonl`: 512 distinct prompts of about 30 tokens, each asking for a 400-word explanation of one of 16 topics.
- `lib/serving_sweep.py` unchanged (SHA-256 `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b`) on the server loopback API, low reasoning effort, `--max-output-tokens 512`. Every request reached the 512-token cap, so each run measures decode of reasoning text.
- Single-wave runs (`<tag>-w<N>`) send the first N prompts at concurrency N through `runs/sweep.sh`, which also reads `vllm:num_preemptions_total` before and after. `runs/base/` is the first sweep, 512 requests per level, so 448 and 504 there include a short second wave.

## Results

Output tokens per second over the whole run; TPOT is the harness estimate per request (p50).

| Run | GPU mem | Max seqs | Async | Clients | Output tok/s | TPOT p50 (s) | Preemptions |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| base | 0.85 | 504 | no | 64 | 1,484 | 0.042 | 0 |
| base | 0.85 | 504 | no | 256 | 2,948 | 0.085 | 0 |
| base | 0.85 | 504 | no | 448 | 2,442 | 0.139 | 421 |
| base | 0.85 | 504 | no | 504 | 2,472 | 0.138 | 421 |
| base-w448 | 0.85 | 504 | no | 448 | 2,385 | 0.134 | 421 |
| base-w504 | 0.85 | 504 | no | 504 | 2,454 | 0.140 | 470 |
| u90 | 0.90 | 504 | no | 256 | 2,915 | 0.086 | 0 |
| u90 | 0.90 | 504 | no | 384 | 3,300 | 0.115 | 0 |
| u90 | 0.90 | 504 | no | 448 | 2,481 | 0.148 | 291 |
| async | 0.90 | 504 | yes | 256 | 3,263 | 0.076 | 0 |
| async | 0.90 | 504 | yes | 384 | 3,764 | 0.100 | 0 |
| s384 | 0.90 | 384 | yes | 448 | 3,112 | 0.102 | 0 |
| s384 | 0.90 | 384 | yes | 504 | 3,212 | 0.103 | 0 |
| **final (profile)** | 0.90 | 384 | yes | 384 | **3,753** | 0.100 | 0 |

The s384 rows at 448 and 504 clients include the queued requests beyond 384, which run as a second, smaller wave; per-request TPOT stays at the 384 level.

## Batch-1 decode on the final profile

8 sequential requests (`runs/final-b1/`), same prompts and 512-token cap: 62.6 output tok/s, 15.6 ms per token (TPOT p50), first text after 0.17 s. The 30 October batch-1 figure, 44.69 tok/s, came from shorter answers that include more first-token time, so the two are not directly comparable.

## Findings

- **KV capacity limits throughput.** At util 0.85 each card has 13.77 GiB of KV (1,680,150 tokens). vLLM's log showed about 331 to 343 requests running with the KV cache 98-99% full and the rest waiting, and the preemption counter rose by 421 to 470 per run at 448 and 504 clients. Preempted requests are recomputed, so throughput at 448 fell below the 256 level.
- **Util 0.90** raised KV to 16.95 GiB (2,067,612 tokens). Cards then use 63.9 of 64 GiB, about 1.6 GiB free; MetaX leaves CUDA graph memory (0.92 GiB) out of the budget, so higher values are risky. 384 clients ran without preemption: 3,300 tok/s.
- **`--async-scheduling`** (MetaX keeps it off by default) cut TPOT at 384 from 0.115 to 0.100 s: 3,764 tok/s. With it the log reports 17.09 GiB but 1,619,592 KV tokens. Correctness checks with it on: `dsctl.sh test` PASS on every start, `37*41-12*13` answered `1361` three times at temperature 0, sampled long outputs read coherently.
- **384-sequence cap.** Without a cap, more than about 400 short requests start preempting. With 384, 448 and 504 clients run without preemption (3,112 and 3,212 tok/s including the queued tail).
- Graph sizes: vLLM 0.28 captures multiples of 16 above 256 and drops sizes above `max-num-seqs`, so with 504 batches of 497-504 ran eager (GPT-6.1 Sol web check, `sol-research-report.md`). At 384 the largest batch is a captured size.
- Workload scope: short prompts and 512-token outputs. Long prompts use far more KV per request, so their useful concurrency is lower than 384.

## Not tried

`FULL_AND_PIECEWISE` graphs, DP8 with expert parallelism, `--stream-interval`, a smaller `MAX_MODEL_LEN` to see whether it frees KV memory, and caps between 384 and 448.

## Files

- `runs/`: summaries (`c<N>-summary.json`, `status.json`), sweep logs and `sweep.sh`. Per-request records, Prometheus snapshots and telemetry are git-ignored; `../../raw-files.sha256` lists them.
- `server-logs/`: the vLLM log of each start; the first line is the exact command.
- `sol-research-report.md`: GPT-6.1 Sol (medium) source review of vLLM 0.28 and vLLM-MetaX flags.
