# DeepSeek 0731 max-sequences startup search and throughput sweep

Date: 30 October 2026 (Asia/Hong_Kong). Instance: SSH port 32627, model `deepseek-v4-flash-0731-w8a8`, MetaX vLLM 0.28.0, eight C550 GPUs.

## Startup search

The user requested 512 concurrent sequences. `MAX_NUM_SEQS=512` failed during `FULL_DECODE_ONLY` graph capture; the 67-shape capture list reached 512, workers logged MCCL socket resets, and EngineCore aborted without a more specific root exception. A binary search over valid multiples of eight found 504 as the highest startable value: 264, 384, 448, 480, 496 and 504 all reached READY; 512 failed. At 504, the arithmetic smoke test returned 258/PASS. The saved local and server profiles now default to 504.

## Method

Used the existing `lib/serving_sweep.py` unchanged (SHA-256 `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b`). Repeated prompt: `What is 17*23-19*7? Answer with the number only.` Low reasoning effort, streaming, 64-token output cap. The harness counts generated completion tokens including reasoning. Every request stopped naturally; none hit the cap.

Concurrency 1–64 ran from the PC through SSH forwarding. The high-load comparisons ran against the server loopback API using the same collector streamed over SSH stdin, after the forwarded connection refused at high load. The 128 and 256 loopback cases each sent 256 requests (two waves at 128); from 16 upward, each other case sent one request per client. Concurrency 1–8 sent eight requests each. These are quick single-pass saturation measurements, not repeated statistical trials.

| Concurrent requests | Requests | Output tokens/s | Request latency p50 (s) | Source |
| ---: | ---: | ---: | ---: | --- |
| 1 | 8 | 36.52 | 0.91 | PC tunnel |
| 2 | 8 | 60.69 | 1.08 | PC tunnel |
| 4 | 8 | 114.29 | 1.14 | PC tunnel |
| 8 | 8 | 193.63 | 1.35 | PC tunnel |
| 16 | 16 | 361.33 | 1.44 | PC tunnel |
| 32 | 32 | 684.78 | 1.53 | PC tunnel |
| 64 | 64 | 1,157.83 | 1.81 | PC tunnel |
| 128 | 256 | 1,896.94 | 2.21 | Server loopback |
| 256 | 256 | 2,640.86 | 3.12 | Server loopback |
| 384 | 384 | 2,922.63 | 4.16 | Server loopback |
| 448 | 448 | **3,008.00** | 4.71 | Server loopback |
| 504 | 504 | 2,560.61 | 6.26 | Server loopback |

Throughput peaked at 448. The 384→448 gain was 2.9%; at 504, throughput fell 14.9%, so the tested curve had flattened and declined at the maximum setting. The high-load results are most comparable to each other because they used the same remote loopback path.

The 504 setting is a scheduling ceiling, not a promise that 504 long contexts fit in KV cache. The latest KV pool holds 1,766,776 tokens total; this sweep used short prompts.

## Evidence

- Local summaries and request records for 1–256: this directory's `c<N>/` folders.
- Successful server-loopback summaries, request records, metrics and MetaX telemetry: `remote-loopback/`.
- Prompt corpora: `prompts-<N>.jsonl`.
- Failed forwarded-load attempts at 384 and 504 are preserved in the top-level `c384/` and `c504/` folders; those attempts do not represent server inference failures.
- Server-side loopback copies remain under `/root/deepseek-w8a8/results-20261030-maxseq504/`.
