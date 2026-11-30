# DeepSeek V4 Flash 0731 concurrency sweep

Date: 30 October 2026, Asia/Hong_Kong. Server: SSH port 32627, model `deepseek-v4-flash-0731-w8a8`. The live profile allows four simultaneous sequences (`MAX_NUM_SEQS=4`), so larger request concurrency queues at the server. The measured peak is for this configuration, not an unconstrained sequence-count sweep.

Method: short repeated arithmetic prompt, reasoning effort `low`, 64-token output cap, streaming completions, aggregate generated-token throughput (reasoning tokens included). Concurrency 1–8 used 8 requests per case; 16 used 16 requests; 32 used 32 requests. All requests completed naturally; none hit the output cap. The fast sweep uses one short workload per level and is a saturation check, not a long-duration benchmark.

| Concurrent clients | Requests | Output tokens/s | Requests/s | p50 request latency (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 36.35 | 1.10 | 0.90 |
| 2 | 8 | 61.36 | 1.83 | 1.08 |
| 4 | 8 | 106.89 | 3.29 | 1.21 |
| 8 | 8 | 125.56 | 3.83 | 1.64 |
| 16 | 16 | 116.19 | 3.44 | 3.10 |
| 32 | 32 | 122.72 | 3.65 | 5.02 |

Throughput flattened after 8 clients: 32 clients reached 122.72 tokens/s, 2.3% below the 8-client result. Stop here for the current 4-sequence server. Higher client counts would queue; measuring more active sequences would require restarting with a larger `MAX_NUM_SEQS` and revalidating the server.

Command used for each case:

```powershell
.venv-benchmark-checks/Scripts/python.exe lib/serving_sweep.py --dataset <prompts-N.jsonl> --output <case-output> --concurrency <N> --effort low --max-output-tokens 64
```

The 1, 2, 4, and 8 cases are in `run/`; 16 and 32 are in `c16/` and `c32/`. Prompt files are retained next to them. Shared collector: `lib/serving_sweep.py`, SHA-256 `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b`.

The local collector could not sample `mx-smi` on the Windows PC; it recorded API `/metrics` snapshots around each case. GPU state was independently confirmed on the server with MetaX `nvtop --snapshot`.
