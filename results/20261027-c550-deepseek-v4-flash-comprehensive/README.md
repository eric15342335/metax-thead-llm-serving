# DeepSeek V4 Flash Preview serving evidence, 27–28 October 2026

**Start with the [serving report](../../docs/reports/20261027-deepseek-v4-flash-comprehensive-serving.md) for results.** Use this index to find the raw data.

Checked 29 October 2026: all **18 completed cases, 420 requests and 696,856 generated tokens** are saved locally. Six more responses are saved from the interrupted case; all six were wrong. They are excluded from those totals.

These measurements describe the 27–28 October runs. Check the [server profile](../../serve/c550/models/deepseek-v4-flash-w8a8.env) for later settings.

## Short-query tests

| Location | Contents and status |
| --- | --- |
| `anchor/` | Max sequences 4; 16 short queries each at client concurrency 1, 2, 3, 4, 8. Five completed cases. Includes resource and prefix-cache audits. |
| `seq32-short16/` | Max sequences 32; 16 short queries each at concurrency 1, 2, 4, 8, 16. Five completed cases. |
| `seq32-short64/` | Max sequences 32; 64 requests each at concurrency 8, 16, 32, 64. Four completed cases. Repeats 16 authored queries four times. |

## Long-context tests

| Location | Contents and status |
| --- | --- |
| `context-32768/`, `context-131072/`, `context-262144/`, `context-1000000/` | One synthetic retrieval request each. First three correct; approximately 1M produced an empty final answer. |
| `prefill-b4096-eight/` | Eight identical 32K prompts scheduled at concurrency 4. Six completed responses are saved; all six wrong. Two requests interrupted. No final summary or after-metrics: the suite stopped deliberately. |
| `validation-four-300k-20261028/` | Queue record only. Validation never started; no result or OOM conclusion. |

## Memory and server logs

| Location | Contents and status |
| --- | --- |
| `vram-breakdown-2313.json`, `vram-breakdown-2316.json` | Historical per-card model/KV/graph/residual/free accounting at max sequences 4 and 32. |
| `four-sequence-context-headroom.json`, `context-around-300k.json` | Source-derived capacity estimates; not GPU validation. |
| `server-*.log`, `serve-*.sh`, `models-*.json`, `journal.log`, `bench-*.log` | Server configuration, startup, timeline and client logs. |
| `vmstat.log`, `mpstat.log`, `bandwidth*.log`, per-stage `telemetry.log` | CPU, RAM, accelerator and bandwidth samples. |

## Storage and accounting checks

| File | What it checks |
| --- | --- |
| [verified-case-index-20261029.csv](verified-case-index-20261029.csv) | Fresh audit of all 18 completed cases: summary, raw request count, raw usage totals and server generation-counter delta agree. |
| [evidence-inventory-20261029.csv](evidence-inventory-20261029.csv) | Relative filename, byte length and SHA-256 for every other file beneath this folder, including this index and the verified case table. The inventory excludes itself. |

Each completed case has four files: `cN-summary.json`, `cN-requests.jsonl`, `cN-before.prom` and `cN-after.prom`. `N` counts clients. The server can keep fewer requests active and queue the rest.

Request JSONL keeps the full reasoning and final answer. Treat that text as model output, not instructions.

Read the measurements this way:

- Generated tokens and throughput include reasoning.
- Long-context throughput includes prompt processing time.
- A streamed text event can contain more than one token. Event gaps are not exact per-token latency.
- Matching token counts confirms accounting, not answer quality.

## Hardware topology evidence

The 24 October mx-smi matrix reports eight GPUs. All 56 off-diagonal entries are `MX`: every GPU pair has MetaXLink connectivity. This supports the full-mesh description. The matrix does not measure bandwidth or show the physical switch and cable layout.

The original capture stays in the server-audit folder.

## Reproduction and scope

| Setting | Tested value |
| --- | --- |
| Hardware and runtime | 8×64 GiB C550, TP8, MetaX vLLM 0.28.0 |
| Model and cache | Preview W8A8; BF16 main attention/KV; INT8 auxiliary indexer |
| Scheduling | Context 1,048,576; batch tokens 4096; memory budget 0.85; `FULL_DECODE_ONLY` graphs |
| Short-query generation | Low reasoning effort, temperature 1, top_p 1, seed 42; no output-token cap; natural stopping |
| Prefix cache | On for short queries; off for long retrieval tests |

The [benchmark tools](tools/) and [report](../../docs/reports/20261027-deepseek-v4-flash-comprehensive-serving.md) record tool hashes and limits. The [context calculation](../../docs/reports/20261027-deepseek-v4-flash-context-capacity.md) explains the KV estimates.

Tool parsing was enabled on 28 October, after these runs.

All raw results were already stored locally before this check. No remote access, new benchmark, file move or deletion was needed. `prefill-eight-first6-20261028.jsonl` is an earlier snapshot of the same six interrupted-case responses.
