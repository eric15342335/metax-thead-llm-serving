# Timing audit

15 November 2026. Scope: all 55 PPU W8A8 cases recorded before this audit, plus thirteen follow-up cases. Other models and servers are outside this audit.

## What the audit checks

Every numeric summary field was recomputed from raw responses with the unchanged shared collector. Request completion, ordered stream-event timestamps, usage arithmetic and independent server token/request counters were checked. All 68 cases pass: 7,875 requests and 4,082,789 generated tokens. See [comprehensive-audit.csv](comprehensive-audit.csv). Cold and warmed timing are assessed separately from accounting.

## Findings

| Finding | Evidence | Treatment |
| --- | --- | --- |
| C8 first-use compilation | First wave about 29.44 s, next about 10.61 s; compiler output during the stall | Original 204.47 tok/s retained as cold-inclusive; three warmed repeats give median 381.13 tok/s, and the full warmed sweep gives 382.25 |
| C16 first-use compilation | First wave about 29.64 s, next about 12.35 s; compiler output during first prefill | Full warmed sweep gives 650.43 tok/s, compared with original 389.91 |
| 64K/C1 first-use compilation | First TTFT 41.069 s; later TTFT 5.865 to 5.942 s; compiler output at 06:24 | Original 256-token budget repeated: all four TTFTs 5.909 to 6.013 s, all answers exact |
| 131K/C4 compilation | Compiler output during last prefill, around 06:29:40 to 06:29:48 | Original 256-token budget repeated: TTFT p95 58.71 s versus 64.99; three exact natural stops, one capped output |
| Initial 4K retrieval probe cold start | TTFT 34.056 s versus subsecond baseline 4K timings after warmup | Retained as startup acceptance, separate from steady-capacity results |
| Cap-384 trial slowdown | 599 request-retractions, reduced sliding-window pool | Retained as a failed tuning choice |
| C256/C384 queueing and throughput variation | Offered concurrency exceeds 224 running requests; finite request sets drain unevenly | Full warmed sweep reproduces the dip: C224 3,685, C256 3,308, C384 3,462 tok/s; retained as delivered performance |
| Eager control | Four requests with a 128-token cap, compared with graph runs using 512 | Retained as an initial control with a different output length |
| Natural-query and context throughput variation | Generated answer lengths vary; prefill and scheduling are included | Compare like conditions and retain actual token counts |

Concurrency is the maximum client count, not a forced fixed GPU batch. Aggregate output is generated tokens divided by whole-case elapsed time, including prefill, scheduling and any first-use compilation. TPOT measures the streamed decode span and can include another request's prefill.

## New measurements

The thirteen new cases completed on the unchanged selected 224-request configuration: eleven short-prompt concurrency levels and two focused context conditions. They add 2,280 requests and 1,164,653 generated tokens. All 65 new remote result files match local SHA-256 digests in [timing-audit-transfer.csv](timing-audit-transfer.csv). Raw-file hashes are appended to the project index.

The new server-log interval contains no compiler messages or cache-full/retraction events. Both context repeats recorded zero prefix-cache token hits. The final health check returned HTTP 200 with the original server and RAM keeper alive and all cgroup memory-event counts zero. Resource samples have no monitor errors; see [warm-resource-summary.csv](warm-resource-summary.csv).

## Updated plots

- [Full warmed concurrency sweep](warm-audit/concurrency.png), with [SVG](warm-audit/concurrency.svg) and [tables](warm-audit/tables.md).
- [Focused warmed context repeats](warm-audit/context.png), with [SVG](warm-audit/context.svg). This contains two conditions, not a complete warmed context matrix.
- Original [concurrency](concurrency.png) and [context](context.png) plots regenerated with explicit cold-compilation labels.

Cold baseline figures remain separate because they use a 128-request limit. The shared plotter now separates crowded C224/C256 ticks and value labels. The required gate and nine unit tests pass; exact plot arguments and tool hashes accompany the figures.
