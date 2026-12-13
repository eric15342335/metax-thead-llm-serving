# Does the DSA kpool metadata fusion flag speed up GLM-5.3-Flash? (6 December 2026)

## The question

We serve GLM-5.3-Flash W8A8 INT8 v2 with SGLang `0.5.19+512ddff883.maca3.10.1.13` on 8 MetaX C550
cards, with decode context parallelism (`--dcp-size 8`) and NEXTN speculative decoding (2 steps,
top-k 1, 3 draft tokens). Terms used below:

- **DSA** is DeepSeek Sparse Attention. For each query it scores the whole context with a small
  pass called the indexer, keeps the best `index_topk` tokens, and attends only to those. This
  checkpoint uses `index_topk` 2048 and scores in pools of `index_kpool` 4 tokens.
- **Metadata** is the per-step bookkeeping that tells the attention kernels which pages and rows to
  read. It is built on the processor (CPU) before each forward pass.
- **TPOT** is time per output token, measured from a request's first streamed text to its last and
  divided by the number of output tokens minus one. It leaves out the wait for the first token.

The installed wheel has an environment flag,
`SGLANG_EXPERIMENTAL_DSA_KPOOL_METADATA_FUSION`, described in `sglang/srt/environ.py:1578` as:
"Later draft steps reuse step-0 metadata instead of recomputing it." Because NEXTN runs the draft
twice per decode step, this should remove processor work from every decode step. The question was
whether it makes the server measurably faster.

## The answer

**No measurable gain in total throughput, and a small consistent gain in decode time that this
experiment cannot separate from run-to-run noise.** The flag is not enabled on the server.

Total output tokens per second, the same sweep run twice:

| Clients | Fusion off | Fusion on | Change |
| ---: | ---: | ---: | ---: |
| 1 | 83 | 86 | +3.0% |
| 2 | 148 | 148 | -0.4% |
| 4 | 255 | 249 | -2.0% |
| 8 | 423 | 409 | -3.2% |
| 16 | 580 | 592 | +2.0% |
| 31 | 820 | 832 | +1.4% |

The changes have mixed signs and none is larger than 3.2%, so the flag does not change total
throughput at any level tested.

Median TPOT, which measures decoding alone and is the metric this flag should move:

| Clients | Fusion off | Fusion on | Change |
| ---: | ---: | ---: | ---: |
| 1 | 11.7 ms | 11.3 ms | -3.4% |
| 2 | 13.0 ms | 12.8 ms | -1.5% |
| 4 | 14.6 ms | 14.4 ms | -1.4% |
| 8 | 17.5 ms | 17.2 ms | -1.7% |
| 16 | 24.5 ms | 24.3 ms | -0.8% |
| 31 | 35.8 ms | 34.6 ms | -3.4% |

Lower is better, and the flag is lower at all six levels, by 0.8% to 3.4%. Six out of six in the
same direction is more than chance would usually give, but the size of each change is inside the
spread we measured on one unchanged configuration: an earlier single-level run with the flag off
recorded 84.6 output tokens per second and 11.39 ms median TPOT, while the sweep's own flag-off
run recorded 83.1 and 11.7 ms. That is a 1.8% spread in throughput and 2.7% in TPOT between two
runs of the same server. Confirming a gain this small needs several repeats of each setting, which
this experiment did not do.

Chart: [charts/concurrency.png](charts/concurrency.png), with the full tables in
[charts/tables.md](charts/tables.md).

## How the runs were made

Both runs used `lib/bench_matrix.py` with `--short-levels 1,2,4,8,16,31`, which is 400-word
prompts, up to 512 output tokens per request, two waves per level and at least 16 requests per
level. Levels stop at 31 because the server resolves `max_running_requests` to 31: the profile asks
for 128, and the Mamba state cache (`--max-mamba-cache-size 155`) caps it, which the startup log
and the graph capture list (`bs=[1, 2, 4, 8, 16, 31]`) both show. Staying at or below 31 keeps
queueing out of the comparison.

The flag-on server was started by exporting the variable so that `dsctl.sh` passed it down through
`env` and `setsid nohup`. The server was then restarted without it for the flag-off sweep.

Run folders, which stay on disk and are not committed: `bench-fusion-on/` and `bench-fusion-off/`,
each holding `manifest.json`, `telemetry.log` and a `short/` folder with one summary, one request
log and two Prometheus snapshots per level.

## What is not known

- **Whether the flag reached the worker processes.** The launcher process had
  `SGLANG_EXPERIMENTAL_DSA_KPOOL_METADATA_FUSION=1` in its environment, read from
  `/proc/<pid>/environ`. The eight scheduler workers could not be checked the same way, because
  SGLang renames them with `setproctitle`, which overwrites the memory region that `/proc` reads
  the environment from; a worker's `environ` file reads as 3,811 lines of unrelated text. SGLang
  logs nothing when the flag is accepted. It only warns when the geometry does not support fusion
  (`sglang/srt/layers/attention/dsa_backend.py:605`), and that warning did not appear, which is
  expected either way for this checkpoint. So a null result here cannot be told apart from a flag
  that never arrived. To settle it, put the variable in the profile's `SGLANG_ENV`, where it is
  written into the recorded command line, and repeat.
- The geometry gate itself does pass: fusion needs `index_kpool > 1`, `page_size == 64`,
  `page_size % index_kpool == 0` and `index_topk % index_kpool == 0`
  (`dsa_backend.py:350`), and this server reports `index_kpool` 4, `page_size` 64, `index_topk`
  2048, with `is_cuda()` true.
- Correctness was checked only by the `dsctl.sh test` arithmetic prompt, which passed. No long
  prompt or planted-record retrieval test ran with the flag on.
- Nothing was measured above 31 clients, and no long-context case was run.

## State of the server

The server was left on the plain profile with no experimental environment variables:
`MODEL=glm-5.3-flash-w8a8-int8-v2-sglang`, DCP 8, NEXTN on, `GPU_MEM_UTIL=0.74`, context length
512,000. It reported READY after 140 seconds and `./dsctl.sh test` returned PASS.
