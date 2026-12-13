# Tuning MTP speculative decoding for GLM-5.3-Flash on 8x C550 (8 December 2026)

## The question

We serve GLM-5.3-Flash W8A8 INT8 v2 with SGLang `0.5.19+512ddff883.maca3.10.1.13` on 8 MetaX C550
cards, with decode context parallelism (`--dcp-size 8`) and NEXTN speculative decoding at 2 steps,
top-k 1 and 3 draft tokens. NEXTN is this checkpoint's own extra prediction head: it drafts the
next few tokens, and the full model verifies them in one pass, so a decode step can emit more than
one token. **Steps** is how many times the draft head runs before a verify, and **draft tokens** is
how many candidates that verify checks (steps + 1 at top-k 1). **Accept length** is how many tokens
one verify yields on average; its ceiling is the number of draft tokens.

Two things were open. Whether `--speculative-adaptive`, which changes the step count at run time,
beats a fixed setting. And whether 2 steps is the right fixed number at all.

## The answer

**Keep 2 steps as the server default. Move to 3 steps only if single-request latency is the goal.**

At one client, 3 steps is faster than 2 by 2.0% on TPOT and 2.2% on output tokens per second,
measured twice on separate server starts, with no overlap between the two settings' samples. From
8 clients up the ordering reverses and 2 steps wins, by 8% on TPOT at 8 clients and 12% at 24.

**Adaptive runs, and it is not a free win.** It started with no trouble at 3 steps, drove the step
count up and down 50 times during its sweep, and finished slower than fixed 2 steps at 8, 12 and
16 clients (by 6% to 13% on TPOT) while winning 2.8% at 24 clients and 3.2% at 32. It also costs
KV cache: 925,184 tokens against 1,044,480 at the current setting.

**More steps is not better.** 5 steps has the highest accept length of anything tested, 2.65 out of
6 draft tokens, and is still slower than 3 steps at one client, because the extra draft passes cost
more than the extra accepted tokens pay back.

| Setting | TPOT p50 at 1 client | Output tok/s at 1 client | Accept length |
| --- | ---: | ---: | ---: |
| No speculation | 17.40 ms | 56.1 | — |
| NEXTN 1 step, 2 draft tokens | 13.15 ms | 73.6 | 1.765 |
| **NEXTN 2 steps, 3 draft tokens (current)** | 11.43 / 11.49 ms | 83.8 / 84.9 | 2.210 / 2.232 |
| **NEXTN 3 steps, 4 draft tokens** | **11.18 / 11.28 ms** | **85.9 / 86.5** | 2.455 / 2.481 |
| NEXTN 5 steps, 6 draft tokens | 12.39 ms | 78.4 | 2.652 |
| NEXTN adaptive, started at 3 steps | 11.33 ms | 85.9 | 2.485 |

Two figures mean the setting was measured twice, on separate server starts. The repeats matter:
the gap between 2 and 3 steps is about 2%, and an earlier experiment on this server measured a
2.7% spread in TPOT between two runs of one unchanged configuration, so a single pair of numbers
could not have settled it. These four runs can: both 3-step samples (11.18, 11.28) sit below both
2-step samples (11.43, 11.49).

## TPOT p50, every concurrency

Milliseconds per output token, lower is better. Bold is the best at that level.

| Clients | No spec | 1 step | 2 steps (current) | 3 steps | Adaptive |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 17.40 | 13.15 | 11.43 | **11.18** | 11.33 |
| 2 | 19.03 | 14.64 | 13.30 | **12.12** | 12.46 |
| 4 | 20.93 | 16.36 | 15.00 | **14.72** | 14.95 |
| 8 | 22.91 | 19.70 | **17.59** | 19.11 | 19.91 |
| 12 | 27.14 | 24.55 | **24.16** | 25.86 | 25.81 |
| 16 | 28.01 | 26.21 | **23.75** | 26.21 | 25.60 |
| 24 | 37.32 | 33.80 | 33.70 | 37.90 | **32.74** |
| 32 | 38.44 | 35.12 | 35.76 | 38.44 | **34.62** |

Speculation beats no speculation at every level tested: 34% lower TPOT at one client with the
current setting, 36% with the best one, and 10% at 32 clients.

## Total output tokens per second, every concurrency

All output tokens of a level divided by that level's wall-clock time, so it includes time to first
token and queueing. Higher is better.

| Clients | No spec | 1 step | 2 steps (current) | 3 steps | Adaptive |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 56.1 | 73.6 | 83.8 | **85.9** | **85.9** |
| 2 | 102.5 | 131.1 | 145.2 | **154.6** | 153.4 |
| 4 | 184.6 | 234.2 | **256.3** | 249.8 | 249.0 |
| 8 | 339.7 | 386.3 | **425.7** | 383.5 | 359.8 |
| 12 | 422.2 | 456.4 | **473.7** | 433.4 | 422.6 |
| 16 | 556.7 | 586.9 | **636.6** | 552.3 | 576.5 |
| 24 | 629.5 | 681.3 | 675.5 | 597.0 | **697.6** |
| 32 | 651.0 | 745.3 | 739.1 | 704.4 | **762.0** |

![Output speed and decode speed against concurrent clients](charts-main/concurrency.png)

The chart holds three of the five runs, because `plot_bench.py` draws at most three lines. Every
run and every column is in [charts/tables.md](charts/tables.md).

Two shapes in these tables are the server, not the setting:

- **The server caps itself at 31 concurrent requests.** The profile asks for
  `--max-running-requests 128` and the Mamba state cache (`--max-mamba-cache-size 155`) cuts it to
  31; the startup log prints `max_running_requests=31`. At 32 clients one request waits, so that
  row measures queueing as well as decoding.
- **Decode CUDA graphs are captured at `bs=[1, 2, 4, 8, 16, 31]`.** A batch of 12 runs the 16
  graph and a batch of 24 runs the 31 graph, so those levels pay for a larger batch than they
  fill. That is why 12 clients give less total throughput than 16 at nearly the same TPOT.

## Accept length, every concurrency

| Clients | 1 step | 2 steps (current) | 3 steps | Adaptive |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.765 | 2.210 | 2.455 | 2.485 |
| 2 | 1.752 | 2.194 | 2.477 | 2.449 |
| 4 | 1.751 | 2.189 | 2.457 | 2.436 |
| 8 | 1.732 | 2.190 | 2.444 | 2.402 |
| 12 | 1.751 | 2.210 | 2.449 | 2.444 |
| 16 | 1.759 | 2.208 | 2.436 | 2.463 |
| 24 | 1.742 | 2.220 | 2.421 | 1.756 |
| 32 | 1.743 | 2.204 | 2.434 | 1.760 |

Acceptance holds flat as the batch grows, in every fixed setting. The adaptive run's last two rows
read 1.75, which is the 1-step figure: by 24 clients the controller had settled on one step, which
is also where its throughput wins come from.

Each figure is the run average, generated tokens divided by the change in
`sglang:spec_verify_calls_total` across the case, not the last-batch `spec_accept_length` gauge.

## What adaptive actually did

The engine refuses `--speculative-adaptive` together with `--speculative-num-steps 2`:
`ValueError: --speculative-num-steps=2 is not in the adaptive config candidate_steps [0, 1, 3, 5, 7]`.
Started at 3 steps with 4 draft tokens, it accepted the flag and served without incident.

During its sweep the controller logged 50 step changes: 19 each way between 3 and 5, 4 each way
between 3 and 1, and 2 each way between 5 and 7. It oscillates rather than settling, and the
oscillation is not free, which is the most likely reason it lands behind fixed 2 steps in the
middle of the range while tracking the better fixed setting at both ends.

Starting it at 3 steps changes two things against the current server at once, the step count and
the adaptive flag, so the adaptive column is not a clean one-variable comparison with 2 steps. It
is a clean comparison with the 3-step column, and against that it is slower at 1, 2, 4 and 8
clients, faster at 16, 24 and 32, and level at 12 (25.81 ms against 25.86).

## Accuracy of the two settings worth shipping

Both checks ran against the live server, once at 3 steps and once at 2 steps.

| Check | 3 steps | 2 steps (current) |
| --- | --- | --- |
| `dsctl.sh test` arithmetic (17×23−19×7 = 258) | PASS | PASS |
| 131,108-token retrieval, three planted records | 3/3 correct | 3/3 correct |
| Time to first token on that prompt | 27.81 s | 27.73 s |

The retrieval prompt is RFC 9293 repeated to length with three records planted at 10%, 50% and 90%
(`lib/prepare_context_cases.py`). Both servers returned `RIVER-8427`, `CEDAR-5193` and
`ORBIT-2068`, and both stopped on their own rather than hitting the token cap.

## Method

Each configuration is one server start of the committed profile
`projects/deepseek/server/models/glm-5.3-flash-w8a8-int8-v2-sglang.env` with its defaults —
`--dcp-size 8`, `--context-length 512000`, `--mem-fraction-static 0.74`,
`--max-mamba-cache-size 155`, `--mamba-ssm-dtype bfloat16`, `--kv-cache-dtype bfloat16`, radix
cache on, tilelang DSA backends, `--enable-linear-replayssm-spec`, with
`patches/sglang-dcp-norope-kv.diff` applied — and nothing changed but the speculative flags. Those
went through `EXTRA_ARGS`, which `dsctl.sh` appends last, so the repeated flag keeps its last
value; the no-speculation run used the profile's own `SPEC=0`. [restart.sh](restart.sh) is the
three lines that do it.

Each sweep is [sweep.sh](sweep.sh): one warmup wave of 32 clients, then the measured run, both
`lib/bench_matrix.py`, 400-word prompts with a distinct first line so nothing is served from the
prefix cache, a 512-token output cap, two waves per level and at least 16 requests per level.
Levels 1, 2, 4, 8, 12, 16, 24 and 32. The accuracy checks are [accuracy.sh](accuracy.sh).

Run folders, each with `manifest.json`, `server-info.json`, per-level summaries and the raw
records that stay out of git: `bench-specoff/`, `bench-fixed1/`, `bench-nextn2/`, `bench-fixed3/`,
`bench-fixed5/` (1 client only), `bench-adaptive3/`, and the batch-1 repeats
`bench-fixed3-repeat/` and `bench-proven-repeat/`.

### The shared-endpoint check

Port 8000 on this instance is the production endpoint, so another client's requests can land
inside a measured case. Every case keeps a Prometheus snapshot before and after it, and a case
counts only when `sglang:num_requests_total` and `sglang:prompt_tokens_total` moved by exactly
that case's own requests and prompt tokens.

Two cases failed that check and were re-measured after the other traffic stopped:

- The first NEXTN-2 sweep, at 2, 4, 16 and 24 clients, with up to 5 extra requests and 63,000
  extra prompt tokens inside one case. It was dropped ([`bench-nextn2-polluted/`](https://github.com/eric15342335/metax-thead-llm-serving/tree/123f5b7096f126271d7955f92fb338673468bf77/projects/glm/evidence/20261208-glm53-mtp-tuning/bench-nextn2-polluted) at the last commit that had it) and none of its
  numbers appear above; the clean sweep replaced it whole.
- The adaptive sweep at 1 client, which absorbed 13 extra requests and 477,625 extra prompt
  tokens. That one level was re-measured on its own after the same warmup wave
  (`bench-adaptive3-c1/`), and its files are the 1-client row of the adaptive column; the polluted
  originals were dropped ([`bench-adaptive3/short-c1-polluted/`](https://github.com/eric15342335/metax-thead-llm-serving/tree/123f5b7096f126271d7955f92fb338673468bf77/projects/glm/evidence/20261208-glm53-mtp-tuning/bench-adaptive3/short-c1-polluted)).

### What that check cannot see, and one case it missed

The Prometheus delta only catches traffic through port 8000. It is blind to load on the host
itself, so a case can pass it while competing for CPU or for `/inspire` bandwidth. Another session
working on this node reported two such windows afterwards, in node UTC, which is also the clock in
these timestamps: a 5.08 GB ModelScope download with four workers at about 26 MB/s from
**19:16:35 to 19:19:53**, and a 27 MB pip install around **18:53:30 to 18:55**.

Reconstructing each case from its run's `started_unix` and the per-case `elapsed_seconds` puts
exactly one measured case inside either window:

| Case | Ran | Overlap |
| --- | --- | ---: |
| `bench-specoff` c24, c32 | 18:31:37 – 18:33:06 | none, 20 min before the pip window |
| `bench-fixed1` all levels | 18:58:21 – 19:04:26 | none, between the two windows |
| **`bench-fixed3` c1** | **19:18:36 – 19:20:11** | **77 s of 95 s inside the download** |
| every other case | before 18:33 or after 19:35 | none |

So the 3-step 1-client figure in the tables above, 85.9 tok/s at 11.18 ms, was measured partly
under that download. Its independent repeat `bench-fixed3-repeat` c1, measured at 19:48:05 and
clear of both windows, gives **86.5 tok/s at 11.28 ms** — 0.7% lower in throughput and 0.9% faster
in TPOT than the suspect sample, inside the measured 1.8% and 2.7% run-to-run spread and pointing
in opposite directions. The contention is therefore not visible above the noise, and the
conclusion that 3 steps beats 2 steps at 1 client rests on the repeat as much as on the original.
No other result in this report is affected.

The difference is worth seeing: the polluted 1-client adaptive case read 71.9 tok/s and 13.38 ms,
the clean one 85.9 tok/s and 11.33 ms. Nothing else in these tables failed the check.

## Environment

MACA 3.10.1.11 with kernel-mode driver 3.8.30, 8x MetaX C550 at 65,536 MiB, Ubuntu 22.04.3,
SGLang `0.5.19+512ddff883.maca3.10.1.13` with sglang_kernel 0.4.6.post1 under `/opt/conda` Python
3.12. Checkpoint `glm-5.3-flash-w8a8-int8-v2`, staged into RAM by `lib/ram_stage.py` and served
from the copy under `/root`; no model-file verification ran at any point, and the RAM keeper
stayed alive across all seven server restarts.

KV cache the server holds, which is what the extra draft tokens are paid for with:

| Setting | `max_total_num_tokens` |
| --- | ---: |
| No speculation | 2,781,184 |
| 1 step | 1,068,032 |
| 2 steps (current) | 1,044,480 |
| 3 steps | 1,020,416 |
| 5 steps | 972,800 |
| Adaptive from 3 steps | 925,184 |

## State of the server

Left on the plain profile with no experimental arguments:
`MODEL=glm-5.3-flash-w8a8-int8-v2-sglang`, DCP 8, NEXTN 2 steps with top-k 1 and 3 draft tokens,
`GPU_MEM_UTIL=0.74`, context length 512,000. It reported READY after 140 seconds, `dsctl.sh test`
returned PASS, and the 131k retrieval prompt came back correct.

## What is not known

- **Every full-sweep number is one sample.** Only the 1-client case was measured twice per
  setting. The ordering from 8 clients up rests on single runs, and an unchanged configuration on
  this server has been seen to move by 2.7% between runs.
- **Nothing above 32 clients, and nothing with long prompts under load.** The sweeps use 34-token
  prompts. Acceptance on real agentic-coding traffic, which is what this endpoint serves, was not
  measured at all, and acceptance is the whole mechanism being tuned here.
- **Adaptive was tested only from a 3-step start, with the default controller.**
  `--speculative-adaptive-config` was left unset, so its thresholds were never tuned, and 0 and 7
  were never used as a starting point.
- **Why 3 steps wins at one client and loses at eight was not instrumented.** The accept lengths
  say the drafts are good at both ends; what was not measured is the verify cost per step as the
  batch grows.
- **Custom all-reduce was off in every run, and stayed off.** SGLang falls back to NCCL on this
  box, which another session has written up in
  [projects/metax-runtime/research/sglang-custom-allreduce-maca.md](../../projects/metax-runtime/research/sglang-custom-allreduce-maca.md).
  That document's patch was applied after this sweep and did not enable custom all-reduce: it
  cleared the NVML blocker and uncovered two more, the last of which (`libcudart is not loaded`)
  is still open. It is a pre-existing condition, not a confound here: all seven
  restarts used the same wheel and the same profile, so the collective path is identical in every
  leg. Whether these settings rank differently with custom all-reduce enabled is untested.
