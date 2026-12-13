# Batch-1 decode: the theoretical ceiling, and how to find out where the time goes

Date: 14 November 2026. Target: DeepSeek V4 Flash 0731 W8A8, eight MetaX C550, TP8, BF16 KV,
MetaX vLLM 0.28.0 / `vllm_metax 0.28.0+g666b8f`. Derived from evidence already in this workspace;
no new remote run. Companion to [batch1-optimization-research-20261113.md](batch1-optimization-research-20261113.md),
which covers the fixes; this file covers the arithmetic and the measurement plan.

## Inputs, and where each comes from

| Quantity | Value | Source |
| --- | --- | --- |
| Total / activated parameters | 284B / 13B | [official README](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/deepseek/results/deepseek-v4-flash-official-readme-20261027.md) lines 43, 83-84 |
| W8A8 checkpoint bytes | ~297 GB | `../results/20261113-0731-throughput-tuning/` and the TP8 capacity note in the 13 November research |
| Bytes per parameter | 1.046 | 297 GB / 284B; `expert_dtype: int8`, non-expert tensors heavier |
| Layers, experts | 43 layers, 256 routed + 1 shared, top-6 | `../deployment/research/0731-compat-2026-10-26/metax--DeepSeek-V4-Flash-0731-W8A8-config.json` |
| Measured per-card streaming bandwidth | 1.146-1.201 TB/s | [server audit](../../../results/20261024-c550-host-microbenchmarks/benchmarks.md) device copy and fill, 256 MiB buffers |
| Measured per-card BF16 GEMM | 247-255 TFLOP/s | same table |
| Measured batch-1 decode | 62.6-63.2 tok/s, TPOT p50 15.5 ms | `../results/20261113-0731-throughput-tuning/batch1-attempts.md` |

C550's HBM generation and vendor-claimed bandwidth are **not published**. Third-party spec pages leave
memory bandwidth and bus width blank, and the widely quoted 896 GB/s is MetaXLink interconnect, not HBM.
The previous-generation C500 is listed by a third party as 64 GB HBM2e at 1800 GB/s. So the honest
denominator here is the workspace's own measured 1.15-1.20 TB/s, with 1.8 TB/s shown only as the
optimistic bound.

## The ceiling

Batch-1 decode is a sequence of matrix-vector products: every weight byte the token touches is read from
HBM, and essentially nothing is reused. So the floor on step time is bytes-read ÷ bandwidth.

```
active bytes per token   = 13e9 params x 1.046 B = 13.60 GB
per card at TP8          = 1.699 GB
```

Cross-check on the MoE part alone: 7 active experts x 3 matrices x 2048 x 4096 int8 = 176 MB per layer,
22 MB per card, x43 layers = 0.95 GB per card per token. The remaining ~0.75 GB is attention (MLA with
`q_lora_rank` 1024, `o_lora_rank` 1024, head_dim 512), the shared expert, norms and the 129,280-row
output head. The two routes agree, so 1.7 GB per card per token is sound.

| Bandwidth assumed | Step floor | Ceiling | Measured 15.5 ms is |
| --- | ---: | ---: | ---: |
| 1.20 TB/s (measured streaming) | 1.42 ms | **706 tok/s** | **9.1% of roofline** |
| 1.80 TB/s (C500 vendor claim, optimistic) | 0.94 ms | 1,059 tok/s | 6.1% of roofline |

Compute is not the constraint and is not close: 13B active params x 2 FLOP = 26 GFLOP per token, 3.25
GFLOP per card, which at the measured 253 BF16 TFLOP/s is **13 microseconds** — 0.08% of the step. KV
traffic is also not the constraint: V4 Flash's sparse attention (`index_topk` 512, `sliding_window` 128,
`compress_ratios` alternating 4/128) keeps per-step KV reads small, and the measurement confirms it —
TPOT p50 is 15.5 ms at 512 prompt tokens and 17.3 ms at 998,863, a 12% rise over a 2,000x context
increase ([comprehensive tables](../../../results/20261113-c550-deepseek-v4-flash-0731-comprehensive/tables.md)).

**So: the ceiling is roughly 700 tok/s, we are at 63, and about 91% of the step is spent on something
that is neither weight reads, KV reads, nor arithmetic.**

## What the overhead is, from evidence already on disk

### The concurrency sweep brackets the fixed cost without any profiler

Model step time as `F + c·B` (F fixed per step, c marginal per sequence) and fit the two ends of the
short-prompt sweep — 15.5 ms at 1 client, 99.0 ms at 384:

```
c = (99.0 - 15.5) / 383 = 0.218 ms per sequence
F = 15.5 - 0.218      = 15.28 ms
```

So ~98.6% of the batch-1 step is batch-size-independent, and since only 1.42 ms of that F is weight
bandwidth, **~13.9 ms per step (about 90%) is fixed cost that is neither bytes nor FLOPs**. The fit is
approximate — at 384 sequences routing reaches most of the 256 experts, so real F grows with batch and
this slightly overstates c — and it is independently consistent with the 9.1% roofline figure reached a
completely different way.

### The 27 October profile says the step is full of tiny kernels

`../results/eager-20261027-2048/` holds a `torch.profiler` capture (eager mode, preview W8A8 checkpoint,
16 decode steps). Re-reading it:

- Rank 3's self CUDA total is 247 ms over 16 steps = **15.45 ms of device time per step**, matching TPOT.
  The GPU is not idle; it is busy doing small things.
- About **29,400 device kernel launches over 16 steps ≈ 1,840 kernels per decode step**, ~43 per layer
  per rank. Average 8.4 microseconds each, while the bytes an average kernel must move would take 0.77
  microseconds at full bandwidth. Each kernel runs about **11x longer than its data movement justifies**.
- The largest single contributors on rank 3 are not GEMMs: `mhc_fused_tilelang_kernel` (23.2 ms, 1,360
  calls, 17.1 us each) and `mhc_pre_big_fuse_with_norm_tilelang_kernel` (22.1 ms, 16.3 us each) —
  TileLang hash-compression attention kernels — then `mctlassEx_w8a8_scaled_mm_azp` (23.0 ms over 3,440
  calls, 6.7 us each). There are 4,816 separate `dynamic_scaled_int8_quant` launches, 301 per step: the
  activation requantization is itself a per-matrix kernel.
- **Rank 3 is a straggler.** Its own all-reduce time is 14.7 ms total (10.6 us per call); on the other
  seven ranks the same 1,392 all-reduces cost 2.6-2.7 s (1.9 ms per call, `allreduce-summary.csv`). Seven
  cards spend 1.9 ms per collective waiting for rank 3 to arrive. With 87 all-reduces per step, TP8
  collective structure plus one slow rank is a large part of the fixed cost — but this was eager mode, so
  it needs re-measuring under the graph profile actually in use.

That is the whole story in one line: **a 43-layer, 87-collective, ~1,840-kernel serial dependency chain,
where per-kernel and per-collective fixed latency dominates the bytes.** It also explains why every flag
in the 13 November sweep landed within noise — swapping one kernel implementation for another cannot
shorten the chain — and why DSpark is the ranked first direction: accepting 1.87 tokens per draft is the
only lever that cuts the *number* of steps rather than their contents.

## What to do, and with which tool

The 27 October profile is eager mode, the preview checkpoint, and three weeks stale. There is **no
profile of the configuration actually running**. That is the gap.

### 1. Re-profile the current 0731 graph configuration — `torch.profiler` through vLLM's endpoint

Cheapest, already scripted: [`../deployment/profile_capture_eager_20261027_2048.sh`](../../../results/20261027-c550-deepseek-v4-flash-eager-profile-2048/profile_capture_eager_20261027_2048.sh)
hits `/start_profile` and `/stop_profile`, so the work is a profile directory at launch and a profile
name in the model env, not new code. Per AGENTS.md this is a flag on the existing tool, not a new tool.

Capture **three** runs with one 512-token batch-1 request each:

| Run | Purpose |
| --- | --- |
| Current profile, `FULL_DECODE_ONLY` graphs | Step wall time, idle gaps, collective placement as served |
| `--enforce-eager`, same checkpoint | Per-operator attribution, comparable to 27 October |
| Either, with per-rank export | Confirm whether the rank-3 straggler persists or moves |

The eager-versus-graph delta *is* the launch-overhead measurement: whatever graph replay buys is exactly
the host-side launch cost it removes.

Under CUDA-graph replay, profilers vary in whether they attribute replayed kernels at all. vLLM's own
profiling guide tells Nsight users to pass
`--cuda-graph-trace=node` for this reason, and tells Triton Proton users to set graph attribution on or
else fall back to `--enforce-eager`. Check that the graph-mode trace actually contains device rows; if it
does not, the graph run still gives honest step times and the eager run gives the attribution. vLLM 0.28
also documents a `--profiler-config` flag with `torch_profiler_dir`; check which form 0.28 wants before
launching, since the October script predates it.

### 2. `mcTracer` — the MACA SDK's own tracer, for what torch.profiler cannot see

MetaX ships `mcTracer` in `$MACA_PATH/bin` (the instances have MACA 3.9.1 installed via dpkg). It wraps a
command, writes JSON, and has a `mcTracer-Viewer` GUI; MetaX's own tuning guide demonstrates it on an
SGLang *serving* process, which is exactly our shape. Invocation per the guide:

```
mcTracer [tracer parameters] [user program] [user program parameters]
```

The companion `Cycle Trace` reports per-wave instruction issue and separates out "GVM Load + Arrive" and
"GVM Store + Arrive" — global-memory stall time — which is the one measurement that would convert the
roofline estimate above into an actual achieved-bandwidth number for these GEMV shapes. The guide names
no MACA version and was validated on C500, its Perf Counter chapter is empty, and nothing in it mentions
graph capture. The authoritative flag list is MetaX's own `mcTracer`
and `mcTracer-Viewer` manuals on `developer.metax-tech.com`, which the instance cannot reach — fetch them
from the PC. Wrapping the vLLM server in a tracer restarts the server, so it belongs in the same
maintenance window as the profile runs.

### 3. A GEMV microbenchmark, to replace the assumed denominator

The 1.2 TB/s in the table above comes from 256 MiB contiguous copies. The decode kernels are int8
matrix-vector products at `hidden=4096`, `moe_intermediate=2048`, sharded eight ways — shapes small
enough that achieved bandwidth may be far below streaming. A standalone timing of exactly those shapes
(and of a 43-layer chain of 87 small all-reduces, which is the collective cost in isolation) turns "9.1%
of roofline" into "x% of what these kernels can actually reach", and tells us whether the gap is
addressable at all or is a kernel-library property. This is a new tool, so per AGENTS.md check for an
official MetaX or vLLM benchmark first (`vllm bench`, MACA SDK samples) before writing one.

### 4. Only then, the fixes

Profiling chooses between the 13 November ranked directions. The decision it settles:

- **Collectives dominate** (rank-3 straggler persists, all-reduce is tens of percent of the step) →
  interconnect and placement work, and TP8's 87 collectives per step become the target.
- **Per-kernel fixed latency dominates** (as the eager profile suggests: many 6-17 us kernels moving
  under 1 MB each) → nothing inside the step is winnable by tuning, and DSpark via MetaX
  [PR #344](https://github.com/MetaX-MACA/vLLM-metax/pull/344) is the only credible lever, with its
  reported 55 → 123-148 tok/s on C550 TP4 W4A8. That route needs the user's authorization to run patched
  vendor code.
- **A single kernel family dominates** (e.g. the TileLang `mhc_*` pair, 45 ms of 247 ms on rank 3) → a
  specific, reportable vendor issue, which is also direction 2 of the 13 November list (ask MetaX) and
  costs nothing but a GitHub issue.

Either way the ceiling stands: ~700 tok/s is the bandwidth limit, DSpark at 1.87 accepted tokens per
draft would reach ~120-150, and the remaining 5x is step-structure overhead that no flag in this stack
has moved.

## Sources

Workspace evidence: [server audit benchmarks](../../../results/20261024-c550-host-microbenchmarks/benchmarks.md),
[comprehensive tables](../../../results/20261113-c550-deepseek-v4-flash-0731-comprehensive/tables.md),
[batch-1 attempts](../../../results/20261113-c550-deepseek-v4-flash-0731-throughput-tuning/batch1-attempts.md),
`../results/eager-20261027-2048/` (profiler output and all-reduce summary),
`../deployment/research/0731-compat-2026-10-26/` (model configs).

External, accessed 14 November 2026:

- MetaX MACA performance tuning guide, chapter 6 (profiling tools): https://gitee.com/metax-maca/mxmaca-performance-tuning-guide
- mcTracer manual (not yet read): https://developer.metax-tech.com/api/client/document/preview/676/split_files/mctracer.html
- mcTracer-Viewer manual (not yet read): https://developer.metax-tech.com/api/client/document/preview/676/split_files/mctracer_viewer.html
- vLLM 0.28 profiling guide: https://docs.vllm.ai/en/v0.28.0/contributing/profiling/
- MetaX vLLM PR #344 (DSpark weight loading): https://github.com/MetaX-MACA/vLLM-metax/pull/344
- C550 third-party spec page, memory bandwidth blank: https://flopper.io/gpu/metax-c550/spec-sheet
- C500 third-party spec page, 64 GB HBM2e / 1800 GB/s claimed: https://evokernel-specs.pages.dev/en/hardware/metax-c500/
