# MetaXLink topology and all-reduce latency — 7 December 2026

Where the [24 October benchmark report](benchmarks.md) left "interconnect peak speed" unmeasured,
this fills in the part that matters for decoding: how long a small `all_reduce` takes, and how much
of a decode step that accounts for. It also records the link topology from the vendor's own tool.

Everything here used the stock `nccl`-named backend, which on MACA is MCCL. No custom all-reduce,
no IPC handles.

## The link fabric, as `mx-smi` reports it

`mx-smi mxlk --show -i 0` reports **seven** MetaXLink ports per card, every one **32 GT/s at x16**,
and `mx-smi mxlk --show-peer -i 0` maps GPU#0's links 1–7 to GPU#4, #7, #3, #1, #6, #2 and #5 — one
dedicated port per peer, so the eight cards form a point-to-point mesh with no switch.

At PCIe-Gen5 signalling that is about 64 GB/s per port per direction, so roughly **448 GB/s per
card per direction and 896 GB/s bidirectional**. That matches the 896 GB/s figure that has been
quoted around this workspace, and it is now a derivation from vendor-reported speed and width
rather than a number of unknown origin — but it is still arithmetic on the link rate, not a
measurement.

`mx-smi topo -m` also reports NUMA affinity: **GPU0–3 on node 0, GPU4–7 on node 1**.

## All-reduce latency, 4 ranks, bfloat16

Four ranks on GPU 4, 5, 6 and 7 — all on NUMA node 1 — under `torchrun`, 200 timed iterations per
cell after at least 20 warmups, timed with CUDA events. GPU#3 was unavailable at the time
(see [the all-reduce research note](../../metax-runtime/research/sglang-custom-allreduce-maca.md)),
which is why this is a 4-rank measurement and not the 8 the server actually runs.

Two timings per cell, because at these sizes the measurement overhead is the same order as the
thing measured:

- **median / p95 / min** come from an event pair around each individual call, with a device
  synchronize after it. That per-call synchronize is itself tens of microseconds.
- **batched** is one event pair around the whole 200-call loop, divided by 200. No per-call host
  sync, so it is the marginal cost of one more all-reduce in a stream of them — which is what a
  captured decode graph actually does.

Where the two disagree, the gap is per-call launch and synchronize overhead, not interconnect time.

| Payload | Leg | Median µs | p95 µs | Min µs | Batched µs | algbw GB/s | busbw GB/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 KiB | eager | 68.35 | 96.77 | 49.41 | 48.81 | 0.12 | 0.18 |
| 8 KiB | **graph** | **34.69** | 60.42 | 28.93 | **19.88** | 0.24 | 0.35 |
| 24 KiB | eager | 67.84 | 75.78 | 64.00 | 49.40 | 0.36 | 0.54 |
| 24 KiB | **graph** | **29.70** | 34.05 | 28.42 | **20.18** | 0.83 | 1.24 |
| 64 KiB | eager | 64.26 | 67.58 | 61.70 | 54.47 | 1.02 | 1.53 |
| 64 KiB | **graph** | **30.72** | 37.38 | 28.16 | **21.68** | 2.13 | 3.20 |
| 256 KiB | eager | 66.56 | 72.70 | 63.23 | 49.27 | 3.94 | 5.91 |
| 256 KiB | **graph** | **38.66** | 42.50 | 35.07 | **29.51** | 6.78 | 10.17 |
| 1 MiB | eager | 56.06 | 60.16 | 54.27 | 57.29 | 18.70 | 28.05 |
| 1 MiB | **graph** | **49.66** | 54.02 | 47.10 | **43.55** | 21.11 | 31.67 |

Raw output: [raw/allreduce-tp4-bf16.json](raw/allreduce-tp4-bf16.json), produced by
[interconnect_bench.py](interconnect_bench.py).

Three things fall out of the table.

**It is latency-bound, not bandwidth-bound, below about 1 MiB.** Graph-replayed latency is roughly
flat at 20–30 µs from 8 KiB to 256 KiB — a 32× increase in payload costs about 50% more time. The
bandwidth columns are therefore close to meaningless at decode sizes: 0.35 GB/s of busbw at 8 KiB
is not a transport limit, it is a fixed cost divided by a small number. Nothing about the 896 GB/s
link rate is reachable at the message sizes decoding actually uses.

**CUDA graph capture of an MCCL collective works, and halves the cost.** Capture succeeded at every
payload (no `graph_error` in the JSON), and replay cut 8 KiB from 68.35 µs to 34.69 µs per call, or
48.81 µs to 19.88 µs batched. About half of the eager cost is launch overhead that a captured graph
removes — which is consistent with the GLM profile capturing decode graphs at
`bs=[1, 2, 4, 8, 16, 31]` rather than running decode eagerly.

**p95 is close to the median except at 8 KiB**, where it is 60.42 µs against a 34.69 µs median. The
smallest payload is the noisiest, which is the usual signature of a fixed-cost-dominated operation.

## How much of a decode step is this?

Taking the reported figure of about **90 all-reduces per forward pass** for GLM-5.3-Flash, and the
graph-replayed numbers above.

**Compare per pass against per pass, not against TPOT.** 90 all-reduces is one *target forward
pass*. With no speculation a pass yields one token, so a pass and a token are the same thing and
the 17.40 ms TPOT is the right denominator. Under 2-step NEXTN they are not: the measured accept
rate is **2.210 tokens per pass**, so one target pass costs `2.210 × 11.43 ms ≈ 25.3 ms` and dividing
a per-pass cost by the 11.43 ms per-token TPOT overstates the share by that same 2.21×.

| Basis | 8 KiB × 90 | 24 KiB × 90 | Share of the 17.40 ms unspeculated pass | Share of the 25.3 ms 2-step pass |
| --- | ---: | ---: | ---: | ---: |
| Batched mean (marginal cost in a graph) | **1.79 ms** | **1.82 ms** | ~10% | **~7%** |
| Per-call median (inflated by sync) | 3.12 ms | 2.67 ms | 15–18% | 10–12% |
| Eager median | 6.15 ms | 6.11 ms | 35% | 24% |

17.40 ms is the measured 1-client TPOT with no speculation, 11.43 ms the 2-step NEXTN TPOT, and
2.210 the 2-step accept length of that same run, all from the
[MTP tuning report](../../../results/20261208-c550-glm-5.3-flash-sglang-mtp-tuning/README.md).

The batched row is the honest one: **roughly 1.8 ms, about 10% of an unspeculated decode pass and
about 7% of a 2-step speculated one** — or, per accepted token, `1.82 / 2.210 ≈ 0.82 ms`, which is
about 7% of the 11.43 ms TPOT. Speculation does not make all-reduce cheaper; it amortises the same
pass over more tokens, which is exactly why its share of a step falls. The eager row is worth
keeping only as a reminder of what decoding would cost without CUDA graphs.

This also sizes the prize that the custom all-reduce work was chasing, and it is smaller than it
first looked. If about 7% of a 2-step pass is spent in MCCL all-reduce, and a custom all-reduce
halves small-message latency at best, the ceiling on that optimisation is **about 3–4% of TPOT**,
not the ~8% that falls out of the wrong denominator. The idea was still sound at the order of
magnitude another session predicted — what failed was the vendor's `mcoplib` kernels, which engage
and then compute wrong answers.

## Is any of that actually MetaXLink? Yes — about half of it

The latency above is only interesting if MetaXLink is carrying it, so the run was repeated with the
transport forced down. That took two attempts, because the obvious flag does nothing.

`MCCL_DEBUG=INFO` prints one line per channel naming the transport it chose. Counting those lines:

| Environment | Transport lines | What MCCL actually did |
| --- | --- | --- |
| (default) | 128 × `via P2P/IPC` | peer-to-peer over MetaXLink |
| `MCCL_P2P_DISABLE_METAXLINK=1` | 128 × `via P2P/IPC` | **identical — the flag is inert** |
| `MCCL_P2P_DISABLE=1` | 192 × `via SHM` | host shared memory, no peer-to-peer |

MCCL reports itself as version 2.30.4. `MCCL_P2P_DISABLE_METAXLINK=1` changed no channel's
transport and, unsurprisingly, no latency either — every payload came back within 0.3% of the
default leg. It is not a PCIe-fallback switch on this build. `MCCL_P2P_DISABLE=1` is the one that
moves the data, and it drops MCCL all the way to host shared memory.

Graph-replayed batched means, default against SHM:

| Payload | P2P/IPC µs | SHM µs | SHM cost |
| ---: | ---: | ---: | ---: |
| 8 KiB | 19.88 | 43.12 | 2.17× |
| 24 KiB | 20.18 | 46.24 | 2.29× |
| 64 KiB | 21.68 | 48.83 | 2.25× |
| 256 KiB | 29.51 | 86.25 | 2.92× |
| 1 MiB | 43.55 | 116.14 | 2.67× |

Raw output: [raw/allreduce-tp4-bf16-shm.json](raw/allreduce-tp4-bf16-shm.json) and
[raw/allreduce-tp4-bf16-nomxlink.json](raw/allreduce-tp4-bf16-nomxlink.json).

**Peer-to-peer over MetaXLink is worth roughly 2.2–2.9× against the host-memory path at every
decode-relevant size.** At 8 KiB, the 43 µs SHM cost is 23 µs more than P2P/IPC pays; that 23 µs is
the penalty for staging through host RAM rather than hopping the fabric, since SHM still moves the
data, just the long way round.

The 20 µs P2P/IPC floor is not pure software overhead either — it is launch, barrier and the
MetaXLink hop combined. What shows it is a floor is the flatness: 8 KiB through 64 KiB all land at
20–22 µs, an 8× payload increase for about 9% more time, so at those sizes almost nothing is being
paid per byte.

Carried through the ×90 extrapolation, SHM would put **3.88 ms (8 KiB) to 4.16 ms (24 KiB)** per
forward pass in all-reduce — about 15–16% of the 25.3 ms 2-step pass, against ~7% for the real
path. This is not a PCIe measurement: SHM stages through host memory and is a lower bound on how
bad a non-MetaXLink path would be, not a model of one.

## What this does not establish

- **These are 4 ranks, not 8.** The server runs `tp_size 8` and `dcp_size 8`. An 8-way all-reduce
  has more hops, a higher bus-bandwidth factor (1.75 against 1.5), and crosses the NUMA boundary
  that this 4-rank run stayed inside. Every figure here is therefore a **lower bound** on the real
  server, and the per-pass shares above are **under**-estimates.
- **The 90 all-reduces per pass is not measured.** It is a reported figure, and every number in the
  per-pass table scales linearly with it. A profile or an NVTX trace would settle it; nothing here
  does.
- **Mixing scales.** The latency is TP4, the TPOT targets are TP8. The combination is indicative
  of the order of magnitude, not an accounting identity.
- **No PCIe leg.** The transport comparison above is MetaXLink peer-to-peer against *host shared
  memory*, not against PCIe peer-to-peer. No MCCL variable found here selects PCIe P2P while
  leaving MetaXLink out, and `MCCL_P2P_DISABLE_METAXLINK=1`, which sounds like it would, is inert.
- **No peer-copy bandwidth matrix.** `--mode p2p` has never completed; the first attempt died
  because GPU#3 had already faulted, and the card is still down.

## Health check afterwards

Uncorrectable MetaXLink error counts, summed over all seven ports of each card, after the run:

| GPU | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UE | 0 | 0 | 0 | **1** | 0 | 0 | 0 | 0 |

GPU 4–7, the four this benchmark used, stayed at **0**. The single UE on GPU#3 predates this run
and is the subject of the research note linked above. `mx-smi --show-unavailable-reason` still
named exactly one card. Note that `mx-smi topo -m` reports `MX` for all 56 pairs even while a card
is unavailable, because it reports link type and not link health — use
`--show-unavailable-reason` and `mxlk --show-aer` to judge health.

## Reproducing

From the workspace, `interconnect_bench.py` goes to the instance and runs under `torchrun`:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 MACA_VISIBLE_DEVICES=4,5,6,7 \
  /opt/conda/bin/torchrun --nproc_per_node=4 --master_port=29581 \
  interconnect_bench.py --mode allreduce --dtype bfloat16 --iters 200 --output ar-tp4.json
```

`--payloads` takes a comma-separated byte list, `--dtype` one of bfloat16, float16, float32. The
script's `--mode p2p` measures a device-to-device copy bandwidth matrix for every ordered pair; it
has not produced a result yet.

Transport selection is left to MCCL's own environment variables, so the shared-memory leg is the
same command with `MCCL_P2P_DISABLE=1` prefixed — **not** `MCCL_P2P_DISABLE_METAXLINK=1`, which
changes nothing. The script records whatever `MCCL_*` and `NCCL_*` variables were set into the
JSON's `mccl_env`, so each leg's raw file says which one it was. To check a transport choice
directly, add `MCCL_DEBUG=INFO` and count the `via P2P/IPC` and `via SHM` lines on stderr.
