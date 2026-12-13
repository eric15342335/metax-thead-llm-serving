# GLM 5.3 Flash W8A8 on eight ZW810 PPUs, rerun, 22 November 2026

This run repeats the [22 November ZW810 experiments](../20261122-ppu-zw810-glm-5.3-flash-first-run/README.md) on a fresh instance (SSH port 30081, `inference-ppu8--ead2f58e4764`, same saved image and checkpoint). Following that run's decisions, only two profiles were measured: the promoted `extra_buffer_lazy` throughput profile and the canceled 0.79 / 4,096-chunk long-context profile. A warm C1–C256 sweep was added on the throughput profile, and the long-context profile was retried at 0.75 static and then at 0.79 without the VRAM guard, which passed every step to 1,048,000 tokens.

Common to all servers: TP8, numeric device order, default PCCL, W8A8 INT8, BF16 KV, 1,048,576 context, TileLang DSA backends, shared-expert fusion off, `--enable-metrics`. Requests use the 16 real queries of `projects/deepseek/benchmarks/real_queries_20261027.jsonl`, reasoning effort max, a 4,096-token cap and a cache flush before each case.

## Results

### Warm concurrency sweep, `extra_buffer_lazy`

![Warm sweep](sweep-plot/concurrency.png)

A 1440 × 2560 Instagram Story version of the same chart, two stacked panels in Source Sans 3, is [sweep-story/concurrency.png](sweep-story/concurrency.png).

[tables.md](sweep-plot/tables.md), data in `sweep/`. One unmeasured C256 wave ran first (2,806 tok/s, first text p50 3.6 s), so every level ran warm. Each level used max(16, C) requests.

| Clients | Output tok/s | TPOT p50 (ms) | First text p50 (s) | Natural stops / capped |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 46.3 | 21.5 | 0.10 | 6 / 10 |
| 2 | 82.3 | 23.8 | 0.12 | 5 / 11 |
| 4 | 149.6 | 24.6 | 0.12 | 5 / 11 |
| 8 | 241.0 | 26.9 | 0.77 | 6 / 10 |
| 16 | 430.4 | 29.8 | 2.34 | 7 / 9 |
| 32 | 725.0 | 34.3 | 2.85 | 11 / 21 |
| 64 | 1,145.6 | 45.0 | 1.12 | 24 / 40 |
| 128 | 1,897.5 | 53.8 | 1.30 | 49 / 79 |
| 256 | 3,020.9 | 67.8 | 2.14 | 91 / 165 |

The TP0 retraction gauge read zero after every level.

Prompt text changes the answers' lengths, which changes throughput. The sweep's C256 set (prefix "Run sweep-c256") hit the cap on 165 of 256 requests, against 117 for the warm-up with the original C256 set ("Run short-c256") on the same server. More long decodes keep the batch fuller: 3,021 against 2,806 tok/s. Compare C256 numbers only within one dataset.

### Throughput profile, three replicates on the original datasets

[lazy-r2-plot/](lazy-r2-plot/tables.md) charts replicate 2. Data in `lazy/`. KV pool 1,990,912 tokens, running cap 297, 1,188 Mamba slots: identical to the first run.

| Case | Replicate 1 | Replicate 2 | Replicate 3 | First run (30324) |
| --- | ---: | ---: | ---: | ---: |
| C1, 16 requests, tok/s | 45.97 | 46.16 | 46.10 | 45.97 (baseline mean) |
| C256, tok/s | 2,097.6 (cold) | 2,808.9 | 2,825.1 | 2,809.5, 2,819.7 (lazy warm) |
| C256 first text p50 (s) | 77.95 (cold) | 2.24 | 2.32 | |

Warm replicates 2 and 3 average 2,817.0 tok/s, within 0.1% of the first run's lazy result and 4.9% above its warm numeric baseline (2,684.6). Replicate 1 ran right after startup, and its first-token wait matches the first run's cold-JIT C256 (71.5 s), so it carries the same cold label. No retractions were sampled.

The first baseline profile case also reproduced before the switch: short C1 replicate 1 at 45.99 tok/s and 21.62 ms TPOT, and the 16K-output C1 at 46.14 tok/s (`baseline/`).

### Long-context profile: 0.79 and 0.75 static, 4,096 chunks, both cross the guard at 256K

Flags: `--mem-fraction-static 0.79 --max-mamba-cache-size 160 --chunked-prefill-size 4096 --disable-prefill-cuda-graph --watchdog-timeout 900`. KV pool 3,104,768 tokens (3,367,680 at 0.82). Prompts were calibrated to exact chat-template token counts of 262,144, 524,288, 786,432, 999,392 and 1,048,000 ([manifest](exact-context/manifest.json)).

The first step, 262,144 tokens, crossed the 95% guard. Per-PPU memory sat at 79.6–80.4 GB for the first 30 s of prefill. It then rose to 82.9 GB at 50 s, 89.8 GB at 61 s and 93.9 GB at 66 s ([trace](ctx1m/exact-262144-vram.log)). At 93,868 MiB, above 93,389, the guard sent SIGTERM to the server. The request still finished: first text at 127.5 s, all three planted records returned, 166 output tokens. The ramp stopped there.

The previous profile (0.82, 8,192 chunks) completed both 128K and 256K before crossing the guard, with 256K first text at 51.7 s. Halving the chunk therefore did not reduce peak memory, and it made prefill 2.5 times slower. Memory grows with the prefilled prefix rather than with chunk size, so a lower static fraction is the remaining lever. The launcher adapter allowed only 0.79–0.90, so its lower bound was moved to 0.75 (`launch_from_ram.py`).

The same flags at 0.75 static gave a KV pool of 2,754,304 tokens ([server info](ctx075/server-info.json)). Per-PPU memory started lower, at 75.7–76.4 GB, but reached 92.0 GB 23 s into prefill and 94.4 GB at 25 s, so the guard stopped the server at 94,394 MiB ([trace](ctx075/exact-262144-vram.log)). SGLang logged the SIGTERM and drained the request: first text at 66.4 s, all three records returned, 368 output tokens, no out-of-memory error in [ctx075-start.log](ctx075-start.log).

Lowering the static fraction by 0.04 lowered the starting memory by about 4 GB but not the peak. The peak was about 94 GB at both fractions, which suggests the allocator expands into whatever memory is free during long prefill. If so, ppu-smi's used memory measures reservation, not need, and a 95% guard on it cannot tell a real out-of-memory risk from a full cache pool. The guard stopped every 256K attempt before any failure was seen, so this run does not establish where the real limit is.

### Long-context profile without the guard: 0.79 static passes every step to 1,048,000 tokens

The 95% guard stopped every 256K attempt, although no request failed and the October run completed a 999,392-token request at 97.5–98.1% ([benchmark-20261029.md](../../docs/reports/20261029-glm-5.3-flash-ppu-benchmark.md)). The 0.79 profile was therefore rerun with `VRAM_LIMIT=off`: memory was still sampled every second, but nothing stopped the server.

| Prompt tokens | First text (s) | TPOT p50 (ms) | Output tokens | Records found | Peak per PPU (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 262,144 | 39.9 | 26.5 | 170 | 3/3 | 96,060 |
| 524,288 | 228.0 | 27.7 | 165 | 3/3 | 96,084 |
| 786,432 | 367.3 | 28.6 | 114 | 3/3 | 96,084 |
| 999,392 | 528.4 | 29.4 | 318 | 3/3 | 96,108 |
| 1,048,000 | 545.1 | 30.9 | 58 | 3/3 | 96,124 |

Every request stopped naturally, the server stayed healthy after each one, and [the server log](ctx079-unguarded-start.log) has no out-of-memory error or traceback. Peak memory hardly moved between 256K and 1,048,000 tokens (96,060 to 96,124 MiB, 97.8% of 98,304), which confirms that ppu-smi shows memory the allocator has reserved, not memory the request needs. A 95% threshold on that number is not a crash signal for this server, so the earlier guard stops at 0.75, 0.79 and 0.82 were false alarms. KV pool 3,104,768 tokens. Data in `ctx079-unguarded/`.

The 256K first-text time of 39.9 s, against 127.5 s on the guarded 0.79 run, comes from the warm JIT cache; the guarded run was that server's first long prefill.

## Procedure

Times are server clock (UTC+8).

1. **Access:** SSH through the PC's SOCKS proxy with the already-unlocked MSYS agent (socket `/tmp/g/d`) and the `/tmp/g/ssh` wrapper.
2. **Upload:** `glmctl.sh`, `server-packages.sh`, `launch_from_ram.py`, `ram_stage.py`, `serving_sweep.py`, `prepare_context_cases.py`, the query set and RFC 9293. One tar stream, SHA-256 checked on the server.
3. **Packages:** `server-packages.sh` stopped on 7 proposed upgrades (systemd, udev, libcap2 and their libraries). It reran with `ALLOW_DEPENDENCY_UPGRADES=1`. Before and after versions are in [logs/apt-20261122-143911/](logs/apt-20261122-143911/). No PPU SDK package changed.
4. **RAM stage:** `glmctl.sh stage`, READY in 311 s, keeper PID 7805. No model-file verification.
5. **Baseline server:** [start.sh](start.sh) (the first run's `baseline-start.sh` profile), healthy at 15:06 after a 22-minute cold start. Smoke test passed. [rerun-suite.sh](rerun-suite.sh) ran short C1 and the 16K-output C1, then was stopped when the user chose the two-profile plan.
6. **Profiles:** [profiles.sh](profiles.sh) stops the server and launches each profile from the same RAM copy. Phase `lazy` (C1/C256 × 3, plus exact prompt calibration outside timed cases), then phase `ctx1m` (the guarded ramp), then `PHASES=sweep` (the warm sweep), then `PHASES=ctx1m CTX_FRACTION=0.75 CTX_NAME=ctx075`, then `PHASES=ctx1m VRAM_LIMIT=off CTX_NAME=ctx079-unguarded`.
   - The first lazy launch failed with "Address already in use" because port 8000 was still in TIME_WAIT ([lazy-start-port-busy.log](lazy-start-port-busy.log), [profiles-attempt1.log](profiles-attempt1.log)). The image launcher binds without `SO_REUSEADDR`, so the driver now waits until the port has no sockets.
   - Startup: lazy healthy after 663 s, ctx1m after 554 s, sweep after 587 s, ctx075 after 527 s, ctx079-unguarded after 557 s.

Tool SHA-256:
- `serving_sweep.py`: `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b`
- `prepare_context_cases.py`: `004c1d95da55dffe5a42634bf44b6a6de22c74fcd5738b1a230469e0605b9656`
- `launch_from_ram.py`: `5d6a143adee58681fb1a670d4cd20370219cc434fb44e0726b3dcd3c6c75d583` for every run before ctx075; ctx075 and ctx079-unguarded used `39d093a164a986ad47b3b4bb4e3bc7a5733c1b68815c4160c9c1de6b43903751` (0.75 lower bound)
- `ram_stage.py`: `c59bfe696c56a71ac0b9eef61c43e3d7f194335b0b144efe80bb2510af8f0f36`
- `rerun-suite.sh`: `954277c6f4d61c9d8413b06ed582531e5d5f6a1772e23466cf7fb2e9e0e40b23`
- `profiles.sh`: `1cb6bcf9…` ran the port failure (kept as `profiles-attempt1.sh`), `3803b517…` ran lazy and ctx1m (`profiles-run2.sh`), `b76fd1b7…` ran the sweep (`profiles-run3.sh`), `e9089357…` ran ctx075 (`profiles-run4.sh`), `4ccc06ec139a402f1e1afd2a25eac570db234d4720e34877d67d288bb7d32945` (adds `VRAM_LIMIT=off`) ran ctx079-unguarded (`profiles-run5.sh`), `352cb33723fd4035d4322398d540d2adec55afc52da6be63412dfc2c4af91c2b` (adds `phase_soak`) runs the soak loop.
- `plot_bench.py`: `25c59d2990c16de43ecead1393c3d69622e5826d2c98867b86d4d5cf6784c82e` drew `lazy-r2-plot/` with `--short-max-output 4096 --utc-offset-hours 8`. `c28ec1f1e45c51e0f065f3b44ad9e7cada6d8a29553b81a6c5399e7b1c09a6c5` drew `sweep-plot/` and `sweep-story/` with `--short-max-output 4096 --font-dir .cache/fonts/source-sans-3.052R/otf`, plus `--layout story` for the story, and the environment text shown in each chart header. The story layout follows a GPT-6.2 Astra (medium effort) design review: [design-critique.md](sweep-story/design-critique.md), brief in [design-critique-brief.md](sweep-story/design-critique-brief.md). The font is Source Sans 3 3.052R (SIL Open Font License) from github.com/adobe-fonts/source-sans.

All 182 transferred files, the 15 pulled after the 0.75 run and the 46 pulled after the unguarded run, were checked against server SHA-256. The 105 git-ignored raw records (request records, Prometheus snapshots, telemetry, calibrated long prompts) are listed at the end of `../../raw-files.sha256`.

## State at the end

- The 0.79 long-context server (`ctx079-unguarded`: 0.79 static, 160 Mamba slots, 4,096 chunks, prefill graphs off, KV 3,104,768) is still serving on port 8000.
- Since 19:42 server time, `PHASES=soak bash profiles.sh` (PID 2772884) has run C32 waves on it back to back, at the user's request, until told to stop: the `sweep-c32` dataset, 4,096-token cap, reasoning effort max, cache flushed before each wave. Results are not kept. Each wave writes to a temporary folder under `/root/glm-ppu-validation/tmp/` that is deleted after one summary line goes to `rerun-20261122/soak.log`. The first two waves gave 665 and 676 tok/s, TPOT p50 38.5 and 38.2 ms, all 32 requests completed, about 2 min 40 s per wave. The loop stops after the current wave when `rerun-20261122/STOP` exists, or by itself if health checks fail for five minutes.
- RAM keeper 7805 holds `/root/glm-ppu-validation/model-ram-glm-20261122-143629`.
- Remote copies of everything above are in `/root/glm-ppu-validation/rerun-20261122/`.
