# GLM-5.3-Flash W8A8 on PPU

Recipes: [C550](../../serve/c550/README.md), [PPU-ZW810](../../serve/ppu-zw810/README.md).

24 November C550 near-256K prefill memory measurement and 0.85 budget decision: [evidence](../../results/20261124-c550-glm-5.3-flash-prefill-memory/README.md).

**Start here: [server runbook](../../serve/ppu-zw810/README.md).**

From Git Bash at the workspace root:

```bash
bash serve/ppu-zw810/glm-5.3-flash/bootstrap.sh 31317 8000
```

The first port is SSH; the second is SGLang's API. Defaults match the current
instance. Requires the saved PPU image and completed checkpoint. Reuses a live
RAM copy or stages a fresh copy without integrity checks; preserves the RAM keeper. Reuses a
matching healthy server rather than launching a duplicate.

The same checkpoint also runs on 8 MetaX C550 GPUs (13 November 2026): the
shared C550 controller, `dsctl.sh`, serves it with profile `glm-5.3-flash-w8a8` on the runtime that
[install-glm-runtime.sh](../../serve/c550/runtimes/glm-runtime/install-glm-runtime.sh) builds. Steps are in the
GLM sections of the [C550 model server runbook](../../serve/c550/README.md); benchmarks and
acceptance are in [evidence/glm53-flash-tp8-20261113/](../../results/20261113-c550-glm-5.3-flash-vllm-tp8/README.md).
A rerun on a new instance (22 November) reproduced it and the 384-sequence sweep, including
the 3x batch-1 slowdown under `MAX_NUM_SEQS=384`:
[evidence/glm53-flash-c550-rerun-20261122/](../../results/20261122-c550-glm-5.3-flash-vllm-rerun/README.md).
That slowdown is now diagnosed: it comes from the number of breakable piecewise CUDA graph capture
sizes, which vLLM derives from `MAX_NUM_SEQS`, not from the concurrency limit itself. Holding
`MAX_NUM_SEQS=384` and changing only the graph configuration moves batch-1 decode from 90 ms to
26.8 ms per token:
[evidence/glm53-flash-batch1-diagnosis-20261122/](../../results/20261122-c550-glm-5.3-flash-vllm-batch1-diagnosis/README.md).
The `glm-5.3-flash-w8a8` profile now pins the capture list, and the full benchmark of that configuration
is in [evidence/glm53-flash-graphfix-bench-20261122/](../../results/20261122-c550-glm-5.3-flash-vllm-graphfix-bench/README.md):
36 output tok/s at batch 1 against 12 before, peaking at 1,791 tok/s with 256 clients, which is why the
profile's `MAX_NUM_SEQS` default is 256.
Speculative decoding (`NextN`/MTP/EAGLE) remains `[UNTESTED]` on C550: `sglang_0.5.19` (`512ddff883`) bundles `Glm5NextForConditionalGenerationNextN` (keep `MX_ENABLE_KDA_PROJECTION_FUSION=0` initially and test both C1 and C8 against the PPU 24-vs-8 shape crash), while `vllm-metax_0.30.0` (`fa7ea7`) comments out `Glm5NextMTP` ([tarball audit](../reports/20261127-c550-runtime-tarball-audit.md)).

On eight ZW810 PPUs, the 22 November experiments are in
[evidence/20261122-zw810/](../../results/20261122-ppu-zw810-glm-5.3-flash-first-run/README.md). A rerun the same day on a fresh
instance reproduced the `extra_buffer_lazy` C256 gain (2,817 tok/s warm), added a warm C1–C256
sweep, and ran the 0.79 / 4,096-chunk long-context profile (3,104,768 KV tokens) through
1,048,000-token prompts with all records retrieved. Its memory stays at about 97.8% from 256K to
1M because the allocator reserves it, so the 95% VRAM guard used earlier that day was a false alarm:
[evidence/glm53-flash-zw810-rerun-20261122/](../../results/20261122-ppu-zw810-glm-5.3-flash-rerun/README.md).

| Location | Purpose |
| --- | --- |
| server/ | One-command bootstrap (runs the shared apt package step `lib/server-packages.sh` first), RAM-first controller, Bash self-test |
| scripts/launch_from_ram.py | Narrow authorized RAM-link adaptation to the frozen GLM launcher; `--mem-fraction-static` and `--enable-metrics` give the benchmark profile |
| ../../lib/ram_stage.py | Shared RAM copier; reused unchanged |
| `ms-hub download OWNER/REPO --revision COMMIT --local-dir DIR` | Official ModelScope CLI (package `modelscope-hub`) for any new checkpoint; DeepSeek `dsctl.sh download` shows the install and retry loop |
| evidence/retired-scripts/ | Superseded GLM downloader and one-off PPU tests, kept as records; see its README |
| docs/ram-inference.md | Exact runtime bindings, isolated PCCL workaround, validation limits |
| docs/launch-command-record.md | Successful commands and failed investigation steps from this session |
| docs/benchmark-20261029.md | Max-reasoning benchmark workloads, metrics and limits |
| docs/optimization-research-20261029.md | Ranked parallelism, speculative-decoding and runtime-setting experiments for the 8 PPUs, none run yet; agent prompts and reports in evidence/optimization-research-20261029/ |
| ../../lib/serving_sweep.py, ../../lib/prepare_context_cases.py | Shared streaming benchmark and long-context corpus preparation; copy both to `/root/glm-ppu-validation/benchmarks-20261029/` before a sweep. The 29 October runs used GLM copies kept in git commit `162f11d`. |
| server/start-benchmark-profile.sh | Benchmark memory-budget launch |
| evidence/benchmark-20261029/scripts/ | Record of the 29 October run scripts (baseline, sweeps, resume). They hard-code that run's server folder. For a new sweep, call `serving_sweep.py` directly with `--dataset`, `--output`, `--concurrency`, `--effort` and `--max-output-tokens` instead of copying them |
| docs/ppu-topology-icn-commands.txt | `ppu-smi topo` and `icn` commands with sample output |
| evidence/ | Original download/allocation evidence and 28 October real-inference evidence |
| known_hosts | Pinned SSH gateway keys |

Checkpoint: all 72 files/62 shards, 328697665988 bytes SHA256 verified. Persistent folder:
`$MODEL_STORE/glm-5.3-flash-w8a8-int8`.

28 October 2026: actual TP8 inference passed health HTTP 200 and arithmetic generation
(`1加1等于2。`, 0.893 s). Server53840 and RAM keeper4273 were left running. API8000,
model `model`, configured context 1048576. This is a short-generation validation;
full 1M, concurrency and throughput remain untested.

Remote personal scripts/logs/RAM live under `/root/glm-ppu-validation`.
The unsupported PCCL workaround uses an isolated library copy and private IPC
files under `/root/pc`; installed vendor libraries remain unchanged.

[Exact TP8 cache arithmetic and limits](../reports/20261028-glm-5.3-flash-memory-arithmetic.md): C1/1M tensor payloads.

28 October 2026 shutdown: server and RAM keeper stopped at user request. A later launch must stage a new RAM checkpoint. Persistent checkpoint and local evidence retained.
