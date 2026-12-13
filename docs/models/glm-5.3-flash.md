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

## GLM-5.3-Flash runtime (vLLM 0.30, Foretoken patches)

The `glm-5.3-flash-w8a8` profile needs its own vLLM: Foretoken's patched vLLM 0.30 / vLLM-MetaX pair in `/root/glm53-runtime`, apart from `/opt/conda`, which DeepSeek keeps using. It runs on the stock C550 image only: Ubuntu 22.04, MACA 3.8.2.6, kernel driver 3.8.30, torch `2.10.0+metax3.8.2.2` in `/opt/conda` (Python 3.10). The installer checks this and stops otherwise.

1. On the PC, run the bootstrap above. It also copies `install-glm-runtime.sh`, the three pinned source archives (52 MB) and four MetaX wheels (323 MB) from `serve/c550/runtimes/glm-runtime/` (git-ignored; fetch them again with the pins in the installer if missing). The instance cannot download these itself: `repos.metax-tech.com` and `codeload.github.com` refuse connections from it. At about 70 KB/s this upload takes about 90 minutes.
2. On the server:

   ```bash
   bash /root/deepseek-w8a8/scripts/install-glm-runtime.sh
   ```

   About 6 minutes after the uploads (335 s on 13 November, 224 CPUs). Log: `/root/glm53-cache/logs/install-<time>.log`. It ends with `VALIDATED`. Running it again checks and reuses a validated runtime without rebuilding.
3. `MODEL=glm-5.3-flash-w8a8 ./dsctl.sh stage` (about 3 minutes into RAM), `MODEL=glm-5.3-flash-w8a8 ./dsctl.sh start` (about 2 to 5 minutes), then `MODEL=glm-5.3-flash-w8a8 ./dsctl.sh test`.

The profile runs TP8 with vLLM's default torch.compile and CUDA graphs, 131,072-token context and 4 sequences. On 13 November (port <n>) it decoded at 27 ms per token for one request and 107 output tok/s with four, and found three planted records exactly in a 119,600-token prompt (32.6 s to the first token). Do not set `MACA_DIRECT_DISPATCH=1` for this model, although Foretoken's image does: with CUDA graphs it crashes the warmup with an illegal memory access. `MACA_GRAPH_LAUNCH_MODE=5` is also left out, because it changed a temperature-0 answer.

The installer builds the two wheels, repacks the stock image's exact-version MetaX packages (torch, triton, flash-attn, mcoplib 0.4.13 and others) from `/opt/conda` into wheels, takes the rest from PyPI through the image's Aliyun mirror, and pins mcoplib to `0.4.13+gcdc10b7.maca3.8.2.6.torch2.10`. `/root/glm53-runtime/VALIDATED.json` records the environment, source revisions, and wheel sizes; `requirements.lock` and `requirements-hashes.lock` list every package. An unvalidated `/root/glm53-runtime` is renamed to `glm53-runtime.failed-<time>` on the next run, never deleted.

## GLM-5.3-Flash under SGLang

The `glm-5.3-flash-w8a8-int8-v2-sglang` profile serves the same checkpoint as `glm-5.3-flash-w8a8-int8-v2`, but with SGLang 0.5.19 instead of vLLM. It needs a C550 image that has SGLang 0.5.19 and MACA 3.10.1 in `/opt/conda`; the stock image does not. With the `-nodcp` settings below, a run on 1 December 2026 served 1 to 128 concurrent requests without preemptions and reached 1,891 output tokens/s ([evidence](../../results/20261201-c550-glm-5.3-flash-sglang-spec-mamba132/README.md)). That run used its own launch script. On 30 November 2026 (server time), `dsctl.sh` started those settings from a live RAM copy in 240 s, `test` passed, and `stop` freed all eight GPUs ([smoke test](../../results/20261201-c550-glm-5.3-flash-sglang-smoke/README.md)).

```bash
MODEL=glm-5.3-flash-w8a8-int8-v2-sglang ./dsctl.sh start
MODEL=glm-5.3-flash-w8a8-int8-v2-sglang ./dsctl.sh test
```

| Profile | What it runs |
| --- | --- |
| `glm-5.3-flash-w8a8-int8-v2-sglang` | DCP over the 8 GPUs, `GPU_MEM_UTIL=0.74` and speculative decoding; prompts up to 576,000 tokens. Needs the DCP patch below |
| `glm-5.3-flash-w8a8-int8-v2-sglang-spec-off` | The same without speculative decoding: slower up to 32 concurrent clients, faster from 48 |
| `glm-5.3-flash-w8a8-int8-v2-sglang-nodcp-hicache` | No DCP and no patch: `GPU_MEM_UTIL=0.78`, prompts up to 262,144 tokens, and the host (CPU RAM) prefix cache on at `HICACHE_RATIO=11` (8 cycles pass; 12 and 16 fail at startup) |

All three serve the model name `glm-5.3-flash-w8a8-int8-v2`, the same as the vLLM profile of that name.

DCP (`DCP_SIZE=8`, on in the first two profiles) spreads the attention cache across the 8 GPUs, which raises the cache from 482,432 to 2,040,320 tokens. It needs a patch to the installed SGLang ([`sglang-dcp-norope-kv.diff`](../../serve/c550/patches/README.md)): without it, an SGLang kernel writes the MLA cache without DCP's slot division, so it writes past the per-GPU cache of 255,040 slots and every prompt longer than about 250,000 tokens hangs after exactly 249,833 tokens of prefill, with SGLang's 300 s watchdog shutting the server down ([diagnosis](../../results/20261201-c550-glm-5.3-flash-sglang-smoke/README.md#cause)). Under concurrent load the same bug crashes the server within minutes, even with short prompts: every GPU reports `Xnack Error/ATU Fault` in `set_mla_kv_buffer_kernel_norope` once the running requests together reach the per-GPU slot count (2 December 2026, twice in production). The patch edits site-packages, so rebuilding the instance drops it. `bootstrap.sh` copies it to `/root/deepseek-w8a8/patches/`, and `dsctl.sh start` refuses a `DCP_SIZE` profile until `bash patches/apply.sh sglang-dcp-norope-kv.diff` has run. With the patch, `GPU_MEM_UTIL=0.74` gives a 1,131,520-token cache. Prompts up to 576,000 tokens then answer correctly, at about 5,300 input tokens/s whatever the length, and 635,000 runs out of memory in the DSA indexer, so `--context-length 576000` is the tested setting ([measurements](../../results/20261201-c550-glm-5.3-flash-sglang-dcp-hicache/README.md)). `RADIX=1` adds the GPU prefix cache, which makes a repeat read of a 128k prompt cost 0.75 s instead of 20.69 s and costs no cache capacity, but each request then holds about 3 Mamba state slots instead of 1, so the scheduler admits only 26 of 128 requests until `MAX_MAMBA` is raised, and every slot costs 3,931 cache tokens. `HICACHE_RATIO` adds a host-RAM tier below it and crashes under `DCP_SIZE`. Without `DCP_SIZE`, the cache holds 482,432 tokens in total, shared by every request running at once: about 3,770 each at 128 requests, or room for about 14 requests of 32,000 tokens. The profile file explains each SGLang flag in a comment.

