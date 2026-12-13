# Qwen3.8-27B on 4 MetaX C550: every launch option that applies, and the ones that do not

What the SGLang 0.5.19 build in the MetaX MACA 3.10.1 image accepts for this model on this host,
why the running profile sets what it sets, and what is worth measuring next. Written for the
parallelism and host-memory options that the first profile left untouched.

How to read the tags:

- `[MEASURED]` read off the server that started on 1 December 2026 at 19:12 UTC (port 31377).
- `[CODE path:line]` read in the image's own Python, paths relative to
  `/opt/conda/lib/python3.12/site-packages/sglang/srt/`.
- `[HOST]` read from the container with a shell command.
- `[REPO path]` measured earlier in this workspace, on the same image family.
- `[ARITHMETIC]` computed here from `[MEASURED]` or `[CODE]` figures; the sums are shown.
- `[UNTESTED]` the code allows it and nothing here contradicts it, but nobody has run it.

Nothing in this document was run on the GPUs except what `[MEASURED]` marks.

---

## 1. The machine and the model, as they actually are

| Fact | Value | Source |
| --- | --- | --- |
| GPUs | 4 x MetaX C550, 65,536 MiB each, all on NUMA node 1 (CPUs 56-111, 168-223), uniform `MX` links | `[HOST] mx-smi topo -m` |
| CPUs | 224 logical (2 x Xeon Platinum 8480+, 56 cores x 2 threads), container quota 77 | `[HOST] lscpu`, `cpu.max` = `7700000 100000` |
| Container memory | limit 750,545,534,976 B (699 GiB); 154,133,950,464 B in use with the server up and the checkpoint in RAM | `[HOST] memory.max`, `memory.current` |
| Host memory | 2,015 GiB total | `[HOST] free -g` |
| Checkpoint | BF16, 55,562,855,904 B of tensors, 18 shards + 1 MTP shard inside them | `[MEASURED]` index, `[REPO projects/qwen38/results/smoke-20261201-192113/]` |
| Layers | 64 = 48 linear attention (gated delta net) + 16 full attention, every 4th | `[MEASURED]` config |
| Full attention | 24 query heads, 4 KV heads, head dim 256 | `[MEASURED]` config |
| Linear attention | 48 value heads, 16 key heads, head dim 128, conv kernel 4 | `[MEASURED]` config |
| Draft layer | 1 MTP layer in the checkpoint | `[MEASURED]`; loaded as `Qwen3_5ForCausalLMMTP` |
| Vision tower | 27 blocks, hidden 1152 | `[MEASURED]` config |
| Context | 262,144 tokens | `[MEASURED]` |

**Terms.** *Tensor parallel* (TP) splits every layer across cards, so all cards work on one request.
*Data parallel* (DP) runs separate copies of the model and sends each request to one of them.
*Pipeline parallel* (PP) gives each card a different group of layers.
The *KV cache* stores past tokens for the 16 full-attention layers. The *state* (sometimes called the
Mamba or recurrent state) is what the other 48 layers keep instead: one fixed-size summary per
request, held in a numbered *slot*.

### Memory arithmetic, verified against the server

Per card at TP4, exact bytes:

| Item | Formula | Bytes | Server says |
| --- | --- | --- | --- |
| Weights, main model | 55,562,855,904 / 4 | 13,890,713,976 (12.94 GiB) | 13.13 GiB `[MEASURED]` (includes padding and buffers) |
| Weights, draft layer | — | — | 1.46 GiB `[MEASURED]` |
| KV per token | 16 layers x 2 x (4/4) heads x 256 x 2 B | **16,384** | 9.35 GiB for K and 9.35 GiB for V at 1,225,785 tokens `[MEASURED]`; 1,225,785 x 16,384 / 2 = 10,041,630,720 B = 9.35 GiB each `[ARITHMETIC]` |
| State per slot, BF16 | conv 48 x 2,560 x 3 x 2 = 737,280; ssm 48 x (48/4) x 128 x 128 x 2 = 18,874,368 | **19,611,648** | 641 slots x 737,280 = 0.44 GiB conv and x 18,874,368 = 11.27 GiB ssm `[MEASURED]` |
| State per slot, FP32 ssm | 737,280 + 37,748,736 | 38,486,016 | — |
| Replay ring per slot | 48 x (12x4x128x2 + 4x4x128x2 + 12x4x4 + 12x4x4) = 48 x 16,768 | **804,864** | `[CODE configs/mamba_utils.py:127-151]` |

Every `[MEASURED]` figure matches the formula exactly, so the arithmetic can be trusted for other
configurations.

**What the running server chose** `[MEASURED]`: `max_total_num_tokens` 1,225,785, 640 state slots,
`max_running_requests` 128, `mem_fraction_static` 0.77, 7.08 GB per card still free after start,
57,574 MiB of 65,536 MiB used per card.

### Why 640 slots gives exactly 128 requests

Each running request holds more than one slot, because the prefix cache keeps a slot per cached
prefix and the overlap scheduler needs a spare pair. The divisor is
`3 + 2 = 5` with the prefix cache and the overlap scheduler both on
`[CODE mem_cache/kv_cache_configurator.py:165-192, 2238-2257]`, and
`max_running_requests` is capped at `slots / 5` = 128. Two switches lower the divisor:

| Change | Divisor | Requests from 640 slots |
| --- | --- | --- |
| Current (`extra_buffer`, overlap on) | 5 | 128 |
| `--mamba-radix-cache-strategy extra_buffer_lazy` | 4 | 160 |
| `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1` | 4 | 160 |
| Both | 3 | 213 |
| `--disable-radix-cache` | 1 | 640, but every prefix cache hit is lost |

`[CODE mem_cache/kv_cache_configurator.py:2160-2192]`. All four are `[UNTESTED]` here and each is a
one-line profile change, which makes them the cheapest throughput experiments available.

---

## 2. The running profile, flag by flag

`projects/deepseek/server/models/qwen3.8-27b.env`, as `[MEASURED]` on the live server.

| Flag | Value | Why | Verified |
| --- | --- | --- | --- |
| `--tp` | 4 | 24, 4, 16 and 48 heads all divide by 4 `[CODE configs/mamba_utils.py:188-237]` | `[MEASURED]` |
| `--mem-fraction-static` | 0.77 | the image's own estimate for this model, about 0.77 `[CODE arg_groups/memory_hook.py:231-281]` | `[MEASURED]` 7.08 GB left over |
| `--context-length` | 262,144 | the model's limit | `[MEASURED]` |
| `--max-running-requests` | 128 | matches the 640 slots | `[MEASURED]`, no "capped" warning |
| `--chunked-prefill-size` | 2,048 | SGLang's published value for this model | `[MEASURED]` |
| `--kv-cache-dtype bfloat16` | set | safe baseline; FP8 has no platform guard but flashinfer ships no FP8 head-dim-256 kernel `[CODE arg_groups/kv_cache_hook.py]` | `[MEASURED]` |
| `--mamba-ssm-dtype bfloat16` | set | halves state: 19,611,648 against 38,486,016 B per slot | `[MEASURED]` |
| `--max-mamba-cache-size` | 640 | 5 x 128 | `[MEASURED]` |
| `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder` | set | both valid; `qwen3_xml` does not exist in this build | `[MEASURED]` all smoke cases pass |
| `--speculative-algorithm NEXTN` + 3/1/4 + draft path | set | this build does not fill the draft path in for this model class `[CODE arg_groups/speculative_hook.py:689-713]` | `[MEASURED]` accept length 3.4 of 4, accept rate 0.8 |
| `--enable-linear-replayssm-spec` | set | 804,864 B per slot instead of a state copy per draft token | `[MEASURED]` |
| `--dist-timeout`, `--watchdog-timeout` | 1,800 | long prefills must not trip the watchdog | `[MEASURED]` |
| attention backend | not set | auto picks `flashinfer` | `[MEASURED]` "Attention backend not specified. Use flashinfer backend by default." |
| linear attention backend | not set | `triton` for prefill, decode and verify | `[MEASURED]` TritonGDNKernel, packed_decode=True |
| vision attention | not set | `triton_attn` | `[MEASURED]` |
| CUDA graphs | not set | full decode, breakable prefill | `[MEASURED]` prefill 57.26 s, verify 35.28 s, draft decode 16.02 s to capture |
| prefix cache | not set (on) | `extra_buffer` strategy | `[MEASURED]` |

**Startup** `[MEASURED]`: ready in 450 s; weights 182.16 s, KV allocation 6.75 s, graph capture
129.1 s in total.

### One thing in the profile I would now change

`--max-mamba-cache-size 640` is set explicitly, which makes the memory solver reserve exactly those
slots and ignore `--mamba-full-memory-ratio` `[CODE mem_cache/kv_cache_configurator.py:2400-2420]`.
Leaving it unset lets the solver split the free memory between KV and state by ratio (0.9 by
default, so about 47% to state) and would pick the slot count itself. That is worth one A/B run,
because the current split (18.7 GiB KV, 11.71 GiB state per card) was chosen by me, not measured.

---

## 3. Parallelism, exhaustively

GPU accounting, confirmed in code: without DP attention each DP replica consumes
`tp_size x pp_size x gpu_id_step` cards, and `base_gpu_id` advances by that much per replica
`[CODE managers/data_parallel_controller.py:376-402, 606-681]`. With `--enable-dp-attention`,
`tp_size` is the whole world and `dp_size` must divide it `[CODE arg_groups/parallel_hook.py:197]`.

| Configuration | Flags | Status | Per-card cost |
| --- | --- | --- | --- |
| **TP4** (current) | `--tp 4` | **works** `[MEASURED]` | weights 13.13 + 1.46 GiB, KV 18.7 GiB, state 11.71 GiB |
| **TP2** (2 cards idle) | `--tp 2` | valid, `[UNTESTED]` | weights 27,781,427,952 B = 25.87 GiB `[ARITHMETIC]`; state 39,223,296 B/slot; KV 32,768 B/token |
| **TP1** | `--tp 1` | **will not fit** | weights 55,562,855,904 B = 51.75 GiB > 0.77 x 64 GiB = 49.28 GiB `[ARITHMETIC]`. Needs the INT8 checkpoint (33.6 GiB) instead |
| **TP2 x DP2** | `--tp 2 --dp 2` | valid, `[UNTESTED]` | 2 independent replicas, 2 cards each; each layer sync spans 2 cards instead of 4, but each replica holds its own weights (25.87 GiB/card) and its own prefix cache |
| **TP1 x DP4** | `--tp 1 --dp 4` | **will not fit**, same reason as TP1 | — |
| **TP4 + DP attention** | `--tp 4 --dp 2|4 --enable-dp-attention` | no hard guard found, but the flag's own help names DeepSeek-V2 and Qwen 2/3 MoE only `[CODE server_args.py:1110]`; it also divides `--chunked-prefill-size` by `dp_size` `[CODE arg_groups/parallel_hook.py:191-205]`. `[UNTESTED]`, and this is a dense hybrid model, so I would not expect a gain | — |
| **Pipeline parallel** | `--pp 2|4` | **rejected with our setup**: PP requires `--disable-overlap-schedule` and allows no speculative decoding except DSPARK `[CODE arg_groups/validation_hook.py:51-62]` | — |
| **Expert parallel** | `--ep-size`, `--moe-a2a-backend` | **not applicable**: dense model, no experts | — |
| **Prefill context parallel** | `--enable-prefill-cp --cp-strategy ...` | **not applicable**: the default model list holds 7 classes and `Qwen3_5ForConditionalGeneration` is not among them `[CODE layers/cp/utils.py:43-53]` | — |
| **Decode context parallel (DCP)** | `--dcp-size 2|4` | code paths exist for non-MLA pools (`dcp_kv_mask` in the MHA pool `[CODE mem_cache/memory_pool.py:2446-2494]`), and `--dcp-size` has no model guard. `[UNTESTED]` here. On GLM it needed a patch and 8 cards `[REPO projects/metax-runtime/patches/README.md]` | would shard the 18.7 GiB KV further, raising the token pool |
| **Vision encoder data parallel** | `--mm-enable-dp-encoder` | valid; replicates the vision tower across TP ranks and splits image work `[CODE server_args.py:2885-2889, arg_groups/parallel_hook.py:180-189]`. Its own log line says to measure it, because replication costs memory. `[UNTESTED]` | — |
| **Prefill/decode disaggregation** | `--disaggregation-mode prefill|decode` | possible in principle but needs two servers, so 2 cards each; with TP2 that fits `[ARITHMETIC]`. `[UNTESTED]`, and a 4-card box is small for it | — |
| **Multi-node** | `--nnodes`, `--node-rank`, `--dist-init-addr` | one node here, so not applicable. Multi-node DP additionally requires DP attention `[CODE arg_groups/validation_hook.py:70]` | — |

### What the interconnect says about this choice

All four cards report the same `MX` link type with no closer pairs `[HOST] mx-smi topo -m`, so there
is no 2+2 grouping that TP2 x DP2 would exploit for free. Earlier microbenchmarks on a C550 host
measured small-message all-reduce around 75 us and 42 GB/s bus bandwidth at 256 MiB
`[REPO projects/qwen38/results/ppu-bench-20261119-235857/]` — that run was on PPU hardware, so it is
a scale, not this host's number. Two observed warnings matter here: the custom all-reduce extension
is missing (NVML not found) and multicast all-gather is off for world size 4 `[MEASURED]`, so TP4
collectives run on the library's standard paths. `--disable-custom-all-reduce` only silences the
warning; it is already falling back.

---

## 4. Host memory (CPU RAM): what is available and what it costs

The container may use 750,545,534,976 B (699.0 GiB). 154,133,950,464 B (143.6 GiB) is in use with
the server running and the checkpoint held in RAM `[HOST]`, so 596,411,584,512 B (**555.6 GiB**) is
free. Two things have to survive: the staged checkpoint (55,586,106,920 B of files, 51.8 GiB) and
the 64 GiB of headroom the RAM copier demands before it will start a stage
`[REPO lib/ram_stage.py]`. The ceiling that keeps a re-stage possible while the server runs is
therefore 699.0 - 143.6 - 51.8 - 64 = **439.6 GiB in total** `[ARITHMETIC]`. Host pool memory is
pinned and not reclaimable, so going past it risks the OOM killer taking the RAM keeper and with it
the staged checkpoint: set this ceiling by configuration, do not discover it by crashing.

### Hierarchical cache (HiCache): a second cache tier in host RAM

When a prefix is evicted from GPU memory, HiCache keeps it in host RAM and can read it back instead
of recomputing the prefill.

| Flag | Default | Notes |
| --- | --- | --- |
| `--enable-hierarchical-cache` | off | the master switch; refused together with `--disable-radix-cache` `[CODE arg_groups/kv_cache_hook.py:167-171]` |
| `--hicache-ratio` | 2.0 in cache mode | host pool as a multiple of the device pool: 2 x 30.41 GiB per rank = 60.8 GiB per rank, about 243 GiB over 4 ranks `[ARITHMETIC]` |
| `--hicache-size` | 0 | host pool in GB; overrides the ratio. Prefer this: it is an absolute number against the container limit. Applied **per rank**, so TP4 multiplies it by four and 109.9 GiB per rank already reaches the 439.6 GiB ceiling `[ARITHMETIC]`; read the allocation off the startup log before raising it |
| `--hicache-write-policy` | `write_through` | `write_back` and `write_through_selective` trade hit rate for bandwidth |
| `--hicache-io-backend` | `kernel` | or `direct`; GLM's measured runs used `direct` `[REPO projects/deepseek/server/models/glm-5.3-flash-w8a8-int8-v2-sglang-nodcp-hicache.env]` |
| `--hicache-mem-layout` | `page_first` | five layouts exist, including `page_first_direct` and `page_head` |
| `--hicache-host-memory-mode` | `cache` | `buffer_only` makes host RAM a staging area and then requires a storage backend |
| `--hicache-storage-backend` | none | `file`, `mooncake`, `hf3fs`, `nixl`, `aibrix`, `shm`, `eic`, `simm`, `mori`, `sim`, `dynamic`. A third tier on disk or over the network |
| `--hicache-storage-prefetch-policy` | `timeout` | `best_effort`, `wait_complete`, `timeout` |

All `[CODE server_args.py:2757-2860]`.

**Is it safe for this hybrid model?** The only hard refusal is with `--enable-int8-mamba-checkpoint`,
because the host path is not INT8-aware `[CODE arg_groups/mamba_hook.py:84-89]`; we do not use that.
On GLM (same image family, 8 cards) HiCache measured a 964,928-token host tier at ratio 2, costing
11.86 GB per rank, 94.9 GB of pinned host RAM in total, and it crashed only when combined with DCP
`[REPO projects/deepseek/server/README.md]`. So HiCache alone is a real option here and DCP+HiCache
is not. **The host tier does carry this model's recurrent state.** For a hybrid model SGLang builds
a `MambaPoolHost` beside the KV host pool and registers a MAMBA pool entry with its own eviction and
allocation hooks `[CODE mem_cache/hybrid_cache/hybrid_pool_assembler.py:735-800]`, and
`--hicache-size` is divided between the two in proportion to their device-pool bytes
`[CODE mem_cache/hybrid_cache/hybrid_pool_assembler.py:184-197]`: 20,083,261,440 B of KV against
12,571,066,368 B of state per card, so 61.5% to tokens and 38.5% to state `[ARITHMETIC]`. Whether a
restored prefix then resumes correctly is `[UNTESTED]`, and `lib/prefix_cache_probe.py` is the
check.

### The size is per rank, and SGLang's own guard does not know the container limit

Two facts that together can cost the staged checkpoint:

1. `--hicache-size` is **per rank**. Each rank turns the GB figure into a token count using its own
   bytes per token, and a fixed size is reconciled across pipeline ranks only
   `[CODE mem_cache/pool_host/base.py:151-153]`. At TP4 the host total is therefore **4x** the
   value, so `--hicache-size 128` would mean about 512 GB, not 128. The GLM run agrees: ratio 2 cost
   11.86 GB per rank and 94.9 GB over its 8 ranks `[REPO projects/deepseek/server/README.md]`.
2. The built-in check does raise `ValueError` when a pool does not fit
   `[CODE mem_cache/pool_host/base.py:173-182]`, but it measures free memory as
   `psutil.virtual_memory().available / ranks_per_host()`
   `[CODE mem_cache/pool_host/base.py:55-60]`, which reads the **host's** 2,015 GiB rather than this
   container's 699 GiB limit `[HOST]`; nothing in that file reads a cgroup file. So the guard would
   wave through a total several times the limit, and the cgroup would kill a process first.

**Budget** `[MEASURED]`, `[ARITHMETIC]`: limit 699.0 GiB, 143.6 GiB in use with the server running
and the checkpoint staged, so 555.6 GiB free. Keeping room to stage the 51.8 GiB checkpoint again
plus the copier's 64 GiB of required headroom `[REPO lib/ram_stage.py]` leaves
699.0 - 143.6 - 51.8 - 64 = **439.6 GiB in total, or 109.9 GiB per rank**. Accepting "stop the server
before any re-stage" raises it to about 491 GiB, which is not worth spending: host pool memory is
pinned and unreclaimable, and if the cgroup reaches its limit the OOM killer can take RAM keeper
8968, which loses the staged checkpoint, breaks the RAM-first rule in `AGENTS.md` and costs a 156 s
re-stage `[MEASURED]`. Set the ceiling in the profile; do not discover it by crashing.

**Ladder to run**, as separate starts: 32, then 64, then 96 GB per rank (about 128, 256 and 384 GiB
in total, all inside the ceiling). After each, read the allocated pool size and token count off the
startup log, check `memory.current` against the ceiling, and measure host-tier hit rate and
repeat-prompt time to first token. Stop when the hit rate stops improving: past the working set of
the traffic, more GiB buy nothing. A host tier at or below the 30.41 GiB device pool logs a warning
that it is too small to help `[CODE mem_cache/pool_host/base.py:160-172]`, so 32 is the floor.

### Host options for weights, not cache

| Flag | Default | Verdict |
| --- | --- | --- |
| `--cpu-offload-gb` | 0 | keeps that many GB of weights in host RAM and streams them per layer `[CODE server_args.py:3108]`. Pointless here: the weights already fit at TP4. It is the lever that would make TP1 or TP2 possible at a latency cost. `[UNTESTED]` |
| `--offload-group-size`, `--offload-num-in-group`, `--offload-prefetch-step`, `--offload-mode` | -1, 1, 1, `cpu` | shape the same streaming `[CODE server_args.py:3111-3120]` |
| `--kt-*` (6 flags) | — | **not applicable**: KTransformers CPU expert offload is for MoE models `[CODE server_args.py:3160-3190]` |
| `--enable-lmcache` | off | a third-party KV cache layer; mutually exclusive with unified memory `[CODE arg_groups/kv_cache_hook.py:249-256]`. `[UNTESTED]` |
| `--enable-unified-memory` | off | one pool for state and KV, but refuses HiCache and DCP `[CODE arg_groups/kv_cache_hook.py:249-262]` |

### CPU-side serving work

| Flag or variable | Default | Notes |
| --- | --- | --- |
| `--tokenizer-worker-num` | 1 | more processes for tokenizing; with 77 CPUs there is room `[CODE server_args.py:450]` |
| `--enable-tokenizer-batch-encode` | off | batches encode calls `[CODE server_args.py:3571]` |
| `OMP_NUM_THREADS` | 8 in our profile | set already |
| NUMA binding | not used | all four GPUs sit on node 1, CPUs 56-111 and 168-223 `[HOST]`, so pinning the server there should shorten host-to-device transfers. `numactl` is **not installed** `[HOST]`; it belongs in `lib/server-packages.sh` rather than a workaround. `[UNTESTED]` |
| `MCCL_*` | unset | this image's collective library reads `MCCL_*` and silently ignores `NCCL_*` `[REPO projects/metax-runtime/research/sglang-3.10.1-qwen-minimax-code-check.md]` |

---

## 5. Other groups worth a measurement

| Option | Current | Why it might matter |
| --- | --- | --- |
| `--attention-backend triton` | auto (`flashinfer`) | the only other backend valid here; `fa3` asserts compute capability 8 or 9, `fa4` raises on MACA, `trtllm_mha` fails its SM gate `[CODE layers/attention/attention_registry.py:219-232]` |
| `--linear-attn-prefill-backend` / `--linear-attn-decode-backend` `flashinfer` | `triton` | FlashInfer gated-delta-net is enabled on MACA when selected `[CODE layers/attention/linear/kernels/gdn_flashinfer.py:130-202]`. Change these per mode: changing the base flag also switches the cache strategy to `no_buffer` |
| `--chunked-prefill-size` 4096/8192 | 2,048 | the image's own default for 60-90 GiB cards is 8,192 `[CODE arg_groups/memory_hook.py:102-115]`; 2,048 is the cookbook's value. Affects long-prompt prefill rate |
| `--speculative-num-steps` / `-num-draft-tokens` 5/6 | 3/4 | accept length is 3.4 of 4 `[MEASURED]`, which is high enough that a deeper draft may pay |
| `--mamba-full-memory-ratio` | 0.9 (unused, see 2) | the KV/state split, once `--max-mamba-cache-size` is unset |
| `--kv-cache-dtype fp8_e4m3` | bfloat16 | would halve KV to 8,192 B per token per card, but scales default to 1.0 with an accuracy warning and flashinfer has no precompiled FP8 kernel at head dim 256 `[CODE model_executor/.../load_model_utils.py:116-135]`. Test accuracy first |
| `--enable-hierarchical-cache --hicache-size 128` | off | see section 4 |
| INT8 W8A8 checkpoint | BF16 | `metax-tech/Qwen3.8-27B-W8A8` exists; its per-linear path reaches a MetaX kernel (`mctlass_w8a8_scaled_mm_azp` in `mctlassEx`), and 33.6 GiB of weights would free about 5 GiB per card for cache. Not downloaded |

---

## 6. Appendix: whole groups that do not apply

- **MoE and expert parallelism** (`--ep-size`, `--moe-a2a-backend`, `--eplb-*`, `--mega-moe-*`,
  `--kt-*`, `--moe-dense-tp-size`): dense model, no experts.
- **Other architectures' hooks** (`deepseek_v4_hook`, `kimi_k3_hook`, `dllm_hook`, `hisparse_hook`,
  DSA/NSA prefill context parallel, `--dsa-*`): different attention families.
- **Diffusion** (`sglang.multimodal_gen`, `--use-fsdp-inference`, `--dit-*`): video models.
- **Vendor-specific**: `--attention-backend fa4` raises "Current MACA Invalid version"
  `[CODE flashattention_backend.py:285-286]`; `mxfp8` KV needs Blackwell, `nvfp4` needs SM100/120
  `[CODE arg_groups/kv_cache_hook.py:24-55]`; `--hicache-io-backend kernel_ascend` is for NPUs;
  `--dcp-comm-backend fi_a2a` requires NVIDIA MNNVL fabric `[CODE arg_groups/parallel_hook.py]`.
  `torch.version.cuda` reads `11.6` in this image, so every Hopper and Blackwell gate is false
  `[CODE utils/common.py:262-299]`.
- **`--language-model-only`**: exists but its allowlist does not include this model class
  `[CODE arg_groups/model_hook.py:854-861]`, so the vision tower cannot be skipped that way.
- **Deprecated aliases**: `--cuda-graph-bs` and `--cuda-graph-max-bs` now mean the `-decode` forms
  `[CODE server_args.py:8785-8801]`.

---

## 7. Ranked benchmark matrix

Each row is one server start (about 8 minutes) plus the sweep. Rows 1 and 2 are the baseline that is
running now.

| # | Configuration | Change | Expect to learn | Run time |
| --- | --- | --- | --- | --- |
| 1 | TP4, speculative on | baseline | throughput and latency against concurrency and prompt length | ~1 h |
| 2 | TP4, speculative off | `SPEC=0` | what MTP is worth, and the larger KV pool without the draft model | ~40 min |
| 3 | More running requests | `MAX_MAMBA=1024`, `MAX_NUM_SEQS=204` | whether the 128-request cap, not the hardware, is the throughput ceiling | ~40 min |
| 4 | Cheaper slots | `--mamba-radix-cache-strategy extra_buffer_lazy` | 160 requests from the same 640 slots | ~40 min |
| 5 | Solver-chosen split | drop `--max-mamba-cache-size` | whether my 18.7/11.7 GiB KV-to-state split is near the best | ~40 min |
| 6 | Bigger prefill chunks | `MAX_BATCHED_TOKENS=8192` | long-prompt prefill rate | ~30 min, long prompts only |
| 7 | Host cache | `HICACHE_SIZE=32`, then 64, then 96 (per rank, so 4x that in total) | repeat-prompt latency and host-tier hit rate, and whether restored state resumes correctly; stop when the hit rate plateaus | ~45 min each |
| 8 | TP2 x DP2 | `--tp 2 --dp 2` | whether avoiding in-layer collectives beats halving the cache | ~1 h |
| 9 | Linear attention on FlashInfer | `--linear-attn-decode-backend flashinfer` | decode speed in the 48 recurrent layers; check accuracy first | ~40 min |
| 10 | DCP | `--dcp-size 4` | a larger KV pool for long prompts, if it works at all here | ~1 h |

Rows 3, 4 and 5 are one-line changes with the largest expected effect, which is why they come before
the structural ones. Row 9 and `--kv-cache-dtype fp8_e4m3` change numerics, so each needs the smoke
test and a long-context retrieval check, not only a throughput number.

## 8. What only a GPU run can settle

- Whether DCP works for this model's grouped-query KV at all, and whether it needs the GLM patch.
- Whether a prefix restored from the HiCache host tier resumes correctly, now that its state pool is
  known to exist, and whether `--hicache-size` is really applied per rank as the code reads.
- Whether DP attention runs for a dense hybrid model, and whether it helps.
- Whether FP8 KV is numerically acceptable without calibrated scales, and whether a kernel exists.
- Whether FlashInfer gated-delta-net is correct and faster than Triton on C550.
- Accept length at deeper draft settings, and the point where verification costs more than it saves.
- Whether NUMA pinning changes host-to-device transfer rates.
