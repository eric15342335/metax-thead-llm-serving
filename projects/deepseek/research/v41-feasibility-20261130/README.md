# DeepSeek V4.1 Flash: can we run it, where, and how much memory?

Research done on 30 November 2026 from this PC. No GPU was used. Every finding below has a
reproduction step that works offline once the listed repositories, images and files are on disk.

## Answers

| Question | Answer |
| --- | --- |
| Which GPU? | PPU-ZW810, 8 cards (safest) or 4 cards. Not the MetaX C550: no runtime can serve V4.1 there today. |
| Speculative decoding? | Yes. The checkpoint includes DSpark (3 draft layers, 7.9 GB). Upstream SGLang and upstream vLLM both support it for V4.1. Never tested on our hardware. |
| Which engine? | SGLang 0.5.21 or later, or vLLM 0.31.0 or later. Our PPU images are based on these (SGLang 0.5.21+1ccf267d76, vllm-sail 0.31.1), but both are private forks, so their V4.1 kernels are unconfirmed. |
| Can the Engram table go to CPU RAM? | Yes, in both engines (commands below). It is 202.8 GB. |
| 4 PPU cards? | Only with the Engram table in host RAM: about 75 GiB of weights per card, about 11 GiB left for the KV cache. |
| Memory per GPU | About 89% at memory fraction 0.90 in every PPU setup that fits. Table below. |
| Context across all requests | Estimated 1.8 to 2.4 million tokens on 4 PPUs, 7.8 to 10.7 million on 8 PPUs (Engram in host RAM). One request is capped at 1,048,576 tokens by the model. |

**Engram** is a large lookup table of 2- to 4-token sequences. Layers 1 and 14 add the looked-up
rows into the model's hidden state. Each token reads only 24 rows of 264 bytes per layer, so the
table can stay in CPU memory and the GPU reads the rows over PCIe.

## The checkpoint

`deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision `f04a978641fa9bfe6f448ec5da3b2e1c2520a6ad`.
We already have it in the tenant folder `$MODEL_STORE/deepseek-v4.1-flash-1017-f04a9786`.

| Part | Size | Where |
| --- | ---: | --- |
| Engram tables (FP8 + one E8M0 scale per 32 values) | 202.76 GB | shards 47 and 48 only |
| Routed experts (FP4, packed as int8, E8M0 scales) | 288.78 GB | shards 1 to 46 |
| MTP / DSpark draft layers | 7.93 GB | |
| Attention, shared expert, norms | 6.88 GB | |
| Embedding and output head | 2.65 GB | |
| Vision tower | 0.97 GB | |
| Engram projections | 0.32 GB | |
| **Total** | **510.29 GB (475.24 GiB)** | 48 shards |

Each Engram table has 384,006,168 (layer 1) or 384,016,682 (layer 14) rows of 256 FP8 values.
Exact byte counts: [checkpoint-sizes.json](checkpoint-sizes.json).

## Engine support (checked in source)

- **Upstream vLLM:** `DeepseekV41ForCausalLM` and `DSparkV41DraftModel` are registered. Engram
  storage is set with `--engram-config`; `cpu_offload` defaults to `true` for V4.1 (since
  v0.31.0). Off Blackwell, V4.1 attention uses the FlashMLA sparse path.
- **Upstream SGLang:** V4.1 config, model and Engram code are in v0.5.21 and later. In v0.5.21 and
  v0.5.22 the host table is switched on with `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` (layout via
  `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared|per_rank`). Current main replaces both variables
  with `--engram-config '{"placement": "cpu"}'`. Without transparent huge pages it logs "expect
  ~10x slower lookups". DSpark handles V4.1. FP4 experts run through MXFP4 Marlin kernels on
  GPUs older than Blackwell. The packed V4.1 KV layouts exist only on Blackwell (SM100/SM103) and
  AMD gfx950; elsewhere SGLang falls back to the V4 layout (584 bytes per entry).
- **Our PPU builds:** the SGLang 0.5.21+1ccf267d76 build prints `deepseek-v41` reasoning and tool
  parsers in its usage text. The vllm-sail 0.31.1.dev0+gdb9527a46 runtime accepted
  `--engram-config` when we served Qwen3.8. The PPU base image ships a DeepEP Engram fetch kernel
  (`deep_ep/include/deep_ep/impls/engram_fetch.cuh`). None of this proves the V4.1 kernels run on
  PPU. Still unknown: FP4 expert kernels (MXFP4 Marlin) and FP8 dense kernels on PPU.
- **MetaX C550:** vLLM-MetaX master (`02de88f4`, 29 November) has V4.1 code, including a host
  Engram table, but no KV-cache path that works on our chip: INT8 decode attention is a stub that
  raises an error, the packed layout accepts only FP8, and MetaX issues #357 and #354 report that
  FP8 is limited to another chip (xcore1600). It now pins MACA 3.10.1.3 and torch 2.13. The MetaX
  SGLang 0.5.19 image has no V4.1 code at all.

## Memory estimate

Output of `memory_estimate.py`. Weights are measured. The KV cache is an estimate (about ±30%):
the per-token size uses SGLang's V4-layout fallback, calibrated against the V4 0731 run on 4 PPUs
(16.63 GiB of KV held 2,035,712 tokens). We also assume 3 GiB per GPU of parts copied to every
GPU.

| Setup | Weights per GPU | KV per GPU | Context, all requests | GPU memory used |
| --- | ---: | ---: | ---: | ---: |
| 8× PPU, Engram on GPU | 62.4 GiB | 22.8 GiB | 3.8–5.3 M tokens | 89% |
| 8× PPU, Engram in host RAM | 38.8 GiB | 46.4 GiB | 7.8–10.7 M tokens | 89% |
| 4× PPU, Engram in host RAM | 74.6 GiB | 10.6 GiB | 1.8–2.4 M tokens | 89% |
| 4× PPU, Engram on GPU | 121.8 GiB | does not fit | | |
| 8× C550, Engram in host RAM | 38.8 GiB | 15.3 GiB | 2.6–3.5 M tokens | 86% (no software) |
| 8× C550, Engram on GPU | 62.4 GiB | does not fit | | |
| 4× C550, either | 74.6 GiB or more | does not fit | | |

**Host RAM.** The Engram table takes 188.8 GiB of host RAM. Our rule keeps a full RAM copy of the
checkpoint alive while serving (475.2 GiB), and the server processes add roughly 70 GB. That is
about 780 GB in total. One 4-PPU container had a 750 GB limit, so check `memory.max` of the
container's cgroup first. The 8× C550 container allowed 1,399 GiB.

## Before a first run

1. Get a PPU instance, 8 cards if possible, and check the cgroup memory limit.
2. RAM-stage the checkpoint with `lib/ram_stage.py` (no model-file verification).
3. Try vllm-sail first (`--engram-config '{"cpu_offload": true}'`, the default), then the PPU
   SGLang build with `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`.
4. Expect the FP4 expert kernels to be the first failure point. Stop and record it.
5. Smoke test, retrieval check, then DSpark.

## How to reproduce

Use a disposable folder outside the workspace, for example `$SCRATCH`. Run Python with `-I`.
Paths starting with `projects/` are in this workspace.

### 1. Checkpoint sizes and reference code

```bash
R=f04a978641fa9bfe6f448ec5da3b2e1c2520a6ad
U=https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/$R
mkdir -p $SCRATCH/ds41 && cd $SCRATCH/ds41
for p in README.md inference/README.md inference/engram.py inference/model.py \
         inference/config.json model.safetensors.index.json; do
  mkdir -p "$(dirname "$p")"; curl -sL -o "$p" "$U/$p"; done
python -I projects/deepseek/research/v41-feasibility-20261130/checkpoint_sizes.py \
  --headers $SCRATCH/ds41/hdr --repo deepseek-ai/DeepSeek-V4.1-Flash-1017 --revision $R
```

`checkpoint_sizes.py` downloads only the 48 shard headers (about 11 MB). Look at:
- `inference/model.py`, class `ParallelEngramEmbedding` (line 296): the table stays FP8 and is
  split by rows over the tensor-parallel ranks.
- `inference/config.json`: `engram_layer_ids [1, 14]`, `engram_num_embeddings`,
  `engram_head_dim 256`, `dspark_*` fields, `compress_ratios`, `kv_source_layers`.
- `model.safetensors.index.json`: shards 47 and 48 hold only `layers.{1,14}.engram.*`.

The config is also saved in
`projects/deepseek/research/c550-2026-10-26/research-20261026/DeepSeek-V4.1-Flash-1017/official-config.json`.

### 2. Upstream source

Clone full history (the release tags are needed) without checking out, because some paths fail
on Windows, and read files with `git show <commit or tag>:<path>`:

```bash
cd $SCRATCH
git clone --no-checkout https://github.com/vllm-project/vllm        # read at 631b64c5
git clone --no-checkout https://github.com/sgl-project/sglang       # read at f69e7239
git clone --no-checkout https://github.com/MetaX-MACA/vLLM-metax    # read at 02de88f4
```

| What | Command |
| --- | --- |
| vLLM Engram options, `cpu_offload: bool = True` (line 46) | `git -C vllm show 631b64c5:vllm/config/engram.py` |
| Same default already in v0.31.0 | `git -C vllm show v0.31.0:vllm/config/engram.py` |
| V4.1 models in v0.31.0 | `git -C vllm ls-tree --name-only v0.31.0 vllm/models/deepseek_v41/` |
| vLLM V4.1 and DSpark registration (lines 379, 707) | `git -C vllm show 631b64c5:vllm/model_executor/models/registry.py` |
| vLLM attention choice off Blackwell | `git -C vllm show v0.31.0:vllm/models/deepseek_v41/nvidia/model.py`, `_select_dsv4_attn_cls` (line 190) |
| SGLang V4.1 code by release | `git -C sglang ls-tree --name-only v0.5.21 python/sglang/srt/configs/ python/sglang/srt/layers/` (has `deepseek_v41.py`, `engram.py`; v0.5.19 has neither) |
| SGLang host table in v0.5.21 | `git -C sglang show v0.5.21:python/sglang/srt/layers/engram.py`, `_HostTable` (line 547), `EngramEmbedding` (line 667, env check line 685) |
| SGLang main `--engram-config` | `git -C sglang show f69e7239:python/sglang/srt/arg_groups/engram_config.py` (`placement`, line 43); old variables mapped in `python/sglang/srt/environ.py` line 2912 |
| KV layout fallback and 584 bytes | `git -C sglang show f69e7239:python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`, `select_dsv4_kv_layout` (line 214), assertion line 332 |
| DSpark for V4.1 | `git -C sglang show f69e7239:python/sglang/srt/models/deepseek_v4_dspark.py`, line 798 |
| MXFP4 Marlin experts | `git -C sglang show f69e7239:python/sglang/srt/layers/moe/fused_moe_triton/fused_marlin_moe.py`, line 224 |
| MetaX INT8 decode stub | `git -C vLLM-metax show 02de88f4:vllm_metax/models/deepseek_v41/metax/ops/kv_cache_int8.py`, line 497 |
| MetaX FP8-only packed layout | `git -C vLLM-metax show 02de88f4:vllm_metax/models/deepseek_v41/attention.py`, line 277 |
| MetaX host Engram table | `git -C vLLM-metax show 02de88f4:vllm_metax/models/deepseek_v41/metax/ops/engram_host_table.py` |
| MetaX MACA pin | `git -C vLLM-metax show 02de88f4:requirements/maca_private.txt`, line 9 |

The MetaX issues are readable with `gh issue view 357 -R MetaX-MACA/vLLM-metax` (also 350, 351, 353, 354, 359).

### 3. Local images

The image tars are git-ignored files in `projects/metax-runtime/`. Copy their engine sources out
and search them:

```bash
D=projects/deepseek/research/v41-feasibility-20261130
for t in inference-xpu-pytorch-opt_v0.5.21_1ccf267d76_20261116_175604 \
         sglang_0.5.19-maca.ai3.10.1.13-torch2.10-py312-ubuntu22.04-amd64 \
         vllm-metax-plugin-03950d1-vllm-5df63a7; do
  python -I $D/image_sources.py projects/metax-runtime/$t.tar $SCRATCH/img/$t; done
grep -rli "engram\|DeepseekV41" $SCRATCH/img/sglang_0.5.19*/ --include=*.py   # no V4.1 code
```

The PPU tar is a base image: it has no SGLang package, but it has DeepEP's
`engram_fetch.cuh` and `comm_tools/deepep_test/elastic/test_engram.py`.

### 4. Our own logs

- PPU SGLang 0.5.21 usage text with `deepseek-v41` parsers:
  `projects/glm/evidence/20261127-glm53-ppu-sglang-tp4/logs/sglang-attempt1-ambiguous-flag.log`, line 483.
- vllm-sail version and `--engram-config` use: `projects/qwen38/README.md`, `projects/qwen38/server/serve.sh` line 23.
- Calibration (weights 69.06 GiB, `Memory pool end` 9.26 GiB, `max_total_num_tokens=2035712`):
  `projects/deepseek/results/20261115-0731-ppu/baseline-server-complete.log` (git-ignored raw log).
- C550 free memory before weights (60.71 GiB):
  `projects/glm/evidence/20261127-glm53-c550-sglang-spec/attempt1-oom/logs/sglang-spec.log`.
- 750 GB container limit on a 4-PPU instance: `projects/qwen38/results/probe-20261119-185153/README.md`.

Then run `python -I projects/deepseek/research/v41-feasibility-20261130/memory_estimate.py`.
