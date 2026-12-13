# MetaX Container Tarball Audit & KMD 3.8.30 Gate

Read-only audit (27 November 2026) of the two downloaded official MetaX container tarballs for our 8× MetaX C550 cluster (64 GiB HBM/card, full-mesh MetaXLink, locked host driver **KMD `3.8.30`**, no local container runtime on GPU hosts).

Provenance tags: `[EXECUTED]` = real GPU run log; `[INSPECTED]` = read directly from local files/tarball layers; `[EXTERNAL-SOURCE]` = primary-source MetaX/upstream GitHub or release-note finding; `[UNTESTED]` = not yet run on C550 hardware.

## 1. Downloaded Tarball Manifests (`[INSPECTED]`)

| Field / Package | `sglang_0.5.19-maca.ai3.10.1.13-torch2.10-py312-ubuntu24.04-amd64.tar` | `vllm-metax_0.30.0-maca.ai3.9.0.1010-torch2.10-py312-ubuntu24.04-amd64.tar` |
| --- | --- | --- |
| Archive size | 14,631,122,944 B (13.63 GiB), 27 layers | 14,455,207,424 B (13.46 GiB), 26 layers |
| Created | `2026-11-17T19:55:59+08:00` | `2026-11-21T16:58:04+08:00` |
| RepoTag | `cr.metax-tech.com/public-ai-release/maca/sglang:0.5.19-maca.ai3.10.1.13-torch2.10-py312-ubuntu24.04-amd64` | `cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.30.0-maca.ai3.9.0.1010-torch2.10-py312-ubuntu24.04-amd64` |
| Driver / SDK labels | `com.metax.driver.version=3.100.0+30`, `com.metax.sdk.version=3.10.1.11`, Ubuntu 24.04 | `com.metax.driver.version=3.9.0.14`, `com.metax.sdk.version=3.9.0.31`, Ubuntu 24.04 |
| `/opt/maca-*/Version.txt` | `3.10.1.11` | `3.9.0.31` |
| Engine | `sglang 0.5.19+512ddff883.maca3.10.1.13` (`release/v0.5.19`) | `vllm 0.30.0` + `vllm_metax 0.30.0+gfa7ea7.d20261121.maca3.9.0.1010.torch2.10.0` |
| `torch` / `mcoplib` | `2.10.0+metax3.10.1.3` / `0.4.13+g7419a0a.maca3.9.0.31.torch2.10` | `2.10.0+metax3.9.0.8` / `0.4.15+g71cf364.maca3.9.0.31.torch2.10` |
| `flash_mla` / `tilelang` / `deep_gemm` | `1.0.1+metax3.10.1.3torch2.10` / `0.1.13+maca` / `0.5.0+maca3.10.1.1torch2.10` | `1.0.1+metax3.9.0.8torch2.10` / `0.1.12+maca` / `0.4.0+maca3.9.2.3` |
| `transformers` / `compressed-tensors` | `5.16.1` / `0.15.0.1` | `5.23.0` / `0.17.0` |
| Verdict | **Only tarball covering all 3 target workloads in software** (DSpark, GLM-5.3 NextN/MTP, MiniMax-H3 diffusion). `[UNTESTED]` on KMD `3.8.30`. | **Do not upload unmodified** for DSpark (missing PR #344 & Issue #350), GLM-5.3 MTP (commented out), or MiniMax-H3 (no `vllm_omni`). `[UNTESTED]` on KMD `3.8.30`. |

## 2. KMD `3.8.30` Gate & Upload Fallback Hierarchy (`[EXTERNAL-SOURCE]` + `[INSPECTED]`)

MetaX release notes certify matched minor driver/SDK tuples only (`3.8.x` ↔ `3.8.x`, `3.9.0.14` ↔ `3.9.0.29`, `3.10.33` ↔ `3.9.1.6`), with no forward-compatibility guarantee for `3.9.x` or `3.10.x` UMD on host KMD `3.8.30` (`[EXTERNAL-SOURCE]`, `upgrade-runbook.md:L44`). No `3.9.x` or `3.10.x` UMD has been GPU-tested on KMD `3.8.30` (`[UNTESTED]`).

Ordered decision tree (minimizing ~13.5 GiB platform-panel uploads):

1. **Step 1 — Upload `sglang_0.5.19-maca.ai3.10.1.13-...tar` first** and run a 5-minute KMD `3.8.30` smoke gate (`mx-smi`, `torch.cuda.is_available()`, BF16 matmul, 8-rank MCCL all-reduce). If PASS, run all three workloads (DeepSeek-V4 DSpark, GLM-5.3 NextN/MTP + non-spec, MiniMax-H3 `FL2VA`) on that single instance.
2. **Step 2 — If `3.10.1` fails KMD init on `3.8.30`:** skip unmodified `vllm-metax_0.30.0` and test our already-built `vllm-metax-plugin-03950d1-vllm-5df63a7.tar` (MACA `3.9.1.6`, PR #344 already applied) with **`VLLM_ENABLE_MOE_ALIGN_BLOCK_SIZE_TRITON=1`** to bypass the `_moe_C::moe_align_block_size()` 8-vs-7 argument mismatch (`vLLM 0.32.0` passes `return_scatter_idx` / `scatter_idx`, whereas `mcoplib 0.4.14`/`0.4.15` exports 7 args). If uploading `vllm-metax_0.30.0` instead, patch PR #344 and Issue #350 first.
3. **Step 3 — If both `3.10.1` and `3.9.x` fail KMD init on `3.8.30`:** use the `3.8.x`-branch official SGLang image `cr.metax-tech.com/public-ai-release/maca/sglang:0.5.14-maca.ai3.8.2.122-torch2.10-py310-ubuntu22.04-amd64` with **only** `SGLANG_DSPARK_KERNEL_EXPAND_PREFILL=torch` and `SGLANG_DSPARK_KERNEL_COMMIT_KV_PROJ=torch` (`--mem-fraction-static 0.87`; do **not** fall back all 22 `SGLANG_DSPARK_KERNEL_*` ops to `torch`, which drops throughput ~4×), or hold on our validated `vLLM 0.28.0` no-spec baseline until KMD is upgraded.

## 3. Per-Workload Source Findings

### DeepSeek-V4-Flash-0731-W8A8 DSpark & V4.1-Flash (`[INSPECTED]` + `[EXTERNAL-SOURCE]`)
- **`vLLM 0.28.0` V1 `mask_hidden` root cause:** Upstream vLLM requires the V2 model runner for `method="dspark"`. Because `vllm_metax/platform.py:1035` in `0.28.0` forces `VLLM_USE_V2_MODEL_RUNNER=False`, vLLM falls back to V1 `EagleProposer` (which expects P-EAGLE's `mask_hidden`). No V1 fix exists.
- **`sglang_0.5.19` (`512ddff883`):** DSpark ready in source: `deepseek_v4_dspark.py:L745` uses `mtp.{stage_id}` prefixes (matches checkpoint ignore-lists), `L115-L116` sets `wo_a_fp8=False` / `wo_a_keeps_quant_config=False`, `environ.py:L541` defaults `SGLANG_DSPARK_KERNEL_SOFTMAX_TEMP="triton"`, graph-folded proposal/sampling enabled by default (`environ.py:L530-L531`), native BF16 KV + `SGLANG_DSV4_INDEX_CACHE_TYPE="int8"` + `MX_DSV4_PAGED_MQA_LOGITS_BACKEND="maca_c"`.
- **`vllm-metax_0.30.0` (`fa7ea7`):** Fixes BF16 KV assertion (`attention.py:L157`) and removes `VLLM_USE_V2_MODEL_RUNNER=False`, **but lacks 2 acceptance-killing fixes**:
  - **PR #344 (Issue #342) missing** in `vllm_metax/models/deepseek_v4/metax/dspark.py:L392-L550`: ignore-listed `mtp.*` `main_proj`/`wo_a` load into INT8 modules with uninitialized scales (~0–0.6% acceptance).
  - **Issue #350 missing** in `vllm_metax/v1/attention/backends/mla/sparse_swa.py:L792-L828`: `update_draft_decode_metadata()` lacks `metadata.is_valid_token.copy_(metadata.slot_mapping >= 0)` before `_COMPUTE_SWA_INDICES_AND_LENS_KERNEL` (drops acceptance from ~52.5% to ~0.43% under FULL draft CUDA graphs).
  - Also verify `torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert` exists in `mcoplib 0.4.15` (PR #360's Triton fallback landed on `master` Nov 18 for V4.1).
- **DeepSeek-V4.1-Flash on C550 (`xcore1002`):** Broken stock in `vLLM-metax` (`[EXTERNAL-SOURCE]`): `flash_mla` gates FP8 KV to `xcore1600`, INT8 decode is stubbed, BF16 is rejected, and non-contiguous KV pool stride silently zeroes gathers via Xnack/ATU (Issue #357); plus Issue #351 (`online_rotation` KeyError) and Issue #353 (2-token chunk NaNs).

### GLM-5.3-Flash Speculative Decoding (`[INSPECTED]` + `[EXTERNAL-SOURCE]`)
- **`sglang_0.5.19` (`512ddff883`):** Bundles `glm5_next.py`, `glm5_next_nextn.py` (`Glm5NextForConditionalGenerationNextN`, preserving `layers.45` ignore entries), and MetaX flags (`MX_ENABLE_KDA_PROJECTION_FUSION`, `MX_ENABLE_FUSE_RMSNORM_QUANT`, `MX_ENABLE_MOE_INT8_QUANT_ONCE`, `MX_ENABLE_MCOPLIB_TILELANG_DSA`, all default `False`).
  - Keep `MX_ENABLE_KDA_PROJECTION_FUSION=0` for initial baselines (`environ.py:L729` warns of decode traps in PD mode).
  - PPU's `max_context_len <= 262208` crash (`kpool_bf16_logits_compat.py`) was PPU SM80-specific, **but** `eagle_draft_cuda_graph_runner.py:L644` still copies `buffers.hidden_states[:raw_bs].copy_(...)` — explicitly test **both C1 and C8** under NextN/EAGLE on C550 to verify the PPU 24-vs-8 shape crash does not recur.
- **`vllm-metax_0.30.0` (`fa7ea7`):** Contains `vllm_metax/models/glm5next/` (`MacaGlm5NextForCausalLM`/`ConditionalGeneration`), but `# from .mtp import Glm5NextMTP` is commented out (`__init__.py:L2,L7`).

### MiniMax-H3 (`FL2VA`) Video+Audio Generation (`[INSPECTED]` + `[EXTERNAL-SOURCE]`)
- **`sglang_0.5.19` (`512ddff883`):** Only bundled candidate (66 `minimax_h3` files under `sglang/multimodal_gen/`, including `_qkv_scale_block_rows`, `_fsdp_mixed_dtype_params = True`, and `LayerwiseOffloadableModuleMixin`).
  - Watch for upstream silent corruption under `--use-fsdp-inference` on BF16 `FL2VA` (`sglang #34227`): validate every output with `ffmpeg -v error -xerror -map 0:v:0 -map 0:a:0 -f null -` plus frame/audio inspection, and fall back to `--dit-layerwise-offload` if artifacts appear.
- **`vllm-metax_0.30.0` (`fa7ea7`):** Zero `vllm_omni` / MiniMax-H3 diffusion files (requires separate `MetaX-MACA/vllm-omni-metax`).

## 4. Controlled Multi-Model Benchmark Standard (Non-Speculative)

Never compare cross-hardware or cross-KV-dtype numbers (e.g., PPU SGLang FP8 KV vs. C550 vLLM BF16 KV). Lock one matched 8× C550 matrix across `vLLM 0.28.0`, `vllm-metax 0.30.0`, and `sglang 0.5.19`:

- **Fixed controls:** `TP8`, `kv_cache_dtype=bfloat16`, `max_model_len=131072`, `max_num_seqs=256`, `max_num_batched_tokens=4096`, `reasoning_effort=low`, `temp=0.0` (determinism) + `temp=1.0, seed=42` (sweep), loopback `lib/serving_sweep.py`, 1 warmup wave before timing, zero prefix-cache reuse.
- **Workloads:** (a) Short ~30-token prompts, `max_output_tokens=512`, `C ∈ {1, 8, 32, 128, 256}`; (b) graded RFC 9293 retrieval (`4K`, `32K`, `120K`), `C ∈ {1, 4}`, exact 3-record JSON check.
