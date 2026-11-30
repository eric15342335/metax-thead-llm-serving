# Can the MetaX SGLang 0.5.19 image run Qwen3.8-Flash-Next and MiniMax-H3? (code only, no GPU)

This is an offline inspection of
`sglang_0.5.19-maca.ai3.10.1.13-torch2.10-py312-ubuntu22.04-amd64.tar`. No code was run or
imported, and no server was touched. Layers were listed with `tar`, and the Python source was
extracted as text into a scratch folder outside this repository.

Claims marked `[INSPECTED]` were read directly from the image. Claims marked
`[EXTERNAL-SOURCE]` come from linked public primary sources. Line numbers refer to paths under
`/opt/conda/lib/python3.12/site-packages/` inside the image.

The model has since been run. Claims marked `[MEASURED]` were read off a running server on
1 December 2026 and are collected in "Measured on hardware". That section supersedes the
inspection where the two disagree; the rest stands as first written.

---

## Verdicts first

Qwen3.8-Flash-Next W8A8: no. SGLang has no code for this model. Neither a `Qwen4Exp` class nor
`qwen_sparse_attention` appears anywhere in the SGLang package, so the launcher falls through
to SGLang's generic "Transformers backend". That backend assigns every layer a standard
full-attention KV cache, whereas the model's 36 linear-attention layers require a recurrent
state, so the fallback cannot produce correct output. The W8A8 checkpoint creates a second,
independent blocker: SGLang accepts only a fixed list of quantization names and rejects
anything else outright.

MiniMax-H3 FL2VA: partly, and better than expected. The complete MiniMax-H3 pipeline is in the
image (DiT, both VAEs, the Qwen3-VL text encoder, scheduler, request validation, and audio
muxing). The image also includes the fix for the silent-corruption bug reported upstream as
issue #34227, a working `ffmpeg` binary, and MetaX-built kernels that do not depend on NVIDIA
hardware. Memory looked like the open problem: the DiT's 61.73 GB of BF16 weights do not fit on
a 64 GiB C550 card, which leaves sharding them across cards with `--use-fsdp-inference` or
streaming them per layer. It has since run on 4 cards with neither.
`--minimax-h3-adaln-online` keeps the AdaLN projections off the card and brings the resident
DiT to 39.17 GB, so the FSDP loader is never entered and the #34227 bug cannot fire. See
"Measured on hardware" below, which supersedes the memory arithmetic in Part 2.

---

## Measured on hardware

Added 1 December 2026, after MiniMax-H3 FL2VA ran on a 4 x C550 64 GiB instance. Every claim
here was read off the running server. Part 2's memory arithmetic uses the DiT size the code
states; the code never mentions the flag that shrinks it, and that gap is what put the
arithmetic wrong.

Reproduce all of it with `MODEL=minimax-h3-fl2va ./dsctl.sh start` and then
`./dsctl.sh test` from `projects/deepseek/server/`; the profile in
`projects/deepseek/server/models/minimax-h3-fl2va.env` holds the flags and the measurements.

### The DiT fits on one card without FSDP

`--minimax-h3-adaln-online true --minimax-h3-adaln-plan-width 3` rebuilds the AdaLN projections
per request instead of keeping them resident, which leaves 24.2 GiB of weights off the card and
brings the resident DiT from 61.73 GB to 39.17 GB `[MEASURED]`. A 64 GiB card holds that
with room for activations, so the run uses `--use-fsdp-inference false` and the DiT is
replicated per rank. Ulysses shards the sequence, not the weights, so extra cards buy
activation room only.

The #34227 FSDP corruption bug therefore cannot affect this deployment, and its fix in this
image stays unexercised, because the FSDP loader is never entered.

### Why the first 4-card runs failed: the startup warmup

The cause is the startup warmup, which always requests its own 1344x768x124f shape regardless
of what you ask for later `[MEASURED]`. That shape does not fit. The failed allocation is
non-fatal to startup but leaves the GPU context broken, so the first real request dies
somewhere unrelated: in the decode-stage audio broadcast on one run, in text encoding on the
next. `--warmup-mode off` is required. A single card had always worked because its warmup shape
passed.

MetaX collectives were the wrong lead. This image's collective library is
`/opt/maca-3.10.1/lib/libmccl.so`, which reads `MCCL_*` environment variables and silently
ignores every `NCCL_*` override `[MEASURED]`. A 4-rank all_to_all_single,
broadcast_object_list and broadcast repro passes on all four cards, so the collective paths
work.

### Timings and peak memory

4.5 s 16:9 clips with audio, 50 steps `[MEASURED]`:

| Config | Wall clock | Peak per card |
|---|---|---|
| 4 cards, short edge 512, DiT resident | 98.3 s | 52.5 GiB |
| 4 cards, short edge 768, DiT resident | 204.2 s | 52.9 GiB |
| 4 cards, short edge 512, DiT offloaded | 131.9 s | 54.2 GiB |
| 1 card, short edge 512, DiT offloaded | 239.5 s | 62.25 GiB |

`--dit-cpu-offload true` costs about 34 s (26 %) and is only needed on one card, where the
text encoder and the resident DiT cannot be co-resident.

### Request shape and the limits the pipeline enforces

A request needs `task`, `conditions` and `target`; a bare prompt is rejected `[MEASURED]`.
24 fps and 32 kHz stereo are fixed. `duration_seconds` runs 4.0 to 15.0. `short_edge` resolves
against a pixel budget of 768*1344, so 768 is the ceiling at 16:9. Guidance, negative prompts,
frame interpolation, upscaling and TeaCache all raise `ValueError`; `num_inference_steps`,
`flow_shift` and `audio_flow_shift` are the knobs that work.

SGLang resolves both the pipeline and its config from the model path's basename, and neither
`--model-id` nor `--pipeline-class-name` overrides that `[MEASURED]`. A RAM stage named
`model-ram-*` therefore loads the generic pipeline instead of H3's, so it has to be served
through a symlink called `MiniMax-H3`.

### Output validation

#34227 exited cleanly while producing dark frames and noise audio, so a clean exit proves
nothing. `./dsctl.sh test` checks the darkest frame's luma, the audio peak and the audio
zero-crossing rate, and fails on any of them. Verified output sits at luma 105 or above,
peak -16.8 dB, and zero-crossing rate 0.047; white noise sits near 0.5 `[MEASURED]`.
Limited-range black is luma 16, not 0, so a threshold of 16 passes a fully black clip.

---

## Part 1: Qwen3.8-Flash-Next W8A8

### Is the model class registered? No.

SGLang builds its model table by importing every module under `sglang/srt/models/` and reading
each module's `EntryClass`, using the class's own name as the table key
(`sglang/srt/models/registry.py:118-125`) `[INSPECTED]`.

Searching all 3,645 Python files in the extracted SGLang tree for `Qwen4Exp`,
`qwen_sparse_attention`, `Qwen4`, and `FlexSmooth` returns nothing `[INSPECTED]`. The Qwen
family files present are `qwen.py`, `qwen2*.py`, `qwen3.py`, `qwen3_5.py`, `qwen3_5_text.py`,
`qwen3_5_mtp.py`, `qwen3_next.py`, `qwen3_vl*.py`, `qwen3_omni_moe.py`, and a few heads. The
newest registered Qwen classes are `Qwen3_5ForConditionalGeneration` and
`Qwen3_5MoeForConditionalGeneration` (`sglang/srt/models/qwen3_5.py:2948`) `[INSPECTED]`. Under
`sglang/srt/configs/`, `qwen3_5.py` and `qwen3_next.py` are present, while `qwen4_exp` is
absent `[INSPECTED]`.

### What happens instead, and why it is still wrong

SGLang does not refuse an unknown architecture. `_normalize_archs` appends
`TransformersForCausalLM` as a last resort (`sglang/srt/models/registry.py:66-83`)
`[INSPECTED]`, handing the model to SGLang's generic wrapper around a Hugging Face
implementation (`sglang/srt/models/transformers.py`).

That wrapper looks plausible at first because the image's `transformers` package includes the
model. The top image layer installs `transformers 5.16.1`, which contains
`transformers/models/qwen4_exp/` with `configuration_qwen4_exp.py`, `modeling_qwen4_exp.py`,
and `modular_qwen4_exp.py` `[INSPECTED]`. That code matches the checkpoint's reported layer
layout:

- `configuration_qwen4_exp.py:174-192` fills `layer_types` with `"linear_attention"` except on
  every fourth layer, which is `"qwen_sparse_attention"`, and rejects any other layer type. At
  48 layers with the default interval of 4, that produces 36 linear layers and 12 sparse layers
  `[INSPECTED]`.
- `modeling_qwen4_exp.py` defines `Qwen4ExpTextGatedDeltaNet` (the linear-attention layer) at
  `:403`, `Qwen4ExpTextQSAIndexer` (the sparse-attention indexer) at `:611`, and
  `Qwen4ExpForConditionalGeneration` at `:2341` `[INSPECTED]`.

The wrapper breaks on attention. `TransformersBase._create_attention_instances` loops over
every layer index and creates one `RadixAttention` (normal paged-KV attention) per layer. The
only per-layer variation it recognizes is `"sliding_attention"`
(`sglang/srt/models/transformers.py:933-954`) `[INSPECTED]`, with no branch for
`"linear_attention"` or `"qwen_sparse_attention"`. As a result, 36 of the 48 layers receive a
KV cache they do not use, while the gated-delta-net recurrent state those layers need is never
allocated or carried between decode steps. Hugging Face's class marks itself
`_is_stateful = True` (`modeling_qwen4_exp.py:1258`) `[INSPECTED]`, meaning it expects a cache
object that SGLang's wrapper does not provide. This breaks output correctness (it does not
merely slow inference down), and no flag can switch it off.

Two smaller details affect the same path. The Hugging Face class sets
`_supports_flash_attn = False` with the comment that "flash-mla kernels need a bit more work",
along with `_supports_flex_attn = False` (`modeling_qwen4_exp.py:1254-1260`) `[INSPECTED]`. It
also omits `_supports_attention_backend`, which SGLang defaults to `True`
(`sglang/srt/models/transformers.py:610-614`) `[INSPECTED]`. Because of that default, the
wrapper will not stop with a clear error; it will start up and produce wrong tokens.

### MACA backend or CUDA-only kernels?

The kernel stack is in place, even though missing native kernels usually kill a port. The
image's `sgl_kernel` is a MetaX build: `sgl_kernel/__init__.py:25-28` imports `mcoplib._C`, and
`sgl_kernel/flash_attn.py:7-12` comments out the upstream `from sgl_kernel import flash_ops`
import `[INSPECTED]`. No `sgl_kernel/*.so` exists; native ops come from
`mcoplib/sgl_kernel.cpython-312-x86_64-linux-gnu.so` `[INSPECTED]`. The image also ships
MetaX-tagged `flash_attn 2.6.3+metax3.10.1.3torch2.10`,
`flash_attn_3 3.0.0+metax3.10.1.3torch2.10`, `flash_mla 1.0.1+metax3.10.1.3torch2.10`,
`tilelang 0.1.13+maca`, `deep_gemm 0.5.0+maca3.10.1.1torch2.10`, and
`torch 2.10.0+metax3.10.1.3` `[INSPECTED]`. SGLang detects the platform via `is_maca()`,
defined as `"metax" in torch.__version__` (`sglang/srt/utils/common.py:181-182`) `[INSPECTED]`,
which evaluates to true in this image.

The primitives a Qwen4Exp port needs already exist on this platform:
`sglang/srt/layers/radix_linear_attention.py` for linear-attention KV handling,
`sglang/srt/layers/attention/mamba/`, the Triton gated-delta-net kernels under
`sglang/kernels/ops/attention/fla/` and `triton_gdn_fused_proj.py`, the hybrid pools
(`HybridReqToTokenPool` in `sglang/srt/mem_cache/memory_pool.py`), and an n-gram/PLE embedding
layer (`sglang/srt/layers/n_gram_embedding.py`) `[INSPECTED]`. `qwen3_next.py` already wires
all of these together for a hybrid Qwen model `[INSPECTED]`. The kernel stack is ready; the
missing piece is a model file and a config class.

### Can the quantization loader read this W8A8 export? No.

SGLang's quantization table is a closed list of names
(`sglang/srt/layers/quantization/__init__.py:80-106`), and an unrecognised name raises
`Invalid quantization method` (`:163-168`) `[INSPECTED]`. Config validation fails earlier with
the same check: `Unknown quantization method: ... Must be one of [...]`
(`sglang/srt/configs/model_config.py:1739-1743`) `[INSPECTED]`. A FlexSmoothQuant-named
`quant_method` therefore stops launch before any weights are read. Neither FlexSmoothQuant code
nor a `smoothquant` handler exists anywhere in `sglang/srt` `[INSPECTED]`.

If the export instead declares a `compression_config` in compressed-tensors style (as the
existing project notes for this checkpoint describe), SGLang accepts `w8a8_int8` as compatible
with `compressed-tensors` (`sglang/srt/configs/model_config.py:1646`) `[INSPECTED]`. At that
point, the shapes become the problem:

- Per-linear scales are created as FP32 per output channel and named `weight_scale`
  (`sglang/srt/layers/quantization/w8a8_int8.py:234-239`) `[INSPECTED]`.
- Fused MoE scales are FP32 and named `w13_weight_scale` / `w2_weight_scale` (`:338-349`)
  `[INSPECTED]`.

Copying BF16 scale values into an FP32 parameter is harmless because FP32 represents every BF16
value exactly, so dtype is not what blocks loading. The blocker is the key names: the MetaX
export stores separate per-expert scale keys, while SGLang expects the two fused `w13`/`w2`
tensors. Nothing in the image maps one layout to the other for this model, because that mapping
would normally live in the missing model file's weight loader.

Even after a port, one more issue remains: the per-linear fast path calls `cutlass_scaled_mm`
(`sglang/srt/layers/quantization/w8a8_int8.py:282`) `[INSPECTED]`. Existing project notes for
this same MetaX W8A8 export record that on another vendor's runtime, INT8 vision linear layers
with bias fell through to a `cutlass_scaled_mm` stub that raises `NotImplementedError`. Whether
MetaX's `mcoplib` implements `cutlass_scaled_mm` for INT8 on C550 cannot be read from a `.so`
file as text; only a GPU run can settle that.

### No local checkpoint config

A workspace-wide search for `config.json` found no copy for either the W8A8 export or the Orca
BF16 checkpoint `[INSPECTED]`. Without that file, the exact `quant_method` string, hidden size,
and parameter count cannot be verified offline. The checks above describe what the runtime
accepts, while the contents of that checkpoint file remain unread.

### Would BF16 fit in 8 x 64 GiB?

That is unknown offline, and one detail gives reason to doubt it. The Hugging Face
implementation in this image includes this comment on the PLE n-gram embedding:

> `# This embedding is so big (~95 GiB) that on most hardware setups, we must completely skip it from the device_map`

(`transformers/models/qwen4_exp/modeling_qwen4_exp.py:1261`), and lists
`ple.ple_embedding.ngram_embedding.weight` in `_no_placement_params` (`:1264`) `[INSPECTED]`.
If this checkpoint's PLE embedding is anywhere near that size, that single tensor consumes
roughly a fifth of the 512 GiB of aggregate card memory on top of a 131-shard BF16 body.
SGLang has an n-gram embedding layer, but no documented control over where that tensor lives.
The other runtime does expose a switch for exactly that choice (`--engram-config` keeps the
n-gram embedding on the device, so it can sit elsewhere), and SGLang has no equivalent in
either direction `[INSPECTED]`.

Settling this requires only the checkpoint files and no GPU: check `config.json` (hidden size,
layer count, `ple_layer_ids`, and n-gram vocab sizes) along with
`model.safetensors.index.json` (total bytes). That takes five minutes on whichever machine
holds the checkpoint and replaces "unknown" with an exact figure.

### Launch command I would try

I would not pay for an instance to test this. No launch command will make this model serve
correctly on this image, and the generic fallback is worse than a clean failure because it
starts up and returns plausible-looking wrong text. To check the reading above for yourself,
list the architectures SGLang registers. That needs no GPU, and neither does the quantization
refusal above, which happens during config validation before any device is touched.

```
python -c "from sglang.srt.models.registry import ModelRegistry; \
print([a for a in sorted(ModelRegistry.get_supported_archs()) if 'wen' in a])"
```

If you want to attempt a port, you would need to add `sglang/srt/models/qwen4_exp.py` and
`sglang/srt/configs/qwen4_exp.py`. That model file would reuse `RadixLinearAttention` and the
FLA gated-delta-net kernels for the 36 linear layers, add a sparse indexer for the 12
`qwen_sparse_attention` layers (the closest existing primitive is the DeepSeek sparse-attention
backend in `sglang/srt/layers/attention/dsa_backend.py`), wire up the n-gram embedding layer
for PLE, and provide a weight loader that folds per-expert scale keys into `w13_weight_scale` /
`w2_weight_scale`. SGLang supports out-of-tree model packages through
`SGLANG_EXTERNAL_MODEL_PACKAGE` (`sglang/srt/models/registry.py:139-141`) `[INSPECTED]`, so you
can build this without editing the image.

### What only a GPU run can prove

- Whether `mcoplib` on C550 implements `cutlass_scaled_mm` for per-channel/per-token INT8 at
  all, including linear layers with bias.
- Whether the MetaX Triton gated-delta-net and FLA kernels are numerically correct and fast
  enough on C550 (compiling in Triton does not guarantee correctness).
- Whether the W8A8 MoE path (`W8A8Int8MoEMethod`) hits a MACA kernel instead of a stub.
- Any of the memory questions above, once a port exists.
- Whether `qwen_sparse_attention` can be served at all without MetaX's own kernels; MetaX's
  vLLM plugin `7031727` handles this layer type but requires MACA 3.9, while this image runs
  MACA 3.10.1.

---

## Part 2: MiniMax-H3 FL2VA

### Entry point and CLI

The diffusion stack lives in `sglang/multimodal_gen/`, with a CLI exposing `generate` and
`serve` subcommands (`sglang/multimodal_gen/runtime/entrypoints/cli/generate.py:242-245`,
`.../serve.py:65-66`) `[INSPECTED]`. MiniMax-H3 is registered under two model ids,
`"minimaxai/minimax-h3"` and `"minimax/minimax-h3"`, both mapping to `MiniMaxH3Pipeline`
(`sglang/multimodal_gen/registry.py:335-336`) `[INSPECTED]`.

`--model-variant` selects the weight partition and accepts `fl2va` or `ref2va`
(`.../runtime/loader/component_loaders/transformer_loader.py:404-406`) `[INSPECTED]`. Supported
request tasks are `t2va`, `fl2va`, and `ref2va`
(`.../pipelines_core/stages/model_specific_stages/minimax_h3/request_validation.py:28-30`)
`[INSPECTED]`. `fl2va` stands for first/last-frame-to-video-with-audio, and its validation path
requires keyframe material (`.../minimax_h3/canvas.py:115-117`) `[INSPECTED]`. Pure
text-to-video-with-audio uses the `t2va` task, which the `fl2va` weight partition also covers
(the needed AdaLN plan width is 2 for `t2va` and 3 for `fl2va`,
`.../runtime/models/dits/minimax_h3.py:1342`) `[INSPECTED]`.

Default request settings are 896x512, 50 steps, 24 fps, 5.0 seconds, no CFG (the released
checkpoint is CFG-distilled, so `should_use_guidance = False`), and 32 kHz stereo audio
(`.../configs/sample/minimax_h3.py:39-56,152`;
`.../configs/pipeline_configs/minimax_h3.py:60-77`) `[INSPECTED]`.

### Attention, Conv3D and VAE: MACA or CUDA-only?

The diffusion stack has no `maca.py` platform module; `.../runtime/platforms/` holds `cuda.py`,
`rocm.py`, `xpu.py`, `npu.py`, `musa.py`, `mps.py`, and `cpu.py` `[INSPECTED]`. On MetaX, torch
exposes itself as CUDA through `cu-bridge` (the image sets
`CUDA_PATH=/opt/maca/tools/cu-bridge` and symlinks `nvcc` to `cucc`) `[INSPECTED]`, so
`CudaPlatform` gets selected. MetaX intends this setup, and the diffusion code includes
explicit MetaX accommodations: `.../runtime/distributed/parallel_state.py:229-231` disables
SGLang's custom all-reduce with the comment "CUDA-compatible runtimes such as MetaX do not ship
SGLang's custom all-reduce extension" `[INSPECTED]`.

For attention, the default backend is FlashAttention, with a fallback to Torch SDPA when the
FlashAttention import fails or the head size is unsupported
(`.../runtime/platforms/cuda.py:534-540` and `:564-608`) `[INSPECTED]`. Calls go to
`sglang/kernels/ops/attention/flash_attention_v3.py`, which loads FA3 ops from
`sgl_kernel.flash_attn` (backed by `mcoplib` in this image) or falls back to the `flash_attn`
package (`:71-80`, `:217-250`) `[INSPECTED]`. Both are MetaX builds, so H3's attention does not
rely on an NVIDIA-only kernel. Which of the two runs on C550 depends at runtime on
`torch.version.cuda` and the reported device capability (`:83-98`) `[INSPECTED]`.

Unless `SGLANG_USE_SGL_FA3_KERNEL` is set, `.../flash_attention_v3.py:30-68` first tries to
fetch FA3 kernels from the Hugging Face repo `kernels-community/sgl-flash-attn3`, falling back
to the local `sgl_kernel` implementation only after that fails `[INSPECTED]`. On an offline GPU
box that causes a slow timeout and a warning, so set `SGLANG_USE_SGL_FA3_KERNEL=1`.

For Conv3D, the video VAE uses plain PyTorch with no custom CUDA extension. `BaseConv3d`
subclasses `nn.Conv3d` and calls `F.conv3d` in its forward pass
(`.../runtime/models/vaes/minimax_h3_video_vae/conv.py:7,76`) `[INSPECTED]`, and the KL-VAE
quant convolutions are `nn.Conv3d` (`.../klvae.py:1267-1268`) `[INSPECTED]`.

The audio VAE in `minimax_h3_audio_vae/` is BigVGAN with anti-aliased activations written in
pure `torch`/`torch.nn.functional`. Searching those files for `load_inline`, `cpp_extension`,
`CUDAExtension`, or an `anti_alias_activation` CUDA op returned nothing
(`.../runtime/models/vaes/minimax_h3_audio_vae/alias_free.py`) `[INSPECTED]`. Upstream BigVGAN
normally ships a fused CUDA kernel, while this copy runs without one.

The configured precisions are BF16 for the DiT and text encoder, FP32 with FP16 autocast for
decode on the video VAE, and FP32 for the audio VAE
(`.../configs/pipeline_configs/minimax_h3.py:60-72`) `[INSPECTED]`.

### Multi-GPU for 8 cards

Yes. Ulysses sequence parallelism and FSDP sharding are both present, and the only constraints
are divisibility checks: `num_gpus` must be divisible by `sp_degree`, `dp_size`, `nnodes`, and
the HSDP dims (`.../runtime/server_args/server_args.py:3564-3610`) `[INSPECTED]`. `8` satisfies
all of them. `--use-fsdp-inference` is described as "shard DiT weights across GPUs"
(`:2477-2479`) `[INSPECTED]` and uses PyTorch `fully_shard` over a 2-D device mesh
(`.../runtime/loader/fsdp_load.py:334-350`, `:478-543`) `[INSPECTED]`.

H3 explicitly does not support CFG parallelism (`supports_cfg_parallel=False`,
`.../configs/pipeline_configs/minimax_h3.py:100-101`) `[INSPECTED]`, so all 8 cards go into
sequence parallelism.

The pipeline carries a hard-coded "audited for quality" deployment and warns when you deviate
from it: `num_gpus=4`, `sp_degree=4`, `ulysses_degree=4`, `ring_degree=1`, `tp_size=1`,
`attention_backend` unset or `fa`, `use_fsdp_inference=False`, layerwise offload not selected,
`performance_mode=speed`, no quantization, and no torch.compile
(`.../configs/pipeline_configs/minimax_h3.py:182-201`) `[INSPECTED]`. This inspection concluded
that the audit assumed cards large enough to hold the DiT, which C550 could not reach. With
`--minimax-h3-adaln-online` it can, and the working 4 x C550 recipe matches every one of those
audited values, so the deployment sits on the audited path. Eight cards would be the deviation.

### Memory per GPU

Superseded by "Measured on hardware": `--minimax-h3-adaln-online` brings the resident DiT to
39.17 GB, which fits on one card, so the conclusion below that only FSDP or layerwise offload
can work is wrong. The arithmetic itself still holds for a DiT kept whole.

The code states the DiT size directly as 61.73 GB of weights, with a comment explaining that
"every card that is not part of a 4xH200 set has to stream them"
(`.../configs/pipeline_configs/minimax_h3.py:91-96`) `[INSPECTED]`. The same config sets
`keep_resident_min_available_gb=120` for keeping the DiT, text encoder, and VAE resident
together, and allows automatic layerwise offload in `("auto", "memory")` modes `[INSPECTED]`.

The text encoder is a truncated Qwen3-VL with hidden size 5120, intermediate size 25600, 50
layers, 64 heads, 8 KV heads, and head dim 128
(`.../configs/models/encoders/minimax_h3_qwen3vl.py:21-30`) `[INSPECTED]`. Multiplying those
dimensions out gives roughly 0.49 B parameters per layer, or about 24-25 B parameters including
embeddings, which comes to roughly 50 GB in BF16. This is a derived estimate; the code does not
state the encoder's parameter count.

A C550 card has 64 GiB of memory (about 68.7 GB):

- Keeping the DiT resident and replicated per rank (plain Ulysses without FSDP) is not viable.
  Holding 61.73 GB of DiT weights leaves about 7 GB per card for activations, the VAEs, and the
  allocator, even before accounting for the ~50 GB text encoder, which cannot stay co-resident.
- Sharding the DiT across 8 ranks with `--use-fsdp-inference` puts about 7.7 GB of DiT weights
  on each card, leaving usable headroom. This is the configuration that fits; without it, the
  image's default residency check (`keep_resident_min_available_gb=120`, which a 64 GiB card
  never satisfies) falls back to layerwise offload `[INSPECTED]`.
- H3's fused QKV output alone takes "roughly 1.45 GiB at 768px"
  (`.../runtime/models/dits/minimax_h3.py:854`) `[INSPECTED]`, which gives a useful scale for
  activation memory and a reason to start at the default 896x512 instead of a higher
  resolution.

These numbers come from capacity arithmetic, so they do not replace measurements. A GPU run is
needed to show peak activation memory, fragmentation, and transient buffers for the FP32 VAEs.

### Is the #34227 fix in this image? Yes.

In upstream issue #34227, MiniMax-H3 served with `--use-fsdp-inference` silently produced
corrupted video and audio with no log errors. The rank-local FSDP checkpoint fast path read
shape-compatible safetensors slices directly, bypassing H3's own weight loader that reorders
per-head-grouped QKV rows into concatenated Q/K/V blocks. PR #34294 fixed this by requiring
standard loader semantics or an explicit rank-local layout transform on the fast path, and by
registering H3's QKV reorder as that transform so it runs before DTensor shard selection
`[EXTERNAL-SOURCE]` (https://github.com/sgl-project/sglang/issues/34227,
https://github.com/sgl-project/sglang/pull/34294).

That mechanism is present in the image `[INSPECTED]`:

- `.../runtime/loader/rank_local_checkpoint.py:481-492` reads
  `actual_param.__dict__["rank_local_weight_transform"]`, applies it when set, and otherwise
  bails out of the fast path (`return None`) with the log line "Falling back from rank-local
  FSDP checkpoint loading for custom weight loader".
- H3 registers that transform on its QKV parameters at
  `.../runtime/models/dits/minimax_h3.py:261`
  (`param.rank_local_weight_transform = _maybe_reorder`) and `:819`
  (`weight.rank_local_weight_transform = _reorder_checkpoint_weight`).
- Two unit tests covering this ship in the image:
  `.../test/unit/test_minimax_h3_qkv_scale_reorder.py:53-56` and
  `.../test/unit/test_minimax_h3_dit_contract.py:445`.

Separately, the DiT declares `_fsdp_mixed_dtype_params = True`
(`.../runtime/models/dits/minimax_h3.py:1752`), causing the loader to set FSDP's
`MixedPrecisionPolicy` `param_dtype=None` so mixed-dtype parameters are all-gathered in their
original dtypes (`.../runtime/loader/fsdp_load.py:271-286`) `[INSPECTED]`. That is a second,
independent mixed-precision measure, not the #34227 fix; I originally misread it as such.

The `--dit-layerwise-offload` fallback is also available for H3
(`dit_layerwise_offload_modes=("auto", "memory")`,
`.../configs/pipeline_configs/minimax_h3.py:96`) `[INSPECTED]`. Neither the upstream issue nor
its fix mentions that flag as the official workaround `[EXTERNAL-SOURCE]`; it is a memory
feature that happens to avoid the FSDP path.

### ffmpeg and audio muxing

A working `ffmpeg` binary is present and works offline. No `ffmpeg` or `ffprobe` exists on the
image's `PATH` (there is no `/usr/bin/ffmpeg`, `/usr/local/bin/ffmpeg`, or `ffprobe` in any
layer) `[INSPECTED]`, but `imageio_ffmpeg 0.8.1` ships its own binary at
`imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2` `[INSPECTED]`. The runtime checks `PATH`
first and then calls `imageio_ffmpeg.get_ffmpeg_exe()`, raising
`RuntimeError("ffmpeg not found")` only if both fail
(`.../runtime/entrypoints/utils.py:436-455`) `[INSPECTED]`.

Audio muxing writes the audio to a temporary WAV file with `scipy.io.wavfile`, then runs
`ffmpeg -y -i <video> -i <wav> -c:v copy -c:a aac -strict experimental`
(`.../runtime/entrypoints/utils.py:738-776`) `[INSPECTED]`. The image includes `scipy`,
`numpy`, `imageio`, `imageio_ffmpeg`, `decord` (with its own bundled
`libavcodec`/`libavformat`), `torchaudio`, `torchcodec`, and `diffusers 0.35.2` `[INSPECTED]`.
`PyAV` and `soundfile` are missing; nothing in the H3 path appears to need them, though you
will need to keep that in mind if you write your own validation script.

You can use the same bundled binary for output validation, which also matches how the existing
project notes propose checking for silent corruption:

```
python -c "import imageio_ffmpeg,sys; print(imageio_ffmpeg.get_ffmpeg_exe())"
```

### Launch command I would try

Superseded by "Measured on hardware". The command below never ran: FSDP is unnecessary, eight
cards were not used, and it omits `--warmup-mode off`, without which the first real request
fails. The working recipe is
`projects/deepseek/server/models/minimax-h3-fl2va.env`, run through `./dsctl.sh`.

Start with the smaller text-only task to get a first output cheaply, then move to `fl2va`. Set
the FA3 env var to avoid the Hugging Face kernel fetch, and run with FSDP so the DiT fits.

```
SGLANG_USE_SGL_FA3_KERNEL=1 \
python -m sglang.multimodal_gen.runtime.entrypoints.cli.main generate \
  --model-path <local MiniMax-H3 checkpoint dir> \
  --model-variant fl2va \
  --num-gpus 8 \
  --sp-degree 8 \
  --ulysses-degree 8 \
  --ring-degree 1 \
  --tp-size 1 \
  --use-fsdp-inference true \
  --attention-backend fa \
  --performance-mode speed \
  --prompt "<a short test prompt>" \
  --height 512 --width 896 --num-inference-steps 50
```

Then validate every output file instead of trusting that the run completed:

```
$(python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())") -v error -xerror -i <out.mp4> -map 0:v:0 -map 0:a:0 -f null -
```

and check frame contrast and audio level, because issue #34227 exited cleanly while producing
dark low-contrast frames and noise-like audio `[EXTERNAL-SOURCE]`. If the output is wrong, the
next step is `--use-fsdp-inference false --dit-layerwise-offload` (memory mode), which trades
throughput to avoid touching the FSDP loader at all.

### What only a GPU run can prove

Verified 4-card output answers four of these, in "Measured on hardware": the FA backend, peak
memory per card, the video VAE decode path and end-to-end latency. Of the three still open, the
#34227 fix remains unproven on MetaX and no longer matters here, since the working recipe never
enters the FSDP loader; 4-way Ulysses works and 8-way is untested; and the layerwise-offload
residency check was never exercised.

- Whether the MetaX FlashAttention build is selected and stays numerically correct for H3's
  head sizes. Picking among FA3 via `mcoplib`, the `flash_attn` FA2 package, and Torch SDPA
  happens at runtime based on `torch.version.cuda` and the capability C550 reports
  (`sglang/kernels/ops/attention/flash_attention_v3.py:83-98`) `[INSPECTED]`.
- Whether the #34227 fix holds on MetaX. The fix is in the code, but upstream validated it on
  H200 with 4-way FSDP `[EXTERNAL-SOURCE]`; nobody has run 8-way FSDP on C550. Because the
  original bug was silent, a clean exit code is not enough, and you need an explicit
  before/after output comparison.
- Whether 8-way Ulysses all-to-all works over MetaX's collectives at this message size, given
  that SGLang disables its custom all-reduce on MetaX by design
  (`.../runtime/distributed/parallel_state.py:229-231`) `[INSPECTED]`.
- Peak memory per card during a run: FP32 video and audio VAE decode buffers, the ~1.45 GiB
  fused QKV activation at higher resolutions, and allocator fragmentation across a 50-step
  denoise.
- Whether the video VAE's FP16-autocast decode path produces clean frames on C550.
- Whether the automatic layerwise-offload check behaves sensibly when no card can ever reach
  `keep_resident_min_available_gb=120`.
- End-to-end latency for a 5-second 896x512 clip, which decides whether this setup is usable at
  all.

---

## If you are deciding what to rent

MiniMax-H3 was worth the GPU time. It now serves verified audio and video on 4 x C550, at 98 s
for a 4.5 s clip at short edge 512 and 204 s at 768. See "Measured on hardware". Qwen3.8-Flash-Next is not worth GPU time yet because SGLang lacks
its model code, which no amount of hardware can fix. Before spending anything on
Qwen3.8-Flash-Next, read the checkpoint's `config.json` and `model.safetensors.index.json` on
whichever machine already holds it to see whether a port could fit in 512 GiB at all.
