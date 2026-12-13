# MiniMax-H3 on four C550 GPUs

MiniMax-H3 FL2VA generates video with audio on MetaX C550 via the MetaX SGLang image with MACA 3.10.1, validated on 1 December 2026 on four 64 GiB cards. T-Head PPU-ZW810 and the vLLM route are blocked.

## Working deployment

Start the server with `MODEL=minimax-h3-fl2va ./dsctl.sh start`.
Profile `serve/c550/models/minimax-h3-fl2va.env`, set to `STATUS=validated`, serves `MiniMax/MiniMax-H3` revision `b025b988b0b036b87ff39034ba3f60097f78837e`.

Requests require `task`, `conditions`, and `target`; bare prompts are rejected.
Output is fixed at 24 fps and 32 kHz stereo, `duration_seconds` runs 4.0 to 15.0, and `short_edge` resolves against a `768*1344` pixel budget.
Guidance, negative prompts, frame interpolation, upscaling, and TeaCache raise `ValueError`; `num_inference_steps`, `flow_shift`, and `audio_flow_shift` work.

Measured 4.5 s 16:9 runs at 50 denoising steps finished in 98.3 s at 52.5 GiB peak per card with resident DiT at short edge 512, and 204.2 s at 52.9 GiB at 768.
With `--dit-cpu-offload true`, the multi-card run took 131.9 s at 54.2 GiB; a single card took 239.5 s at 62.25 GiB.
DiT offload is only needed there, where the text encoder and resident DiT cannot share card memory.

A clean exit proves nothing: sglang issue `#34227` exited cleanly with dark frames and noise audio.
`./dsctl.sh test` checks darkest-frame luma, audio peak, and zero-crossing rate.
Verified output measured luma 105 or above, peak -16.8 dB, and zero-crossing rate 0.047.
White noise sits near 0.5, and limited-range black is luma 16, so that threshold passes a fully black clip.

Eight-card shapes, concurrency sweeps, and throughput benchmarks have not run, and this run has no `results/` folder with `run.yaml`.

## Settings not to change

* `--warmup-mode off`: Startup warmup always requests `1344x768x124f`, which fails allocation without stopping startup and leaves the GPU context broken, killing the first real request later in audio broadcast or text encoding.
* `--minimax-h3-adaln-online true --minimax-h3-adaln-plan-width 3`: Rebuilds AdaLN projections per request, cutting resident DiT memory from 61.73 GB to 39.17 GB so activations fit.
* `--use-fsdp-inference false`: Keeps the DiT out of the FSDP loader where that silent-corruption bug fires; the image carries the upstream fix unexercised.
* `LINK_NAME=MiniMax-H3`: SGLang derives the pipeline and config from the model path's basename, ignoring `--model-id` and `--pipeline-class-name`. Staging under `model-ram-*` loads the generic pipeline unless served through that symlink.
* Sequence parallelism: `supports_cfg_parallel=False`, and Ulysses shards only the sequence while replicating the DiT per rank, so every card goes into sequence parallelism for activation room.
* Host packages: Run `scripts/server-packages.sh` to install `ninja-build` for first-use QKNorm+RoPE compilation and Ubuntu `ffmpeg` over the MetaX build, which lacks `ffprobe` and cannot load `libxcb-shm.so.0`.
* Runtime config: Set `"allow_inference": true` in `control.json` if H3 reports `Inference disabled`. Collective overrides read `MCCL_*` and silently ignore `NCCL_*`. See [the C550 serving runbook](../../serve/c550/README.md) for troubleshooting.

## Blocked

**PPU.** The 15 November 2026 [preflight](../reports/20261115-minimax-h3-ppu-preflight.md) found H3 code in SGLang 0.5.17, but diffusion imports failed on missing `imageio` and `diffusers`. The diffusion platform directory has no PPU-specific platform; its CUDA detection only has a generic torch fallback, which does not establish kernel support, and official SGLang diffusion docs list no PPU path. Unblocking requires an isolated diffusion environment and PPU kernel compatibility work.

**vLLM.** `vllm-metax 0.30.0` contains zero `vllm_omni` files, so H3 requires `MetaX-MACA/vllm-omni-metax` commit `35cc3687bba127a760331bea9466bf554dce028b`, which is uninstalled and unvalidated. Prior attempts stopped on a git `early EOF` in `results/20261115-c550-minimax-h3-deployment`, a refused package upgrade guard without `ALLOW_DEPENDENCY_UPGRADES`, and an expired vendor registry token blocking the Python 3.12 image build. Unblocking requires a valid registry credential, enabling the package prerequisites, and installing and validating the Omni adapter.
