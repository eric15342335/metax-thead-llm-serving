# MiniMax H3 on PPU: preflight

15 November 2026, Asia/Singapore. Target: SSH port 31949, four PPU-ZW810 devices.

DeepSeek was stopped at the user's request. Its RAM keeper remained alive (PID 8727); the four PPUs each reported 2 MiB allocated after shutdown. The existing MiniMax H3 FL2VA checkpoint's root model index is accessible in the authorized tenant folder.

The installed SGLang 0.5.17 tree contains MiniMax H3 diffusion model code, but the diffusion module fails to import with `ModuleNotFoundError: No module named 'imageio'`. No model was staged or loaded and no inference was run. The installed diffusion platform directory has no PPU-specific platform. Its CUDA detection includes a generic torch CUDA-compatible fallback; that alone does not establish H3 kernel support on PPU.

The official [SGLang Diffusion installation guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/sglang-diffusion/installation.mdx) lists NVIDIA, AMD, MUSA and Ascend installation paths, and its [platform overview](https://github.com/sgl-project/sglang/blob/main/docs/docs/sglang-diffusion/index.mdx) also lists Intel and Apple hardware. Neither establishes a PPU H3 configuration. The official [H3 recipe](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx) documents other hardware; no PPU recipe was identified in this preflight.

An isolated diffusion environment and PPU compatibility work would be exploratory. The workspace rule requires user direction before unsupported-runtime workarounds. No packages or runtime files were changed.

## Dependency follow-up

At the user's request, installed imageio 2.36.0 into /root/minimax-h3/deps from the official PyPI wheel, without changing the system Python packages. The import proceeds past imageio and then fails because diffusers is missing. Set PYTHONPATH=/root/minimax-h3/deps when using this installation. PPU compatibility and inference remain untested.
