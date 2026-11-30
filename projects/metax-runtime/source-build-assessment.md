# V4.1 source-build assessment — 27 October 2026

The SDK image is a usable starting point. A newer prebuilt inference image is not
strictly necessary: MetaX publishes both the vLLM plugin and mcoplib operator sources.

## Proposed build sequence

1. Keep the SDK base pinned to digest 31ac057dffb45ccad26c8d8b3d1d6da9910f829ce77c26f7187ffab3c0836960.
2. Add Python 3.12 and a C++/CMake/Ninja build environment inside the Linux image.
3. Install the selected plugin's exact MetaX PyTorch and other vendor dependencies.
4. Build a compatible mcoplib wheel from a pinned source revision if no matching
   binary is obtainable; retain the wheel and compiler logs.
5. Build upstream vLLM 0.32.0 with VLLM_TARGET_DEVICE=empty, then the pinned MetaX
   plugin using mcoplib (USE_PRECOMPILED_KERNEL=1). Do not install generic CUDA vLLM.
6. Check imports, package metadata, V4.1 registration and required operator symbols
   locally. Local success is not GPU execution evidence.
7. Transfer the image through the platform's supported image-launch mechanism and
   confirm host KMD compatibility. Run BF16 arithmetic, then reduced random-weight
   V4.1 eager generation with offline model loading and no checkpoint downloads.

## Version gate that needs resolution

The selected V4.1 plugin commit 703172700abbd84143e530c7c4a723e06619327a pins
mcoplib==0.4.14, torch2.10.0+metax3.9.0.8, triton 3.6.0+metax3.9.0.8,
TileLang 0.1.12+maca and apache-tvm-ffi 0.1.11+maca.

Public mcoplib main is commit 1089e4bafb1096cc1faf41dc683b2d35ca577a15 and
setup.py declares 0.4.15. Its tree includes V4.1-specific test coverage, including
unit_test/test_vllm_fused_deepseek_v41_qnorm_rope_kv_rope_quant_int8_insert.py.
The latest GitHub release remains 0.4.13 (no binary assets). The public branch listing
has branches through mcoplib-0.4.13; no separate 0.4.14 branch was listed. Setup.py
history on main jumps from an 0.4.12 update to a latest-code sync declaring 0.4.15.
No matching revision has been identified from these checks.

Building 0.4.15 and changing the plugin dependency would be an experimental
compatibility change. Do not disguise it as 0.4.14 or assume its API/ABI matches.
The source-build path removes the requirement for a ready-made Docker image,
but still requires a coherent operator/plugin pair and actual C550 validation.

## Primary sources

- https://vllm-metax.readthedocs.io/en/latest/getting_started/installation/maca.html
- https://github.com/MetaX-MACA/vLLM-metax/blob/703172700abbd84143e530c7c4a723e06619327a/requirements/maca_private.txt
- https://github.com/MetaX-MACA/mcoplib/blob/1089e4bafb1096cc1faf41dc683b2d35ca577a15/setup.py
- https://github.com/MetaX-MACA/mcoplib/blob/1089e4bafb1096cc1faf41dc683b2d35ca577a15/README.md
- https://github.com/MetaX-MACA/mcoplib/releases/tag/mcoplib_0.4.13

Status: SDK base pulled; source build not executed. No dependency overrides, host
driver installation, model-weight downloads or remote environment changes.
