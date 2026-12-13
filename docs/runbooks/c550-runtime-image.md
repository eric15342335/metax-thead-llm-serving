# Deploying a MetaX runtime image on C550 instances

These hosts have no Docker, Podman, or containerd, so images cannot be loaded locally. MACA
images run on MetaX hardware only; T-Head PPU-ZW810 hosts use `vllm-sail`.

## Getting an image onto an instance

Start with `sglang_0.5.19-maca.ai3.10.1.13-torch2.10-py312-ubuntu24.04-amd64.tar`, the only
audited tarball covering all three target workloads in software. Upload it through the platform
management panel, about 13.5 GiB, and boot an instance from it. Package details for both vendor
tarballs live in [the runtime tarball audit](../reports/20261127-c550-runtime-tarball-audit.md).

To skip the upload, refresh a running instance instead. Copy `refresh-in-instance.sh` and
`safe_upgrade.py` from `serve/c550/runtimes/maca-image/` to a working directory under `/root`,
run the refresh script, and use the panel's save-as-image button. Keep the editable SGLang source
tree in place so imports resolve. Build steps live in
[c550-image.md](c550-image.md).

* `解析镜像文件失败: 系统错误` and `incomplete upload chunks: got 0 chunks with max index -1`
indicate a dropped chunked upload. Retry before rebuilding. Test archive acceptance cheaply
with a 3.5 MB `alpine` image, and keep `--provenance=false` on build plus
`--platform linux/amd64` on save to hold a single manifest.
* Instances reach `mirrors.aliyun.com` directly and `pip` already uses Aliyun PyPI, while
`github.com` times out. Fetch source tarballs from `codeload.github.com` instead of cloning.
* Vendor images ship `wget` without `curl`, `git`, or `cmake`, so a probe built on those missing
tools fails regardless of connectivity.
* Never install `torch`, `flashinfer`, `flash_attn`, or MACA kernel wheels from PyPI, which swaps
in CUDA builds. Unmarked packages linking `libtorch` carry the same risk: `torchao`,
`torchcodec`, `torch_memory_saver`, and `humming-kernels`. Keep `numpy` at 1.26.4 because 2.x
breaks compiled extensions. Run the upgrade script with `classify` to inspect packages safely.

The refreshed `release/v0.5.21` image in [the 0.5.21 build log](../reports/20261208-c550-sglang-0.5.21-image.md)
declares `sglang-kernel` 0.4.7 while shipping `0.4.6.post1+maca3.10.1.13.torch2.10.0`; missing
symbols surface only on a GPU host.

## Driver gate and fallback order

Host kernel drivers are locked at KMD 3.8.30. MetaX certifies matched minor driver and SDK tuples
only, with no forward-compatibility guarantee for newer user-mode drivers. Local builds never
touch an accelerator, so a `mctlassEx` segfault reporting "get device failed" on a build PC
reflects the missing device.

Trust an image only after the 5-minute smoke gate passes on a host: `mx-smi`,
`torch.cuda.is_available()`, a BF16 matmul, and an 8-rank MCCL all-reduce. Neither audited
tarball has run this gate yet, so treat this order as an untested plan:

1. Boot the primary SGLang tarball above and run the gate. If it passes, run DeepSeek-V4 DSpark,
GLM-5.3 NextN/MTP with and without speculation, and MiniMax-H3 FL2VA on that instance.
2. If driver initialization fails, skip unmodified
`vllm-metax_0.30.0-maca.ai3.9.0.1010-torch2.10-py312-ubuntu24.04-amd64.tar` and test
`vllm-metax-plugin-03950d1-vllm-5df63a7.tar` with `VLLM_ENABLE_MOE_ALIGN_BLOCK_SIZE_TRITON=1`.
That flag bypasses a `_moe_C::moe_align_block_size()` mismatch where vLLM passes
`return_scatter_idx` and `scatter_idx` while `mcoplib` 0.4.14 and 0.4.15 export seven
arguments. The unmodified vendor tarball lacks DSpark, comments out MTP, omits `vllm_omni`,
and needs PR #344 and Issue #350 patched first.
3. If both newer user-mode drivers fail, use
`cr.metax-tech.com/public-ai-release/maca/sglang:0.5.14-maca.ai3.8.2.122-torch2.10-py310-ubuntu22.04-amd64`
with only `SGLANG_DSPARK_KERNEL_EXPAND_PREFILL=torch`,
`SGLANG_DSPARK_KERNEL_COMMIT_KV_PROJ=torch`, and `--mem-fraction-static 0.87`. Falling back
all 22 `SGLANG_DSPARK_KERNEL_*` operators to torch cuts throughput about fourfold. Otherwise
hold on the validated vLLM 0.28.0 non-speculative baseline until the kernel driver is upgraded.

## Older route: MACA 3.9.1 / vLLM 0.32

This local image route was abandoned for a native install on stock MACA 3.8.2.6 instances and
never ran on a GPU. Its SDK needs a newer kernel driver than the locked host driver, and hosts
lack a container engine to load it directly. All build files and logs were deleted on
13 December 2026 and remain only in repository history. Use
`serve/c550/runtimes/glm-runtime/install-glm-runtime.sh` for the native patched vLLM runtime.

## Blocked: Python 3.12 H3 image

Pulling `cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.26.0-maca.ai3.8.2.2-torch2.10-py312-ubuntu22.04-amd64`
failed with an expired registry token, so this image was never built. The workload has since run
on four cards on the primary SGLang image; see [the MiniMax-H3 model page](../models/minimax-h3.md).
