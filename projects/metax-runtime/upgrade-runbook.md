MetaX C550 V4.1 upgrade preparation — 27 October 2026

**Recommendation: use a separate, matched MetaX V4.1 runtime through the Fudan platform. Preserve the current SGLang image. Do not start with an in-place pip upgrade.** The immediate goal is reduced random-weight V4.1 inference, not the full 503 GB checkpoint.

**Live server findings**

The SSH server was reachable and authenticated successfully. Read-only checks found:

| Item | Observed |
|---|---|
| GPU | One MetaX C550 |
| Kernel-mode driver | 3.8.30 |
| MACA SDK | 3.7.1.13.dsv4 |
| Python | 3.10.10 in /opt/conda |
| PyTorch | 2.8.0+metax3.7.1.17.dsv4 |
| SGLang | 0.5.12+maca0.0.0.0 |
| mcoplib | 0.4.7+maca3.7.1.13.dsv4.torch2.8 |
| vLLM / uv / CMake / Git | Not found by the checks performed |
| GCC / Ninja | GCC 11.4; Ninja available |
| Docker/Podman | No commands found; no exposed /var/run/docker.sock |
| GPU device nodes | /dev/mxcd and /dev/dri available |
| Limits | 174 GiB RAM, 19 CPU cores equivalent |
| /root storage | About 3.1 TB available on the container overlay; this is not proof of persistence |
| Existing test artifacts | /root/dsv4-dummy-smoke, about 5.6 MB; previously copied locally |

One HTTP HEAD probe per endpoint found PyPI and ModelScope reachable from the server, MetaX's wheel repository connection refused, and GitHub timing out. The same MetaX wheel index returned HTTP 200 from the personal computer. No network configuration was changed.

**Candidate runtime and unresolved gates**

The source candidate is MetaX plugin commit 703172700abbd84143e530c7c4a723e06619327a, whose commit describes a V4.1 update for vLLM 0.32. The upstream v0.32.0 tag resolves to 5df63a7203cdb9328d824a27b682e77c7b9928be. This is a version-aligned research candidate, not a validated C550 combination.

| Component | Candidate source requirement |
|---|---|
| Python | >=3.11,<3.13; use 3.12 for the inspected wheel set |
| PyTorch | 2.10.0+metax3.9.0.8 |
| mcoplib | 0.4.14 |
| TileLang | 0.1.12+maca |
| TVM-FFI | 0.1.11+maca |
| CMake | >=3.26.1 for the plugin build |
| vLLM build | Empty-device build paired with the MetaX plugin |

The public wheel index lists the matching torch CPython 3.12 Linux wheel, TVM-FFI CPython 3.12 wheel and TileLang cp39-abi3 Linux wheel, with SHA256 fragments. The inspected mcoplib index has 54 links but **no 0.4.14 wheel**. Its listed 0.4.9 or our installed 0.4.7 must not silently substitute for that pin. Therefore this is not yet a complete reproducible offline installation bundle.

Host-driver compatibility is also unresolved. The official 3.9.0 monthly release lists a coordinated tuple including SDK 3.9.0.29, driver 3.9.0.14 and PyTorch build 3.9.0.8. That tuple is not a minimum-driver compatibility matrix. The user-reported V4.1 environment uses another tuple: SDK 3.9.1.6, driver 3.10.33 and torch2.10.0+metax3.9.1.1. Do not mix the source pins and that report arbitrarily.

**Preferred update sequence**

1. Obtain a C550-compatible V4.1 image or complete offline software bundle from the platform/vendor. Record image digest, MACA SDK, required host-driver range, Python, torch, mcoplib, plugin commit and upstream commit. Ask specifically for the vendor W4A8-PerChannel checkpoint path and a dummy-weight test, rather than general DeepSeek support.
2. Have the platform operator confirm or provide a compatible GPU node. Kernel driver/firmware are host responsibilities. Installing driver packages inside this notebook does not replace the host driver. Do not reboot or change the shared host from this container.
3. Before image replacement/rebuild, back up required personal code, data, results, environment manifests and any non-reconstructible artifacts under /root to the PC or personal persistent storage; verify the copies. Keep the current runtime available for rollback. No automatic file/cache deletion is part of this process.
4. Prefer a separate notebook/container allocation using the matched image. The present notebook cannot run the usual Docker commands directly because no Docker daemon/socket is exposed. Platform image selection can still be possible.
5. If an image is unavailable but driver compatibility and all packages are established, build an isolated environment under /root/metax-v41-upgrade/. Keep source, venv, SDK if user-space installation is vendor-approved, caches, build trees, logs and results there. Do not modify /opt/conda or the existing /opt/maca symlink. A Python venv isolates Python packages; it does not itself supply or isolate the GPU SDK and host driver.
6. Stage sources and Linux wheels on the PC when server connectivity is insufficient; transfer them with `lib/xfer.sh`. Build platform-specific wheels in the matched Linux environment or obtain vendor-built wheels. A Windows Python environment cannot build the required Linux GPU extensions as a routine local wheel build.
7. Install from the verified bundle into the new environment, with the exact source/dependency pins. Follow the vendor empty-device vLLM build route and use matched mcoplib. Do not install the generic CUDA vLLM wheel and assume it works on MACA. Pin a complete transitive dependency lock after a successful resolution and save actual installed package versions.

**Validation order after the runtime is available**

| Stage | Test and pass criterion |
|---|---|
| Imports | Matching torch, mcoplib, plugin and kernel-extension imports; GPU detected |
| Device arithmetic | BF16 allocation/matmul/synchronization with expected finite output |
| Configuration | Native deepseek_v41 registration and nested text/vision config handling |
| First inference | Tiny BF16 V4.1 text model, TP1, eager, one request, no tokenizer or weights downloaded |
| V4.1-specific paths | Compression1/2, source-layer KV/index sharing and mHC with valid layer mappings |
| Conditional memory | Separately sized Engram test; preserve hash/table contracts rather than arbitrarily truncating fields |
| Quantization | Separate W4A8 dummy test with deliberate integer-weight and scale initialization |
| Stability | Repeated 128-token requests; cgroup RAM and native GPU telemetry; exact output counts |
| Optional features | CUDA graphs, DSpark and vision each tested independently after eager text passes |

Use offline Hugging Face/Transformers mode for the smoke. Permit up to 900 s for initial kernel compilation, but bound the whole job. Recompute a RAM stop threshold from the actual cgroup limit; 148 GiB is a proposed 85% threshold for the currently observed 174 GiB cap. Stop the test process on a threshold breach while preserving logs and caches. The earlier tiny V4 test reached 109.5 GiB container RAM, so host-memory monitoring is essential. A scalar or disabled-Engram pass must not be called full V4.1 coverage.

DSpark should be disabled initially because the public V4.1 execution report includes an open draft-SWA validity problem under CUDA graph replay. Do not apply its proposed patch blindly to a different commit.

**Concrete platform/vendor request — prepared, not sent**

> We have one MetaX C550 64 GiB on Fudan, KMD 3.8.30, MACA SDK 3.7.1.13 and a SGLang 0.5.12/torch2.8 image. We want a reduced random-weight DeepSeek-V4.1 smoke test, without downloading the full checkpoint. Please provide a C550-validated vLLM-MetaX V4.1 image or offline bundle, its immutable digest and exact plugin/upstream/torch/mcoplib/SDK versions, and the compatible host-driver/firmware range. Please confirm whether our allocated node supports that image or needs a newer node/driver. The source candidate pins torch2.10.0+metax3.9.0.8 and mcoplib 0.4.14; the public index checked does not list mcoplib 0.4.14. Please include all required wheels and SDK/cu-bridge components, the recommended eager launch recipe, and current DSpark limitations.

**Sources**

- [MetaX installation/build guidance](https://vllm-metax.readthedocs.io/en/latest/getting_started/installation/maca.html): empty-device build, vendor index and matching mcoplib guidance.
- [Pinned plugin commit](https://github.com/MetaX-MACA/vLLM-metax/commit/703172700abbd84143e530c7c4a723e06619327a).
- [Pinned build requirements](https://github.com/MetaX-MACA/vLLM-metax/blob/703172700abbd84143e530c7c4a723e06619327a/requirements/build.txt).
- [Pinned runtime requirements](https://github.com/MetaX-MACA/vLLM-metax/blob/703172700abbd84143e530c7c4a723e06619327a/requirements/maca_private.txt).
- [MACA 3.9.0 release tuple](https://developer.metax-tech.com/blog/mel4gxmsldge1vnjaj7985of).
- [Reported V4.1 execution and DSpark issue](https://github.com/MetaX-MACA/vLLM-metax/issues/350).
- [Official GPU Operator SDK version management](https://developer.metax-tech.com/api/client/document/preview/%E9%9B%86%E7%BE%A4%E9%83%A8%E7%BD%B2/%E4%BA%91%E5%8E%9F%E7%94%9F%E5%8F%82%E8%80%83%E6%89%8B%E5%86%8C/%E6%9B%A6%E4%BA%91C500%E7%B3%BB%E5%88%97/0.16.0/k8s/03_component.html): platform-managed SDK versions are possible, but not verified for this specific deployment.

No runtime packages, SDKs or model weights were installed/downloaded during this live research. No host settings, network settings, existing source or personal files were changed remotely. SSH was closed after inspection.
