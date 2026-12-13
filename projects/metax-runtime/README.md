# MetaX V4.1 runtime image (local build)

## Refreshing a vendor image (8 December 2026)

[maca-image/](maca-image/README.md) rebuilds any MetaX MACA image with Ubuntu updates, current
Python packages, a MetaX-enabled nvtop and optionally an SGLang branch, without replacing a single
vendor-compiled wheel — the check is what each wheel's binaries link against, not its version
string. One command writes the upload tarball; it refuses to save if a vendor package moved.

First use: `sglang_0.5.21-maca.ai3.10.1.13-torch2.10-py312-ubuntu22.04-amd64-stage1.tar`
(git-ignored), MetaX `release/v0.5.21` at `2e9f616a` over the 0.5.19 base, 86 apt and 72 pip
packages upgraded, 74 pinned, nvtop 3.3.2. `[UNTESTED]` on a GPU: the PC has no MetaX device.
Do not pip install or upgrade MetaX-built packages in it: PyPI serves CUDA builds that will not
run on this hardware, and torchao, torchcodec, torch_memory_saver and humming-kernels carry no
MetaX version marker, yet all link libtorch. Keep numpy at 1.26.4; 2.x breaks compiled extensions.
Known gap: the branch declares sglang-kernel 0.4.7, while the image has
0.4.6.post1+maca3.10.1.13.torch2.10.0. No MACA build of the newer kernel exists, so a missing
symbol will surface on the GPU host, not before.
MACA images run on MetaX hardware only, not on the T-Head PPU-ZW810 (vllm-sail).

## Official MetaX Tarballs & KMD 3.8.30 Gate (27 November 2026)

Two official MetaX container archives are saved locally (git-ignored) and audited read-only in [tarball-audit.md](tarball-audit.md) (`[INSPECTED]` / `[UNTESTED]` on KMD `3.8.30`):
- `sglang_0.5.19-maca.ai3.10.1.13-torch2.10-py312-ubuntu24.04-amd64.tar` (SDK `3.10.1.11`, `sglang 0.5.19+512ddff883`) — **upload first** for the KMD `3.8.30` gate; only tarball covering DeepSeek-V4 DSpark, GLM-5.3 NextN/MTP, and MiniMax-H3 diffusion in software.
- `vllm-metax_0.30.0-maca.ai3.9.0.1010-torch2.10-py312-ubuntu24.04-amd64.tar` (SDK `3.9.0.31`, `vllm_metax 0.30.0+gfa7ea7`) — do not upload unmodified for DSpark (lacks PR #344 & Issue #350), GLM-5.3 MTP (commented out), or MiniMax-H3 (no `vllm_omni`).

See [tarball-audit.md](tarball-audit.md) for exact package pins, the 3-step KMD `3.8.30` fallback hierarchy (including `VLLM_ENABLE_MOE_ALIGN_BLOCK_SIZE_TRITON=1` on `vllm-metax-plugin-03950d1-vllm-5df63a7.tar`), and the matched 8× C550 benchmark standard.

## H3 Python 3.12 image

STATUS: BLOCKED (13 November 2026). The requested H3 image has not been built.
The cloned vendor release guide at
`.cache/minimax-h3/sources/vllm-metax/docs/release/0.26.0/en.md` identifies the preferred base:

```text
cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.26.0-maca.ai3.8.2.2-torch2.10-py312-ubuntu22.04-amd64
```

Docker Desktop answers locally, but pulling this base rejects the stored registry token
as expired. The build stopped under the user's authentication rule. Refresh registry
authentication outside the agent task before resuming. The base digest, installed
versions, CPU import/CLI checks, image export and portable Python environment export
remain pending. No H3 build profile or target was added before resolving this blocker.
The existing `.gitignore` covers image `.tar` and environment `.tar.gz` archives in this
folder. No existing images, archives or caches were removed. See `build-status.md`
for the attempt.

## Status: superseded (November 2026)

This MACA 3.9.1 / vLLM 0.32 image route is abandoned in favour of a native install on the stock MACA 3.8.2.6 C550 instance. Two reasons: the image's MACA SDK 3.9.1.6 needs a newer driver than the C550 hosts' KMD 3.8.30, and the instances have no container engine (no Docker, Podman or containerd), so the image cannot be loaded there. Neither image has run on a GPU. The files below stay as build evidence.

Large files the user could archive or delete to reclaim space (all git-ignored, so git holds no copy):

| File | Bytes | Notes |
| --- | --- | --- |
| `vllm-metax_0.32.0-…-src20261027.tar` | 13,061,222,912 | 27 October image, ID `308e2099…`. Needed only for `REUSE_MCOPLIB=1` rebuilds |
| `vllm-metax_0.32.0-…-vllm-nightly-5df63a7.tar` | 13,137,391,616 | 30 October image, ID `be0c4852…` |
| `vllm-5df63a7.tar.gz` | 44,400,048 | Source archive, re-downloadable from GitHub with the pin in `build-image.sh` |
| `vllm-e126687.tar.gz` | 40,712,818 | Source archive for the abandoned `e126687` pin |
| `plugin-fc8d184.tar.gz` | 19,338,344 | Source archive, current pin |
| `plugin-7031727.tar.gz` | 12,253,134 | Source archive for the earlier plugin pin |
| `mcoplib-1089e4b.tar.gz` | 5,753,033 | Source archive, current pin |

Together about 26.3 GB, almost all in the two image archives. Docker Desktop on this PC may also still hold the image tags and build cache. Unreferenced one-off scripts: `Dockerfile.ubuntu20-preserved`, `build-kernels-bounded.sh`, `build-runtime-bounded.sh` and `resume-ubuntu22.sh` are linked from no other file; `prepare-ubuntu22.sh`, `complete-local-build.ps1` and `finalize-runtime.sh` are named only in `build-status.md`. They are small and record how the 27 October image was built.

The rest of this README describes the image as of 28 to 30 October.

Status, 28 October 2026: a local experimental Docker image is built and archived. It has not run on a C550 GPU. The DeepSeek server does not use it; that server runs MetaX vLLM 0.28.0 from the remote `/opt/conda` environment.

| Item | Value |
| --- | --- |
| Tag | `local/vllm-metax:0.32.0-maca3.9.1.6-torch2.10.0.metax3.9.0.8-mcoplib0.4.15-py312-ubuntu22.04-amd64-src20261027` |
| Image ID | `sha256:308e20994c1d8362b6af7b106cc6786bd58e0b5cd9c5d5a2c4c4128313135c97` |
| Archive | `vllm-metax_0.32.0-…-src20261027.tar` in this folder, 13,061,222,912 bytes |
| Contents | Ubuntu 22.04, MACA SDK 3.9.1.6, PyTorch 2.10.0+metax3.9.0.8, vLLM 0.32.0, MetaX plugin 0.32.0, mcoplib 0.4.15 built from source |

To copy and load it on a Docker host, follow [image-transfer-20261027.md](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/metax-runtime/image-transfer-20261027.md).

## Rebuild

The build scripts of this route (`build-image.sh` and its test, the Dockerfiles, the bounded-build and preflight scripts) were deleted on 13 December 2026 with the rest of the abandoned MACA 3.9.1 image route. They are in [the folder at the last commit that had them](https://github.com/eric15342335/metax-thead-llm-serving/tree/123f5b7096f126271d7955f92fb338673468bf77/projects/metax-runtime).

## What is verified

- Dependency check clean, native modules import, the four required operator schemas exist, and the V4.1 configuration parses, including in a fresh container: `runtime-check.json`, `logs/final-image-smoke-20261027.log`, `logs/complete-local-build-final-20261027.log`.
- Not verified: GPU execution, and compatibility with the server's driver. On 28 October the server reported kernel driver 3.8.30 and MACA 3.8.2.6, older than the image's SDK 3.9.1.6.
- mcoplib 0.4.15 reports vLLM op version 0.30 while vLLM is 0.32. Treat the combination as experimental.

## Files

- `install-glm-runtime.sh` and `test_install_glm_runtime.sh`: the native replacement for this image on the C550 instances. It installs Foretoken's patched vLLM 0.30 / vLLM-MetaX runtime for GLM-5.3 into a venv under `/root`; `glm-runtime/glm-runtime.lock` is the validated lock, and its built wheels stay git-ignored under `glm-runtime/wheels/`.
- The MACA 3.9.1 image route's build scripts, Dockerfiles, checkers and evidence files, its build logs and `source-audit/`: deleted on 13 December 2026; see [the folder at the last commit that had them](https://github.com/eric15342335/metax-thead-llm-serving/tree/123f5b7096f126271d7955f92fb338673468bf77/projects/metax-runtime).
- `logs/`: build, smoke-test and Docker cache-cleanup logs.
- `upgrade-candidate.json` and `upgrade-runbook.md`: proposed upgrade path for the server. Not executed.
- `source-build-assessment.md`, `research/`: analysis.
- `build-status.md`: dated build history.

Docker on this PC keeps the canonical tag. Intermediate containers, tags and 27.58 GB of matching build cache were removed on 27 October; unrelated images and 19.86 GB of unrelated build cache were left alone.

A GPU test would mean loading the archive on the server and checking the driver first. Nothing like that has been started.
