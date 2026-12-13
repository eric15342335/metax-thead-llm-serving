# Historical findings and progress

Historical evidence only; see project README for current state.

## findings.md

Prior smoke used synthetic DeepseekV4ForCausalLM, 2 layers, width 4096, 8 routed experts top 2 + 1 shared, vocab 4096, BF16, compress [0,4]. No tokenizer or pretrained weights. Outputs first [508,30,508,30], warm [2484,31,2484,31]. First 75.454 s, warm 0.058618 s client. No utilization sampled during generation.
Installed branch sglang-0.5.12_rel3.7.1-glm5; no V4.1 matches in source search. Driver 3.8.30 MACA 3.7.1.13 torch2.8.0 MetaX.
Official DeepSeek V4.1-Flash-1017 card and config verified. model_type deepseek_v41, arch DeepseekV41ForCausalLM. Upstream SGLang V4.1 guide says preview image required, NVIDIA/AMD recipes; not proof of MetaX support.
Vendor FlagRelease ModelScope V4 Flash/Pro metax model pages exist, contents pending API read.
Verified MetaX FlagRelease V4 Flash/Pro cards, dedicated images and multi-GPU deployment. Flash repository 643 GB, 16 pre-sharded model*-mp16.safetensors; not a normal Hugging Face SGLang checkpoint. V4.1 latest config is distinct DeepseekV41ForCausalLM, deepseek_v41 with nested text/vision configs. Installed source has no V41 matches. Original dummy weights initialized uniform [-0.001,0.001], per-parameter seed 1234. Installed commit 20f29f5d2fbdf6c519abd2582f3d80a10a06ad1b. mx-smi file mode rejects HBM bandwidth; benchmark will collect raw text through subprocess instead.
Primary-source discovery: vendor forum https://developer.metax-tech.com/forum/t/mu-xi-c500shang-bu-shu-deepseek-v4/751/ identifies metax-tech/DeepSeek-V4-Flash-FlexSMQ-AWQ-W8A8 and DeepSeek-V4-Flash-0731-W8A8. Staff explicitly says vLLM-MetaX 0.24 image does not support 0731 W8A8; suggests forthcoming/POC image. Need exact package configs and current release docs, not infer compatibility from model existence.
Baseline instrumented pass: 17 measured requests across 4/128,128/128,512/128 single and 128/128 concurrency 4; all cached_tokens=0. Median single decode 136-143 tokens/s; initial c4 aggregate 267.8 tokens/s. Only 4-5 GPU samples per workload: preliminary 5-7% activity, 125-132 W, ~2.9 GiB VRAM, insufficient for robust utilization inference. Sustained run prepared for 30 single requests/shape and 16 batches of 4.
ModelScope metadata accessible from server; Hugging Face network unreachable. Switched config-only metadata retrieval to ModelScope, no weights downloaded. Vendor quant method lives under compression_config, compressed-tensors INT8 per-channel weights/per-token dynamic activation.
Upstream-source discrepancy resolved: current 0.5.22 release (2026-10-19) explicitly includes V4.1 optimizations and requires Python>=3.11, while cookbook still says preview-only. Prefer dated release evidence; neither establishes MetaX compatibility. Current vendor vLLM 0.28.0 release (2026-10-12) covers V4/DSpark, maps MACA 3.8.2.x, torch2.10, mcoplib 0.4.13; installed 3.7.1/torch2.8/mcoplib 0.4.7 is different. No verified V4.1 MetaX adaptation found.
Flash and Flash0731 reduced BF16 text smokes pass. Pro and Pro0813 fail in C4 sparse indexer topk_1024.cuh:331, CUDA invalid argument. No runtime patch applied. FlagOS repository file manifests show Flash 16 shards 643,387,205,192 bytes; Pro 64 shards 2,597,966,988,640 bytes. Neither has config.json; flag_gems/flagtree/vllm absent. Only packaging/runtime preflight feasible without new runtimes/weights.
V4.1-Flash actual startup failed: unknown deepseek_v41 architecture/config. VisionExp reduced text path passed; image modality not exercised. Published 0.5.22 release contains upstream V4.1 support; no current MetaX V41 support verified. Do not recommend blind upstream pip upgrade over vendor builds.
Candidate progress: vendor FlexSMQ compressed-tensors actual quant path verified in load log, allocated 0.87 GB vs 1.42 GB BF16 reduced model and generated IDs[3236,44,3236,44]. Dummy loader initializes floating tensors only; this is execution/shape validation, not numerical quantization/checkpoint correctness.
All 154 steady requests passed: single median decode 139.7-141.6 tok/s, median TTFT 18.2-18.9 ms, c4 aggregate 517.46 tok/s/median TTFT 28.63 ms/p95 TTFT 74.79 ms. Native GPU activity ~8-9%, 133-137 W, ~2.8-2.9 GiB VRAM. CPU 3.75-4.69 cores. RSS sum invalid; discarded for interpretation.
Separate quarter-second cgroup memory probe peak 117,566,300,160 bytes=109.49 GiB; anonymous 115,041,636,352 bytes; memory rises in loaded phase and drops 0.92 GiB after exit. No OOM event. Steady host memory not established; no assumption CPU offload is feasible. All test servers stopped, TCP 30000 closed. Raw evidence backed up locally by SFTP.
Correction discovered through branch-specific GitHub API reads: MetaX-MACA/sglang release/v0.5.21 (2b6d2c59fe1e171947764dd34172a01a7aeec6ec) contains configs/deepseek_v41.py and models/deepseek_v41_vit.py. Default-branch code search misses this. MetaX-MACA/vLLM-metax default branch search finds 14 V41-related files including models/deepseek_v41/metax/flashmla.py. Therefore previous no-verified-adaptation conclusion is incomplete; source availability established, runtime/dependency validation pending.
V41 adaptation is confirmed beyond mere upstream files: vLLM-metax master __init__ imports MacaDeepseekV41FP8Config and MetaX vl_model/DSpark implementations. Stable tag v0.28.0 lacks the dedicated V41 directory (404). Master README says tracks upstream main, functionality not guaranteed. Master pyproject targets vLLM 0.32, Python>=3.11,<3.13; requirements pin torch2.10.0+metax3.9.0.8, mcoplib 0.4.14, tilelang 0.1.12+maca, tvmffi 0.1.11+maca. Not a drop-in upgrade for current Python 3.10/torch2.8/MACA 3.7.1 image.
Follow-up research complete. Confirmed V41 vendor W4A8 package 503,502,190,560 bytes/468.92 GiB; config uses compressed-tensors INT8 linears/INT4 MoE. Issue 350 dated Oct 23 reports 8 C500 execution, vLLM 0.32/MetaX 0.30.g1f36d74, MACA 3.9.1.6/driver 3.10.33/torch2.10; open DSpark bug with proposed fix, no comments. No C550-certified image verified. Saved supplemental report and prepended correction to original report. No remote changes.
27 October upgrade research: official installation guide requires mcoplib matching release, warns standard PyPI vLLM installs CUDA kernels/dependencies; source-build vLLM_TARGET_DEVICE=empty with plugin. Public image catalogue exposes login; exact V4.1 image/digest and host-driver compatibility not publicly verified. MACA 3.9.0 release supplies coherent driver 3.9.0.14/SDK 3.9.0.29/PyTorch 3.9.0.8 components, but this is not proof old driver 3.8.30 supports 3.9 SDK. Avoid host driver installation in managed instance; platform-managed compatibility first. User shut down server; no SSH attempted.
27 Oct live research: SSH online, same C550/KMD 3.8.30/MACA 3.7.1.13/Py 3.10/torch2.8; no Docker Podman/socket, Git/uv/CMake absent. /root has 3.1 TB free overlay (not persistent proof), previous smoke 5.6 MB. Server HEAD vendor index connection refused/GitHub timeout; PyPI/ModelScope 200. PC vendor index 200, exact torchcp312+TVMFFIcp312+TileLangcp39abi3 wheels listed. mcoplib 0.4.14 absent in inspected vendor index; public PyPI 404; public GitHub releases checked through 0.4.13, no assets. Source candidate 7031727+upstream v0.32 tag 5df63a7 confirmed. Driver compat minimum matrix not found; official 3.9 release lists 3.9.0.14 driver+3.9.0.29 SDK+3.9.0.8 torch build, a tuple not proof our driver compatible. No remote changes or installs; SSH closed. Wrote runbook and updated candidate JSON; platform request draft not sent.
27 Oct source-build reassessment: mcoplib source is public and buildable in principle; current main 1089e4bafb1096cc1faf41dc683b2d35ca577a15 declares 0.4.15 and includes V41 test kernels. Plugin 7031727 pins 0.4.14. Public branches list through 0.4.13, latest release 0.4.13 no assets; main setup history jumps 0.4.12 to 0.4.15 latest sync. No coherent exact 0.4.14 revision identified. Source-build assessment saved; no silent version override or actual inference build.

## progress.md

2026-10-26: Started read-only research and remote environment identification. No subagents. All plans local, remote files /root only. git and rg unavailable remotely; using file reads/grep.
Baseline benchmark harness authored locally and copied under remote /root; telemetry, SSE TTFT and decode measurements enabled. Benchmark allows 4 concurrent requests, CUDA graphs disabled, original reduced config.
Candidate sweep started: V4 Flash/0731/Pro/0813/VisionExp, V4.1 Flash/1017, vendor FlexSMQ-W8A8/0731-W8A8. Reduced BF16 configs for V4; vendor compressed-tensors config retained. Full V41 config for honest startup rejection before allocation. Sustained benchmark queued after sweep.
All 9 candidate launches completed: Flash/0731/VisionExp(text)/FlexSMQ-W8A8/0731-W8A8 pass reduced smoke; Pro/0813 fail topk1024; V41/1017 fail unknown config. Sustained benchmark now running sequentially. Pro failure at dynamic shared-memory setup setup_kernel_smem_once before kernel launch; root cause not established.
Completed 9 launch checks, 2 FlagOS packaging preflights, 154-request sustained benchmark and separate cgroup memory check. Generated dsv4-c550-report-2026-10-26.md. No weights downloaded, packages installed, source patches, deletion, or shared-directory access.
Follow-up V4.1 research: complete; deliver correction and distinguish development adaptation, stable support and memory capacity.
Research/preparation complete: metax-v41-upgrade-runbook-2026-10-27.md, candidate manifest and public wheel metadata. Live preflight completed with no installation. Remaining external inputs: compatible host/SDK confirmation and complete vendor package/image delivery.
27 Oct local Docker: refreshed credentials accepted; exact SDK image pulled (20,124,024,304 bytes), digest 31ac057dffb45ccad26c8d8b3d1d6da9910f829ce77c26f7187ffab3c0836960. SDK version 3.9.1.6, bundled driver-tree 3.9.1.33, Ubuntu 20.04/glibc 2.31/Python 3.8.10; no inference distributions or wheels. Read-only containers retained. Asked user for exact AI/vLLM image reference; no guessed package substitutions, new inference build or remote changes.
Authorized local source build: pinned sources downloaded, static audit all 4 V41 direct torch.ops names exist and parameter counts align (defaults accounted). Found INT8 KV decode explicitly not implemented; will not claim support. Foundation built, Python 3.12.15, torch2.10.0+metax3.9.0.8/triton 3.6.0+metax3.9.0.8 dependency install passed. mcop 0.4.15 cmake configuration passed and native compile underway. Dockerfile retains source/wheels/cache; no deletion commands.

## Local V4.1 build history — 27 October 2026

Dated history, oldest first. The build finished later that day (see COMPLETE near the end); current state is in [README.md](../runbooks/c550-runtime-image.md). Log files named below now live in `logs/`.

At the time of the first entry: the inference image was not complete. No GPU execution had been validated.

The persistent container `metax-v41-compiler-bounded-20261027` is compiling
mcoplib 0.4.15 from pinned commit 1089e4bafb1096cc1faf41dc683b2d35ca577a15.
Latest observed native progress: 3/159 objects. Limits are 4 CPUs, cpuset 0-3,
10 GiB RAM and 12 GiB including swap. Ninja now uses 2 jobs after an intentional
interruption to adjust the limit; completed objects retained. Observed memory
roughly 1.6 GiB. Objects, source and caches remain inside the container.
Evidence: `build-kernels-bounded.log`; Docker container logs survive client exit.

The selected plugin's full dependency set cannot install on the current Ubuntu 20.04
base (glibc 2.31): its pinned Mooncake wheel is only available as manylinux2_35.
See `vendor-package-preflight.log`. A no-dependencies dry-run for the Ubuntu 22.04
platform resolved all 26 direct vendor requirements, excluding mcoplib, whose 0.4.15
source build is explicit. This is platform-resolution evidence, not an ABI or
complete transitive-dependency validation. See `vendor-package-preflight-ubuntu22.log`.

User approved official MetaX Ubuntu 22.04 SDK and refreshed local registry login.
The latest-ubuntu22.04-amd64 image unexpectedly contains SDK 3.8.4.9; retained but
excluded. Versioned 3.9.1.2-ubuntu22.04-amd64 was pulled and inspected: SDK 3.9.1.6,
bundled driver tree 3.9.1.33, glibc 2.35. Immutable base digest:
sha256:a4cd8337f3fd795eb75e3d0ff2090c566ff00cd329bf01df60b5b073cff25730.
Dockerfile pins it. New persistent runtime container
metax-v41-runtime-ubuntu22-20261027 uses 2 CPUs, 4 GiB RAM/5 GiB including swap.
It restores the preserved 4.1 GiB package cache, then prepares the vendor dependencies
and upstream/plugin wheels while mcoplib compilation continues separately.
No forced wheel-tag install, glibc replacement or optional-package omission applied.

`check_runtime.py` passed all requested local static checks before execution;
it has not yet run against a completed runtime. Default benchmark quality checks
currently fail two pre-existing Case API mismatches; that source was left unchanged.

To inspect the ongoing compiler without changing it:

```powershell
docker logs --tail 25 metax-v41-compiler-bounded-20261027
docker stats --no-stream metax-v41-compiler-bounded-20261027
```

27 October resume: vLLM 0.32.0+empty wheel built and installed; MetaX plugin 0.32.0+maca3.9.1.6.torch2.10.0 wheel built and installed. Retained under runtime-wheels-20261027 with inventory runtime-environment-before-mcop.txt. Stage-only build container metax-v41-runtime-ubuntu22-resume2-20261027 exited 0. Native mcoplib 0.4.15 resumed from preserved objects and remains compiling. Latest runtime-checker gate passes all requested tools; native/config/GPU checks pending.

COMPLETE: Local experimental image metax-v41:ubuntu22-vllm032-mcop015-experimental, ID sha256:308e20994c1d8362b6af7b106cc6786bd58e0b5cd9c5d5a2c4c4128313135c97, reported size 39797949362 bytes. Full dependency check passed. Fresh image probe: all three native modules loaded, four operator schemas found, V4.1 registered=true/config_parsed=true, failures empty. No GPU execution. Runtime report runtime-check.json and final log complete-local-build-final-20261027.log. mcoplib 0.4.15 still advertises VllmOp 0.30 while plugin/vLLM 0.32; not an official compatibility certification.

Canonical image name and archive now use the version-rich local/vllm-metax tag documented in README.md and image-transfer-20261027.md. New archive SHA256 fa1893f29859e5dd34c973f6a7d8d397b08ee202a64a7bc005da2a128fd01654; 13061222912 bytes; embedded RepoTags verified. Original shorter archive retained.

### Rebuild plan, 29 October 2026

**Purpose:** correct the startup import mismatch on `ds-v41-flash-inference-metax`. This is a plan only. Build on this PC in Docker, save a new local image, then transfer/load it on the GPU instance using [image-transfer-20261027.md](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/metax-runtime/image-transfer-20261027.md). Do not build on the CPU downloader or on the GPU instance. The downloader's 27 October apt history records a `prepare-ubuntu22.sh` package-install command; by itself that does not prove a build ran there and may reflect the shared base image.

**Pinned source pair:** MetaX plugin commit [`703172700abbd84143e530c7c4a723e06619327a`](https://github.com/MetaX-MACA/vLLM-metax/commit/703172700abbd84143e530c7c4a723e06619327a) (“update dsv41 on 0.32.0”) with upstream vLLM commit [`e126687a9a828d513c01a07cd69f025f27d63280`](https://github.com/vllm-project/vllm/commit/e126687a9a828d513c01a07cd69f025f27d63280). The required [`vllm/models/qwen4_exp/config.py`](https://github.com/vllm-project/vllm/blob/e126687a9a828d513c01a07cd69f025f27d63280/vllm/models/qwen4_exp/config.py) exists at the selected upstream commit. The previous upstream v0.32.0 release is commit `5df63a7203cdb9328d824a27b682e77c7b9928be` ([release record](https://github.com/vllm-project/vllm/releases/tag/v0.32.0)); its [`qwen4_exp/config.py` path](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/models/qwen4_exp/config.py) is absent, matching the failure. The plugin requirements pin torch `2.10.0+metax3.9.0.8` and mcoplib `0.4.14` ([pinned requirements](https://github.com/MetaX-MACA/vLLM-metax/blob/703172700abbd84143e530c7c4a723e06619327a/requirements/maca_private.txt)). This pair addresses the missing module; it is not a MetaX-certified GPU compatibility statement. The image recipe continues its explicit experimental mcoplib `0.4.15` source-build override; retain that as a known compatibility risk.

**Fetch sources again:** the old source archives named by the Dockerfile were removed. From PowerShell on this PC, run the following from `projects/metax-runtime`:

```powershell
$pluginArchive = 'plugin-7031727.tar.gz'
$vllmArchive = 'vllm-e126687.tar.gz'
Invoke-WebRequest 'https://github.com/MetaX-MACA/vLLM-metax/archive/703172700abbd84143e530c7c4a723e06619327a.tar.gz' -OutFile $pluginArchive
Invoke-WebRequest 'https://github.com/vllm-project/vllm/archive/e126687a9a828d513c01a07cd69f025f27d63280.tar.gz' -OutFile $vllmArchive
Invoke-WebRequest 'https://github.com/MetaX-MACA/mcoplib/archive/1089e4bafb1096cc1faf41dc683b2d35ca577a15.tar.gz' -OutFile 'mcoplib-1089e4b.tar.gz'
Get-FileHash $pluginArchive, $vllmArchive, 'mcoplib-1089e4b.tar.gz' -Algorithm SHA256
```

The mcoplib source remains pinned to [`1089e4bafb1096cc1faf41dc683b2d35ca577a15`](https://github.com/MetaX-MACA/mcoplib/commit/1089e4bafb1096cc1faf41dc683b2d35ca577a15). Record the three archive hashes with the build evidence.

**Build locally:** run `bash projects/metax-runtime/build-image.sh`; it does the fetch, build, check and save below from its pins. The Dockerfile takes the archives and commits as build arguments. `complete-local-build.ps1` finalizes the fixed 27 October compiler/runtime containers, so it is not the build entry point for these refreshed source archives. Still in that directory, run:

```powershell
$tag = 'local/vllm-metax:0.32.0-maca3.9.1.6-torch2.10.0.metax3.9.0.8-mcoplib0.4.15-py312-ubuntu22.04-amd64-vllm-e126687'
docker build --file Dockerfile --tag $tag --build-arg "PLUGIN_ARCHIVE=$pluginArchive" --build-arg "VLLM_ARCHIVE=$vllmArchive" .
if ($LASTEXITCODE -ne 0) { throw "Docker build failed: $LASTEXITCODE" }
docker run --rm --entrypoint /opt/venv/bin/vllm $tag serve --help
if ($LASTEXITCODE -ne 0) { throw "vLLM import/help check failed: $LASTEXITCODE" }
```

The `serve --help` check must complete in the new image; it exercises plugin imports without starting inference. Save the image and create a sha256sum-compatible sidecar:

```powershell
$archive = 'vllm-metax-vllm-e126687.tar'
docker save --output $archive $tag
if ($LASTEXITCODE -ne 0) { throw "Docker save failed: $LASTEXITCODE" }
$hash = (Get-FileHash $archive -Algorithm SHA256).Hash.ToLowerInvariant()
"$hash  $archive" | Set-Content -Encoding ascii "$archive.sha256"
```

**Transfer and load:** copy the `.tar` and `.sha256` to `/root/` on the GPU instance with `scp -P <current-ssh-port>`. On that Docker host, verify and load:

```powershell
$sshPort = '<current-ssh-port>'
scp -P $sshPort $archive "$archive.sha256" root@<ssh-host>:/root/
```

```sh
cd /root
sha256sum -c vllm-metax-vllm-e126687.tar.sha256
docker load --input vllm-metax-vllm-e126687.tar
docker image inspect local/vllm-metax:0.32.0-maca3.9.1.6-torch2.10.0.metax3.9.0.8-mcoplib0.4.15-py312-ubuntu22.04-amd64-vllm-e126687 --format '{{.Id}}'
```

Activate the loaded image through the instance's supported image/runtime path, with the existing DeepSeek controller and authorized model storage available there. Then, in order, run `cd /root/deepseek-w8a8 && ./dsctl.sh start`, `./dsctl.sh test` (must report answer `258` and `PASS`), and `./dsctl.sh stop`. A failure at any step stops the sequence and preserves logs for diagnosis.

**Estimated time:** budget 12–24 hours for the first rebuild, including a full native mcoplib compile and import check. Transfer/load time depends on the new archive size and the instance link; the previous archive was 13.06 GB.

**Driver risk:** the GPU instance reported KMD 3.8.30 on 28 October, older than the image's MACA SDK 3.9.1.6. The image may import successfully but fail GPU initialization, kernel/operator loading, or inference because host-driver compatibility is unverified. Do not treat the local `serve --help` pass as GPU validation; record the `start` logs and stop if device initialization fails. The GPU-instance sequence is the compatibility check; no driver change is included in this plan.

#### Build attempt, 29 October 2026

- Source archives fetched from GitHub. SHA-256: `mcoplib-1089e4b.tar.gz` `d19ed6132871a2e7dad41cae5b5045450f07db92f4bf6164e3d47c99b22e3bb6` and `plugin-7031727.tar.gz` `807ebe537da07676f99b5fdf2eb5bfd6a21fc258207f5f5e905c9153dc2fc835`, both equal to the 27 October values in `compatibility-static.json`; `vllm-e126687.tar.gz` `8c8a90297a147d2f71079ede83e7e677657aea95c50fce3023dd900c95c7753b` (contains `vllm/models/qwen4_exp/config.py`).
- Fixes before building: `.dockerignore` admitted only `vllm-5df63a7.tar.gz`, so it now admits any `mcoplib-*`, `plugin-*` and `vllm-*` archive. The Dockerfile now copies the plugin and vLLM archives in the `runtime` stage, so a new vLLM no longer invalidates the cached mcoplib compile.
- `docker build` stopped at once, log `logs/build-vllm-e126687.log`: pulling the base image `cr.metax-tech.com/public-library/maca@sha256:a4cd8337…` failed with "failed to fetch oauth token: unauthorized: invalid token claims … token is expired". Docker on this PC holds an expired login for that registry. Nothing was built.
- Second attempt, after the user's `docker login`: `build-image.sh` now holds the pins and runs fetch, build, the `serve --help` check, save and a receipt; the PowerShell blocks in the plan above are what it automates. The Dockerfile takes all three archives and commits as build arguments. Offline check `test_build_image.sh` passes 6 of 6. The base image pull passed authentication; build running, log `logs/build-vllm-e126687.log`.
- The user asked for full CPU use. That running build (started 14:29) still compiles mcoplib with one job. The Dockerfile now takes `JOBS` (default: every CPU) and no longer sets `MAX_JOBS=2`. The 27 October build measured about 0.8 GiB per job, against 15.2 GiB in Docker's VM. To apply it, stop the running build and rerun `bash projects/metax-runtime/build-image.sh`; foundation and dependencies are cached up to the edited `ENV` line.
- 24-job run started 14:52 (user's terminal, Git Bash). The mcoplib compile began at about 14:53. By 15:30 no object had finished (with one job, 3 of 159 had finished in about 7 minutes). Docker's engine answered HTTP 500 and `wsl -d docker-desktop` timed out (WSAETIMEDOUT). Host CPU was 82%. Reading: Docker's WSL VM (15.2 GiB) ran out of memory with 24 jobs. Next step is the user's choice: give the VM more memory, or rerun with fewer jobs.
- The user chose 12 jobs. Docker's engine still answered HTTP 500 afterwards, with the 24-job `docker build` client (PID 22584) still running, so the VM needs a restart before the rerun: `JOBS=12 bash projects/metax-runtime/build-image.sh`. The script default stays every CPU; 12 applies to this PC's 15.2 GiB VM.
- 12-job run started 15:38:58. Its log reached 31 of 159 objects about 14 minutes into the compile. The user then chose to skip the compile. The 27 October image holds no mcoplib wheel file: `finalize-runtime.sh` installed it from a bind-mounted `native-wheels-20261027/`, which the cleanup removed. New `REUSE_MCOPLIB=1` path: the Dockerfile stage `mcoplib-image` repacks the mcoplib that `RECORD` lists in that image (ID `308e2099…`, checked by `build-image.sh`) with `wheel pack`, and `kernels-reused` installs it. That mcoplib was compiled from the same commit and torch on the Ubuntu 20.04 MACA image (`31ac057…`, SDK 3.9.1.6). Offline test extended; neither it nor the build has run yet (this session's shell is blocked).
- 16:04: the user's run of `test_build_image.sh` passed (its files match all 10 checks). The reuse build then stopped at its image check: the 27 October image is not loaded in Docker ("No such image"). Docker here now uses the containerd image store (`io.containerd.snapshotter.v1`), so after `docker load` the ID it reports may differ from the recorded `308e2099…`. Next: verify and load the archive, then compare the ID.
- The user then chose the full compile over reuse and gave WSL 28 GB (`~/.wslconfig`, `memory=28GB`; the PC has 31.1 GB). Docker reports 29,426,171,904 bytes and 24 CPUs. The 16:57 run stopped at once: it ran in WSL's bash, which has no Docker ("The command 'docker' could not be found in this WSL 2 distro"). The 16:58 rerun in Git Bash (24 jobs) spent 3 minutes in apt on the base image's Aliyun mirror. Measured from this PC: Huawei Cloud 31.9 MB/s, USTC 23.2, TUNA 3.7, Aliyun 0.47. The user stopped that run as the compile began.
- 17:08: restarted with `JOBS=8` (the user's choice; the script default stays every CPU). The Dockerfile now points apt at Huawei Cloud's mirror; apt fetched its indexes at 12.5 MB/s (49.1 MB in 4 s). The build runs from this session's background shell, log `logs/build-vllm-e126687.log`.
- 17:53: stopped the 8-job build at mcoplib object 78 of 159; Docker build history shows Error after 45 minutes. Static inspection found that plugin `7031727` imports `vllm.models.deepseek_v41.quant_config` during initialization (`vllm_metax/registry/quant_config/deepseek_fp8.py:18`), but vLLM `e126687` has no `deepseek_v41` module, and nothing registers GLM-5.3-Flash's `Glm5NextForConditionalGeneration`. These source findings prompted the stop; no GPU test was run.

#### Build attempt, 30 October 2026

- The `mkdir -p /root/mcoplib-wheel` fix let the reused-mcoplib build reach image export, but `vllm serve --help` failed during MetaX NVML discovery with `NVMLError_InvalidArgument` because this PC has no MetaX GPU.
- Saved `vllm-metax_0.32.0-maca3.9.1.6-torch2.10.0.metax3.9.0.8-mcoplib0.4.15-py312-ubuntu22.04-amd64-vllm-5df63a7.tar` (SHA-256 `cc39be107e7a6a595708a77efbe1a368641697b95cbb5f2bafa878f178312f80`), image ID `sha256:be0c4852403b678bcaea0e8ee8dd6525baaea21c3e48d40c5767566779c63a58`.

### H3 Python 3.12 image — 13 November 2026

- 2026-11-13 13:01:00 +08:00 — Started local-only base inspection, build, CPU smoke checks and two exports. Existing artifacts preserved; no SSH or host-agent files accessed.
- 2026-11-13 13:01:00 +08:00 — Docker Desktop is installed per-user; docker desktop start reports already running and docker version answers with Linux engine 29.9.3. Engine access requires sandbox escalation.
- 2026-11-13 13:01:22 +08:00 — Official base identified from the cloned vendor release guide: cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.26.0-maca.ai3.8.2.2-torch2.10-py312-ubuntu22.04-amd64.
- 2026-11-13 13:01:22 +08:00 — STATUS: BLOCKED. docker pull rejected stored authentication: unauthorized: invalid token claims; standard claim invalid: token is expired. Stopped as requested; no login attempted and no credentials accessed or recorded. Base digest and installed versions unavailable; no image built, CPU checks run, image archive or environment tar produced. Existing Docker images, archives and caches preserved. Next action: user refreshes registry authentication outside this task, then resumes the build.
- 2026-11-13 13:01:22 +08:00 — Existing .gitignore patterns cover projects/metax-runtime/*.tar and *.tar.gz. No code changed; Python quality gate and shell tests not applicable.
- 2026-11-13 13:08:48 +08:00 — Resumed after user refreshed registry login. User selected official vllm-omni-metax 0.26.0 image: pull, CPU inspection and docker-save export only; local build abandoned, no Dockerfile/build-image.sh changes. MACA 3.9 candidate excluded.

## V4.1 source-build assessment — 27 October 2026

The SDK image is a usable starting point. A newer prebuilt inference image is not
strictly necessary: MetaX publishes both the vLLM plugin and mcoplib operator sources.

### Proposed build sequence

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

### Version gate that needs resolution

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

### Primary sources

- https://vllm-metax.readthedocs.io/en/latest/getting_started/installation/maca.html
- https://github.com/MetaX-MACA/vLLM-metax/blob/703172700abbd84143e530c7c4a723e06619327a/requirements/maca_private.txt
- https://github.com/MetaX-MACA/mcoplib/blob/1089e4bafb1096cc1faf41dc683b2d35ca577a15/setup.py
- https://github.com/MetaX-MACA/mcoplib/blob/1089e4bafb1096cc1faf41dc683b2d35ca577a15/README.md
- https://github.com/MetaX-MACA/mcoplib/releases/tag/mcoplib_0.4.13

Status: SDK base pulled; source build not executed. No dependency overrides, host
driver installation, model-weight downloads or remote environment changes.
