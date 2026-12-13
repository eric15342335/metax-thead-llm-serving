# MiniMax-H3 on four C550 GPUs

STATUS: BLOCKED by the shared package helper's dependency-upgrade guard, 13 November 2026.

The USTC APT mirror works, but the helper's simulated install proposes 9 upgrades and 43 new packages. It stopped before installing anything. Proposed upgrades affect six systemd packages and three ncurses/tinfo packages. `ALLOW_DEPENDENCY_UPGRADES` was not enabled. Evidence: [upgrade proposal](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/minimax-h3/evidence/20261113-32063/apt-upgrade-blocker.log), [complete helper log](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/minimax-h3/evidence/20261113-32063/server-packages-ustc.log).

The original Huawei mirror refused connections. The shared [server-packages.sh](../../lib/server-packages.sh) now accepts `APT_MIRROR`, retaining Huawei by default; its local `bash -n` check passed. The remote retry used `APT_MIRROR=https://mirrors.ustc.edu.cn/ubuntu`. APT sources were updated with their previous contents backed up at `/root/apt-backup-20261113-130309`. Package installation never ran. The upgrade/removal safeguards remain active.

Current runtime state: `/root/minimax-h3/.venv` uses Python 3.10.10 but has no H3 packages installed. Isolated uv 0.12.22 is available under `/root/minimax-h3/tools`. No wheel repack, runtime build, RAM staging, operator preflight or inference has run. All jobs exited; no server or RAM keeper remains. The stock `/opt/conda` package-list SHA-256 is unchanged before/after: `10a9066c8bddea1a5b2da44a5421a539d438d3a2d9384534986f59c450a29e04`.

The user has authorized Python 3.10, ignoring the adapter's Requires-Python >=3.12 check, using maca_private apache-tvm-ffi 0.1.11+maca and tilelang 0.1.12+maca, and using stock mcoplib 0.4.13. The 0.4.11 cp310 wheel is 199.7 MiB, exceeding the user's upload threshold. These earlier blockers are resolved; no such override has yet been applied during installation.

The pinned official adapter is `MetaX-MACA/vllm-omni-metax` commit `35cc3687bba127a760331bea9466bf554dce028b`. Its sources and `tests/minimax_h3` are under `/root/minimax-h3/src/vllm-omni-metax`; the plugin is not installed or validated. SDK repacking will call the existing [install-glm-runtime.sh](../../serve/c550/runtimes/glm-runtime/install-glm-runtime.sh) function and Foretoken's existing sdk_audio.py, without duplicating the logic. No files under projects/metax-runtime/ were edited and no Docker command ran.

Target: `inference-video--1046106c8bc5-onyuttqivt`, the 13 November 2026 C550 instance, four C550 GPUs (0–3, 64 GiB each), MACA 3.8.2.6, KMD 3.8.30, 2 TiB RAM, 699 GiB `/dev/shm`. [Inventory](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/minimax-h3/evidence/20261113-32063/host-final.log) records idle GPUs; these memory values are not inference peaks. Startup time, generation latency and peak host/GPU memory are unmeasured. No video exists.

The read-only model source is `$MODEL_STORE/minimax-h3-fl2va`. `FL2VA/`, root `model_index.json` and `.download/complete.json` are present. No model files were read, staged or verified. The shared [ram_stage.py](../../lib/ram_stage.py) supports `--recursive`; its previous quality gate and two tests passed ([validation](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/minimax-h3/evidence/20261113-32063/validation.txt)). No custom Python changed in this continuation.

The unused Python 3.12 partial remains untouched at `/root/minimax-h3/python.tar.gz.part` (12,681,216 bytes). All local download caches and prior evidence remain intact. The original [sandbox log](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/minimax-h3/evidence/20261113-32063/local-prerequisite.log) is historical: Git Bash works outside the sandbox and was not repaired.

Use authorized escalation for every Git Bash/SSH/transfer command; keep other work sandboxed:

```powershell
& 'C:\Program Files\Git\bin\bash.exe' -lc 'SSH_AUTH_SOCK=/tmp/g/b /tmp/g/r4 "hostname"'
```

Keep the unlocked agent intact, use only that instance, keep remote work under `/root/`, bind servers to `127.0.0.1`, and run long jobs detached. Full TP4 launch and acceptance commands remain in the task, subject to the user's corrections.

Decision required: May I restrict the shared package helper to the H3-required build tools and retry with dependency upgrades still forbidden?

## Container Tarball Audit (27 November 2026, `[INSPECTED]` / `[UNTESTED]`)

`sglang_0.5.19-maca.ai3.10.1.13` (`512ddff883`) is the only downloaded tarball that bundles MiniMax-H3 diffusion (`sglang/multimodal_gen/`, 66 files, `FL2VA`/`Ref2VA` + block-FP8 DiT load fix); `vllm-metax_0.30.0` contains zero `vllm_omni` files. Pending the KMD `3.8.30` gate; watch for upstream silent corruption under `--use-fsdp-inference` on BF16 `FL2VA` (`sglang #34227`) and fall back to `--dit-layerwise-offload` if `ffmpeg` / frame checks show artifacts. Details: [docs/reports/20261127-c550-runtime-tarball-audit.md](../reports/20261127-c550-runtime-tarball-audit.md).

Recipes: [C550](../../serve/c550/README.md), [PPU-ZW810](../../serve/ppu-zw810/README.md).
