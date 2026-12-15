# Building the sglang 1.0.0 stack on a C550 instance

This is the build behind the 1.0.0 profiles: mcoplib 0.4.17 (built from the MetaX-MACA
`main` branch, which hardcodes `mcoplib_version="0.4.17"`; there is no 0.4.17 tag, and
the v1.0.0 pairing is unconfirmed — 0.4.16/0.4.17 is the latest-release pairing, so
`main` is the closest available), the sglang-kernel 0.4.11 pure-Python MACA shim
(`SGLANG_USE_MCOPLIB=1`), and the sglang 1.0.0 wheel. The vendor stack around it stays
byte-identical: torch 2.10.0+metax, triton 3.6.0+metax, flashinfer 0.2.6+metax,
transformers 5.16.1. Build in a throwaway venv with `--system-site-packages` on
`/opt/conda` so the vendor torch, triton and mctlass resolve at build time, and install
nothing into `/opt/conda` until the refresh step at the end.

Read build limits from cgroup v2 (`cpu.max`, `memory.max`), not `nproc` or `free`.

## The five fixes

Apply all five or the build fails, crawls, or ships the wrong pairing exactly as
documented per item:

1. **cmake 3.26.3 from the venv, first on `PATH`.** The cu-bridge wrapper
   `/opt/maca/tools/cu-bridge/tools/cmake_maca` shells out to plain `cmake`, which the
   image does not carry. `pip install cmake==3.26.3` into the build venv and put
   `$VENV/bin` before the cu-bridge dirs on `PATH`, and export `CUCC_CMAKE_ENTRY=2`
   (what mcoplib's own `env.sh` adds). Do not source `env.sh`/`env_local.sh`: they
   prepend a nonexistent `$HOME/cu-bridge` and break `CUDA_PATH`.
2. **`MAX_JOBS=150 NVCC_THREADS=1`.** The archived recipe's `MAX_JOBS=38
   NVCC_THREADS=4` left the 154-vCPU cgroup quota idle; 150 jobs with single-threaded
   nvcc saturates it (about 151 cores busy, measured from a `/sys/fs/cgroup/cpu.stat`
   delta). A run that stops mid-compile resumes: the ninja `.o` objects survive the
   tar re-extraction, and the extraction, `setup.py` and fix patches re-apply
   idempotently on relaunch.
3. **The source tarball is a bare git archive.** `sglang-rel-v1.0.0.tar.gz` has no
   top-level directory, so extract it into a created directory instead of assuming
   `tar xzf` wraps it. Sources are byte-identical to the recipe's; only the layout
   differs.
4. **`USE_CUDA` for `STD_CUDA_CHECK`.** mcoplib's
   `op/vllm/moe/fused_globalize_align_block_size.cu` expands `STD_CUDA_CHECK` directly,
   and torch 2.10's `torch/csrc/stable/macros.h` defines that macro through
   `torch_c10_cuda_check_msg` / `torch_c10_cuda_free_error_msg`, which the vendor
   torch's `torch/csrc/stable/c/shim.h` declares only under `#ifdef USE_CUDA`
   (~lines 120-150). MACA builds define `USE_MACA`, not `USE_CUDA`, so the expansion
   fails with `use of undeclared identifier 'torch_c10_cuda_check_msg'` on that one
   object. Insert, idempotently and before the `#include <torch/csrc/stable/macros.h>`
   in that one file:

   ```c
   #ifndef USE_CUDA
   #define USE_CUDA 1
   #endif
   ```

   The hypothesis was verified with a one-file test compile of `-DUSE_CUDA` (rc=0).
   `hadamard_transform_cuda.cu`, the other `STD_CUDA_CHECK` user, only expands it
   inside a never-expanded macro body and compiles unchanged. Upstream main is
   byte-identical to the tarball, so there is no fix to port.
5. **`pip install --no-deps` the built mcoplib wheel into the venv after the build**, so
   mcoplib 0.4.17 shadows the system 0.4.13 visible through `--system-site-packages`.
   The recipe block installs only the shim wheel; this step is what brings the venv in
   line with the stack it just built.

## Install the wheels into /opt/conda (the refresh)

Install the three wheels — sglang 1.0.0 (built with
`SGLANG_BUILD_RUST_EXTS=none pip wheel . --no-build-isolation --no-deps` from
`python/` of the patched release tree), sglang-kernel 0.4.11 shim, mcoplib 0.4.17 —
with `pip install --no-deps` into `/opt/conda`, replacing the earlier editable sglang.
Keep all three wheels on the box and off-box afterwards, so a target instance needs no
source tree: the installed dists are self-contained, and the `file://` URLs
`direct_url.json` records are provenance metadata only. Verified shape of the final
environment: 300 packages, exactly 3 lines changed against the 0.5.21 refresh
(mcoplib 0.4.13 → 0.4.17, sglang editable 0.5.21 → 1.0.0 wheel, sglang-kernel
0.4.6.post1 → 0.4.11+maca0.0.0.0); torch, triton, flashinfer, transformers, numpy all
unchanged.

Two refresh-time notes:

- Run the upgrade pass against the USTC PyPI index, not Aliyun: on one 3.5 MB range
  GET of the same wheel, Aliyun measured 58 kB/s against USTC's 36,117 kB/s (tuna
  1,674 kB/s; SJTU refused; Tencent unreachable). The pip config lives at
  `/root/.config/pip/pip.conf` (there is no `/etc/pip.conf`); keep the original as
  `pip.conf-aliyun-orig`.
- `safe_upgrade.py` pins the `nvidia-*` family, and its namespace rule over-pins
  `nvidia-cutlass-dsl`: sglang 1.0.0 declares `quack-kernels==0.6.5`, which needs
  `nvidia-cutlass-dsl>=4.7`, so holding the family at the installed 4.6.2 makes the
  resolver graph unsatisfiable. The `EXEMPT` frozenset in
  `serve/c550/runtimes/maca-image/safe_upgrade.py` releases that family (pure-Python
  DSL with no vendor marker; its version-locked libs payload pins with it) and
  `_constraints` drops bounds only from packages this pass itself upgrades (bounds from
  pinned packages still apply) — members resolve fresh and pip keeps the family
  internally consistent.

## Verify before serving

`pip list` shows sglang 1.0.0, sglang-kernel 0.4.11+maca0.0.0.0,
mcoplib 0.4.17+maca3.10.1.11.torch2.10. Then: `import sglang` → 1.0.0;
`SGLANG_USE_MCOPLIB=1 python -c "import sglang, mcoplib"` → ok; the srt engine module
imports. A memory watchdog sampling `memory.current` every 15-20 s is worth running
alongside a full mcoplib compile — peak usage stays far below the cgroup limit but a
runaway link is not free. After the wheel lands, apply the `sglang-version: 1.0.0`
patches from `serve/c550/patches/` (`sglang-glm5next-quant-ignore.diff`,
`sglang-flashinfer-fast-decode-plan.diff`, `sglang-mqa-maca-smem.diff`); the wheel was
cut from a tree that already carried the mqa fix, so `apply.sh` reports APPLIED for it.
