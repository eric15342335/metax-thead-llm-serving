# SGLang custom all-reduce on MetaX C550: why it falls back, and what would unblock it

Status: **tested, numerically broken, reverted — do not repeat.** Everything in "What is verified"
was read off the running instance on 8 December 2026. The patch was then applied, custom all-reduce
was made to engage, and it produced garbage output; all three patched files were restored from
their backups. "Blocker 3 solved" has the evidence. The two sections between "The proposed patch"
and "What happened when the patch was applied" are the pre-test plan, kept as written for the
record.

## The symptom

Every SGLang start on the 8x C550 box logs this once per rank, twice per startup:

```
Setup Custom allreduce failed with NVML Shared Library Not Found.
To silence this warning, specify --disable-custom-all-reduce explicitly.
```

The profiles do not pass `--disable-custom-all-reduce`; `server_args` shows
`disable_custom_all_reduce: False`. Tensor-parallel collectives therefore run on NCCL
(`sglang is using nccl==2.30.4`, which is MetaX's MCCL behind the cu-bridge name). The earlier
reading of this, recorded in [sglang-3.10.1-qwen-minimax-code-check.md](20261201-sglang-maca-3.10.1-qwen-minimax-code-check.md)
and in `projects/qwen38/research/sglang-launch-options.md`, was that MetaX does not ship the
custom all-reduce extension at all, so the flag would only silence a warning. **That reading is
wrong for the SGLang wheel.** The note it came from describes the diffusion stack, which disables
custom all-reduce in its own `parallel_state.py`; the serving wheel is a different story.

## What is verified

### 1. mcoplib ships the kernels, built for MACA

`/opt/conda/lib/python3.12/site-packages/mcoplib/sgl_kernel.cpython-312-x86_64-linux-gnu.so`
(mcoplib `0.4.13+g7419a0a.maca3.9.0.31.torch2.10`) was compiled from
`op/sglang/csrc/allreduce/custom_all_reduce.cu` and defines `sglang::CustomAllreduce` with
MACA-native instantiations: `allreduce<__maca_bfloat16>`, `allreduce<__half>`, `allreduce<float>`,
`MCstream_st` streams, `open_ipc_handle`, `register_buffer`, `register_graph_buffers`,
`get_graph_buffer_ipc_meta`, `check_rank_data_capacity`.

All seven entry points the Python wrapper calls are defined in that object: `init_custom_ar`,
`all_reduce`, `register_buffer`, `register_graph_buffers`, `get_graph_buffer_ipc_meta`, `dispose`,
`meta_size`. Two carry visible torch schema strings:

```
init_custom_ar(int[] ipc_tensors, Tensor rank_data, int rank, bool full_nvlink) -> int
all_reduce(int fa, Tensor inp, Tensor! out, int reg_buffer, int reg_buffer_sz_bytes) -> ()
```

`mcoplib/_C.abi3.so` carries the vLLM twin of the same kernels (`_C_custom_ar`, built from
`op/vllm/custom_all_reduce.cu`).

### 2. The import chain to SGLang is intact

- `sgl_kernel/__init__.py:31` — `import mcoplib.sgl_kernel as sglang_kernel`, so the ops above
  are reachable as `torch.ops.sgl_kernel.*`
- `sgl_kernel/allreduce.py:95-130` — the non-HIP `else:` branch wraps each of the seven ops
- `sglang/srt/distributed/device_communicators/custom_all_reduce_ops.py:21` —
  `import sgl_kernel.allreduce as _custom_ar`, and `IS_CUSTOM_AR_AVAILABLE` is true because
  `is_cuda()` is true on MACA through cu-bridge

Nothing in this chain is missing. Runtime resolution of `torch.ops.sgl_kernel.init_custom_ar`
was **not** checked, because that means importing torch and mcoplib on a box that is serving.

### 3. One uncaught call is the whole blocker

- `custom_all_reduce.py:87` calls `can_use_custom_all_reduce_with_nvlink(...)`
- which calls `is_full_nvlink()` at `custom_all_reduce_utils.py:353`, decorated
  `with_nvml_context` (`:334`)
- the decorator's non-HIP path runs `pynvml.nvmlInit()` at `:344` with **no except** around it
- it raises `NVMLError_LibraryNotFound`, which propagates through
  `can_use_custom_all_reduce_with_nvlink` and `CustomAllreduce.__init__` and is caught only at
  `parallel_state.py:486`, which logs the warning and leaves `ca_comm = None`

The `except pynvml.NVMLError` at `:386` wraps only `nvmlDeviceGetP2PStatus` and would treat
failure as "no NVLink". It is never reached. And "no NVLink" would not be enough anyway:
`custom_all_reduce_utils.py:493` disables custom all-reduce whenever
`world_size > 2 and not full_nvlink`. The probe has to answer **True**, not merely survive.

The v2 path declines cleanly and is not involved. `dispatch_custom_allreduce`
(`custom_all_reduce.py:344`) tries `CustomAllReduceV2` first when
`SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2` is set, which it is by default; its gate is
`is_one_nvlink_clique(...) and _is_vmm_backed_allocator(...)`, and `is_one_nvlink_clique`
catches its own failure at `:404-410` ("GPU fabric clique query failed ... custom-AR stays
intra-node") and returns False. So v2 steps aside and v1 is the single failure point.

### 4. The pynvml fallback in that file is for Moore Threads, not MetaX

`custom_all_reduce_utils.py:40-44` has `import pymtml as pynvml` under `_is_musa`. MUSA is Moore
Threads. There is no `pymtml` or `libmtml` on this box, and `is_musa()` is false here.

### 5. MetaX ships its own NVML, with a one-to-one API

`pymxsml` 2.3.4 is installed in site-packages, and `libmxsml.so.2.3.1` is in `/opt/mxdriver/lib`.
The four calls `is_full_nvlink` needs all have direct counterparts in
`pymxsml/mxsml_extension.py`:

| NVML | pymxsml |
| --- | --- |
| `nvmlInit` / `nvmlShutdown` | `mxSmlExInit` (`:377`) / `mxSmlExShutdown` (`:384`) |
| `nvmlDeviceGetHandleByIndex` | `mxSmlExDeviceGetHandleByIndex` (`:429`) |
| `nvmlDeviceGetP2PStatus(h, peer, NVML_P2P_CAPS_INDEX_NVLINK)` | `mxSmlExDeviceGetP2PStatus(h1, h2, MXSMLEX_P2P_CAPS_INDEX_MXLINK)` (`:685`, constant `= 2` at `:82`) |
| `NVML_P2P_STATUS_OK` | `MXSMLEX_P2P_STATUS_OK = 0` (`:71`) |

The library also exposes MetaXLink-specific queries that have no NVML equivalent:
`mxSmlExDeviceGetMetaXLinkState`, `mxSmlGetMetaXLinkTopo`, `mxSmlGetMetaXLinkBandwidth`,
`mxSmlGetMetaXLinkPortState`, `mxSmlGetMetaXLinkRemoteInfo`.

### 6. The box really is a full MXLink mesh

Asking MetaX's own library, read-only, with `MXSMLEX_P2P_CAPS_INDEX_MXLINK`:

```
devices: 8
0 X 0 0 0 0 0 0      every entry is MXSMLEX_P2P_STATUS_OK (0)
1 0 X 0 0 0 0 0 0
... (8x8)
pairs not STATUS_OK: none (all 56 ordered pairs OK)
```

`mx-smi topo -m` agrees at a coarser grain: link type `MX` for every pair, one node affinity.
So a `full_nvlink = True` answer on this host is a true statement taken from the vendor's own
API, not a value forced to get past a gate. This is what makes the change below a port rather
than a bypass.

### 7. Upstream does not fix this, and no flag forces it on

SGLang v0.5.21 (fetched from GitHub) has no MetaX, MACA or `is_maca()` branch in either
`custom_all_reduce_utils.py` or `custom_all_reduce.py`; the vendor flags are still
`_is_cuda` / `_is_hip` / `_is_musa`. Between v0.5.19 and v0.5.21 that file changed only
cosmetically: two warning strings rejoined and one `assert` reformatted. `is_full_nvlink`,
`with_nvml_context`, `can_p2p` and `gpu_p2p_access_check` are identical.

No environment variable forces custom all-reduce on without the probe.
`SGLANG_SKIP_P2P_CHECK=1` only replaces the cached P2P subprocess test in `can_p2p` with
`torch.cuda.can_device_access_peer`; it does not touch the NVLink probe or the
`world_size > 2` early return. So upgrading the wheel buys nothing here, and a local patch is
the only route.

`is_maca()` already exists in this wheel at `sglang/srt/utils/common.py:181` and is used
elsewhere in it (`common.py:858`, `:1954`, `hf_transformers_patches.py:77`), so the branch has
a ready-made predicate.

## The proposed patch (pre-test plan, superseded)

This section and the next were written before the test. They are kept as the plan that was
actually executed; what the execution found is in "What happened when the patch was applied" and
"Blocker 3 solved". The patch never moved to `projects/metax-runtime/patches/`, and after the
result below it never should.

Saved as [sglang-maca-pymxsml-custom-allreduce.diff](20261208-sglang-maca-custom-allreduce/sglang-maca-pymxsml-custom-allreduce.diff),
cut against the installed file and verified to apply with `patch -p1 --fuzz=0` (dry run, against
a local copy of the wheel's own file), with the patched file passing `py_compile`. It has not
been applied to any server and has not been run.

It keeps to this folder on purpose. `apply.sh` applies any `.diff` in
`projects/metax-runtime/patches/`, so it moves there, with a row in that folder's README, only
after the smoke test below passes.

Five hunks in `sglang/srt/distributed/device_communicators/custom_all_reduce_utils.py`, adding a
fourth vendor branch in the same shape as the existing HIP and MUSA ones. `is_cuda()` is also
true on MACA, so the MACA branch has to be tested before the `pynvml` one in both places. Sketch:

```diff
@@ import block, after the _is_musa branch
+if _is_maca:
+    try:
+        import pymxsml.mxsml_extension as pymxsml
+    except ImportError as e:
+        logger.warning("Failed to import pymxsml with %r", e)
+        pymxsml = None

@@ with_nvml_context, line 337
         if _is_hip:
             try:
                 amdsmi_init()
                 return fn(*args, **kwargs)
             finally:
                 amdsmi_shut_down()
+        elif _is_maca:
+            pymxsml.mxSmlExInit()
+            try:
+                return fn(*args, **kwargs)
+            finally:
+                pymxsml.mxSmlExShutdown()
         else:
             pynvml.nvmlInit()

@@ is_full_nvlink, line 372
+    elif _is_maca:
+        """
+        query if the set of gpus are fully connected by MetaXLink
+        """
+        handles = [pymxsml.mxSmlExDeviceGetHandleByIndex(i) for i in physical_device_ids]
+        for i, handle in enumerate(handles):
+            for j, peer_handle in enumerate(handles):
+                if i < j:
+                    try:
+                        status = pymxsml.mxSmlExDeviceGetP2PStatus(
+                            handle, peer_handle, pymxsml.MXSMLEX_P2P_CAPS_INDEX_MXLINK
+                        )
+                        if status != pymxsml.MXSMLEX_P2P_STATUS_OK:
+                            return False
+                    except Exception:
+                        logger.exception("MetaXLink detection failed.")
+                        return False
+        return True
     else:
```

`_is_maca = is_maca()` goes next to the other three flags, and `is_maca` joins the
`from sglang.srt.utils import ...` line at the top of the file.

`except Exception` rather than a named error because `pymxsml`'s exception type was not
established; narrow it once the smoke test shows what it raises.

This file belongs in `projects/metax-runtime/patches/` as a pinned `.diff` with a row in that
folder's README **once it has been smoke-tested**, and not before: `apply.sh` will apply any
`.diff` in that folder, so an unverified one sitting there is a trap.

## What the smoke test had to prove (pre-test plan, superseded)

The criteria set before the restart. Steps 1 and 3 passed, step 4 failed — see "Blocker 3 solved".

1. Custom all-reduce initialises on all 8 ranks with no `Setup Custom allreduce failed` line in
   the log, for both communicator groups (the warning currently appears twice per startup, and
   DCP plus MTP build more than one group).
2. `can_p2p` passes. It calls `gpu_p2p_access_check`, which forks a subprocess that does a real
   IPC write and read between each pair; that has never run on MACA. If this is the only
   failing step, `SGLANG_SKIP_P2P_CHECK=1` falls back to `torch.cuda.can_device_access_peer`.
3. Decode CUDA graph capture succeeds through `register_graph_buffers`, at the profile's
   captured batch sizes 1, 2, 4, 8, 16, 31. If capture breaks, that is a defect to fix, not a
   reason to measure in eager mode.
4. Output is still correct: the `dsctl.sh test` arithmetic prompt, and a long-prompt retrieval
   case. A broken reduction gives plausible-looking wrong tokens, so a coherence check by eye
   is not enough.
5. Decode speed at batch 1, against the baselines below, with `SPEC=0` and with the NEXTN
   profile.

Revert is `patch -R` from the saved copy, then restart. The patch lives in site-packages, so an
instance rebuild drops it anyway.

## What happened when the patch was applied

The patch was applied to the live instance's site-packages on 7 December 2026, with a backup at
`custom_all_reduce_utils.py.pre-maca-ar`, and the server restarted on the otherwise unchanged GLM
profile. It cleared the NVML blocker, and two further blockers appeared behind it. Each one is
confirmed by the error message changing, which proves the fix in front of it took effect.

**Blocker 1, NVML: fixed.** Before the patch, all eight ranks logged
`Setup Custom allreduce failed with NVML Shared Library Not Found` (16 occurrences in the startup
log). After it, that message is gone.

**Blocker 2, the JIT communicator: avoided by a flag.** With NVML answered, startup failed on
`Failed to build JIT module sgl_kernel_jit_communicator`, from `invalid input constraint 'l' in
asm` at `sgl_kernel/distributed/ptx.cuh:49,60,77,88,134,143` — hand-written NVIDIA PTX
(`ld.relaxed.sys.global.v2.b32`) that MACA's clang-based `nvcc` rejects, compiled for
`-gencode=arch=compute_80,code=sm_80`. The cause is the dispatch gate at
`sglang/srt/distributed/device_communicators/custom_all_reduce.py:358`:

```python
if _is_cuda and envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.get():
    from .custom_all_reduce_v2 import CustomAllReduceV2, can_use_custom_all_reduce_v2
```

`is_cuda()` returns **True** on MACA (`is_maca()` is also True; `is_hip()` is False), and
`SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2` defaults to True (`environ.py:1299`), so MACA takes the
NVIDIA JIT path. Setting `SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2=0` falls through to the legacy
`CustomAllreduce`, which calls the AOT `sgl_kernel.allreduce` ops — and that path is real here:
`import sgl_kernel.allreduce` succeeds and exposes `['all_reduce', 'init_custom_ar']`, and
`custom_all_reduce_ops.IS_CUSTOM_AR_AVAILABLE` is True. With the flag at `0` the server started
with **no JIT compilation at all**.

**Blocker 3, libcudart: not fixed.** The legacy path then failed on
`Setup Custom allreduce failed with libcudart is not loaded in the current process` (16
occurrences), from the assertion at `cuda_wrapper.py:130`:

```python
so_file = find_loaded_library("libcudart" if not _is_musa else "libmusart")
assert so_file is not None, "libcudart is not loaded in the current process"
```

The process loads `/opt/maca-3.10.1/lib/libmcruntime.so`, not `libcudart.so`, so the lookup
returns None. Pointing the lookup at `libmcruntime.so` would not be enough: `CudaRTLibrary` then
binds `cudaSetDevice`, `cudaDeviceSynchronize`, `cudaDeviceReset`, `cudaGetErrorString`,
`cudaFree`, `cudaMalloc`, `cudaMemcpy`, `cudaIpcGetMemHandle`, `cudaIpcOpenMemHandle` and
`cudaIpcCloseMemHandle` by name through `ctypes`, and `nm -D --defined-only` on
`libmcruntime.so` reports **0** symbols matching `cuda[A-Z]` against **629** matching `mc[A-Z]`.
The IPC entry points exist under MACA names — `mcIpcGetMemHandle`, `mcIpcOpenMemHandle`,
`mcIpcCloseMemHandle`, `mcIpcGetEventHandle`, `mcIpcOpenEventHandle` and five more. So a second
patch is possible but is not a one-line guard: it has to add a MACA arm to `cuda_wrapper.py` that
maps each `cuda*` name to its `mc*` equivalent, and `cudaIpcGetMemHandleCross` /
`mcIpcGetMemHandleCross` shows the two sets are not a strict one-to-one rename.

**Measured effect in those states: none, as expected.** Custom all-reduce had not engaged, so the
patch could not change decode speed. Batch 1, same prompts and caps as the baselines below:
patched `83.9 tok/s, 11.57 ms TPOT, accept 2.220` against unpatched
`84.9 tok/s, 11.49 ms, accept 2.232`. Both runs were clean of foreign traffic; the gap is inside
the 2.7% run-to-run spread and points the wrong way. Every leg of the 8 December MTP sweep
therefore ran on the identical NCCL collective path.

## Blocker 3 solved, and the answer is that custom all-reduce is numerically wrong here

The change that got this far is saved as
[sglang-maca-cudart-custom-allreduce.diff](20261208-sglang-maca-custom-allreduce/sglang-maca-cudart-custom-allreduce.diff) — the MACA arm
for `CudaRTLibrary` plus the fine-grained meta-buffer allocation, rendered from the exact-anchor
patcher that applied it. It stays in this research folder and must **not** be moved to
`projects/metax-runtime/patches/`: `apply.sh` applies any `.diff` there, and this one makes the
server produce wrong tokens. It is kept only so the next person does not have to rediscover the
mapping before hitting the same wall. The live wheel is pristine — the diff was re-derived against
the installed files and every anchor still matched, which is the revert's proof.

MetaX had already done this port. `flashinfer/comm/cuda_ipc.py`, in the installed wheel, is a
copy of the same vLLM `CudaRTLibrary` with `find_loaded_library("libmcruntime")` and every
`cuda*` name replaced by its `mc*` equivalent. That answers the mapping question outright:

- SGLang's `CudaRTLibrary` binds exactly ten symbols — `cudaSetDevice`,
  `cudaDeviceSynchronize`, `cudaDeviceReset`, `cudaGetErrorString`, `cudaMalloc`, `cudaFree`,
  `cudaMemset`, `cudaMemcpy`, `cudaIpcGetMemHandle`, `cudaIpcOpenMemHandle` — and
  `libmcruntime.so` exports all ten under a strict `cuda` → `mc` prefix rename.
- The handle is safe by luck. `MC_IPC_HANDLE_SIZE` is **80** bytes
  (`/opt/maca/include/mcr/mc_runtime_types.h:167`), not the 64 of CUDA, and MetaX's own port
  declares its ctypes struct as 80. SGLang declares `cudaIpcMemHandle_t` as `c_byte * 128`
  (`cuda_wrapper.py:34`), which is larger than either, so `mcIpcGetMemHandle` cannot overrun it
  and the by-value pass to `mcIpcOpenMemHandle` still presents the first 80 bytes.
- One real hazard, documented by MetaX in that same file: `mcMalloc` memory "is not guaranteed to
  provide multi-card L2 read/write coherency, which vLLM custom allreduce barrier flags require",
  and their workaround is `mcExtMallocWithFlags(..., mcDeviceMallocFinegrained)`. SGLang's barrier
  flags live in `meta_ptrs`, which `create_shared_buffer` allocates with plain `cudaMalloc`
  (`custom_all_reduce.py:155`). This mirrors the existing HIP arm, where the comment at
  `custom_all_reduce.py:126` says meta buffers "need to be 'uncached' for signal on MI200".

The patch therefore had two parts: a MACA arm in `cuda_wrapper.py` (library name, `cuda*` → `mc*`
lookup, and a `cudaMallocFineGrained` helper), and `fine_grained=_is_maca` for the meta buffer
only, with the `_is_musa` zeroing extended to MACA. Out of process, every piece worked:
`is_maca()` True, the runtime resolved to `/opt/maca-3.10.1/lib/libmcruntime.so`, all ten symbols
bound, and both plain and fine-grained allocations returned handles.

**In the server, custom all-reduce engaged, and the model's output became garbage.** Engagement is
not in doubt. `register_graph_buffers` only runs inside `CustomAllreduce.capture()` when the
communicator is live, and its log line appeared six times, up to `Registering 546 cuda graph
addresses`; the run before it, on the same wheel without this patch, logged that line **0** times
and `Setup Custom allreduce failed` **16** times. This run logged it 0 times. Decode CUDA graphs
captured cleanly at `bs=[1, 2, 4, 8, 16, 31]` and the server reached READY in 145 s with no
traceback.

The outputs were wrong from the first token. A greedy request for five fixed words returned 64
reasoning tokens of `'!!!!!!!!...'` and empty content, and the arithmetic smoke test never
terminated, logging `accept len: 1.00, accept rate: 0.00` — every draft token rejected, which is
what a numerically wrong collective looks like when a draft head and a verifier both read it.

So the AOT `mcoplib` kernels are reachable, they run, and they do not compute the right answer on
this build. The three loading blockers were all real and all fixable; the fourth is correctness,
and it is not something a wrapper can patch around. Candidate causes, none tested: the fine-grained
flag is necessary but not sufficient for the barrier protocol; the 80-byte handle carries
`crossHandle` fields (`hostId`, `index`, `pcieBarAddr`) that the vLLM-shaped C++ does not
populate; or the kernels in `mcoplib` expect MetaX's own calling convention rather than the
upstream one. Anything further belongs with MetaX, not in site-packages.

All three files were restored from their backups (`cuda_wrapper.py`, `custom_all_reduce.py` and
the earlier `custom_all_reduce_utils.py`), and the instance now runs the stock wheel with no
`SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2` override. Custom all-reduce is off again, by NVML, as it was
before any of this.

### GPU#3 took an uncorrectable MetaXLink error during this experiment

After the patched server was stopped, **no new process could create a DMA queue**: a bare
`torch.ones(1024, device="cuda:0")` failed with
`[mxkwCreateQueueBlock]ioctl create queue block failed -1` and
`Device::acquireQueue: mxc_queue_acquire failed!`.

`mx-smi --show-unavailable-reason` names the cause: GPU#3 reports
`Metaxlink AER UE on port : 3`, and `mx-smi mxlk --show-aer -i 3` counts **metaxlink3 UE = 1**,
with every other port on every other card at 0. Per-card isolation
(`MACA_VISIBLE_DEVICES=<n>` with a trivial allocation) shows GPU 0, 1, 2, 4, 5, 6 and 7 healthy
and **GPU#3 unusable**. All seven of its ports still report `up` and its state is `enabled`, so
this is a latched uncorrectable error, not a downed link. `mx-smi mxlk --show-event` needs
privileges this container does not have.

The link is the GPU#3 ↔ GPU#0 one: `mx-smi mxlk --show-peer -i 0` maps GPU#0's link 3 to GPU#3.
GPU#3 was also the first rank to `SIGSEGV` once the GPUs were free. The error was already latched
before any interconnect benchmarking ran — the benchmark's very first host-to-device copy failed —
so the benchmark found it rather than caused it. What remains is circumstantial but pointed: the
only workload between a healthy server and this state was custom all-reduce writing peer memory
through IPC handles with the barrier protocol described above. It is not proof, and the error
counter does not say which transaction raised it.

Consequence for the instance: the GLM profile needs all eight cards (`tp_size 8`, `dcp_size 8`),
so **the server cannot start** while GPU#3 is unavailable. The RAM keeper for the staged checkpoint
(PID 8743) stayed alive throughout, so the checkpoint does not have to be staged from shared
storage again.

Neither in-place recovery is available from inside this container. Both were tried:

| Attempt | Result |
| --- | --- |
| `mx-smi mxlk --clear-event 3 -i 3` | `GPU#3 clear-event Permission denied` |
| `mx-smi --flr -i 3` | `GPU#3 Function level reset Sysfs error: Read-only file system` |

The reason is the container itself: `/sys` is mounted `sysfs (ro,nosuid,nodev,noexec,relatime)`, so
a function-level reset cannot be written, and the MetaXLink event registers need a privilege this
container does not hold — the same `Permission denied` that `mx-smi mxlk --show-event` returns.
After both attempts the state was unchanged: `metaxlink3 UE` still 1, GPU#3 still failing to
allocate, the other seven still healthy. Recovery therefore needs the platform's management panel
or the staff.

One reporting trap worth recording: `mx-smi topo -m` shows `MX` for all 56 pairs even while GPU#3
is unavailable, because the matrix reports link *type*, not link health. Use
`mx-smi --show-unavailable-reason` and `mx-smi mxlk --show-aer` to judge health. The same listing
gives the NUMA split: GPU0–3 on node 0, GPU4–7 on node 1.

## Interconnect figures, from the vendor's own tool

This corrects an earlier claim in this document that `mx-smi` cannot report MetaXLink. This
`mx-smi` build (2.3.1) does: `mx-smi --show-metaxlink-bandwidth` gives live
per-link RX/TX rates, and the `mx-smi mxlk` subsystem has `--show`, `--show-peer`,
`--show-bandwidth` and `--show-traffic-stat`.

`mx-smi mxlk --show -i 0` reports **seven** MetaXLink ports per card, each **32 GT/s at x16**, and
`mx-smi mxlk --show-peer -i 0` maps GPU#0's links 1–7 to GPU#4, #7, #3, #1, #6, #2 and #5 — one
dedicated port per peer, so the mesh is point-to-point with no switch. At PCIe-Gen5 signalling
that is about 64 GB/s per port per direction, hence roughly 448 GB/s per card per direction and
**896 GB/s bidirectional** — the figure from the original tip, now derivable from vendor-reported
speed and width rather than quoted. It is still a link-rate derivation, not a measurement.
Measured all-reduce and peer-copy bandwidth is in
[projects/server-audit/benchmarks/interconnect.md](../../results/20261024-c550-host-microbenchmarks/interconnect.md).

## Baselines to beat

From the 8 December MTP sweep on this same instance, one client, 400-word prompts, 512-token
output cap, 16 requests, no other traffic on the endpoint. Per-request decode is `1 / TPOT p50`;
TPOT excludes time to first token.

| Configuration | TPOT p50 | Per-request decode | Total output |
| --- | ---: | ---: | ---: |
| No speculation (`SPEC=0`) | 17.40 ms | 57.5 tok/s | 56.1 tok/s |
| NEXTN 2 steps, top-k 1, 3 draft tokens | 11.43 ms | 87.5 tok/s | 83.8 tok/s |

Collective time is a fraction of each decode step, so the expected gain is single-digit percent
at best. Run-to-run spread on this server has been measured at 1.8% in throughput and 2.7% in
TPOT between two runs of one unchanged configuration, so a claim under about 3% needs repeats.

## Other zero-patch candidates for the same batch-1 ceiling

- `--enable-fused-moe-sum-all-reduce`. Present in this wheel (`server_args.py:2020`, help "Enable
  fused moe triton and sum all reduce.", default `False`, namespace `exec.moe`).
  `projects/glm/evidence/optimization-research-20261029/report-optimizations.md:67` flagged it as
  present but untested. No patch, one restart. What it actually does, read on the instance:
  `layers/moe/moe_runner/triton_utils/fused_moe.py:1350` zeroes `out_hidden_states` and points the
  second MoE GEMM's output at that buffer, so the per-expert combine is summed in-kernel instead of
  in a separate pass before the all-reduce. Four conditions gate it at `fused_moe.py:869`: not
  `no_combine`, **`topk > 2`**, and none of `int8_w8a16` / `int4_w4a16` / `fp4_w4a8` (this
  checkpoint is W8A8, not W8A16, so that exclusion should not bite). It is a **Triton MoE runner**
  path, and the live server logs `moe_runner_backend=auto`, resolved at runtime — whether `auto`
  lands on Triton under MACA is **not verified**, and if it does not, the flag is inert and a null
  result would say nothing about the idea. It is reachable for this model: `models/glm5_next.py:112`
  imports `DeepseekV2MoE as Glm5NextMoE` (and `DeepseekV2AttentionMLA` at `:110`), so the
  `deepseek_v2` MoE code is what serves GLM-5.3-Flash. One interaction to respect: at
  `models/deepseek_v2.py:1717` the flag reads `if get_exec().moe.enable_fused_moe_sum_all_reduce:
  return False`, so turning it on **disables** MetaX's `MX_FUSE_MOE_SUM_ADD` fused sum+add. Nothing
  is lost today, because `environ.py:739` defaults `MX_FUSE_MOE_SUM_ADD` to `False` and the profile
  does not set it — but the two are mutually exclusive by design, so never enable both.
- `MX_FUSE_MOE_SUM_ADD=1`, MetaX's own fused shared-expert sum+add, and the other half of that
  mutual exclusion. `environ.py:739` defaults it `False` and the GLM profile does not set it, so
  today it is off. It folds the shared-expert output into the top-k reduction instead of adding it
  afterwards (`layers/moe/token_dispatcher/standard.py:77` carries the `shared_output` field it
  uses). A separate zero-patch leg from the flag above, and it must be tested separately, never
  together.
  **It is not the runner-independent alternative it looks like.** `_can_fuse_moe_sum_add`
  (`models/deepseek_v2.py:1696`) ends with `runner.runner_backend.is_triton()` and a bfloat16
  check, so like `--enable-fused-moe-sum-all-reduce` it is **inert unless `moe_runner_backend=auto`
  resolves to Triton**. The same unverified precondition gates both, which means one experiment
  settles whether either is worth running: log the resolved runner backend first. Its other gates
  are `top_k > 1` (expert top-k is 8 here, fine), no A2A MoE, `num_fused_shared_experts == 0`, not
  `_shared_expert_tp1`, no `apply_router_weight_on_input`, no routed-scaling fusion in top-k, and
  not inside a piecewise CUDA graph — none of which has been checked against the live server.
- `MX_ENABLE_KDA_PROJECTION_FUSION=1`. The GLM profile pins it to `0`
  (`models/glm-5.3-flash-w8a8-int8-v2-sglang.env:18`, inside `SGLANG_ENV+=(...)`) and the
  1 December run set `0` as well, but **no record says why**. `environ.py:727` defaults it to
  `False`, so the `0` only restates the default; `1` opts into a non-default MACA fusion of the KDA
  projections. Find the reason before flipping it; it may be hiding a correctness or stability
  problem, and it touches the same linear-attention path as `--enable-linear-replayssm-spec`, which
  this profile has on. It is also the one candidate here that **cannot** be passed through
  `EXTRA_ARGS`: it is an environment variable, the profile hardcodes it, `dsctl.sh` builds
  `senv=("${SGLANG_ENV[@]}")` with no override hook, and the server's copy of `dsctl.sh` has no
  `EXTRA_ENV` (that feature is an uncommitted local change). Testing it means editing the profile
  line on the server for the run and putting it back, or syncing `EXTRA_ENV` there first.

## Where the suggestions came from

Two of the leads above came to this workspace as external suggestions pasted into a session on
8 December 2026, not from vendor documentation: that `mcoplib`'s `CMakeLists.txt` compiles
`op/sglang/csrc/allreduce/custom_all_reduce.cu`, that MetaX ships `pymxsml` where upstream wants
NVML, and that `--enable-fused-moe-sum-all-reduce` is worth testing. Each claim that could be
checked on the instance is recorded under "What is verified" with the file it was read from.
Of the figures in those suggestions, 896 GB/s is now derived from `mx-smi mxlk --show -i 0` (see
"Interconnect figures, from the vendor's own tool"), and the all-reduce latency it was standing in
for has been measured directly in
[projects/server-audit/benchmarks/interconnect.md](../../results/20261024-c550-host-microbenchmarks/interconnect.md).
The **90 all-reduces per forward pass** is still unverified: every per-pass figure that uses it
scales linearly with it, and only a profile or an NVTX trace would settle it.
