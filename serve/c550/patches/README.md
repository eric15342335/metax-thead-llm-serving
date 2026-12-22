# Patches for the MetaX inference wheels

Each patch here is pinned to one wheel version, because it edits that wheel's Python files in place.
Check the version before applying, and re-check it after any runtime upgrade.

| Patch | Target | Fixes |
| --- | --- | --- |
| `sglang-dcp-norope-kv.diff` | sglang `0.5.19+512ddff883.maca3.10.1.13` | GLM-5.3-Flash with `--dcp-size` crashes under concurrent load (`Xnack Error/ATU Fault`) and hangs after ~250k prompt tokens. Port of sgl-project/sglang#36989; the file's own header explains every deviation |
| `sglang-token-ids-logprobs-list.diff` | sglang `0.5.19+512ddff883.maca3.10.1.13` | A request for the logprobs of specific token ids kills every rank with `AttributeError: 'list' object has no attribute 'tolist'`. The field holds lists or tensors by design, as its own type says; the file's header has the trace |
| `sglang-glm5next-final-layer-capture.diff` | sglang `0.5.21` | A DSpark or DFLASH draft that asks for the output of GLM-5.3-Flash's last layer gets nothing, because capture index `end_layer` is one past the decoder loop. The published draft asks for layer 44 of 45, so five of six features arrive and it dies with `DFLASH target_hidden feature dim mismatch ... got shape=(34, 20480)`. Nine other models in the tree already carry the post-loop capture this adds |
| `sglang-mqa-maca-smem.diff` | sglang `1.0.0` | The QSA indexer's TileLang prefill kernels fail to compile on the C550: `_prefill_num_stages` sizes the pipeline against gfx942's 64 KiB LDS alone, but MACA enforces the same 64 KiB per-workgroup ceiling, so the default 3 stages request 81920 B and MCR rejects the kernel. The fix admits MACA into the wheel's own sizing ladder (3, 2, 1 — deepest that fits). Already inside the 1.0.0 wheel cut from the patched tree, so `apply.sh` reports APPLIED there |
| `sglang-topk-softmax-bias-fp32.diff` | sglang `0.5.21` | First MoE layer kills every rank: the softmax branch of `fused_topk` passes `None` as the bias to the MetaX vendor kernel `mcoplib` `moe_fused_gate`, which asserts `bias.dtype == torch.float32` unconditionally. On MACA the patch passes the real `correction_bias` cast to float32, falling back to a zeros tensor only when the caller passes none — the same fallback the function's own sigmoid branch uses (non-MACA keeps passing `None`). Cut against 0.5.21; the 1.0.0 tree still passes `None` at the same call site, so check the kernel contract before porting there |
| `sglang-glm5next-quant-ignore.diff` | sglang `1.0.0` | GLM-5.3-Flash with a compressed-tensors checkpoint dies in weight load (`Unsupported copy between dtypes: target int8, loaded bfloat16`): the loader rewrites the checkpoint's `quantization_config.ignore` into attach-path names while the modules are constructed under the HF name, so nothing is ignored and every bf16 module is built int8. On MACA the patch keeps the original names beside the rewritten ones (filtering `None` in both ignore lists) |
| `sglang-flashinfer-fast-decode-plan.diff` | sglang `1.0.0` | NEXTN kills all 8 ranks at draft worker construction (`ImportError: cannot import name 'fast_decode_plan' from 'flashinfer'`, through `eagle_worker_v2.py:15`), because 1.0.0 imports the name unconditionally and the MetaX flashinfer fork tops out at 0.2.6, which predates it (flashinfer v0.4.0); there is no newer MACA build to upgrade to. Port of the 0.5.21 fork's own fix: `_is_maca` import guard, a `_maca_fast_decode_plan` shim ABI-matched to the 0.2.6 wheel, `backend=`/split-kv kwargs withheld on MACA, and `NotImplementedError` on MACA if any multi-item scoring pointer is non-`None` |
| `sglang-qwen4-moe-alias.diff` | sglang `0.5.21` | Model-support addition, not a defect fix (maintainer's call whether a wheel patch set carries a new model alias): aliases `qwen4`/`qwen4_moe` checkpoints onto the Qwen4-Exp config classes so the Qwen4-35B-A3B checkpoint serves on the `qwen3_5` stack. Verified serving at TP=2 with cuda graphs on; the file's header lists what each touched file gains |
| `sglang-mqa-logits-cached-free-mem.diff` | sglang `0.5.21` | The DSA indexer sizes its fp32 logits scratch from `torch.cuda.mem_get_info()` alone, which ignores the memory the PyTorch caching allocator holds reserved but unused. With several long-context requests in flight the budget fell to about one row, so the indexer ran 4096 one-row chunks per layer and a 4096-token prefill chunk took 20 s instead of 0.6 s. Not applied: it counts memory the allocator cannot hand out (fragments, CUDA graph pools), and on 14 December 2026 a 480 MiB logits chunk it sized ran a C550 out of GPU memory and stopped the server. Upstream main has the same code |
| `sglang-glm4v-cpu-jpeg-decode.diff` | sglang `1.0.0` | Every image request on a GLM-V server hangs after the first JPEG: `load_image` hands JPEG bytes to torchvision's `decode_jpeg(device="cuda")` whenever the processor's `gpu_image_decode` is true, and MACA's nvjpeg shim wedges the two multimodal preprocessing threads (31070 at 2026-12-16 00:04:17, 31009 at 01:24:39; both then timed out on a 1x1 PNG while text answered in 0.32 s). `Glm4vImageProcessor` serves `Glm5NextForConditionalGeneration` and takes the default `True`; eleven processors in the same folder already set it to `False`, DeepSeek v4.1 among them. There is no CLI flag or env var for it, so the override has to be a patch |
| `sglang-dsv4-index-logits-int8.diff` | sglang `1.0.0` | DSv4 INT8 indexer: the decode path raises `ImportError` on `support_cvt_fp4`, which the MetaX deep_gemm build lacks, and the MaCA int8 MQA kernel scores a flattened multi-request batch against every request's kv (pads each request tile back to `ceil_align(max(context_lengths), 64)` so callers get the promised width). Listed in the DSv4 profile's `SGLANG_PATCHES` |
| `sglang-dsv4-scoring-decode-memory.diff` | sglang `1.0.0` | DSv4 indexer memory: a 2 GiB prefill score tile that runs out of memory at 128K, a 5.91 GiB per-row slot table at 768 verify rows, and a crash when DeepGEMM schedules are row-chunked (a list handed to the kernel). Listed in `SGLANG_PATCHES` |
| `sglang-dsv4-eager-metadata-bound.diff` | sglang `1.0.0` | DSv4 eager metadata sized to the 1,048,576-token capture bound: eager decode and verify steps allocate page tables for the whole context. Eager steps now use the live batch length; capture, replay and early verify keep the bound. Listed in `SGLANG_PATCHES` |
| `sglang-dsv4-int8-decode-oob.diff` | sglang `1.0.0` | DSv4 INT8 decode corruption on MACA: `int8_paged_mqa_logits` leaves columns `>= lens` uninitialized (NaN/garbage), so `FullTopKIndexer._torch_decode` (`scores.topk(512)`) and `DenseBlocksBackend.publish_decode` (`select_candidate_block_ids`) pick out-of-bounds slots and blind layers 2–19 and 24–39. Routes `FullTopKIndexer._torch_decode` through `topk_transform_paged` and masks `d.scores` past `d.lens` to `-inf` before `select_candidate_block_ids`. Listed in `SGLANG_PATCHES` |
| `sglang-dsv4-int8-schedule-group.diff` | sglang `1.0.0` | DSv4 INT8 CUDA-graph verify corruption on MACA with DSpark (`rows_per_request > 1`): `PagedIndexerMetadata` builds `deep_gemm_metadata` with `lens.view(-1, group)` (scheduling only `0..num_reqs-1`), while `decode_scores` calls `int8_paged_mqa_logits` with `next_n=1` (`bs = num_reqs * group`). Inside CUDA graphs the flat-walk kernel consumes the `group=4` schedule verbatim, leaving 75% of verify rows uncomputed (NaN/garbage) at long context. Builds the schedule with `group=1` on MACA INT8. Listed in `SGLANG_PATCHES` |
| `sglang-mooncake-mla-dedup-staging.diff` | sglang `1.0.0` | Opt-in 1x MLA main-KV send for Mooncake TCP PD (`SGLANG_MOONCAKE_MLA_DEDUP_STAGING=1`). Defaults: `DIRECT_TCP=1`, `TCP_LANES=4`, `RECV_BOUNCE=1`, `4 MiB` chunks. P0 stripes each gathered chunk across persistent data sockets; D0 receives each nonzero offset slice into a private, nonzero-stamped/pre-touched 128 MiB `bytearray` per connection, copies into `mv[offset:offset+nbytes]` of the `/dev/shm` slot, and ACKs only after that copy; the commit socket publishes only after all lane ACKs. `RECV_BOUNCE=0` rolls back to direct receive into the shared mmap; `DIRECT_TCP=0` falls back to Mooncake `_transfer_data` (`TCP_STRIPES=8`, `HOST_STAGE=0/1`). Skips D0 HBM staging/D2H; keys `/dev/shm` by `os.getppid()` and atomically publishes `ready_ring.bin` after creating/pre-faulting `slot_*.bin`. Leaves `SWA_RING`, `DSV4_REQUEST_STATE`, and `aux` on Mooncake TCP. |
| `dspark-unquantized-mtp-weights.diff` | vllm-metax-plugin | Unquantized MTP weights in DSpark checkpoints |

Each patch names the wheel it was cut against in a `sglang-version:` line in its own header, and
`apply.sh` reads that line and refuses any other build. The two sglang patches cut against 0.5.19 predate
the line, so a patch without one is treated as targeting 0.5.19.

`sglang-qwen4-moe-alias.diff` is a model-support addition rather than a defect fix. Whether a wheel
patch set should carry a new model alias is a judgment call for the maintainer; it is included
because it is what let the Qwen4-35B-A3B checkpoint serve on the 0.5.21 image at all, and the
`results/` run set that depends on it is part of the same contribution. The alias rewrites every
`qwen4`/`qwen4_moe` config on all hardware, so a future qwen4 checkpoint that diverges from
Qwen4-Exp would load with the wrong config without an error.

Where the patched file sits depends on the image. The 0.5.19 wheel installs into site-packages. The
refreshed 0.5.21 image is an editable install, so `apply.sh` lands in the source tree at
`/root/maca-refresh/sglang-src/python/` instead; that tree is inside the saved image, so a patch
applied there survives a restart but not a rebuild from the vendor image.

Apply with `apply.sh`, which checks the wheel version, does nothing when the patch is already in
place, and syntax-checks every file it touched:

```
bash apply.sh sglang-dcp-norope-kv.diff
bash apply.sh --check sglang-dcp-norope-kv.diff
bash apply.sh --reset
```

Before modifying a file for the first time, `apply.sh` saves a pristine copy in
`<site-packages>/.sglang-patch-state/orig/` and records each applied diff in
`.sglang-patch-state/applied/<name>.diff`. When a patch file is updated later and conflicts with
the previously applied copy, `apply.sh` automatically reverses the recorded prior diff and reapplies
the new one (rolling back if the new patch fails to apply or compile). If the recorded copy cannot be
reversed, it also tries any shipped `<stem>.prev*.diff` snapshots (for example,
`sglang-dsv4-index-logits-int8.prev.diff`); it restores the version it actually reversed if the update
fails to apply or compile. Run `bash apply.sh --reset` to restore every backed-up original file when
you need to reapply the full patch set cleanly without rebuilding the image.

Run the `--check` form before starting a profile with `DCP_SIZE`; `dsctl.sh start` runs it and refuses
to start when it fails. Unpatched, DCP crashes within minutes under concurrent load, with every GPU
reporting `Xnack Error/ATU Fault` in `set_mla_kv_buffer_kernel_norope`, and a single long prompt
hangs after about 250k prefill tokens. The `--check` form prints `APPLIED` or `NOT APPLIED` and exits non-zero for
the second. The patch lives in site-packages, so rebuilding the instance drops it: apply it again
after every rebuild.

`apply.sh` applies with `git apply`, which has no fuzz setting: every hunk must match its context
exactly (`--ignore-whitespace` only relaxes whitespace, for the CRLF wheel files). GNU `patch` at
`--fuzz=0` also applies all three `sglang-dsv4-*.diff` files cleanly, so a fuzzy match is not a risk
here. The reverse dry-run is what tells a patched install from an unpatched one.

Two tests cover the arithmetic the patch relies on. `python test_dcp_remap.py` checks the DCP slot
rules and the index-K size: the virtual range tops out at `(size + page) * dcp`, so the side buffer
needs `(size + page) * dcp - page`, which is 2,040,768 rows where the upstream PR's `size * dcp`
gives 2,040,320 — 448 short. `python test_dsa_remap.py` checks the sparse-extend index remap against
a brute-force layout on 200 random batches, including empty prefixes; it needs torch, so run it on
the server.

## DCP does not work on sglang 0.5.21, and the 0.5.19 patch does not port

Measured at `--dcp-size 4`, TP=4, on the refreshed 0.5.21 image. `--dcp-size` above 1 cannot reach a
single forward pass with the `dsa` attention backend, which is the backend GLM-5.3-Flash forces:

```
  File ".../models/deepseek_common/attention_forward_methods/forward_mla.py", line 815, in forward_absorb_core
    attn_output, lse = self.attn_mqa_for_dcp_decode(
ValueError: not enough values to unpack (expected 2, got 1)
```

`forward_mla.py:813` selects that call from `is_dcp_mla_decode_phase()` alone, which tests only
`dcp_enabled` and the forward mode, then unpacks two values. Only the `flashmla` backend returns an
LSE; `dsa` returns one tensor. The sibling call site at `forward_mla.py:852-867` carries the test
that is missing here, `current_attention_backend == "flashmla"`. Because the predicate covers
`is_decode()` as well as `is_target_verify()`, this fires on any DCP decode, with or without
speculative decoding, and with or without CUDA graphs: turning graphs off only moves the crash to
the first real decode.

Guarding that line is not enough to make DCP safe, because the two write-path defects the 0.5.19
patch fixed are still present:

- `kernels/ops/kvcache/mla_buffer.py`: `set_mla_kv_buffer_kernel_norope` takes no `DCP_RANK` or
  `DCP_WORLD_SIZE` and applies neither `loc % dcp_size == rank` nor `loc // dcp_size`. The rope
  variant beside it does both. `_set_mla_kv_buffer_impl` launches the norope kernel and returns
  before the DCP-aware launch, discarding the arguments. GLM-5.3-Flash has `qk_rope_head_dim: 0` in
  the real config, so this is its live path, and the bound check admits locs up to
  `(size + page_size) * dcp_size` which are then written raw into a buffer of `size + page_size`
  rows. That is the same overflow that produced `Xnack Error/ATU Fault` on 0.5.19.
- `memory_pool.py`: `index_buf_size` still defaults to `size`, and no caller passes the widened
  value, so the DSA index-K side buffer is short by the `(size + page_size) * dcp_size - page_size`
  margin.

The read side is restructured rather than missing: `dsa_backend.py` contains no `dcp` references at
all, and reads now go through `srt/mem_cache/kv_index_translator.py`, whose `translate_dcp_read_ids`
applies `widened // dcp_size` without the owner filter the 0.5.19 patch used. Whether that is sound
by some other mechanism is unresolved, because the crash above happens before any DCP read runs.

So `sglang-dcp-norope-kv.diff` needs rebasing, not reapplying: its kernel and `index_buf_size`
hunks still describe real defects, while its `dsa_backend.py` hunks target code that no longer
exists. Until that work happens, run this image with DCP off. A short prompt passing under
`--dcp-size 1` says nothing about DCP's safety.

## When a long prompt stops making progress

Symptom: prefill advances at a normal rate, then the server emits no further `Prefill batch` or
`Decode batch` line, and after `watchdog_timeout` seconds every rank exits.

Run `lib/longctx_probe.sh` on the server. It takes the prompt lengths and nothing else, because
every model and engine setting comes from the profile `dsctl.sh` loads:

```
cd /root/deepseek-w8a8
MODEL=glm-5.3-flash-w8a8-int8-v2-sglang DCP_SIZE=8 GPU_MEM_UTIL=0.74 \
  bash lib/longctx_probe.sh --lengths 128000,256000,1000000
```

It starts the profile if it is down, sends one retrieval prompt per length, checks each answer
against the records the prompt dataset planted, and stops the server at the end. Exit status 0 means
every length answered correctly. Bisect with the length list: the failure point is usually exact and
names the buffer that overflows. GLM-5.3-Flash stopped after 249,833 tokens every time, and the
per-rank MLA cache held 255,040 slots; a number that close to a buffer size is the answer.

When a length stops making progress the probe separates the two cases, which look identical from
outside:

- **`raised after Ns idle`** - the engine threw and is unwinding. The printed error is the
  diagnosis. GPUs read 0% in `mx-smi` here.
- **`stalled Ns with no exception`** - a kernel is still running, so the fault is on the device, and
  GPUs read 100%. The probe records each rank's Python stack by sending SIGABRT to every
  `sglang::scheduler_TP*`, which makes SGLang's `faulthandler` print it to the server log. py-spy
  and SGLang's own watchdog dump cannot do this: these containers have no `CAP_SYS_PTRACE` and
  `ptrace_scope` is 1, so both fail with "Permission denied".

Expect those stacks to point at the wrong line. Every rank sits on whichever line next reads a GPU
value into Python (for GLM-5.3-Flash, `int(query_start_loc[-1])` in the KDA backend), which is only
where the CPU waits for the queue. The broken kernel was launched earlier and the stack cannot name
it. To name it, re-run that one length with synchronous launches, as the probe's own output
suggests:

```
MACA_LAUNCH_BLOCKING=1 CUDA_LAUNCH_BLOCKING=1 MODEL=... DCP_SIZE=8 \
  bash lib/longctx_probe.sh --lengths 256000
```

Both variables are needed: `libmcruntime.so` and `libmxc-runtime64.so` read the MACA name, and the
CUDA compatibility layer `libruntime_cu.so` reads the CUDA one. The runtime then prints the failing
`kernelName` and a `trapType`, where `Xnack Error/ATU Fault(0x8)` is an out-of-range access. This is
the step that turns a hang into a one-line diagnosis, so reach for it as soon as the probe reports a
stall with no exception.

## Checking a kernel against DCP

Decode context parallelism shards the KV cache across ranks, and SGLang expresses that in the slot
numbers rather than in the tensors. Any kernel that writes the cache must honour the same rule, and
several in this wheel do not.

The allocator hands out *virtual* slots in `[0, (size + page_size) * dcp_size)`, with a 512-token
page. A per-rank buffer has only `size` slots. So a writer must keep the slots it owns,
`loc % dcp_size == rank`, and divide: the physical slot is `loc // dcp_size`. A reader must
translate its page table the same way. Sizing a side buffer from `size` alone is also wrong; it has
to cover the virtual range, which is `(size + page_size) * dcp_size - page_size`.

When a kernel ignores this it does not fail at startup. It writes past the end of its buffer only
once a prompt is long enough to reach a slot number above `size`, which is why this class of bug
looks like a length-dependent hang. Before enabling `--dcp-size` for a new model, grep the writers
its attention path actually calls for `DCP_WORLD_SIZE`, and treat a writer without it as broken.

## Measured envelope: GLM-5.3-Flash W8A8, 8x C550, `--dcp-size 8`

Reproduce with the probe command above. With the patch applied and `GPU_MEM_UTIL=0.74` (0.78 leaves
too little room for MCCL buffers and fails on an 8 MB all-gather):

| Prompt | Result |
| --- | --- |
| 128,287 tokens | Correct, first answer after 26.0 s |
| 256,140 tokens | Correct, 43.4 s; this length hung before the patch |
| 2 x 64k concurrent | Both correct, 21.4 s for the pair |
| 320,000 tokens | Correct, 61.9 s |
| 384,000 tokens | Correct, 68.4 s |
| 448,000 tokens | Correct, 81.5 s |
| 512,000 tokens | Correct, 95.0 s |
| 576,000 tokens | Correct, 115.0 s; the highest length tested, and the setting for `--context-length` |
| 999,380 tokens | Out of memory, and not in the DCP code: the DSA indexer's `int8_mqa_logits` asked for 2.46 GiB with 1.52 GiB free, after about 635k tokens of prefill |

Prefill holds about 5,300 input tokens/s from 128k to 576k, so the ceiling is memory rather than
time. Two more attempts at 1,048,576 failed differently: chunk 2,048 ran out of memory at 768k, and
chunk 1,024 took a segmentation fault at 792k, at 3,918 and 2,820 input tokens/s. Smaller chunks
cost prefill speed and stopped buying headroom.

HiCache's host tier cannot be combined with `--dcp-size` on this wheel. At `GPU_MEM_UTIL=0.74` it
runs out of contiguous device memory in the DSA indexer; at 0.68 the host backup raises
`IndexError: select(): index 1816 out of range for tensor of size [1816, 11, 1, 8448]` in
`pool_host/dsa.py backup_from_device_all_layer`, one row past the end of the host pool's page table.
That is this same unsharded-index bug on the host side, and the fix belongs in the same place.

That last allocation is roughly `chunked_prefill_size x prefix_length` bytes, so it scales with the
prompt and is the next thing to lower (`MAX_BATCHED_TOKENS`) for prompts past about 650k. The KV
pool itself is not the limit there; it was 58% used.
