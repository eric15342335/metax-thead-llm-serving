# GLM RAM-first inference

Uses the shared `lib/ram_stage.py` (written for DeepSeek) unchanged and the image's frozen
GLM SGLang launcher. The DeepSeek vLLM controller targets different hardware and
is not used to serve GLM.

Checkpoint source:
`$MODEL_STORE/glm-5.3-flash-w8a8-int8`.

Remote working directory: `/root/glm-ppu-validation`.

## Current attempt, 28 October 2026

- SSH port: 31317. Eight PPU-ZW810 cards, 96 GiB each.
- RAM directory: `/root/glm-ppu-validation/model-ram-glm-20261028`.
- Copier/keeper: `ram_stage.py`, unchanged SHA256
  `5b41ffd9ac301cd14053e69a736c9082be11a37e4b9b57c51a5855e886a2dcc4`.
- Copy log: `ram-stage-20261028.log`. Wait for `READY` and the READY JSON.
- Launch log: `inference-ram-20261028.log`.
- Keep the copier process alive during loading and serving. After a restart,
  stale links do not constitute a live RAM checkpoint; stage into a fresh directory.

## Authorized adaptation

The frozen launcher rejects links whose resolved file escapes the model folder.
The existing RAM copier intentionally links to its keeper's sealed memfds.
User approved a narrow adaptation on 28 October 2026.

`scripts/launch_from_ram.py` imports the existing image gate and launcher, without
editing either. It validates READY against the image's original checkpoint receipt.
Its file guard requires the live keeper's exact source and destination arguments,
links belonging to that PID, memfd backing, and all four Linux file seals.
The vendor's full checksum verification, hardware checks, collectives checks, and
launch command remain enabled. New caches and launch records go under `/root/`.

After READY, launch with the SDK sourced:

```bash
source /usr/local/PPU_SDK/envsetup.sh cuda
python3 -B /root/glm-ppu-validation/launch_from_ram.py \
  /root/glm-ppu-validation/model-ram-glm-20261028
```

The saved profile uses TP8, W8A8 INT8, BF16 KV, a 1,048,576-token context,
vendor MHC PRE/POST, and no MTP. API model alias is `model`, port 8000.
The saved launcher binds `0.0.0.0`; access control remains the platform's responsibility.

Local validation of the adaptation: Ruff/import sorting/format, Pylint, strict mypy,
pyscn, and the guard unit test. This does not certify all vendor code. Record
live health and generation results separately.

## Container shared-memory workaround

The container exposes only 64 MiB at `/dev/shm` and lacks `CAP_SYS_ADMIN`.
Remounting failed; private-namespace tmpfs mounting also failed. `SHM_DISABLE=1`
does not remove PCCL's separate proxy operation pools, about 10.65 MB per rank.
Both default socket fallback and loopback probes failed.

An isolated copy of `/usr/local/pccl/lib/libpccl.so.2.2.1` redirects the literal
`/dev/shm` path to the equal-length private directory `/root/pc`. Installed libraries
remain unchanged. This is an unsupported binary compatibility adaptation; IPC
uses ordinary mmap-backed files and can have different performance from tmpfs.
The variant is scoped to processes selecting it through `LD_LIBRARY_PATH`.
No automatic checkpoint/cache cleanup is performed.

- Original SHA256: `3f4eff5667e8065d940242085b570da9a8d6651222b014631eab0b4fd3831362`.
- Variant SHA256: `99c91a1729b73fbdf668e20e6ee96e067c1f7cee21006da67807aeaac365de64`.
- Variant directory: `/root/glm-ppu-validation/pccl-root-ipc`.
- Reversing the path substitution reproduced the original library byte-for-byte.
- Existing eight-card collectives probe passed on all ranks with the correct sum 36:
  `/root/glm-ppu-validation/collectives-root-ipc-20261028/receipt.json`.
- No SHM-disable or loopback settings were needed in that passing probe.

To select the tested copy, after sourcing the SDK and before the launch command:

```bash
export LD_LIBRARY_PATH=/root/glm-ppu-validation/pccl-root-ipc:$LD_LIBRARY_PATH
```

Inference retry log: `/root/glm-ppu-validation/inference-root-ipc-20261028.log`.

## Live validation, 28 October 2026

Full launch with the isolated PCCL copy succeeded. Server PID53840 and RAM keeper
PID4273 were left alive. `/health` returned HTTP 200; `/v1/models` exposed alias
`model` with configured `max_model_len` 1048576. The image's existing
`http_smoke.py` returned `1加1等于2。` in 0.893 s and wrote
`/root/glm-ppu-validation/smoke-root-ipc-20261028.json`.
This validates a short real-checkpoint generation, not 1M correctness, concurrency,
or the performance impact of the IPC workaround.

The isolated copy was created with the existing `sed` utility, replacing the
equal-length byte string `/dev/shm` with `/root/pc`. It was written as
`pccl-root-ipc/libpccl.so.2`, with `libpccl.so` linked to it for the NCCL wrapper's
dynamic loader. Reversing that substitution and comparing with `cmp` established
that no other bytes changed. Recreate only from the exact original SHA above;
never patch the installed library or reuse the substitution on a different build.
