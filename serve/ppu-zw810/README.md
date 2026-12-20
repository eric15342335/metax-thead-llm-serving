# GLM-5.3-Flash W8A8 on eight PPUs

Qwen3.8-Flash-Next on the PPU-ZW810 (`qwen3.8-flash-next/serve.sh`): see [its model page](../../docs/models/qwen3.8-flash-next.md).

## One command from the PC

Run in Git Bash from the workspace root:

```bash
bash serve/ppu-zw810/glm-5.3-flash/bootstrap.sh 31317 8000
```

First argument is the SSH port; second is the SGLang API port. Both shown values
are defaults. Uses the existing DeepSeek `xfer.sh` for resumable transfers checked
by size and modification time, and keeps differing remote scripts as dated backups. SSH handles
authentication; credentials are never stored by these tools.
Before transferring, runs Bash syntax/self-tests and the existing PowerShell
Python quality gate plus guard unit test. Requires the workspace's existing
`.venv-benchmark-checks` and PowerShell 7; installs nothing.

This requires the same saved PPU image and completed pinned checkpoint. It does
not provision drivers, install runtimes or download weights. Before starting, it
runs the shared apt package step (see "APT packages" below).

## On the instance

```bash
cd /root/glm-ppu-validation
bash glmctl.sh start
```

`start` finds the existing keeper by exact script/source arguments and waits for READY
if copying. Checkpoint integrity is not verified while copying or loading.
If no keeper exists it stages a fresh copy with the unchanged DeepSeek RAM stager.
It never loads weights directly from shared storage. A stale explicit `RAM_DIR`
fails rather than silently selecting a disk copy.

A matching healthy SGLang server is reused. Otherwise it checks that PCCL 2.2.1 is
installed at its tested path, creates or reuses the isolated IPC-path variant (checked
to differ from the installed library only in that path), sources the vendor SDK and
calls the RAM adapter. The frozen image gate and hardware and collective
preflights still run. It waits for health and runs the
image's arithmetic smoke test. No keeper or server is automatically stopped.

Cold staging took about 14 minutes and cold graph compilation about 14 minutes in
this session, in addition to weight loading. Reusing live RAM
and compiled caches avoids staging and repeated cold compilation. Maximum stage
and startup waits are one hour each. Logs/check receipts go under `logs/`.

Other commands:

```bash
bash glmctl.sh status
bash glmctl.sh stage
bash glmctl.sh test
API_PORT=8001 bash glmctl.sh start
RAM_DIR=/root/glm-ppu-validation/model-ram-glm-20261028 bash glmctl.sh stage
```

API: `http://127.0.0.1:8000/v1`, model `model`. Saved settings: TP8, W8A8,
BF16 KV, context 1048576, MHC PRE/POST, no MTP. The saved launcher binds all
interfaces.

## APT packages

```bash
bash /root/glm-ppu-validation/server-packages.sh
```

The bootstrap runs this before `glmctl.sh start`; it is `lib/server-packages.sh`
in the workspace, shared with the DeepSeek bootstrap. It installs missing admin
tools (`curl`, which `glmctl.sh` needs, plus `ss`, `lsof`, `strace`, `tmux` and
others) and does nothing when all are present. It prevents removals, installs
the dependency upgrades apt needs and records versions in `/root/apt-evidence-STAMP/`. On this Ubuntu 24.04 image it first backs up the deb822 source to
`/root/apt-backup-STAMP/` and points its URIs at
`https://mirrors.aliyun.com/ubuntu/` if they point elsewhere (the saved image uses
T-Head Artifactory), keeping suites, components and the Ubuntu signing key.
Aliyun's official reference: https://developer.aliyun.com/mirror/ubuntu .

## Evidence and limits

See [RAM workflow and investigation](README.md),
[command record](README.md) and `../evidence/`.
The IPC path substitution is an unsupported compatibility patch to an isolated
library copy; the installed SDK is unchanged. Eight-card collectives, real weight
loading, health and short generation passed. Throughput, concurrency, 1M requests
and restart of this exact controller on a fresh instance remain untested.

Local checks: Bash syntax and controller self-test; full repository Python quality
gate and RAM guard unit test. They do not certify all vendor code.

Live controller reuse was tested 28 October 2026: validated keeper4273 and retained healthy server53840 on8000. No restart or checkpoint recopy occurred.

Concurrency-one measurement recipe: `bash measure-c1.sh 8000` (512 output tokens, three sequential requests after warmup). Results and allocation breakdown: [speed and memory](../../docs/reports/20261028-glm-5.3-flash-speed-memory.md).

## GLM RAM-first inference

Uses the shared `lib/ram_stage.py` (written for DeepSeek) unchanged and the image's frozen
GLM SGLang launcher. The DeepSeek vLLM controller targets different hardware and
is not used to serve GLM.

Checkpoint source:
`$MODEL_STORE/glm-5.3-flash-w8a8-int8`.

Remote working directory: `/root/glm-ppu-validation`.

### Current attempt, 28 October 2026

- SSH port: 31317. Eight PPU-ZW810 cards, 96 GiB each.
- RAM directory: `/root/glm-ppu-validation/model-ram-glm-20261028`.
- Copier/keeper: `ram_stage.py`, unchanged SHA256
  `5b41ffd9ac301cd14053e69a736c9082be11a37e4b9b57c51a5855e886a2dcc4`.
- Copy log: `ram-stage-20261028.log`. Wait for `READY` and the READY JSON.
- Launch log: `inference-ram-20261028.log`.
- Keep the copier process alive during loading and serving. After a restart,
  stale links do not constitute a live RAM checkpoint; stage into a fresh directory.

### Authorized adaptation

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
vendor MHC PRE/POST, and no MTP. `glmctl.sh` serves it on port 8000 under the unified request
model id `glm-5.3-flash`, shared with the C550 GLM-5.3-Flash profiles; the vendor launcher's own
default remains `model`.
The saved launcher binds `0.0.0.0`; access control remains the platform's responsibility.

Local validation of the adaptation: Ruff/import sorting/format, Pylint, strict mypy,
pyscn, and the guard unit test. This does not certify all vendor code. Record
live health and generation results separately.

### Container shared-memory workaround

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

### Live validation, 28 October 2026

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

## Launch command record, 28 October 2026

The reproducible success path is `server/bootstrap.sh` -> `glmctl.sh start` ->
the unchanged DeepSeek RAM copier and `scripts/launch_from_ram.py` -> the frozen
image launcher. Source scripts, exact pinned library hashes and test receipts are
kept in this project. Live status inspections are not replayed by the launcher.

### Discovery and verification

- Connected to the updated SSH 31317, checked eight idle PPU-ZW810 96 GiB devices,
  container RAM limit 1502164811776 bytes, absence of existing keepers/servers.
- Read the workspace index, DeepSeek runbook/controller/stager and the previous
  DeepSeek chat. The MetaX/vLLM controller was not used to serve this PPU model.
- Checked the completed pinned 72 file 328697665988 byte checkpoint and frozen
  GLM image entry, contract, helper and archive identities.
- Reused DeepSeek's `ram_stage.py` unchanged, SHA256 recorded in the runbook.
  Started with `nohup python3 -B -u ram_stage.py RAM --source SOURCE`, output in
  `ram-stage-20261028.log`. Each copy independently hashed and sealed, then READY.

### RAM adaptation

The image file guard rejects proc-fd links. After explicit approval, the adapter
added an exception requiring exact keeper/source arguments, live PID, owned
proc-fd, memfd backing, all four seals and pinned READY hashes/sizes. Original
full model hashing and GPU/collective preflights were retained. No vendor script
was overwritten. New caches/state stay under `/root/`.

### Shared-memory investigation and successful workaround

1. Initial launch passed RAM hashes and hardware; eight-rank collectives failed
   allocating 10.65 MB proxy pools in the 64 MiB `/dev/shm` mount.
2. Approved `mount -o remount,size=2G /dev/shm` failed. Container effective/bounding
   capabilities lacked `CAP_SYS_ADMIN`. RAM keeper was preserved.
3. Vendor `probe_collectives.py` with `PCCL_SHM_DISABLE=1` and
   `NCCL_SHM_DISABLE=1` failed on socket fallback. Adding both
   `PCCL_SOCKET_IFNAME=lo` and `NCCL_SOCKET_IFNAME=lo` still failed on shared memory.
4. Source investigation identified independent proxy operation pools in PCCL
   `src/proxy.cc`. Private user/mount namespace creation was possible, but tmpfs
   mounting was denied. These failed attempts are not part of normal startup.
5. Created an isolated library copy with equal-length substitution:
   `LC_ALL=C sed 's|/dev/shm|/root/pc|g' ORIGINAL > VARIANT`.
   Reverse substitution piped to `cmp` reproduced the original byte-for-byte.
   Exact original/variant SHA256 values are pinned in `glmctl.sh`.
6. Created the private IPC directory and `libpccl.so` alias; selected the variant
   only via `LD_LIBRARY_PATH`. Default transports were restored. Existing tiny
   eight-rank all-reduce passed, expected sum 36 on every rank.
7. Sourced `/usr/local/PPU_SDK/envsetup.sh cuda`, exported the library prefix, and
   ran the RAM adapter. Full hashes, hardware and collectives passed. Verified
   scheduler process mappings actually selected the isolated library.
8. Real weights loaded, prefill/decode graph capture completed; health HTTP 200 and
   existing `http_smoke.py` returned `1加1等于2。` in 0.893 s. Server and keeper stayed
   alive. Logs and receipts were backed up to `evidence-inference-20261028.tar.gz`.

No checkpoint/cache cleanup or instance restart was performed. Installed vendor
libraries remain unchanged.

### APT mirror

Inspected Ubuntu 24.04 noble and all APT source files. The only active repositories
used T-Head Artifactory; backed them up under `/root/glm-ppu-validation/`, changed
the two deb822 URIs to official `https://mirrors.aliyun.com/ubuntu/`, preserving
Ubuntu archive signatures, suites and components, and ran bounded `apt-get update`.
`server/aliyun-apt.sh` reproduced this separately from inference startup; since
29 October `lib/server-packages.sh` does it and installs missing tools, run by the bootstrap.

Primary references: https://developer.aliyun.com/mirror/ubuntu ;
https://github.com/t-head/pccl/blob/main/src/proxy.cc ;
https://docs.docker.com/engine/containers/run/#runtime-privilege-and-linux-capabilities .

### Reproducible entry-point verification
The complete PC bootstrap passed at 16:22 HKT. It ran the repository quality gate and tests, verified all five deployed files by size/SHA256, validated the live RAM checkpoint and reused the healthy server without restarting it. Git's SSH client failed with the workspace Windows ProxyCommand; bootstrap now selects native Windows OpenSSH and uses it as the transport for Git SFTP. This selection is scoped to bootstrap; no global SSH or proxy configuration changed. Final APT update succeeded with 33.6 MB fetched from Aliyun. Final configuration and test evidence are backed up locally in evidence-reproducible-20261028.tar.gz.
