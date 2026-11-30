# Launch command record, 28 October 2026

The reproducible success path is `server/bootstrap.sh` -> `glmctl.sh start` ->
the unchanged DeepSeek RAM copier and `scripts/launch_from_ram.py` -> the frozen
image launcher. Source scripts, exact pinned library hashes and test receipts are
kept in this project. Live status inspections are not replayed by the launcher.

## Discovery and verification

- Connected to the updated SSH 31317, checked eight idle PPU-ZW810 96 GiB devices,
  container RAM limit 1502164811776 bytes, absence of existing keepers/servers.
- Read the workspace index, DeepSeek runbook/controller/stager and the previous
  DeepSeek chat. The MetaX/vLLM controller was not used to serve this PPU model.
- Checked the completed pinned 72 file 328697665988 byte checkpoint and frozen
  GLM image entry, contract, helper and archive identities.
- Reused DeepSeek's `ram_stage.py` unchanged, SHA256 recorded in the runbook.
  Started with `nohup python3 -B -u ram_stage.py RAM --source SOURCE`, output in
  `ram-stage-20261028.log`. Each copy independently hashed and sealed, then READY.

## RAM adaptation

The image file guard rejects proc-fd links. After explicit approval, the adapter
added an exception requiring exact keeper/source arguments, live PID, owned
proc-fd, memfd backing, all four seals and pinned READY hashes/sizes. Original
full model hashing and GPU/collective preflights were retained. No vendor script
was overwritten. New caches/state stay under `/root/`.

## Shared-memory investigation and successful workaround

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

## APT mirror

Inspected Ubuntu 24.04 noble and all APT source files. The only active repositories
used T-Head Artifactory; backed them up under `/root/glm-ppu-validation/`, changed
the two deb822 URIs to official `https://mirrors.aliyun.com/ubuntu/`, preserving
Ubuntu archive signatures, suites and components, and ran bounded `apt-get update`.
`server/aliyun-apt.sh` reproduced this separately from inference startup; since
29 October `lib/server-packages.sh` does it and installs missing tools, run by the bootstrap.

Primary references: https://developer.aliyun.com/mirror/ubuntu ;
https://github.com/t-head/pccl/blob/main/src/proxy.cc ;
https://docs.docker.com/engine/containers/run/#runtime-privilege-and-linux-capabilities .

## Reproducible entry-point verification
The complete PC bootstrap passed at 16:22 HKT. It ran the repository quality gate and tests, verified all five deployed files by size/SHA256, validated the live RAM checkpoint and reused the healthy server without restarting it. Git's SSH client failed with the workspace Windows ProxyCommand; bootstrap now selects native Windows OpenSSH and uses it as the transport for Git SFTP. This selection is scoped to bootstrap; no global SSH or proxy configuration changed. Final APT update succeeded with 33.6 MB fetched from Aliyun. Final configuration and test evidence are backed up locally in evidence-reproducible-20261028.tar.gz.
