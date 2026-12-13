# GLM-5.3-Flash W8A8 on eight PPUs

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

See [RAM workflow and investigation](../../projects/glm/docs/ram-inference.md),
[command record](../../projects/glm/docs/launch-command-record.md) and `../evidence/`.
The IPC path substitution is an unsupported compatibility patch to an isolated
library copy; the installed SDK is unchanged. Eight-card collectives, real weight
loading, health and short generation passed. Throughput, concurrency, 1M requests
and restart of this exact controller on a fresh instance remain untested.

Local checks: Bash syntax and controller self-test; full repository Python quality
gate and RAM guard unit test. They do not certify all vendor code.

Live controller reuse was tested 28 October 2026: validated keeper4273 and retained healthy server53840 on8000. No restart or checkpoint recopy occurred.

Concurrency-one measurement recipe: `bash measure-c1.sh 8000` (512 output tokens, three sequential requests after warmup). Results and allocation breakdown: [speed and memory](../../docs/reports/20261028-glm-5.3-flash-speed-memory.md).
