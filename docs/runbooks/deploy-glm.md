# Deploy GLM-5.3-Flash on a C550 server

One command sets up the standard GLM-5.3-Flash server (profile `glm-5.3-flash-w8a8-int8-v3-sglang-nol3`, SGLang 0.5.21 on 8x MetaX C550) and the EmbeddingGemma 2 server beside it. This page is all you need to read. To serve another profile, set `PROFILE=NAME`; it must be a profile of `serve/c550/models/`.

## Before you start

- The owner has unlocked the SSH key in an ephemeral `ssh-agent`, and your shell has its `SSH_AUTH_SOCK`. `deploy.sh` never asks for a passphrase: without a key in the agent it stops at step 1.
- `server.env` at the workspace root (copied from `server.env.example`) sets `SERVER`, `MODEL_STORE`, `TUNNEL_KEY` and `LOG_ARCHIVE_KEY`; `log-archive.pub.asc` is at the workspace root.
- The instance runs the SGLang 0.5.21 image.
- You know the instance's current SSH port. It changes whenever the instance restarts.

## Run it

In Git Bash, from the workspace root:

```bash
PORT=<ssh-port> serve/c550/deploy.sh               # add --no-embed to skip the embedding server
serve/c550/deploy.sh wait                          # blocks up to 9 min, then prints the summary
```

From PowerShell, in the workspace root, call Git's bash: `& "$env:ProgramFiles\Git\bin\bash.exe" -c 'PORT=<ssh-port> serve/c550/deploy.sh'`.

Run it once and wait once. Start it in the background and wait for your runtime's exit notification; without one, call `deploy.sh wait` (again, if it says the deploy is still running). Do not poll, tail the log or start a second copy: a second copy refuses to start while one runs. Every step skips what is already done, so after a failure, fix the cause and run the same command again.

## Steps

| Step | What it does | Expected time |
| --- | --- | --- |
| 1 preflight | SSH answers with the agent's key; `/opt/conda` has SGLang 0.5.21; the profile's checkpoint folder `SRC` exists, is not empty and is not under `FORBIDDEN`. It prints `SRC`. | seconds |
| 2 bootstrap | `bootstrap.sh --update`: copies the server tools, profiles, `server.env`, the HiCache backend and the embedding scripts; installs missing apt tools; adds the tunnel key | about 4 SSH connections; longer when files changed |
| 3 archive-check | `log-archive.sh --self-test`: `LOG_ARCHIVE_KEY` is set, the key imports and can encrypt, `gpg` and `zstd` work. Inference does not start without it. | seconds |
| 4 GLM | A running server with the same command line and environment is kept; a different one stops the deploy. Otherwise `dsctl.sh start`, which reuses a READY RAM copy or makes one, then waits for `/health`. Then `dsctl.sh test` must pass and the request-log archiver must run. | RAM copy about 10 min per 300 GB; start about 2 min; test under 1 min |
| 5 embedding | `embed.sh start`: reuses a READY RAM copy of the GGUF, else runs `setup.sh` (skips the venv, download and build when present) and copies it into RAM; starts `llama-server`; checks one embedding has 768 dimensions | seconds when set up; the first build takes longer |
| 6 summary | `dsctl.sh status`, `embed.sh status`, the CPU quota, `/dev/shm`, the HiCache settings and the request-log folder | seconds |

Each step prints `STEP n name: OK (seconds)` or `STEP n name: FAIL (seconds); read ...`, naming what to read. A failed step exits with `10 + n`. The full output goes to `.cache/deploy/<time>.log`, and the step lines and summary to `.cache/deploy/latest.txt`, which ends with `EXIT=<code>`.

## Reading a failure

- Exit 11: `SSH failed` means no key in the agent or a wrong `PORT`; ask the owner. Otherwise the line above names the wrong image or the missing checkpoint.
- Exit 12: a copy or the setup failed; the `bootstrap.sh` lines above say which file.
- Exit 13: fix `LOG_ARCHIVE_KEY` in `server.env` or `log-archive.pub.asc`, then rerun.
- Exit 14: "runs another configuration" means a different server is up. Ask the owner before you run `./dsctl.sh stop` on the server. Otherwise read the newest `/root/deepseek-w8a8/logs/sglang-*.log`.
- Exit 15: read the newest `/root/deepseek-w8a8/logs/embeddinggemma-2-*.log`.

The step 4 comparison covers the command line and the profile's environment variables only. A patched `site-packages`, files under `/dev/shm` or a profile edited after the start are not detected.

## Facts you may need

- SSH: `deploy.sh` uses `lib/xfer.sh`'s choice of client (Windows OpenSSH, or Git's ssh when the agent is a Git Bash agent) with `BatchMode=yes` and `StrictHostKeyChecking=accept-new`.
- Ports on the server, both on 127.0.0.1 only: 8000 for GLM (`http://127.0.0.1:8000/v1`), 8001 for embeddings (`/v1/embeddings`, model `embeddinggemma-2`).
- Server files are in `/root/deepseek-w8a8/`: logs in `logs/`, request logs in `logs/requests/<start time>/`, encrypted request logs in `log-archive/*.zst.gpg`.
- To read request logs, copy them with `lib/xfer.sh pull`, then on the PC: `gpg -d FILE.zst.gpg | zstd -d --long=31 > FILE.jsonl`.
- More on the controller: [serve/c550/README.md](../../serve/c550/README.md).

## Do not

- Compare this server with another one, re-check apt or `pip list`, or read `test_dsctl.sh` as documentation.
- Verify model files (hashes, sizes, comparisons): the workspace rules forbid it.
- Read or write the server folder that `FORBIDDEN` names.

## Stop and restart

On the server, in `/root/deepseek-w8a8/`: `./dsctl.sh stop` stops GLM and `bash embeddinggemma-2/embed.sh stop` stops the embedding server; both keep their RAM copies, so the next deploy starts fast. To restart, run `deploy.sh` again.
