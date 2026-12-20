# Deploy GLM-5.3-Flash on a C550 server

One command sets up the standard GLM-5.3-Flash server (profile `glm-5.3-flash-w8a8-int8-v3-sglang`, with the L3 HiCache tier, marked experimental, on 8x MetaX C550) and the EmbeddingGemma 2 server beside it. This page covers everything you need. To serve another profile, set `PROFILE=NAME` to a profile in `serve/c550/models/`. OpenAI requests use the unified model id `glm-5.3-flash` whichever GLM-5.3-Flash profile is running.

## Before you start

- The owner has unlocked the SSH key in an ephemeral `ssh-agent`, and your shell has `SSH_AUTH_SOCK` set. `deploy.sh` never asks for a passphrase and stops at step 1 without a key in the agent.
- `server.env` at the workspace root (copied from `server.env.example`) sets `SERVER`, `MODEL_STORE`, `TUNNEL_KEY`, and `LOG_ARCHIVE_KEY`. `log-archive.pub.asc` is also at the workspace root.
- The instance runs the SGLang 0.5.21 or 1.0.0 image (on 1.0.0 the default profile turns prefill CUDA graphs off).
- You have the instance's current SSH port, which changes whenever the instance restarts.

## Run it

In Git Bash, from the workspace root:

```bash
PORT=<ssh-port> serve/c550/deploy.sh               # add --no-embed to skip the embedding server
PORT=<ssh-port> serve/c550/deploy.sh wait          # blocks up to 9 min, then prints the summary
```

From PowerShell, in the workspace root, call Git's bash: `& "$env:ProgramFiles\Git\bin\bash.exe" -c 'PORT=<ssh-port> serve/c550/deploy.sh'`.

Run it once and wait once. Start it in the background and wait for your runtime's exit notification. Without one, call `deploy.sh wait`, and call it again if it reports the deploy is still running. Do not poll, tail the log, or start a second copy; a second copy for the same port refuses to start while one runs. Deploys to different ports run side by side. Every step skips work that is already done, so after a failure, fix the cause and run the same command again.

## Steps

| Step | What it does | Expected time |
| --- | --- | --- |
| 1 preflight | SSH answers with the agent's key; `/opt/conda` has SGLang 0.5.21 or 1.0.0; the profile's checkpoint folder `SRC` exists, is not empty, and is not under `FORBIDDEN`. Prints `SRC`. | seconds |
| 2 bootstrap | `bootstrap.sh --update`: copies the server tools, profiles, `server.env`, the HiCache backend, and the embedding scripts; installs missing apt tools; adds the tunnel key | about 4 SSH connections; longer when files changed |
| 3 archive-check | `log-archive.sh --self-test`: `LOG_ARCHIVE_KEY` is set, the key imports and can encrypt, and `gpg` and `zstd` work. Inference does not start without it. | seconds |
| 4 GLM | Keeps a running server with the same command line and environment; stops the deploy if a different one is running. Otherwise runs `dsctl.sh start`, which reuses a READY RAM copy or makes one, then waits for `/health`. `dsctl.sh test` must pass and the request-log archiver must run. | RAM copy about 10 min per 300 GB; start about 2 min; test under 1 min |
| 5 embedding | `embed.sh start`: reuses a READY RAM copy of the GGUF, or runs `setup.sh` (skipping the venv, download, and build when present) and copies it into RAM; starts `llama-server`; checks that one embedding has 768 dimensions | seconds when set up; the first build takes longer |
| 6 summary | `dsctl.sh status`, `embed.sh status`, the CPU quota, `/dev/shm`, the HiCache settings, and the request-log folder | seconds |

Each step prints `STEP n name: OK (seconds)` or `STEP n name: FAIL (seconds); read ...`, naming what to read. A failed step exits with `10 + n`. Full output goes to `.cache/deploy/<port>/<time>.log`. Step lines and the summary go to `.cache/deploy/<port>/latest.txt`, which ends with `EXIT=<code>`.

## Reading a failure

- Exit 11: `SSH failed` means no key in the agent or a wrong `PORT`; ask the owner. Otherwise the line above names the wrong image or the missing checkpoint.
- Exit 12: a copy or setup step failed; the `bootstrap.sh` lines above name the file.
- Exit 13: fix `LOG_ARCHIVE_KEY` in `server.env` or `log-archive.pub.asc`, then rerun.
- Exit 14: "runs another configuration" means a different server is up. Ask the owner before running `./dsctl.sh stop` on the server. Otherwise read the newest `/root/deepseek-w8a8/logs/sglang-*.log`.
- Exit 15: read the newest `/root/deepseek-w8a8/logs/embeddinggemma-2-*.log`.

The step 4 comparison checks only the command line and the profile's environment variables. It does not detect a patched `site-packages`, files under `/dev/shm`, or a profile edited after the server started.

## Facts you may need

- SSH: `deploy.sh` uses `lib/xfer.sh`'s client choice (Windows OpenSSH, or Git's ssh when the agent is a Git Bash agent) with `BatchMode=yes` and `StrictHostKeyChecking=accept-new`.
- Server ports, both bound to 127.0.0.1 only: 8000 for GLM (`http://127.0.0.1:8000/v1`), 8001 for embeddings (`/v1/embeddings`, model `embeddinggemma-2`).
- Server files live in `/root/deepseek-w8a8/`: logs in `logs/`, request logs in `logs/requests/<start time>/`, and encrypted request logs in `log-archive/*.zst.gpg`.
- To read request logs, copy them with `lib/xfer.sh pull`, then run `gpg -d FILE.zst.gpg | zstd -d --long=31 > FILE.jsonl` on the PC.
- More on the controller: [serve/c550/README.md](../../serve/c550/README.md).

## Do not

- Compare this server with another one, re-check apt or `pip list`, or read `test_dsctl.sh` as documentation.
- Verify model files by hash, size, or comparison; the workspace rules forbid it.
- Read or write the server folder named by `FORBIDDEN`.

## Stop and restart

On the server, in `/root/deepseek-w8a8/`: `./dsctl.sh stop` stops GLM and `bash embeddinggemma-2/embed.sh stop` stops the embedding server. Both keep their RAM copies, so the next deploy starts fast. To restart, run `deploy.sh` again.
