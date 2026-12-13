# C550 model server runbook

How to run models on MetaX C550 GPUs at Fudan with `dsctl.sh`: DeepSeek V4 Flash, GLM-5.3-Flash and MiniMax H3, under vLLM or SGLang. Most profiles use eight GPUs; the 0731 W4A8 and MiniMax H3 profiles use four. Dated notes on past deployments are at the end. The control script is `/root/deepseek-w8a8/dsctl.sh` on the server. This file is next to it as `README.md`. Local copies are in `projects/deepseek/server/` of the workspace; the RAM copier and the copy helper are shared tools in `lib/`. Downloads use the official ModelScope CLI, `ms-hub`. The GLM-5.3-Flash profiles live here, but their benchmark and diagnostic evidence lives under `projects/glm/evidence/`, and the GLM helper scripts under `projects/glm/scripts/`; look there before measuring a GLM-5.3-Flash configuration again.

**The SSH port changes whenever the instance is stopped and started.** Every command below writes it as `<ssh-port>`. Use the port the platform shows for the running instance now.

## Start the server

About 2 minutes. About 12 minutes after an instance restart, because the model must first be copied into RAM.

1. On your PC, start whatever your `~/.ssh/config` needs to reach the server, such as a proxy.
2. Connect from PowerShell: `ssh -p <ssh-port> root@<ssh-host>`, then type your key passphrase. Keep this window open. It forwards `localhost:8000` on your PC to the server.
3. `cd /root/deepseek-w8a8`
4. `./dsctl.sh start <profile>`, with a profile name from `./dsctl.sh list`, such as `deepseek-v4-flash-0731-w8a8`.
   - If no RAM copy is alive, it first copies the model from the network drive into RAM. This takes about 10 minutes and prints progress every 30 seconds.
   - It then starts vLLM from RAM and waits. Success ends with `READY after …s`.
5. `./dsctl.sh test <profile>`. It must print `"content":"258"` and `PASS`.

Use the server from your PC while the SSH window stays open:

- OpenAI-compatible base URL `http://127.0.0.1:8000/v1`, with the model name that `./dsctl.sh status` shows after `model=`. The server has no API key. If a client insists on one, type any text.

## Stop the server

`./dsctl.sh stop` stops every vLLM process in about 15 seconds. The RAM copy stays, so the next start takes about 2 minutes.

To also release the RAM copy (about 277 GiB):

1. `./dsctl.sh stop`
2. `kill <keeper PID>`, with the PID that `./dsctl.sh status` shows under "RAM copies".

The next `start` copies the model again (about 10 minutes).

## Commands

Name the profile after the command, as in `./dsctl.sh start deepseek-v4-flash-0731-w8a8`, or put `MODEL=name` in front (see "Add another model"). Without either, commands use `DEFAULT_MODEL` from `server.env`; if that is not set, they stop and ask for a name. `list`, `status`, `stop` and `logs` work without one.

| Command | What it does | Time |
| --- | --- | --- |
| `./dsctl.sh list` | Every profile with its `STATUS` (see "Add another model") and engine | instant |
| `./dsctl.sh status` | Profiles, RAM copies, server health, running requests, download, GPU and RAM use | instant |
| `./dsctl.sh download <profile>` | Download the profile's `REPO` at `REVISION` into its `SRC` folder with `ms-hub` in the background; rerun resumes | about 17 h per 300 GB |
| `./dsctl.sh stage <profile>` | Copy the model into RAM only. Reuses a live, complete copy of the same `SRC`. | about 10 min, else instant |
| `./dsctl.sh start <profile>` | `stage` if needed, start vLLM from RAM, wait for `/health` | about 2 min |
| `./dsctl.sh start <profile> --dry-run` | Print the command `start` would run, with the profile's settings and any given in front; copies and starts nothing | instant |
| `./dsctl.sh test <profile>` | One short chat request; expects 258 | a few seconds |
| `./dsctl.sh stop` | Graceful stop of every vLLM process; keeps the RAM copy | about 15 s |
| `./dsctl.sh logs` | Follow the newest vLLM log. Ctrl-C stops watching, not the server. | |

## Settings

Put settings before the command, for example `MAX_NUM_SEQS=32 ./dsctl.sh start <profile>`. Stop the server before changing them. Defaults marked "profile" come from `models/<model>.env`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `MAX_MODEL_LEN` | 1048576 (profile) | User-requested 1M limit, prompt plus answer. 262144 is the longest length that answered correctly in tests. Empty means the model's own limit. |
| `MAX_NUM_SEQS` | 384 (0731 profile) | Maximum sequences processed per iteration; actual concurrency is bounded by KV cache. Use 1, 2, 4 or a multiple of 8. Above about 400 short requests vLLM preempts and throughput drops; 512 failed graph capture. |
| `MAX_BATCHED_TOKENS` | 4096 | Prompt tokens processed per step |
| `NUM_GPUS` | 8; 4 (W4A8, MiniMax H3 and Qwen3.8-27B profiles) | GPUs the model is split across (tensor parallel size) |
| `GPU_MEM_UTIL` | 0.85; 0.90 (0731 profile) | Share of each 64 GiB card that vLLM plans to use. At 0.90 the cards hold 63.9 GiB; MetaX leaves CUDA graph memory out of this budget, so higher values risk running out of memory |
| `PORT` | 8000 | API port on the server, reachable only from the server itself and through SSH forwarding. Not the SSH port. |
| `EXTRA_ARGS` | empty | Extra vLLM flags, for example `EXTRA_ARGS=--no-enable-prefix-caching` |
| `START_TIMEOUT` | 1200 | Seconds `start` waits for the server to become healthy |
| `REQUEST_LOG` | 3 | SGLang only: `--log-requests-level` of the request log (3 keeps whole prompts, outputs and images). 0 leaves request logging to the profile |

Measured output speed with short written questions and low reasoning effort (27 October): 1 client about 56 tokens/s; 4 clients about 172 tokens/s with `MAX_NUM_SEQS=4`; 32 clients about 675 tokens/s with `MAX_NUM_SEQS=32`.

## Request logs (SGLang)

`start` sends every SGLang request log to `logs/requests/<start time>/` as JSON lines, one file per hour (SGLang's own rotation), and keeps it out of the server log. Beside the server it runs `scripts/log-archive.sh`, which compresses each closed file with zstd, encrypts it to the public key `LOG_ARCHIVE_KEY` (in `server.env`: the fingerprint of the key's encryption subkey; the key file is `log-archive.pub.asc`, copied by the bootstrap) and only then deletes the plaintext. When the server stops, the archiver does the same for the last file and exits. A later `start` also finishes any older folder whose archiver died, for example with an instance restart. `status` shows what is still unencrypted, what is archived and the archivers' latest errors.

The server holds no secret key, so the archives can be read only with the key's secret half. Root on the server can still read the current hour's plaintext and redirect future archives to another key.

Download `/root/deepseek-w8a8/log-archive/*.zst.gpg` with `lib/xfer.sh`, then on the PC: `gpg -d FILE.zst.gpg | zstd -d --long=31 > FILE.jsonl`. To finish a folder by hand after its server has stopped (the script skips files that are still open): `LOG_ARCHIVE_KEY=... LOG_ARCHIVE_PUBKEY=log-archive.pub.asc LOG_ARCHIVE_GNUPGHOME=log-archive-gnupg bash scripts/log-archive.sh logs/requests/STAMP log-archive`.

Measured on 13 December 2026 on a 945 MB level-3 log of agent traffic: zstd with `--long=31` reached 10.9x at any level from 3 to 22 (the archiver's level 12 takes about 1 s per GB and about 2 GiB of memory), but files compressed separately reached only 3.3x at 64 MB, 6.9x at 256 MB and 9.1x at 512 MB, because the same screenshots recur across the whole history. At that day's traffic, about 3.8 GB an hour, each hourly file is about 4 GB.

## Known problems: read before sending long prompts

- **Long prompts sent at the same time produce wrong answers.** The same 32K-token prompt answered correctly alone. Four copies sent together gave 6 of 6 wrong, invented answers. The cause is not known yet.
  - Safe: send long prompts one at a time, or start with `MAX_NUM_SEQS=1` for document work.
  - Open WebUI can send background requests (titles, tags) with the same chat text at the same time. With a long pasted document this can trigger the problem.
- Single long prompts answered correctly at 32K, 131K and 262K tokens. A prompt of about 1M tokens produced no answer. The user requested the current 1048576 limit; this does not establish correctness or capacity for four full-length requests.
- Short questions sent at the same time were answered normally in all tests.
- The default reasoning effort is high, so the model thinks for a long time before answering. For shorter thinking, add `"chat_template_kwargs": {"reasoning_effort": "low"}` to the request.
- After `stop`, `ps` can show `vllm <defunct>`. It uses no memory or GPU.

## Set up a new or rebuilt server

About 5 minutes, then the first `start` (about 12 minutes). Use this when `/root/deepseek-w8a8/` is missing or out of date. The model itself stays on the tenant network drive, so a new instance in the same tenant needs no download.

1. Make sure SSH can reach the server (step 1 of "Start the server").
2. In PowerShell in the workspace folder, with the instance's current SSH port:

   ```powershell
   $env:PORT = '<ssh-port>'
   & 'C:\Program Files\Git\bin\bash.exe' projects/deepseek/server/bootstrap.sh
   ```

   Type your key passphrase at each prompt, about 4 times. Use the full path to Git's `bash.exe`: plain `bash` in PowerShell can start WSL instead.
3. The output ends with `./dsctl.sh status` from the server. Then connect (step 2 of "Start the server") and run `./dsctl.sh start <profile>`.

What it does:

- Copies `dsctl.sh`, this `README.md`, `models/*.env` and `runtimes/*.env` to `/root/deepseek-w8a8/`, plus `ram_stage.py` and `server-packages.sh` to `/root/deepseek-w8a8/scripts/`. It also copies any files added by `bootstrap.local.sh`, an optional git-ignored file at the workspace root for your own extras.
- Skips files that are already identical. Stops before setup if a server file differs, and lists it.
- Installs missing admin and nvtop build tools with apt (see `lib/server-packages.sh`). It prevents removals, installs the dependency upgrades apt needs and records versions in `/root/apt-evidence-STAMP/`, and does nothing when all packages are present. Installed packages survive an instance restart but not a rebuild.
- Then makes the tools executable, creates `logs/`, creates `control.json` with inference on if it is missing, and shows the status. Last, it runs any server commands `bootstrap.local.sh` sets in `LOCAL_SETUP`.

After you change a file locally, run the same command with `--update` at the end. Server files that differ are renamed to `NAME.old-STAMP`, then replaced. Nothing is deleted.

## GLM-5.3-Flash runtime (vLLM 0.30, Foretoken patches)

The `glm-5.3-flash-w8a8` profile needs its own vLLM: Foretoken's patched vLLM 0.30 / vLLM-MetaX pair in `/root/glm53-runtime`, apart from `/opt/conda`, which DeepSeek keeps using. It runs on the stock C550 image only: Ubuntu 22.04, MACA 3.8.2.6, kernel driver 3.8.30, torch `2.10.0+metax3.8.2.2` in `/opt/conda` (Python 3.10). The installer checks this and stops otherwise.

1. On the PC, run the bootstrap above. It also copies `install-glm-runtime.sh`, the three pinned source archives (52 MB) and four MetaX wheels (323 MB) from `projects/metax-runtime/glm-runtime/` (git-ignored; fetch them again with the pins in the installer if missing). The instance cannot download these itself: `repos.metax-tech.com` and `codeload.github.com` refuse connections from it. At about 70 KB/s this upload takes about 90 minutes.
2. On the server:

   ```bash
   bash /root/deepseek-w8a8/scripts/install-glm-runtime.sh
   ```

   About 6 minutes after the uploads (335 s on 13 November, 224 CPUs). Log: `/root/glm53-cache/logs/install-<time>.log`. It ends with `VALIDATED`. Running it again checks and reuses a validated runtime without rebuilding.
3. `MODEL=glm-5.3-flash-w8a8 ./dsctl.sh stage` (about 3 minutes into RAM), `MODEL=glm-5.3-flash-w8a8 ./dsctl.sh start` (about 2 to 5 minutes), then `MODEL=glm-5.3-flash-w8a8 ./dsctl.sh test`.

The profile runs TP8 with vLLM's default torch.compile and CUDA graphs, 131,072-token context and 4 sequences. On 13 November (port 31468) it decoded at 27 ms per token for one request and 107 output tok/s with four, and found three planted records exactly in a 119,600-token prompt (32.6 s to the first token). Do not set `MACA_DIRECT_DISPATCH=1` for this model, although Foretoken's image does: with CUDA graphs it crashes the warmup with an illegal memory access. `MACA_GRAPH_LAUNCH_MODE=5` is also left out, because it changed a temperature-0 answer.

The installer builds the two wheels, repacks the stock image's exact-version MetaX packages (torch, triton, flash-attn, mcoplib 0.4.13 and others) from `/opt/conda` into wheels, takes the rest from PyPI through the image's Aliyun mirror, and pins mcoplib to `0.4.13+gcdc10b7.maca3.8.2.6.torch2.10`. `/root/glm53-runtime/VALIDATED.json` records the environment, source revisions, and wheel sizes; `requirements.lock` and `requirements-hashes.lock` list every package. An unvalidated `/root/glm53-runtime` is renamed to `glm53-runtime.failed-<time>` on the next run, never deleted.

## GLM-5.3-Flash under SGLang

The `glm-5.3-flash-w8a8-int8-v2-sglang` profile serves the same checkpoint as `glm-5.3-flash-w8a8-int8-v2`, but with SGLang 0.5.19 instead of vLLM. It needs a C550 image that has SGLang 0.5.19 and MACA 3.10.1 in `/opt/conda`; the stock image does not. With the `-nodcp` settings below, a run on 1 December 2026 served 1 to 128 concurrent requests without preemptions and reached 1,891 output tokens/s ([evidence](../../glm/evidence/20261201-glm53-c550-sglang-spec-mamba132/README.md)). That run used its own launch script. On 30 November 2026 (server time), `dsctl.sh` started those settings from a live RAM copy in 240 s, `test` passed, and `stop` freed all eight GPUs ([smoke test](../results/20261201-glm53-sglang-dsctl-smoke/README.md)).

```bash
MODEL=glm-5.3-flash-w8a8-int8-v2-sglang ./dsctl.sh start
MODEL=glm-5.3-flash-w8a8-int8-v2-sglang ./dsctl.sh test
```

| Profile | What it runs |
| --- | --- |
| `glm-5.3-flash-w8a8-int8-v2-sglang` | DCP over the 8 GPUs, `GPU_MEM_UTIL=0.74` and speculative decoding; prompts up to 576,000 tokens. Needs the DCP patch below |
| `glm-5.3-flash-w8a8-int8-v2-sglang-spec-off` | The same without speculative decoding: slower up to 32 concurrent clients, faster from 48 |
| `glm-5.3-flash-w8a8-int8-v2-sglang-nodcp-hicache` | No DCP and no patch: `GPU_MEM_UTIL=0.78`, prompts up to 262,144 tokens, and the host (CPU RAM) prefix cache on at `HICACHE_RATIO=11` (8 cycles pass; 12 and 16 fail at startup) |

All three serve the model name `glm-5.3-flash-w8a8-int8-v2`, the same as the vLLM profile of that name.

DCP (`DCP_SIZE=8`, on in the first two profiles) spreads the attention cache across the 8 GPUs, which raises the cache from 482,432 to 2,040,320 tokens. It needs a patch to the installed SGLang ([`sglang-dcp-norope-kv.diff`](../../metax-runtime/patches/README.md)): without it, an SGLang kernel writes the MLA cache without DCP's slot division, so it writes past the per-GPU cache of 255,040 slots and every prompt longer than about 250,000 tokens hangs after exactly 249,833 tokens of prefill, with SGLang's 300 s watchdog shutting the server down ([diagnosis](../results/20261201-glm53-sglang-dsctl-smoke/README.md#cause)). Under concurrent load the same bug crashes the server within minutes, even with short prompts: every GPU reports `Xnack Error/ATU Fault` in `set_mla_kv_buffer_kernel_norope` once the running requests together reach the per-GPU slot count (2 December 2026, twice in production). The patch edits site-packages, so rebuilding the instance drops it. `bootstrap.sh` copies it to `/root/deepseek-w8a8/patches/`, and `dsctl.sh start` refuses a `DCP_SIZE` profile until `bash patches/apply.sh sglang-dcp-norope-kv.diff` has run. With the patch, `GPU_MEM_UTIL=0.74` gives a 1,131,520-token cache. Prompts up to 576,000 tokens then answer correctly, at about 5,300 input tokens/s whatever the length, and 635,000 runs out of memory in the DSA indexer, so `--context-length 576000` is the tested setting ([measurements](../../glm/evidence/20261201-glm53-c550-sglang-dcp-hicache/README.md)). `RADIX=1` adds the GPU prefix cache, which makes a repeat read of a 128k prompt cost 0.75 s instead of 20.69 s and costs no cache capacity, but each request then holds about 3 Mamba state slots instead of 1, so the scheduler admits only 26 of 128 requests until `MAX_MAMBA` is raised, and every slot costs 3,931 cache tokens. `HICACHE_RATIO` adds a host-RAM tier below it and crashes under `DCP_SIZE`. Without `DCP_SIZE`, the cache holds 482,432 tokens in total, shared by every request running at once: about 3,770 each at 128 requests, or room for about 14 requests of 32,000 tokens. The profile file explains each SGLang flag in a comment.

## Qwen3.8-27B under SGLang

The `qwen3.8-27b` profile serves the BF16 checkpoint on four C550 with SGLang 0.5.19, with images and speculative decoding from the checkpoint's own draft layer. It needs the same image as the GLM SGLang profiles. It is `experimental` until a start and test on the hardware have passed.

```bash
./dsctl.sh start qwen3.8-27b
./dsctl.sh test qwen3.8-27b
```

`SPEC=0` turns speculative decoding off. `MAX_MAMBA` sets the number of recurrent state slots (default five per request in `MAX_NUM_SEQS`).

## Copy files between the PC and the server

`xfer.sh` copies one file or folder, resumes broken copies, and checks at the end that every copy matches the source's size and modification time. Run it from PowerShell in the workspace folder:

```powershell
$env:PORT = '<ssh-port>'
& 'C:\Program Files\Git\bin\bash.exe' lib/xfer.sh pull /root/deepseek-w8a8/logs projects/deepseek/results/server-logs-20261029
& 'C:\Program Files\Git\bin\bash.exe' lib/xfer.sh push projects/deepseek/server/models /root/deepseek-w8a8/models
```

- `push LOCAL REMOTE` copies PC to server; `pull REMOTE LOCAL` copies server to PC.
- The second path is the exact path of the copy, not a folder to put it in. Server paths must be absolute. Write local paths with `/`; paths relative to the workspace folder work.
- Identical files are skipped. A shorter copy whose bytes match the source is resumed.
- A different file at a copy path is listed as `NOT COPIED` and left alone. Add `--replace` to rename it to `NAME.old-STAMP` first.
- Up to 10 rounds, waiting 30 s longer each round. It ends with `OK: all … file(s) at the target match the source`.
- About 3 SSH connections per copy, each asking for the passphrase.

Both helpers use Windows OpenSSH (`C:\Windows\System32\OpenSSH\ssh.exe`), because Git's own `ssh` cannot run the Windows `ProxyCommand` in `~/.ssh/config`. Typing the passphrase only once would need the Windows ssh-agent service. It is disabled on this PC, and enabling it needs admin rights. Once a key is added, the agent keeps it unlocked for your Windows account, also after reboots, until `ssh-add -D`.

## Download a model

`./dsctl.sh download` runs the official ModelScope CLI, [`ms-hub`](https://github.com/modelscope/modelscope_hub) (package `modelscope-hub` 0.5.1), for the profile's `REPO` at `REVISION` into `SRC`, in the background (PID in `logs/download-<model>.pid`). Log: `logs/download-<model>-<time>.log`. Watch it with `./dsctl.sh status` or `tail -f` on the printed log.

- **First run:** installs `modelscope-hub` 0.5.1 with pip from pypi.org into `/root/deepseek-w8a8/tools/modelscope-hub-0.5.1/`, apart from vLLM's packages. It checks the version, not just the import: the PPU images ship their own `modelscope-hub` 0.4.6, and their `pip.conf` names T-Head's internal index, which does not resolve. Needs Python 3.10 or newer. pip's "dependency conflicts" message at the end of the install refers to the image's own packages and does not stop the download.
- **Part of a repository:** a profile's `INCLUDE=(…)` globs become `ms-hub --include` flags, and `complete.json` lists them. `*` also matches `/`, so `'FL2VA/*'` takes the whole folder. A completed folder is left alone, so download another part into a new `SRC`.
- **Revision:** `REVISION` must be set, preferably to a commit id, because a branch such as `master` can change during a long download.
- **Time:** about 17 hours per 300 GB at the 25 October speed (4.4–5.4 MiB/s with 4 parallel files). The 28–29 October download of 510 GB averaged about 9 MiB/s.
- **Resume:** after any stop, failure or instance restart, run the same command again. Partial files (`NAME.incomplete`) are continued. Finished files are hashed again and kept, which takes a while for large models. A failed `ms-hub` run is repeated up to 20 times (`DOWNLOAD_ROUNDS`), waiting a minute longer each time.
- **Checks and deletions:** every file's SHA-256 must match ModelScope. `ms-hub` discards a file or partial file that fails this check, or that the server cannot resume, and fetches it again. So `download` only works on folders it started itself (with `SRC/.download/`), and leaves a completed one alone.
- **Done:** the log ends with `Download complete` and `SRC/.download/complete.json` names the repo, revision and tool version. `stage` and `start` refuse a folder whose download has not completed.
- **Where:** put `SRC` on the tenant network drive. A folder under `/root` gets a warning, because it counts toward the saved image size. The staff folder `$FORBIDDEN/` is refused.
- **Route:** the download and pip install use `DOWNLOAD_PROXY` only when it is set in `server.env` and its port is listening on the server. Otherwise, both connect directly.

`dsctl.sh` needs no tmux, so `download` also works on the CPU-only downloader instance: bootstrap it, or copy `dsctl.sh` and the profile to `/root/deepseek-w8a8/`. By hand: `PYTHONPATH=<install folder> python -m modelscope_hub.cli.main download REPO --revision COMMIT --local-dir SRC`.

## Add another model

Each model has a profile `models/<name>.env`. The file name is the profile name: letters, digits, `.`, `-` and `_` only. Clients send it as the model name unless the profile sets `SERVED_NAME`.

| Field | Meaning |
| --- | --- |
| `STATUS` | Required. `validated`: started and tested through `dsctl.sh` on the hardware, with the evidence named in the profile. `experimental`: has serving settings that have not been run that way yet; `start` warns. `download-only`: no serving settings; `start` refuses |
| `REPO` | ModelScope `owner/name`, used by `download` |
| `REVISION=${REVISION:-…}` | ModelScope commit id to download; `download` refuses without one |
| `INCLUDE=(…)` | Optional globs; `download` fetches only matching files. Empty or absent means the whole repository |
| `SRC` | Absolute model folder on the network drive. `stage` copies its top-level files into RAM; subfolders are skipped with a warning. |
| `MAX_MODEL_LEN=${MAX_MODEL_LEN:-…}`, `MAX_NUM_SEQS=${MAX_NUM_SEQS:-…}` | The profile's defaults; a value on the command line still wins |
| `VLLM_ENV=(…)` | Environment variables for vLLM |
| `VLLM_ARGS=(…)` | Model-specific vLLM flags. They come after the generic flags (`NUM_GPUS` GPUs, ports, memory, batch sizes); `EXTRA_ARGS` comes last. |
| `TEST_KWARGS` | Extra JSON fields for the `test` request |
| `SERVED_NAME=${SERVED_NAME:-…}` | Optional model name that clients send; the default is the profile name. Profiles of one checkpoint set the same name, so clients need no change when you switch between them |
| `RUNTIME` | Optional venv prefix from `scripts/install-glm-runtime.sh`. `start` refuses until its `VALIDATED.json` exists, then runs vLLM through its `activate` script. Empty means `/opt/conda`'s vLLM 0.28 |
| `ENGINE` | `vllm` (default) or `sglang`. With `sglang`, `start` runs `PYTHON -m sglang.launch_server` and passes `GPU_MEM_UTIL`, `MAX_NUM_SEQS`, `MAX_BATCHED_TOKENS` and `MAX_MODEL_LEN` as `--mem-fraction-static`, `--max-running-requests`, `--chunked-prefill-size` and `--context-length` |
| `PYTHON` | Python that runs SGLang; default `python` |
| `SGLANG_ENV=(…)`, `SGLANG_ARGS=(…)` | Like `VLLM_ENV` and `VLLM_ARGS`, for an `ENGINE=sglang` profile. `@MODEL_DIR@` in `SGLANG_ARGS` becomes the RAM copy's folder |

Settings that belong to an image rather than a model live once in `runtimes/<name>.env`. `runtimes/sglang-maca-3.10.1.env` sets `PYTHON` and the MACA paths for SGLang 0.5.19 on MACA 3.10.1 in `/opt/conda`. A profile for that image sources it before its own settings and then adds to `SGLANG_ENV` with `+=`, as `models/glm-5.3-flash-w8a8-int8-v2-sglang.env` does.

1. On the PC, copy `projects/deepseek/server/models/deepseek-v4-flash-w8a8.env` to `models/<name>.env`.
2. Set `REPO` and `REVISION`, and set `SRC` to a new folder under the tenant folder `$MODEL_STORE/`. Replace `VLLM_ENV`, `VLLM_ARGS` and `TEST_KWARGS` with that model's own settings; the DeepSeek ones only fit DeepSeek V4. Set `STATUS=experimental`, or `download-only` while it has no serving settings.
3. Copy it to the server with the bootstrap command (add `--update` if other files changed too).
4. On the server: `MODEL=<name> ./dsctl.sh download`. Wait for `Download complete`.
5. `./dsctl.sh stop`, then `MODEL=<name> ./dsctl.sh start` and `MODEL=<name> ./dsctl.sh test`. Only one model can use port 8000 at a time. Once `test` passes, set `STATUS=validated` and name the evidence in a comment.

Each model keeps its own RAM copy. The DeepSeek copy uses about 277 GiB; the RAM copier refuses to start without 64 GiB of headroom, so release one copy first if both do not fit (see "Stop the server"). The `test` request expects the answer 258 from any model.

## How the RAM copy works

- The durable checkpoint sits on the network drive: `$MODEL_STORE/deepseek-v4-flash-preview-w8a8`, 297 GB. Nothing writes to it.
- `scripts/ram_stage.py` copies each top-level file into a RAM-only file (Linux `memfd`), seals it read-only and links it into a new folder `model-ram-<model>-<time>/`. It does not verify checkpoint integrity. After the last file it writes `RAM_STAGE_READY.json` and keeps running, because the RAM copy lives only as long as this keeper process.
- The keeper runs detached (`setsid nohup`), so it survives SSH disconnects. An instance restart or a killed keeper loses the RAM copy. The old folder then holds dead links, and `dsctl.sh` makes a fresh copy in a new folder.
- `dsctl.sh` serves a RAM copy only when the live keeper's `--source` equals the profile's `SRC` and its READY record exists.
- Why: weights load in about 20 seconds from RAM instead of about 732 seconds from the network drive.
- `start` never loads directly from the network drive: RAM first, always.
- The copy uses about 277 GiB of the 1399 GiB container memory limit and refuses to start without 64 GiB of headroom.

## Without the script

The same steps by hand:

```bash
cd /root/deepseek-w8a8
SRC=$MODEL_STORE/deepseek-v4-flash-preview-w8a8
RAM=/root/deepseek-w8a8/model-ram-manual    # must not exist yet

# 1. Copy into RAM (about 10 min). Skip when ./dsctl.sh status shows READY; use that folder as RAM instead.
setsid nohup nice -n 10 python -u scripts/ram_stage.py $RAM --source $SRC >> logs/ram-stage-manual.log 2>&1 < /dev/null &
tail -n 2 logs/ram-stage-manual.log        # repeat until it prints READY

# 2. Start vLLM from RAM (about 2 min)
NO_PROXY=127.0.0.1,localhost MACA_SMALL_PAGESIZE_ENABLE=1 TILELANG_CLEANUP_TEMP_FILES=0 setsid nohup \
  vllm serve $RAM --served-model-name deepseek-v4-flash-w8a8 \
  --tensor-parallel-size 8 --distributed-executor-backend mp \
  --quantization compressed-tensors --dtype bfloat16 --kv-cache-dtype bfloat16 \
  --block-size 256 --gpu-memory-utilization 0.85 --tokenizer-mode deepseek_v4 --trust-remote-code \
  --max-model-len 1048576 --max-num-seqs 4 --max-num-batched-tokens 4096 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --reasoning-parser deepseek_v4 --tool-call-parser deepseek_v4 --enable-auto-tool-choice \
  --host 127.0.0.1 --port 8000 >> logs/vllm-manual.log 2>&1 < /dev/null &
curl --noproxy '*' -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health   # 200 when ready

# 3. Stop
pkill -TERM -x vllm
```

`dsctl.sh start` also sets cache folders under `/root/.cache`. It writes the exact command it ran as the first line of each `logs/vllm-*.log`.

## Troubleshooting

| Message or symptom | What to do |
| --- | --- |
| `ssh` hangs or the connection is refused | SSH cannot reach the server (step 1 of "Start the server"), or the SSH port changed. Use the port the platform shows now. |
| `ssh` typed in Git Bash fails or hangs | Use PowerShell's `ssh` (Windows OpenSSH). Git's `ssh` cannot run the Windows proxy command. |
| `Set PORT to the instance's current SSH port` | Set `$env:PORT` to the current SSH port, then run the command again. |
| `NOT COPIED: a different file is already at these paths` | Look at the listed files. To replace them, rerun with `--replace` (xfer) or `--update` (bootstrap). |
| `Missing … run bootstrap.sh from the PC` or `No profile …` | Run the bootstrap command; it copies the scripts, profiles and `control.json`. |
| `curl: command not found`, or `start` waits until it times out | The image lacks curl. Run the bootstrap command, or on the server `bash /root/deepseek-w8a8/scripts/server-packages.sh`. |
| `MiniMax H3 requires ffmpeg and ffprobe … missing executables: ffprobe` | The MetaX image ships no `ffprobe`, and its `/usr/bin/ffmpeg` is a MetaX build that cannot load `libxcb-shm.so.0`. Run `bash /root/deepseek-w8a8/scripts/server-packages.sh`; it installs Ubuntu's `ffmpeg` package over both. |
| Every H3 request fails with `No such file or directory: 'ninja'` | The same script installs `ninja-build`, which SGLang needs to compile the fused QKNorm+RoPE kernel on first use. |
| `Failed to fetch … mirrors.huaweicloud.com … Connection refused` | The instance's outbound path is not up yet. Wait, then run `server-packages.sh` again; it installs nothing until the mirror answers. |
| H3 reports `Could not find model at …` and tries to download from Hugging Face | SGLang reads the pipeline from the folder name, so `--model-path` must be a folder whose name contains `minimax-h3` and which holds `FL2VA/`, not `FL2VA/` itself. `--model-id` and `--pipeline-class-name` do not override this. See `models/minimax-h3-fl2va.env`. |
| `Inference disabled` | Set `"allow_inference": true` in `/root/deepseek-w8a8/control.json`. |
| `Download into … is not complete` | `MODEL=<name> ./dsctl.sh download`; it resumes. |
| `No REVISION in …` | Add `REVISION=${REVISION:-<commit id>}` to the profile, or run `REVISION=<commit id> ./dsctl.sh download`. |
| `… already has files that dsctl did not download` | That folder was filled another way. Download into a new, empty `SRC` instead. |
| `Still incomplete after 20 rounds` | Read the log for `ms-hub`'s error. Then run `./dsctl.sh download` again; partial files are kept. |
| `Server processes exist but are not healthy` | `./dsctl.sh stop`, then `./dsctl.sh start`. |
| `Port 8000 is used by another program` | `ss -ltnp 'sport = :8000'` shows which program. |
| `Port 8000 already serves …` | Another model is running. `./dsctl.sh stop` first. |
| `vLLM exited during startup` or `sglang exited during startup` | Read the printed log lines; the full log path is printed too. |
| `RAM copy stopped before READY` | Read the printed log lines. A `MemoryError` means less than about 341 GiB of container memory is free. |
| `Not healthy after 1200s` | `./dsctl.sh logs` shows the vLLM log. |
| Still running after `stop` | Run the printed `kill -9` command for the listed PIDs. |

## Files

On the server, in `/root/deepseek-w8a8/`:

- `dsctl.sh`: control script. `models/*.env`: one profile per model. `runtimes/*.env`: settings shared by the profiles for one image.
- `scripts/ram_stage.py`: RAM copier and keeper; checkpoint integrity verification is disabled.
- `scripts/server-packages.sh`: installs missing apt tools; the bootstrap runs it.
- `tools/modelscope-hub-0.5.1/`: the ModelScope CLI, installed by the first `download`. An older `scripts/modelscope_download.py` may remain from before 29 October; it is no longer used.
- `logs/vllm-*.log`, `logs/ram-stage-*.log` and `logs/download-*.log`: one log per start, copy or download.
- `control.json`: inference on/off switch.
- Older `scripts/serve_*.sh` launchers point to old paths or settings. Use `dsctl.sh` instead. Other folders hold evidence from the 27–28 October experiments.

On the PC: `dsctl.sh`, `models/`, `runtimes/`, this runbook and `bootstrap.sh` in `projects/deepseek/server/`; `ram_stage.py`, `server-packages.sh` and `xfer.sh` in the shared `lib/` (see [lib/README.md](../../../lib/README.md)). Offline checks, run from the workspace folder in Git Bash; they write only under `.cache/quality/`:

- `bash projects/deepseek/server/test_dsctl.sh`
- `bash projects/deepseek/server/test_bootstrap.sh` (the setup step on a fake `/root`)
- `bash lib/test_xfer.sh` (also real `sftp` against a local sftp-server), and the `lib/` unit tests listed in its README

## Deployment notes

Dated records of earlier deployments. The ports, process IDs and RAM copies they name were current on those dates only.

### PPU W8A8 deployment, 15 November 2026

SSH port 31949 has four PPU-ZW810 devices and uses installed SGLang, FP8 KV and a 224-request cap. The service remains live after 68 audited benchmark cases, including a full warmed concurrency repeat and focused context repeats. The C550 controller commands above apply to MetaX hosts; the [PPU report](../results/20261115-0731-ppu/README.md) contains the tested PPU command, RAM recovery procedure, updated plots and benchmark evidence.

### W4A8 deployment — 15 November 2026

SSH port 30831 has four C550 64 GiB GPUs, stock MetaX vLLM 0.28, and a live READY RAM stage for `deepseek-v4-flash-0731-w4a8`. Arithmetic acceptance passed and the complete performance matrix reached 3,160 generated tok/s and 1M context without preemptions. All 80 uncapped general-prompt responses finished. Dedicated single-client 32K retrieval scored 0/4; the user stopped further tests after diagnosis and an uncapped request. The API remains healthy. See the [W4A8 report](../results/20261115-0731-w4a8/README.md) for exact outcomes and remaining coverage.

```bash
cd /root/deepseek-w8a8
MODEL=deepseek-v4-flash-0731-w4a8 bash dsctl.sh status
MODEL=deepseek-v4-flash-0731-w4a8 bash dsctl.sh start
MODEL=deepseek-v4-flash-0731-w4a8 bash dsctl.sh test
nvtop
```

The W4A8 profile selects TP4, BF16 KV, a 1,048,576-token limit, 256 running sequences, 4,096 batched tokens, 0.85 GPU memory utilization, async scheduling and decode graphs. At 384 clients, its sequence cap causes long queues; 256 clients gave similar aggregate output with much lower p95 TTFT. DSpark is disabled. The user-authorized full Ubuntu upgrade completed without removals; MACA 3.8.2.6 and KMD 3.8.30 remain unchanged. C550-enabled nvtop 3.3.2 is installed.

### W8A8 deployment — 13 November 2026

The 0731 W8A8 profile is running on SSH port 31468, from the RAM copy `model-ram-deepseek-v4-flash-0731-w8a8-20261113-130830` (keeper PID 1297424; the GLM RAM copy, keeper 21545, is also kept). On the server, use:

```bash
cd /root/deepseek-w8a8
MODEL=deepseek-v4-flash-0731-w8a8 ./dsctl.sh status
MODEL=deepseek-v4-flash-0731-w8a8 ./dsctl.sh start
MODEL=deepseek-v4-flash-0731-w8a8 ./dsctl.sh test
```

The profile is tuned for throughput: context 1,048,576, `MAX_NUM_SEQS=384`, `GPU_MEM_UTIL=0.90`, `--async-scheduling`, graph decode. It reached 3,753 output tok/s with 384 concurrent short requests, against 2,948 for the earlier 504-sequence, 0.85 profile ([results](../results/20261113-0731-throughput-tuning/README.md)). To connect from the PC, forward port 8000 with `ssh -L 8000:127.0.0.1:8000 -p 31468 root@<ssh-host>`; use model `deepseek-v4-flash-0731-w8a8` at `http://127.0.0.1:8000/v1`.

The older `deepseek-v4-flash-w8a8` profile is the preview checkpoint.

- Verified 28 October 2026 on the server: `start` was ready in 110 seconds from the RAM copy, `test` answered 258, and `stop` finished in 12 seconds.
- The 510 GB DeepSeek V4.1 checkpoint was fetched on 28–29 October with the workspace's own downloader, which `ms-hub` replaced on 29 October. The copy helper ran inside the GLM bootstrap on 28 October.
- Verified 29 October on real servers: `bootstrap.sh` and `--update` on the DeepSeek instance; a copy-helper round trip of 39 files on the GLM MetaX instance; an `ms-hub` download on the CPU-only downloader that resumed after its process was killed and passed SHA-256; the apt package step on all four instances (9 to 61 seconds each).
- Not working since 29 October on the instance named `ds-v41-flash-inference-metax`: vLLM exits at startup because its `vllm_metax 0.32.0+maca3.9.1.6` plugin imports `vllm.models.qwen4_exp.config`, which that image's `vllm 0.32.0+empty` does not have. Unresolved.
