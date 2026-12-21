# C550 model server runbook

How to run models on MetaX C550 GPUs at Fudan with `dsctl.sh`: DeepSeek V4 Flash, GLM-5.3-Flash and MiniMax H3, under vLLM or SGLang. Most profiles use eight GPUs; the 0731 W4A8 and MiniMax H3 profiles use four. To set up the standard GLM-5.3-Flash server in one command, follow [docs/runbooks/deploy-glm.md](../../docs/runbooks/deploy-glm.md). The control script is `/root/deepseek-w8a8/dsctl.sh` on the server. This file is next to it as `README.md`. Local copies are in `serve/c550/` of the workspace; the RAM copier and the copy helper are shared tools in `lib/`. Downloads use the official ModelScope CLI, `ms-hub`. The GLM-5.3-Flash profiles live here, but their benchmark and diagnostic evidence lives in the run folders under `results/` (index: [results/README.md](../../results/README.md)) and the GLM helper scripts in `serve/c550/glm-5.3-flash/`; look there before measuring a GLM-5.3-Flash configuration again.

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

- OpenAI-compatible base URL `http://127.0.0.1:8000/v1`, with the model name that `./dsctl.sh status` shows after `model=`. It is one unified request id per model (for example `deepseek-v4.1-flash-1214` or `glm-5.3-flash`), not the profile name. The server has no API key. If a client insists on one, type any text.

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

## Profiles

Every profile in `models/` (`./dsctl.sh list` shows each one's STATUS, engine and request model id):

**Request model ids are unified per model.** OpenAI requests send the model's base id, never the profile file name: `deepseek-v4-flash-0731` for all DeepSeek V4 Flash 0731 profiles, `deepseek-v4-flash-preview` for the earlier MetaX preview (`deepseek-v4-flash-w8a8`), `deepseek-v4.1-flash-1214` for all DeepSeek V4.1 Flash 1214 profiles, `glm-5.3-flash` for every GLM-5.3-Flash profile (vLLM or SGLang, v2 or v3, DSpark, DFlash2, offload, or download-only), `qwen4-35b-a3b` for the Qwen4 W8A8 profile, `qwen3.8-flash-next` for Qwen3.8-Flash-Next, `qwen3.8-27b`, `gemma-4-31b-it`, `magistral-small-2509`, and `minimax-h3` for the video profile. Quantization, engine (`-sglang`), speculative decoding (`-dspark`, `-dflash2`), indexer, layout and `orca-` differences stay in the profile name and its `SERVED_NAME` line, so a client keeps the same id when you switch variants. For example, `"model": "glm-5.3-flash"` works with `glm-5.3-flash-w8a8-int8-v3-sglang-dflash2`, and `"model": "deepseek-v4.1-flash-1214"` with any `deepseek-v4.1-flash-1214-w4a8*` profile.

| Profile | What it is |
| --- | --- |
| `deepseek-v4.1-flash-1214-w4a8` | DeepSeek V4.1 Flash 1214 W4A8 (ModelScope `eric310/ressl-DeepSeek-V4.1-Flash-1214-W4A8`, revision `bbed1b12`) under SGLang 1.0.0 (MACA 3.10.1) on 8x MetaX C550, with DSpark speculative decoding and HiCache (L2 host RAM, L3 SharedRAMHiCache). Experimental. Starts from a RAM copy made by `./dsctl.sh stage`, and applies the three DSv4 wheel patches in `patches/` at start. Defaults: 32 running requests, GPU memory 0.78, context 1,048,576 tokens. |
| `deepseek-v4.1-flash-1214-w4a8-int8-index` | Variant of `deepseek-v4.1-flash-1214-w4a8.env` with `SGLANG_DSV4_INDEX_CACHE_TYPE=int8` to use the patched MACA DeepGEMM INT8 paged MQA logits and `topk_transform_paged` path instead of the Triton manual FP4 indexer. |
| `deepseek-v4.1-flash-1214-w4a8-int8-index-nodspark` | Variant of `deepseek-v4.1-flash-1214-w4a8.env` with `SGLANG_DSV4_INDEX_CACHE_TYPE=int8` and `DSPARK=0` (INT8 indexer cache with DSpark speculative decoding disabled). |
| `deepseek-v4.1-flash-1214-w4a8-int8-index-dspark-draft6` | Variant of `deepseek-v4.1-flash-1214-w4a8.env` with `SGLANG_DSV4_INDEX_CACHE_TYPE=int8` and DSpark at the checkpoint's native maximum block size, `gamma=5` (`DSPARK_BLOCK=5`), giving `speculative_num_draft_tokens=6` instead of the base profile's default 4. |
| `deepseek-v4.1-flash-1214-w4a8-int8-index-dspark-draft6-pd-prefill` | Prefill worker for disaggregated serving, based on the draft6 profile and transferring KV over Mooncake TCP on `eth0`. Defaults: `HOST=0.0.0.0`, port 8002, GPU memory 0.72, 64 running requests, 8192-token prefill chunks, CUDA graphs off, no prefill/decode interleaving, shortest-prefill-first scheduling with aging, HiCache on, and bootstrap port 8998. Experimental; start alongside a matching decode worker. |
| `deepseek-v4.1-flash-1214-w4a8-int8-index-dspark-draft6-pd-decode` | Decode worker for disaggregated serving, based on the draft6 profile and receiving KV over Mooncake TCP on `eth0`. Defaults: `HOST=0.0.0.0`, port 8000, GPU memory 0.80, 32 running requests, decode CUDA graphs on for batches 1..32 (`CUDA_GRAPH_BS_DECODE`), no prefill/decode interleaving, SPF scheduling disabled, and HiCache off. Experimental; start alongside a matching prefill worker. |
| `deepseek-v4.1-flash-1214-w4a8-nodspark` | Variant of `deepseek-v4.1-flash-1214-w4a8.env` with DSpark speculative decoding force-disabled (`DSPARK=0`). |
| `deepseek-v4-flash-0731-w4a8` | DeepSeek V4 Flash 0731, MetaX W4A8. Read by dsctl.sh. |
| `deepseek-v4-flash-0731-w8a8-sglang-dspark` | DeepSeek V4 Flash 0731 W8A8 under SGLang 0.5.19 (MACA 3.10.1) on 8x MetaX C550, with DSpark speculative decoding. DSpark is a draft head bundled in the same checkpoint: the draft model path is the RAM copy's folder (@MODEL_DIR@), so the draft never reads from shared storage. |
| `deepseek-v4-flash-0731-w8a8-sglang` | DeepSeek V4 Flash 0731 W8A8 under SGLang 0.5.19 (MACA 3.10.1) on 8x MetaX C550. Same checkpoint as deepseek-v4-flash-0731-w8a8.env, which serves it with vLLM instead. |
| `deepseek-v4-flash-0731-w8a8` | DeepSeek V4 Flash 0731, MetaX W8A8. Read by dsctl.sh. |
| `deepseek-v4-flash-w8a8` | DeepSeek V4 Flash W8A8 (MetaX preview). Read by dsctl.sh. |
| `gemma-4-31b-it` | Download profile; serving compatibility has not been validated. |
| `glm-5.3-flash-adaptive-spec` | Adaptive speculative-decoding plan (JSON) that the v3 SGLang profiles pass as `--speculative-adaptive-config`. |
| `glm-5.3-flash-dflash2` | Download/stage profile; serving compatibility has not been validated. |
| `glm-5.3-flash-speculator-dspark` | Download profile; serving compatibility has not been validated. |
| `glm-5.3-flash-w8a8-int8-v2-sglang-dspark-offload` | Variant of glm-5.3-flash-w8a8-int8-v2-sglang.env for 4 GPUs instead of 8: the DSpark draft on, INT8 KV, and the routed experts offloaded to host RAM so the whole 45-layer target fits. |
| `glm-5.3-flash-w8a8-int8-v2-sglang-nodcp-hicache` | Variant of glm-5.3-flash-w8a8-int8-v2-sglang.env without DCP, with the host (CPU RAM) prefix cache on: the KV cache is 489,664 tokens shared by all running requests, the host tier holds eleven times that (11 is the largest ratio that passed 8 cycles, 66.19 GB per rank; ratio 2 measured 979,392 tokens and 12.03 GB per rank; 12 and 16 failed at startup with the pinned-allocation error; production ran 10 via HICACHE_RATIO=10), prompts go up to 262,144 tokens, and GPU_MEM_UTIL is 0.78. It does not need the DCP patch. Set HICACHE_RATIO= (empty) to run without the host tier. |
| `glm-5.3-flash-w8a8-int8-v2-sglang-spec-off` | Variant of glm-5.3-flash-w8a8-int8-v2-sglang.env: the same long-context DCP setup with speculative decoding off. Use it from about 48 concurrent clients; the measured figures are in that profile. |
| `glm-5.3-flash-w8a8-int8-v2-sglang` | GLM-5.3-Flash W8A8 under SGLang 0.5.19 (MACA 3.10.1) on 8x MetaX C550. Same checkpoint as glm-5.3-flash-w8a8-int8-v2.env, which serves it with vLLM instead. |
| `glm-5.3-flash-w8a8-int8-v2` | Converted W8A8 checkpoint, served by vLLM. |
| `glm-5.3-flash-w8a8-int8-v3-sglang-dflash2` | GLM-5.3-Flash W8A8 INT8 under SGLang 0.5.21 on 8x MetaX C550 with the official DFlash2 block-diffusion draft (incoai/GLM-5.3-Flash-DFlash2, downloaded by glm-5.3-flash-dflash2.env), tuned for batch 1/2/4 rather than throughput. Reuses glm-5.3-flash-w8a8-int8-v3-sglang.env with both of its speculative paths off, then adds DFLASH's own flags. |
| `glm-5.3-flash-w8a8-int8-v3-sglang-nol3` | GLM-5.3-Flash v3 W8A8 INT8 under SGLang 0.5.21 on 8x MetaX C550 (TP8, DCP off, INT8 KV, HiCache 7, DSpark=6 draft, L3 storage backend off). Same as glm-5.3-flash-w8a8-int8-v3-sglang.env but without --hicache-storage-backend, to isolate the SharedRAMHiCache hang found on 12 December 2026 (server/README.md "GLM-5.3-Flash under SGLang"): all 8 TP schedulers spun at 99% CPU with 0% GPU util and the detokenizer never responded, right after that profile switched its L3 backend from file to shared_ram_hicache.SharedRAMHiCache. |
| `glm-5.3-flash-w8a8-int8-v3-sglang` | GLM-5.3-Flash v3 W8A8 INT8 under SGLang 0.5.21 on 8x MetaX C550 (TP8, DCP off, INT8 KV, HiCache 7, DSpark=6 draft). Reuses glm-5.3-flash-w8a8-int8-v2-sglang.env with DCP off. |
| `glm-5.3-flash-w8a8-int8-v3` | Download profile; serving has not been tried, so no engine arguments are recorded yet. |
| `glm-5.3-flash-w8a8` | GLM-5.3-Flash, T-Head W8A8 (INT8 per-channel weights, dynamic INT8 per-token activations). |
| `magistral-small-2509` | Download profile; includes consolidated and sharded weight formats. |
| `minimax-h3-fl2va` | MiniMax H3 Base FL2VA (text/first-last-frame to audio-video), BF16. Read by dsctl.sh. |
| `orca-glm-5.3-flash-fp8` | Download profile for `eric310/GLM-5.3-Flash-FP8`. |
| `orca-qwen3.8-flash-next` | Download profile for `eric310/Qwen3.8-Flash-Next`. |
| `qwen3.8-27b` | Qwen3.8-27B BF16 under SGLang 0.5.19 (MACA 3.10.1) on 4x MetaX C550, tensor parallel 4, with images and MTP speculative decoding. The flags were chosen from the image's own code and the SGLang cookbook. |
| `qwen3.8-flash-next-w8a8` | Download profile; C550 inference has not been validated. |
| `qwen4-35b-a3b-w8a8-sglang` | Qwen4-35B-A3B W8A8 under SGLang 1.0.0 (MACA 3.10.1) on 8x MetaX C550, TP8. The 1.0.0 wheel serves the checkpoint's native qwen4_moe type, so no alias patch is needed; the checkpoint's hybrid MTP head is left off. Clients send the unified model id, `qwen4-35b-a3b`. |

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
   & 'C:\Program Files\Git\bin\bash.exe' serve/c550/bootstrap.sh
   ```

   Type your key passphrase at each prompt, about 4 times. Use the full path to Git's `bash.exe`: plain `bash` in PowerShell can start WSL instead.
3. The output ends with `./dsctl.sh status` from the server. Then connect (step 2 of "Start the server") and run `./dsctl.sh start <profile>`.

What it does:

- Copies `dsctl.sh`, this `README.md`, `models/*.env` and `runtimes/*.env` to `/root/deepseek-w8a8/`, plus `ram_stage.py` and `server-packages.sh` to `/root/deepseek-w8a8/scripts/`. It also copies any files added by `bootstrap.local.sh`, an optional git-ignored file at the workspace root for your own extras.
- Skips files that are already identical. Stops before setup if a server file differs, and lists it.
- Installs missing admin and nvtop build tools with apt (see `lib/server-packages.sh`). It prevents removals, installs the dependency upgrades apt needs and records versions in `/root/apt-evidence-STAMP/`, and does nothing when all packages are present. Installed packages survive an instance restart but not a rebuild.
- Then makes the tools executable, creates `logs/`, creates `control.json` with inference on if it is missing, and shows the status. Last, it runs any server commands `bootstrap.local.sh` sets in `LOCAL_SETUP`.

After you change a file locally, run the same command with `--update` at the end. Server files that differ are renamed to `NAME.old-STAMP`, then replaced. Nothing is deleted.

## GLM-5.3-Flash and Qwen3.8-27B

Model notes for these profiles are on the model pages: [GLM-5.3-Flash](../../docs/models/glm-5.3-flash.md) and [Qwen3.8-27B](../../docs/models/qwen3.8-27b.md).

## Copy files between the PC and the server

`xfer.sh` copies one file or folder, resumes broken copies, and checks at the end that every copy matches the source's size and modification time. Run it from PowerShell in the workspace folder:

```powershell
$env:PORT = '<ssh-port>'
& 'C:\Program Files\Git\bin\bash.exe' lib/xfer.sh pull /root/deepseek-w8a8/logs results/<YYYYMMDD>-c550-<model>-server-logs
& 'C:\Program Files\Git\bin\bash.exe' lib/xfer.sh push serve/c550/models /root/deepseek-w8a8/models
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

Each model has a profile `models/<name>.env`. The file name is the profile name: letters, digits, `.`, `-` and `_` only. It describes the variant and is not the OpenAI request model id. Every profile sets `SERVED_NAME` to its model's unified request id, the base model name without variant suffixes, such as `glm-5.3-flash` or `deepseek-v4.1-flash-1214`. All profiles of one model use the same value. A profile that sets no `SERVED_NAME` falls back to its file name.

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
| `SERVED_NAME=${SERVED_NAME:-…}` | Unified OpenAI request model id: the model's base name with no quantization, engine, indexer, or speculative-decoding suffix. Every profile sets it; all profiles of one model share the same value, so clients need no change when you switch between them. When unset, dsctl falls back to the profile name. |
| `RUNTIME` | Optional venv prefix from `scripts/install-glm-runtime.sh`. `start` refuses until its `VALIDATED.json` exists, then runs vLLM through its `activate` script. Empty means `/opt/conda`'s vLLM 0.28 |
| `ENGINE` | `vllm` (default) or `sglang`. With `sglang`, `start` runs `PYTHON -m sglang.launch_server` and passes `GPU_MEM_UTIL`, `MAX_NUM_SEQS`, `MAX_BATCHED_TOKENS` and `MAX_MODEL_LEN` as `--mem-fraction-static`, `--max-running-requests`, `--chunked-prefill-size` and `--context-length` |
| `PYTHON` | Python that runs SGLang; default `python` |
| `SGLANG_ENV=(…)`, `SGLANG_ARGS=(…)` | Like `VLLM_ENV` and `VLLM_ARGS`, for an `ENGINE=sglang` profile. `@MODEL_DIR@` in `SGLANG_ARGS` becomes the RAM copy's folder |

Settings that belong to an image rather than a model live once in `runtimes/<name>.env`. `runtimes/sglang-maca-3.10.1.env` sets `PYTHON` and the MACA paths for SGLang 0.5.19 on MACA 3.10.1 in `/opt/conda`. A profile for that image sources it before its own settings and then adds to `SGLANG_ENV` with `+=`, as `models/glm-5.3-flash-w8a8-int8-v2-sglang.env` does.

1. On the PC, copy `serve/c550/models/deepseek-v4-flash-w8a8.env` to `models/<name>.env`.
2. Set `REPO` and `REVISION`, and set `SRC` to a new folder under the tenant folder `$MODEL_STORE/`. Replace `VLLM_ENV`, `VLLM_ARGS` and `TEST_KWARGS` with that model's own settings; the DeepSeek ones only fit DeepSeek V4. Set `STATUS=experimental`, or `download-only` while it has no serving settings. Set `SERVED_NAME=${SERVED_NAME:-<model-id>}` to the model's unified request id, the same value in every profile of that model; for a new model use its base name without variant suffixes.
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
  vllm serve $RAM --served-model-name deepseek-v4-flash-preview \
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

On the PC: `dsctl.sh`, `models/`, `runtimes/`, this runbook and `bootstrap.sh` in `serve/c550/`; `ram_stage.py`, `server-packages.sh` and `xfer.sh` in the shared `lib/` (see [lib/README.md](../../lib/README.md)). Offline checks, run from the workspace folder in Git Bash; they write only under `.cache/quality/`:

- `bash serve/c550/test_dsctl.sh`
- `bash serve/c550/test_bootstrap.sh` (the setup step on a fake `/root`)
- `bash lib/test_xfer.sh` (also real `sftp` against a local sftp-server), and the `lib/` unit tests listed in its README

## Deployment notes

The dated deployment notes of November 2026 are in [docs/history/deepseek-v4-flash.md](../../docs/history/deepseek-v4-flash.md).
