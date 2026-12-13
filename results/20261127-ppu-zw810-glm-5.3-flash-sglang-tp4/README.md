# GLM-5.3-Flash W8A8 INT8 on four PPU-ZW810 cards

**27 November 2026. Stopped at Step 3.** The one memory fallback allocated its Mamba and KV caches, then TileLang failed during prefill CUDA graph capture. SGLang exited before serving HTTP. Effective `max_running_requests`, decode graph coverage, the arithmetic check, and benchmark results are unavailable.

| SGLang attempt | Result | Evidence |
| --- | --- | --- |
| 1 | SGLang `0.5.21+1ccf267d76` rejected `--cuda-graph-max-bs 256` as ambiguous during argument parsing. | [Launcher](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/glm/evidence/20261127-glm53-ppu-sglang-tp4/launch-attempt1-ambiguous-flag.sh), `Log`, `PID` |
| 2 | Changed the flag to `--cuda-graph-max-bs-decode 256`. PID 20271 started at 06:32:14 +08:00. All 62 shards loaded. The scheduler exited at 06:38:18 while sizing the KV cache. SGLang reported `Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=0.9.` | [Launcher](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/glm/evidence/20261127-glm53-ppu-sglang-tp4/launch-attempt2-kv-memory.sh), `Log`, `PID` |
| 3 | PID 30576 started at 06:39:02 +08:00 with 128 running requests, decode graphs through batch 128, and 256 Mamba slots requested. All ranks allocated the 256 Mamba slots and a BF16 KV pool of 92,736 tokens. All ranks hit `AssertionError: warp_row_tiles must be greater than 16, got 8` at 06:50:11 during breakable prefill CUDA graph capture. | [Launcher](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/glm/evidence/20261127-glm53-ppu-sglang-tp4/launch.sh), `Log`, `PID` |

| Staging attempt | Result | Evidence |
| --- | --- | --- |
| 1 | `fcntl(F_ADD_SEALS)` returned `OSError: [Errno 16] Device or resource busy` in `seal()` on weight shard 36 of 62. The keeper exited before `READY`. The partial stage's 41 links are preserved at `/root/glm-ppu/model-ram-glm53-attempt1-ebusy`. | `Log`, `PID` |
| 2 | Same loader and staging command. All 62 weight shards staged. The poll observed `READY` at 06:25:50 +08:00, and keeper PID 12462 was still live at 06:28:29 +08:00. | `Log`, `PID` |

Preflight found four idle 96 GiB PPU-ZW810 cards and 2.0 TiB host RAM. All launches requested TP4 and left graph enablement at runtime defaults.

## 29 October comparison

TTFT measures arrival of the first generated text, including reasoning. TPOT is estimated from the first and last text events and completion token counts. The comparison uses a 128-token cap and max reasoning.

| Concurrency | 29 Oct output tok/s | TTFT p50 (ms) | TPOT p50 (ms) | 27 Nov output tok/s, TTFT, TPOT |
| --- | ---: | ---: | ---: | --- |
| C1 | 52.8507 | 162.908 | 17.759 | Unmeasured |
| C256 | 490.6629 | 31,509.897 | 30.725 | Unmeasured |

The summaries and startup log record the baseline measurements and server settings. [C1 summary](../20261029-ppu-zw810-glm-5.3-flash-tp4/baseline-c1/c1-summary.json), [C256 summary](../20261029-ppu-zw810-glm-5.3-flash-tp4/baseline-c256/c256-summary.json), [baseline startup log](../20261029-ppu-zw810-glm-5.3-flash-tp4/tp4-baseline-reuse-20261029.log)

| Setting | 29 October baseline | 27 November fallback settings |
| --- | --- | --- |
| SGLang | Unknown | `0.5.21+1ccf267d76` installed |
| `serving_sweep.py` SHA-256 | `349583266d746a8a8b61575f818d0a36530ba76afeaaaf42df5c750ddf96b78b` | `a0bc5c7e058d96d45b8119021146c9a12e6b46a2953343bea08df991f1456e4d` |
| Max running requests | 16 | 128 requested |
| Context length | 1,048,576 | 262,144 |
| Static memory fraction | 0.90 | 0.90 |
| Mamba slots | 80 | 256 allocated |

Any future throughput comparison also needs to account for the scheduler cap, context length, Mamba slots, and collector revision.

## Commands and evidence

All SSH, SCP, and `sha256sum` commands ran through Git Bash. SSH and SCP used `SSH_AUTH_SOCK=/tmp/cc-agent.sock`, `-o BatchMode=yes -o StrictHostKeyChecking=no -o ClearAllForwardings=yes -o LogLevel=ERROR`, endpoint `root@<ssh-host>`, and port `31491` via `-p` or `-P`. Polls used `-o ServerAliveInterval=60 -o ServerAliveCountMax=3` and checked readiness and process state every 60 seconds on the instance.

The retry moved the partial directory aside because the loader requires a fresh destination. It reused the existing remote loader after checking its script SHA-256 against the first attempt's tool record.

```bash
cd /root/glm-ppu
sed -n '/  ram_stage.py$/p' logs/tool-sha256.txt | sha256sum -c -
mv -T -- model-ram-glm53 model-ram-glm53-attempt1-ebusy
mv -T -- logs/stage-glm53.log logs/stage-glm53-attempt1-ebusy.log
mv -T -- logs/stage-glm53.pid logs/stage-glm53-attempt1-ebusy.pid
nohup python3 -B /root/glm-ppu/ram_stage.py /root/glm-ppu/model-ram-glm53 \
  --source $MODEL_STORE/glm-5.3-flash-w8a8-int8 \
  </dev/null >logs/stage-glm53.log 2>&1 &
printf '%s\n' "$!" >logs/stage-glm53.pid
```

After `READY`, the three existing benchmark scripts and three datasets matched the local workspace copies by SHA-256. SGLang PID 16488 started at 06:26:52 +08:00 and had exited by 06:28:05 +08:00. The launch script records the full flags and sourced environment.

```bash
cd /root/glm-ppu
bash -n launch.sh
nohup bash /root/glm-ppu/launch.sh </dev/null >logs/sglang.log 2>&1 &
printf '%s\n' "$!" >logs/sglang.pid
curl --noproxy '*' -fsS --max-time 10 http://127.0.0.1:8000/health
python3 -B -c 'from importlib.metadata import version; print(version("sglang"))'
```

The loader, benchmark scripts, and first launcher match the original tool record (`logs/tool-sha256.txt`, since deleted). The two resumed launchers were hashed when started.

```text
c59bfe696c56a71ac0b9eef61c43e3d7f194335b0b144efe80bb2510af8f0f36  ram_stage.py
5448fd58031eaa76c5db0805d44318811c7f0d976bcdc02f9927863ec2ac492b  bench/bench_matrix.py
a0bc5c7e058d96d45b8119021146c9a12e6b46a2953343bea08df991f1456e4d  bench/serving_sweep.py
004c1d95da55dffe5a42634bf44b6a6de22c74fcd5738b1a230469e0605b9656  bench/prepare_context_cases.py
d2badf40be7864c0ea4e93376d61d31c136d8e385a6c8c793a81846c97ab6466  launch-attempt1-ambiguous-flag.sh
c66f8f19801d2874fa2c4d3cf3fdc52879a416ce7cc50c05d1283fe4000a9d23  launch-attempt2-kv-memory.sh
5802af6fb40e708faa48ccc746fdd79fa8684cf9d7e8e305150404b8b76e4622  launch.sh
```

For attempt 2, the attempt 1 launcher was copied and the attempt 1 log and PID record were renamed, then the same `nohup` command ran with the updated `launch.sh`.

```bash
cd /root/glm-ppu
cp -p -- launch.sh launch-attempt1-ambiguous-flag.sh
sed -i -- 's/--cuda-graph-max-bs 256/--cuda-graph-max-bs-decode 256/' launch.sh
bash -n launch.sh
mv -T -- logs/sglang.log logs/sglang-attempt1-ambiguous-flag.log
mv -T -- logs/sglang.pid logs/sglang-attempt1-ambiguous-flag.pid
nohup bash /root/glm-ppu/launch.sh </dev/null >logs/sglang.log 2>&1 &
printf '%s\n' "$!" >logs/sglang.pid
```

For attempt 3, the brief's memory fallback changed the three capacity arguments. The context length and static memory fraction stayed at 262,144 and 0.90.

```bash
cd /root/glm-ppu
cp -p -- launch.sh launch-attempt2-kv-memory.sh
sed -i -e 's/--max-running-requests 256/--max-running-requests 128/' \
  -e 's/--cuda-graph-max-bs-decode 256/--cuda-graph-max-bs-decode 128/' \
  -e 's/--max-mamba-cache-size 512/--max-mamba-cache-size 256/' -- launch.sh
bash -n launch.sh
mv -T -- logs/sglang.log logs/sglang-attempt2-kv-memory.log
mv -T -- logs/sglang.pid logs/sglang-attempt2-kv-memory.pid
nohup bash /root/glm-ppu/launch.sh </dev/null >logs/sglang.log 2>&1 &
printf '%s\n' "$!" >logs/sglang.pid
```

The following benchmark commands were prepared for use after the server and CUDA-graph checks. [October prompt-generation recipe](../20261029-ppu-zw810-glm-5.3-flash-benchmark/scripts/run-sweep-short.sh), [C550 matrix arguments](../20261127-c550-glm-5.3-flash-sglang/manifest.json)

```bash
source /usr/local/PPU_SDK/envsetup.sh
source /usr/local/pccl/envsetup.sh
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export PYTHONDONTWRITEBYTECODE=1
base=/root/glm-ppu
compare=$base/results/compare-20261029
sweep=$base/results/bench-20261127-sglang-tp4
mkdir "$compare"
jq -n -c --slurpfile rows "$base/bench/real_queries_20261027.jsonl" --argjson n 256 --arg run 256 \
  'range(0;$n) as $i | $rows[$i % ($rows|length)] |
   .prompt = ("Run " + $run + ", request " + ($i|tostring) + ": " + .prompt)' \
  >"$compare/short-c256.jsonl"
python3 -B "$base/bench/serving_sweep.py" --effort max --max-output-tokens 128 \
  --concurrency 1 --dataset "$base/bench/c1.jsonl" --output "$compare/c1"
python3 -B "$base/bench/serving_sweep.py" --effort max --max-output-tokens 128 \
  --concurrency 256 --dataset "$compare/short-c256.jsonl" --output "$compare/c256"
python3 -B "$base/bench/bench_matrix.py" --output "$sweep" --effort low \
  --short-levels 1,2,4,8,16,32,64,128,256 --context-source "$base/bench/rfc9293.txt" \
  --context-targets 4000,16000,64000,131072,250000 --context-levels 1,2,4 \
  --context-max-batch-tokens 600000
```

All three launchers and all 11 log, PID, and tool-hash files match the instance by SHA-256. The log and PID entries for attempt 1 now use their preserved filenames in `raw-files.sha256`. The four new entries cover attempts 2 and 3. All 11 entries passed `sha256sum -c` from `projects/glm`.

At 06:50:39 +08:00, `/health` was unreachable, `/root/glm-ppu/results/` was empty, and RAM keeper PID 12462 was live. `server-info.json`, arithmetic output, benchmark telemetry, and result folders were never generated. All available evidence is local. Shutting down the instance would release the staged checkpoint.
