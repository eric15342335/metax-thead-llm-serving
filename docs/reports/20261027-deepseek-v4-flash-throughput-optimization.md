# Throughput optimization ledger (historical)

Closed 28 October 2026. Current state and known problems: [DeepSeek README](../../projects/deepseek/README.md). How to run the server: [server runbook](../../serve/c550/README.md). Final suite results: [comprehensive serving report](20261027-deepseek-v4-flash-comprehensive-serving.md). The sections below are dated observations, not current instructions.

## Status — 27 October 2026, 22:56 HKT

User finished interactive Open WebUI testing and authorized comprehensive serving experiments. Current API 423678 is healthy and reserved for benchmarking: RAM checkpoint, TP8, W8A8, BF16 main KV/compute, 1M context, maxseq4, batchtokens4096, FULL_DECODE_ONLY graphs and deepseek_v4 reasoning parser. RAM keeper 156427 remains alive. Verify these process identities before acting.

- Graph coverage regression diagnosed from installed source: maxseq3 captured only sizes 1 and 2, but three-request decode padded to 4 and fell back to eager. Current maxseq4 captures 1, 2, 4 successfully.
- Latest restart loaded weights from RAM in 20.23 seconds. Structured reasoning and final content were verified separately in streaming and nonstreaming chat responses. Default effort remains high; performance tests explicitly use low with thinking enabled.
- Comprehensive anchor sweep is running in tmux `serving-anchor-sweep-2259`; suffix2259 is an identifier, actual start 22:53 HKT. Same 16 authored prompts at client 1, 2, 3, 4, 8, uncapped output and natural stop. Client 8 is queue stress against four active sequences. Result root `/root/deepseek-w8a8/benchmarks-serving-anchor-20261027-2259`. Eight of 16 first-case requests completed at 22:56; no aggregate result yet.
- New collector `benchmarks/serving_sweep.py` (moved from deployment/ on 28 October) passed Ruff/import sorting/format, Pylint 10, strict mypy, pyscn and unit tests before execution. It measures actual nonempty reasoning/content arrivals and saves both, usage tokens, finish reasons, per-request timing and telemetry. Event gaps are explicitly not guaranteed token ITL. Smoke returned correct 258 and natural stop.
- Long-context retrieval datasets prepared from RFC9293 repeated natural text, with three known records: raw prompt counts 32756, 131117, 262005, 998848. Chat overhead is additional. These are synthetic retrieval stress tests; actual generation is still pending.
- Remaining: anchor completion, larger active-sequence/concurrency sweep, controlled prefill/batch-budget experiments, long-input inference and final local report. No new subagents or shared-store housekeeping.

## Historical status — 27 October 2026, 21:38 HKT

- Eager baseline: approximately 7–7.6 tokens/s, accepted as provisional after early stopping.
- `FULL_DECODE_ONLY` graph baseline: 3568 tokens/60 seconds = 59.47 tokens/s. Two short natural completions passed arithmetic/reasoning smoke checks.
- RAM checkpoint staging completed: 297384453705 bytes, 609.959 seconds, source and target hashes checked. Keeper 156427 holds volatile memfds, exposed under `/root/deepseek-w8a8/model-ram-20261027-2118`.
- RAM4K graph run succeeded: weight loading 20.57 seconds versus network 731.84 seconds; model-loading phase 21.118 seconds versus 732.294 seconds. API startup 107 seconds. Correct natural arithmetic answer, finish_reason stop. Matching 60 second generation window 3587 tokens = 59.78 tokens/s; no meaningful steady-generation improvement from RAM.
- Current server: tmux `deepseek-graph-ram-8k-2137`, API 227370, ready 21:38:48 after 106 seconds. Only context limit changed 4096→8192. RAM checkpoint, TP8, maxseq1, batchtokens4096, BF16 KV, compressed-tensors W8A8 and graph mode preserved. Log `/root/deepseek-w8a8/logs/graph-ram-8k-20261027-2137.log`. Revalidate process IDs before acting.
- Long default-high-reasoning query also reached 8K: 123 prompt + 8069 completion tokens, finish_reason length, still planning final answer. Runtime throughput remains about 60 tokens/s.
- Low-effort explanation completed: 44 prompt + 2557 completion tokens, natural stop and final answer. Reasoning remains enabled. Review found overgeneralizations. Default server behavior remains high effort; low is an explicit request option.
- Completed seq1/client c4 benchmark: 4 successful, 0 failed, 6442 output tokens in 104.912 seconds = 61.40 tokens/s; mean TTFT 50.52 seconds, mean TPOT 16.13 ms. Explicit low effort, temperature/top_p 1.0, request seed 42, no output caps. Result directory `/root/deepseek-w8a8/benchmarks-8k-low-seq1-c4-20261027-2146`.
- Current run: prior 8K seq1 server exited cleanly after completed tests. New tmux `deepseek-graph-ram-seq4-2151` launched 21:50:33, changing only maxseq1→4. Log `/root/deepseek-w8a8/logs/graph-ram-8k-seq4-20261027-2151.log`. Await readiness before repeating the identical official four-query benchmark. API 227370 above is historical, not live.
- Keep RAM keeper alive. Preserve partial results. No deletion, shared-store organization, or new subagents. Current user instruction permits routine failure retries; substantive unsupported-runtime workarounds still require stopping under AGENTS.md.

Local evidence includes `../results/graph-{before,after,request}-20261027-2133.*`, `graph-ram-arithmetic-20261027-2133.json`, `graph-ram-20261027-2133.log`, and the earlier natural-query JSON files.

## Live resume — 27 October 2026, 20:20 HKT

The user stopped and restarted the instance after quota exhaustion. Inspection confirmed no surviving inference, benchmark or controller, eight idle C550 GPUs, and an interrupted baseline without completed result JSON. No graph result exists.

Started unchanged eager launcher in `deepseek-optimization-resume`: API PID 1923, worker TP0 PID 3661; loading observed at 1/30 shards. Queued `real-query-natural-chat-resume` (pane8165) to wait for health then run the unchanged checked benchmark. `graph-controller-resume` (pane8169) waits for baseline completion, then performs the graph trial. All survive SSH disconnection.

- Baseline results: `/root/deepseek-w8a8/benchmarks-natural-chat-eager-seq1-resume-20261027-2020`
- Graph results: `/root/deepseek-w8a8/benchmarks-natural-chat-graph-seq1-resume-20261027-2020`
- Server log: `/root/deepseek-w8a8/logs/optimization-eager-resume-20261027-2020.log`
- Baseline log: `/root/deepseek-w8a8/logs/natural-chat-baseline-resume-20261027-2020.log`
- Controller log: `/root/deepseek-w8a8/logs/graph-controller-resume-20261027-2020.log`
- Current controller: `deployment/graph_trial_resume_20261027_2020.sh`; hash `0daa18d7f5b4de63e5dc5d76cfa8948402ef59492fd6114ef317e2d6ab92efd1`, verified after transfer and bash syntax check. It uses current PID 1923; earlier controllers' PID 12418 is invalid after restart.

Finish-reason metric snapshots are preserved before eager shutdown and after graph benchmarking. Current benchmark hash remains `136da905e08dc480d984ffc22999a07c978e61211b9b5f010c5770038779a2bf`; no changed Python execution needs new certification.

## Current settings — supersedes earlier experiment notes below

User requested no output-token caps. The former capped suite/controller were stopped at decode; their evidence is retained, not a completed baseline. A subsequent legacy-completions attempt silently truncated at 16 tokens: installed CompletionRequest.normalize_null_max_tokens replaces null with its default 16. That attempt and controller were stopped too; do not use those measurements as uncapped results.

The current runner uses the official openai-chat backend and /v1/chat/completions. Its extra-body override sets BOTH max_tokens and max_completion_tokens to null. Chat protocol leaves those null; the direct default-thinking chat validation below generated 94 tokens and stopped naturally. Raw written queries are sent with skip-chat-template so the server applies its chat template once. Only the configured 4096-token server context bounds generation. The custom dataset API requires a nominal expected-length estimate; installed endpoint code replaces that value with null in the HTTP payload before sending it. Generated lengths/throughput come from actual server usage.

Current cases: four sequential requests and sixteen requests at client concurrency 8. Default-thinking validation returned correct 134 for `5*18+8*7-12`, 94 generated tokens, finish_reason=stop. Thinking-disabled validation incorrectly returned 146; that mode is no longer used. Current API places reasoning inline, so generated-token throughput includes reasoning and answer. All requested quality checks and four tests pass.

The pre-restart sessions `real-query-natural-chat` and `graph-natural-chat-controller` are gone. The live resume section above identifies their replacements. Graph trial uses `FULL_DECODE_ONLY`, seq1, identical natural-completion workload. The controller waits for a completed baseline before switching and stops on failure.

## Workload correction

The previous checked benchmark used vLLM's random dataset, fixed input lengths and `--ignore-eos`. Those results measure synthetic throughput, not useful answers. Preserve those historical results separately.

The current local runner uses the installed vLLM custom JSONL interface with 16 original written queries. It applies the model chat template, uses deterministic order and natural stopping. Six cases measure single-request decode and client concurrency 4/8. Synthetic long-prefill case names were removed. This corpus does not cover long-document prefill.

The full local quality gate passes: Ruff E/F/I/B/UP, format, Pylint 10/10, strict mypy, pyscn and four tests. Detailed result JSON retains generated text for review.

## Current experiment

Remote inventory: eight idle C550s; vLLM 0.28.0; no previous inference process after restart. Existing unchanged eager launcher started in tmux `deepseek-optimization`; log `/root/deepseek-w8a8/logs/optimization-eager-20261027.log`. Model loading observed live. Existing launch settings TP8, max sequences 1, BF16 KV, context 4096 and eager remain baseline.

Use identical prompts, request order and output caps for comparisons. Report output tokens/s, per-request token latency, TTFT, failures and readable answers. Client concurrency on max sequences 1 is a queueing test. Do not claim batching gains before changing the server sequence limit.

After baseline, remove enforce-eager as a single-variable graph experiment, keeping max sequences 1. Inspect actual capture mode and successful generation before benchmarking. After a valid graph comparison, vary max sequences 8 then 16 if memory and operator support permit. Keep launches/results separate, do not overwrite evidence. Stop and ask on substantive runtime failures; no unsupported workarounds.

## Primary-source research

User requested Luna High for research; one research-only agent supplied these official sources:

- [MetaX vLLM 0.28 release notes](https://vllm-metax.readthedocs.io/en/latest/release/0.28.0/index.html): MACA 3.8.2.x/PyTorch 2.10 stack and DeepSeek-V4 adaptation.
- [MetaX deployment guide](https://vllm-metax.readthedocs.io/en/latest/release/common/common_en.html): published 0.28 container family.
- [Upstream vLLM graph design](https://github.com/vllm-project/vllm/blob/main/docs/design/cuda_graphs.md): graph modes and attention-backend constraints. This is upstream behavior, not a guarantee all MetaX model operators capture.

The research did not find official certification for this exact FlexSMQ AWQ W8A8 checkpoint's graph execution on C550. Treat graph support as an experiment. Do not infer a speedup from startup alone.

All scripts/results stay under `/root/`; local plans stay on the personal computer. Only existing authorized model weights are read from their preexisting checkpoint location.

## Tokenizer inspection correction
Installed DeepSeekV4 tokenizer defaults thinking=true and high effort when neither thinking key is supplied. Explicit chat-template kwargs thinking=false are now set and unit-tested, so caps measure answer generation rather than mainly hidden reasoning. All quality checks reran successfully. Server was still loading when this pre-execution correction was transferred. Installed MetaX sparse_swa backend declares UNIFORM_BATCH graph support.
Historical synthetic results: short 7.49, decode 7.52, sustained-c8 7.50 output tok/s with max sequences 1. They are not an apples-to-apples real-query baseline.

## Further primary-source findings

Research found MetaX sparse FlashMLA declares UNIFORM_BATCH graph support with uniform decodes. Prefer explicit FULL_DECODE_ONLY for the first graph trial, keeping all other settings fixed. Existing prepared launcher currently only removes enforce-eager; select the explicit mode before launch and record its actual effective configuration.

- https://raw.githubusercontent.com/MetaX-MACA/vLLM-metax/releases/v0.28.0/vllm_metax/v1/attention/backends/mla/flashmla_sparse.py
- https://raw.githubusercontent.com/MetaX-MACA/vLLM-metax/releases/v0.28.0/vllm_metax/envs.py
- https://raw.githubusercontent.com/MetaX-MACA/vLLM-metax/releases/v0.28.0/vllm_metax/model_executor/layers/fused_moe/fused_moe.py

USE_VLLM_TRITON_EXPERT=1 is a documented debug/comparison option. Default MCTlass W8A8 options and matching precompiled MCOP kernels should remain the reference; precompiled-kernel switching is a build/debug path, not a routine runtime performance setting. Do not force batched Triton without compatible DeepEP activation/communication format. Baseline logs already choose PYNCCL all-reduce, so disable-custom-all-reduce is unlikely to make a useful comparison unless later logs show otherwise.

Baseline load observation: all 30 shards loaded in 732.85 seconds, model memory 35.51 GiB per worker reported. Runtime warmup finishing; baseline benchmark still pending. A separate serve_graph_decode_seq1_20261027.sh now supplies compilation-config cudagraph_mode FULL_DECODE_ONLY, replacing enforce-eager; shell syntax passes. It has not run.

## First measured real-query result
Eager/seq1 smoke: 2/2 completed, 0 failed, 128 output tokens in 17.59997 s = 7.27274 output tok/s; mean TPOT 132.2356 ms, mean TTFT 468.7244 ms. Two 57-token inputs. Generated text is readable and on-topic (TCP explanation and interval-merge code), but 64-token caps truncate both. Raw evidence: ../results/optimization-2026-10-27/eager-seq1/smoke.json. Longer baseline cases still running.

## Queued controlled transition
Local deployment/graph_trial_20261027.sh mirrors uploaded controller. Bash syntax checked. tmux graph-trial-controller PID 59811 observed alive, waiting for complete baseline. It verifies complete state before gracefully stopping observed eager API 12418/session deepseek-optimization. Graph server session deepseek-graph-seq1 uses FULL_DECODE_ONLY/maxseq1; results benchmarks-real-graph-decode-seq1-20261027. All original evidence retained. It stops on failures without trying unsupported workarounds. Current baseline progressed to decode.

2026-10-27 20:42 HKT live inference diagnostics:
- Reconnected SSH after old session disconnected. Server is decoding, no longer loading. Eager TP8/max-seqs1 still active; graph controller and benchmark sessions remain.
- Exact 10-second counter sample: 2725 to 2796 generation tokens, 71/10 = 7.1 tokens/s. Logs roughly 7.0–7.6 tokens/s. One request running.
- Built /root/nvtop/build/src/nvtop version 3.3.2 snapshot confirms 3–4% GPU utilization, ~56.64 GiB/64 GiB allocated per GPU, ~119–128 W, 1371 MHz GPU/1800 MHz memory. These memory percentages measure capacity, not bandwidth.
- Inspected local MetaX nvtop backend: Xcore usage from mxSmlGetDeviceIpUsage; PCIe RX/TX from mxSmlGetPcieThroughput. RX is PCIe device traffic, not internet throughput or VRAM bandwidth. Upstream source: https://raw.githubusercontent.com/Syllo/nvtop/master/src/extract_gpuinfo_metax.c
- Made built nvtop default with new /usr/local/bin/nvtop symlink pointing to /root/nvtop/build/src/nvtop. Verified command resolution and version. Preserved packaged /usr/bin/nvtop.
- Decode sample eight workers each ~322–344% CPU (~27 logical CPU equivalents total). WorkerTP0 thread sample: TID 3661 101%, TID 5050 101%, TID 5036 69%; total 330%. Cgroup CPU quota 154 equivalents, nr_throttled 0/throttled_usec 0. Thus several saturated threads with many idle CPUs is real; CPU quota exhaustion is not observed.
- JIT warning during inference: int8_paged_mqa_logits_kernel, latency spike. No CPU/GPU timeline yet; host dispatch, synchronization, communication and kernels remain unranked bottleneck candidates. No inference settings changed.

2026-10-27 20:45 HKT profiling attempt stopped:
- Vendor mcTracer PID attach to worker 3661 initially reported Attach launch and Ctrl-T stop instructions. The tracer tmux session then exited before the scheduled 12-second stop. Expected trace directory was not produced; no trace available.
- Did not retry, alter permissions, inject libraries or restart the model. Sent SIGINT to only the diagnostic curl PID 75730 after the capture failure. Server remains preserved.
- Substantive profiling failure: user input needed before restart-based profiling or an alternative sampling-tool installation. The provisional eager baseline remains ~7 tokens/s.

2026-10-27 20:48 HKT profiling restart and RAM-staging assessment:
- User authorized profiling restart and explicitly revoked ask-on-failure requirement for current work; handle routine diagnostic failures autonomously.
- Old eager server exited cleanly. New tmux deepseek-profile-eager-2048 runs /root/deepseek-w8a8/scripts/serve_profile_eager_20261027_2048.sh, original inference flags plus installed vLLM torch profiler configuration. Log /root/deepseek-w8a8/logs/profile-eager-20261027-2048.log. No graph mode changes.
- Profiler config: torch, directory /root/deepseek-w8a8/profiles/eager-20261027-2048, stack=false, shapes=true, ignore_frontend=true, delay_iterations 5, max_iterations 16. Limits concern captured iterations, not model output length.
- Checked shell capture controller preserved locally projects/deepseek/deployment/profile_capture_eager_20261027_2048.sh and same remote scripts path. tmux profile-capture-2048 waits health up to 30 min, starts profiling, sends real streamed query, stops profiling 12 sec later and intentionally cancels diagnostic request. No token cap. Server preserved. Controller log /root/deepseek-w8a8/logs/profile-capture-20261027-2048.log. Trace not yet available at checkpoint.
- Host available RAM 1.9 TiB, cgroup memory.max 1502164811776 bytes (~1.37 TiB), checkpoint 297368500848 bytes (~277 GiB weights). /dev/shm 64 GiB; no CAP_SYS_ADMIN (cannot mount/remount larger tmpfs) and no CAP_IPC_LOCK. No new RAM mount or local checkpoint copy created.
- Source is CloudStor_fs storage mount. fincore reports 0 resident pages for 30 weight files; this may reflect filesystem reporting, not proof of uncached physical network reads.
- Sequential source read samples using dd to /dev/null: 256 MiB in 0.0480862 s (5.6 GB/s), 8 GiB in 1.05849 s (8.1 GB/s), first shard. Could benefit from storage caches; not cold/full-model/random-access measurement. Suggests 13 min startup includes substantial load/transform/distribution overhead. RAM copy would not remove quantization preparation or GPU transfers.
- Avoided recreating 277 GiB image-layer checkpoint given prior image-size incident. Pure RAM cache would need larger RAM-backed mount from platform or additional userspace machinery; not configured. Profiling restart proceeds against existing authorized checkpoint.

2026-10-27 continuing autonomously after user asked why waiting:
- Copied all 8 gzip traces and 8 text summaries to projects/deepseek/results/eager-20261027-2048 via SCP. Derived allreduce-rank0..7.csv and allreduce-summary.csv locally using PowerShell/System.Text.Json (no custom Python executed).
- All 1392 matching all-reduce kernel events: rank3 average 10.59 us, total 14.74 ms; other ranks average 1872–1939 us, total 2606–2699 ms. Matching rank3 versus rank0 event starts lag 1928.41 us average; event ends differ 0.02 us average, range -9.22 to 15.62 us. This strongly supports rank arrival/skew waiting, not interpretation that 2.7 s is wire transfer. Root cause of late rank3 submission remains unknown; profiling can perturb host scheduling.
- Profiling eager server gracefully stopped; traces preserved. Launched existing FULL_DECODE_ONLY launcher in tmux deepseek-graph-trial-2110, log /root/deepseek-w8a8/logs/graph-trial-20261027-2110.log. Identical model, TP8, maxseq1, context 4096, BF16 KV; no profiler for throughput test.
- Checked shell controller graph-window-2110 waits health, records metrics before/after 60 sec streamed real query, intentionally cancels remaining request, preserves SSE. No output token cap. Local script [projects/deepseek/deployment/graph_window_20261027_2110.sh](https://github.com/eric15342335/metax-thead-llm-serving/blob/123f5b7096f126271d7955f92fb338673468bf77/projects/deepseek/deployment/graph_window_20261027_2110.sh). Remote metrics/SSE under /root/deepseek-w8a8/profiles/graph-*-20261027-2110.*, log /root/deepseek-w8a8/logs/graph-window-20261027-2110.log. No full benchmark suite. Startup/reload in progress; no graph result yet. Need validate actual graph capture and text quality, then compare unprofiled throughput.

2026-10-27 RAM staging launched (remote wallclock 21:13 HKT; artifact suffix2118):
- User explicitly authorized asynchronous RAM checkpoint copy; existing graph run must remain untouched and next run should try RAM.
- Added projects/deepseek/server/ram_stage.py and test_ram_stage.py (moved from deployment/ on 28 October). Full requested gate passed: Ruff E/F/I/B/UP, format, Pylint 10/10, strict mypy, pyscn; 1 multi-chunk copy/hash test passed. SHA256 5b41ffd9ac301cd14053e69a736c9082be11a37e4b9b57c51a5855e886a2dcc4 matches remote v3.
- Remote Python lacks os.memfd_create and fcntl seal constants. Revised helper calls libc memfd_create via ctypes and uses Linux seal constants verified from installed headers. Initial failed helpers/probe directories preserved, no deletion. Final tiny probe passed ordinary path read, cross-process cmp and safetensors mmap/value 42 after read-only sealing.
- Background tmux model-ram-stage-2118 runs nice 10 python -u /root/deepseek-w8a8/scripts/ram_stage_20261027_v3.py. Copies authorized checkpoint read-only into RAM-held memfds; file name symlinks under /root/deepseek-w8a8/model-ram-20261027-2118 point to keeper /proc/PID/fd/FD. Log /root/deepseek-w8a8/logs/ram-stage-20261027-2118.log. No weight bytes in image filesystem. Metadata/readiness manifest alone on disk.
- Per-file SHA256 calculated from source bytes and independently reread RAM target before sealing and publishing link. Capacity check requires 64 GiB headroom within cgroup. Final RAM_STAGE_READY.json records keeper PID, elapsed, per-file bytes/hashes; do not use incomplete stage.
- Keeper holds descriptors indefinitely and survives SSH disconnect through tmux; stopping instance/keeper loses RAM copy and leaves links. No automatic file cleanup. Do not stop keeper while a model load uses it.
- Graph server/session deepseek-graph-trial-2110 and graph-window-2110 preserved. Full vLLM load from staged paths remains untested; next run only after READY.

2026-10-27 21:28 HKT validation:
- RAM manifest: 609.9594355 seconds for 297384453705 bytes; cumulative 0.48755 GB/s. Keeper 156427 alive. RAM staging complete; full vLLM loading from RAM remains untested.
- Graph natural arithmetic query completed 343 tokens, finish_reason=stop, correct 258. Memory reasoning query completed 875 tokens, finish_reason=stop, correct 17 GiB/GPU and identifies fragmentation, communication buffers and uneven sharding risks. It omits explicit KV-cache discussion and includes training-related detail.
- Both requests use chat endpoint, null output limits and default thinking. Reasoning is exposed inline before </think>; no reasoning parser change made.
- Raw evidence: /root/deepseek-w8a8/profiles/graph-natural-{arithmetic,memory}-20261027-2127.json. Graph server preserved. No RAM restart while preserve-current-run instruction remains in force.
- Next useful experiment: at next restart, retain graph settings and change only model source to verified RAM stage; measure shard-load and total-ready times. Batch/concurrency tuning remains pending.

2026-10-27 21:29 HKT graph resource sample during a natural performance-explanation query:
- mx-smi reports 23% GPU utilization on all 8 devices, board power 138.514–147.434 W, VRAM 88.7%, HBM throughput 180865–211987 MBytes/s as labeled by vendor tool. This is a single sample, not sustained saturation or a FLOPS measurement.
- top second interval reports worker CPU 282–290% each; summed 2285% = 22.85 logical CPU equivalents. Prior eager workers used about 27 cores.
- Raw resource evidence /root/deepseek-w8a8/profiles/graph-resources-20261027-2129.txt. Natural query currently live as curl 202034, no output cap; 180 second transport timeout only. Result target /root/deepseek-w8a8/profiles/graph-natural-performance-20261027-2129.json.
- Current constraints: preserve graph server; next RAM load cannot be run concurrently because 8 GPUs already hold model and KV allocations.

2026-10-27 21:31 HKT longer graph response finished: curl exit 0, prompt 123 tokens, completion 3973 tokens, total 4096, finish_reason=length. Server context ceiling truncated this response despite null output-token limits. 4096 context is now a demonstrated usability limit. During full generation log windows 62.4 and 61.8 tok/s, independently corroborating roughly 60 tok/s. Response included NVIDIA-specific profiling suggestions despite MetaX hardware; do not treat generated recommendations as validated instructions. Next configuration experiment should consider supported longer context and maxseq batching after preserving current baseline, alongside RAM load timing. No configuration change made.

2026-10-27 21:32 HKT next-run decision: original request preserved the graph run while RAM staged. That graph test and subsequent quality/resource requests are now complete and idle. Proceeding to the user-requested next RAM-loading run, preserving graph settings. Prepared remote serve_graph_ram_20261027_2133.sh by exact model-path substitution; bash -n passed and diff confirms one changed line, embedded Python unchanged. RAM manifest/keeper and 30 shard links checked. Sent graceful TERM to graph API 131987. Await full exit before new TP8 launch. Logs/results retained; keeper untouched.
- KV startup evidence: 15.37 GiB available per worker, 25164 token cache capacity, 6.14x theoretical 4096 token concurrency (scheduler maxseq1 still limits active requests). Model config max_position_embeddings 1048576 is an advertised configuration ceiling, not verified runtime capacity. Plan later 8K/maxseq1 then batching tests separately; avoid using cache arithmetic as performance proof.

2026-10-27 21:34 HKT RAM run ready: startup log API application startup complete 21:34:03, from tmux start 21:32:16 = 107 seconds total; health 200 observed 21:34:12. Prior network graph launch 21:05:40 to application-ready roughly 21:19:50 (~850 seconds; exact prior ready line still to inspect). Weight loading 731.84 s network vs 20.57 s RAM, 35.58x faster. Model loading 732.293586 s vs 21.117759 s; same 35.51 GiB weights/device. Full vLLM loading from RAM succeeded. Repeat correctness/throughput next before declaring experiment complete.

2026-10-27 21:35 HKT RAM correctness passed: same uncapped arithmetic prompt returns correct 258,337 completion tokens, finish_reason stop. Graph capture 1 sec 0.09 GiB; engine warmup 16.16 sec (prior 19.38 sec). Reused graph 60 sec controller with only session/artifact suffix replacements, bash -n passed, launched tmux graph-ram-window-2133. Raw graph-before/after/request-20261027-2133 files and log graph-ram-window-20261027-2133.log. Await controller completion and compare token-counter delta. No further reload or context/batching changes yet.

2026-10-27 21:36 HKT RAM experiment verified:
- Matching 60 sec window 21:35:00–21:36:00: generation counter 337→3924, delta 3587, 59.7833 tok/s. Prior network-source graph window 3568/60 = 59.4667 tok/s. Difference 0.53% is within uncontrolled run variation; no evidence RAM improves steady decode. Controller intentionally cancelled remaining generation after measurement; health 200 afterward.
- Main result: network weights 731.84 seconds versus RAM 20.57 seconds, 35.58x faster weight loading. RAM API ready 107 seconds after tmux launch. Graph replay retained and correctness smoke test passed. One run each, not repeated controlled statistics.
- Current server deepseek-graph-ram-2133 remains healthy; keeper 156427 must stay live. Ready for later longer-context/batching experiment; no additional changes now.

2026-10-27 generation investigation: checkpoint has no generation_config.json; model card is a placeholder. Installed vllm/tokenizers/deepseek_v4.py defaults thinking=true and reasoning_effort=high; accepts low/minimal/medium mapped to low, max mapped to max, none disables thinking. Installed sampling_params defaults temperature 1.0, top_p 1.0. Official current DeepSeek V4 Flash README downloaded directly from https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/README.md to results/deepseek-v4-flash-official-readme-20261027.md; recommends temperature 1.0, top_p 1.0 and 384K context for ThinkMax only. This current upstream card does not certify the older vendor checkpoint. Web-search tools returned 403; direct official HTTPS retrieval succeeded.
- Testing same 8K explanation with chat_template_kwargs reasoning_effort low, thinking still enabled, explicit temperature/top_p 1.0, no output cap. No server restart. Output graph-8k-low-performance-20261027-2144.json. Compare finish/quality before adopting.

2026-10-27 21:45 HKT low-effort result: 44 prompt + 2557 completion tokens, finish_reason stop, includes </think> and full final response. Both 8K JSONs copied locally. Installed deepseek_v4_encoding.py REASONING_EFFORT_PROMPTS low is empty; high injects demands for exhaustive deliberation and no shortcuts. This explains 79 extra prompt tokens and plausibly contributes to verbosity, but single stochastic sample cannot isolate all causes.
- Semantic review: answer covers requested topics but contains overgeneralizations (all model weights read every step is inappropriate for sparse MoE; all-reduce volume is not generally constant with batch; NVIDIA tools are examples, not usable MetaX prescriptions). Arithmetic prior smoke tests passed. Keep high as existing default; low remains an explicit request-level option pending broader tests.
