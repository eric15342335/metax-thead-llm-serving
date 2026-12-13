# Retrieval diagnosis

Final status: the user requested stop and report. All benchmark processes are terminal; the original serving profile and RAM keeper remain live. The uncapped 131K request was interrupted after 66,255 generated tokens and is not a completed accuracy result.

The user authorized continuation and requested online research before runtime experiments. The original 32K/C1 failure remains unexplained. Graph replay is one hypothesis, not an established cause.

## Research and test order

1. Audit request construction, effective reasoning settings, prompt encoding and exact-answer grading. DeepSeek's [0731 encoding reference](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/main/encoding/README.md) specifies no effort prefix for low effort and an open thinking delimiter for thinking mode. The installed vLLM tokenizer implements those rules. Its renderer passes message content through the encoder, and the serving path merges per-request template settings with server defaults. The benchmark explicitly requests low effort despite the server's max default. This source inspection has not yet established the actual rendered token sequence for each failed request.
2. Complete the interrupted four-client baseline in a new output directory. Use shorter retrieval controls to establish whether failure depends on length; retain temperature, effort and answer criteria when comparing lengths.
3. If controls still suggest a runtime problem, compare the same fixed prompts under graph replay and without graph replay, holding other settings constant. The [version-matched vLLM 0.28 debugging guide](https://docs.vllm.ai/en/v0.28.0/design/debug_vllm_compile/) specifies `-cc.cudagraph_mode=NONE` for disabling graph replay alone and `--enforce-eager` for disabling both compilation and replay. The installed compilation enum includes NONE. Use the narrow graph-mode switch. Repeat comparisons; a single sampled answer difference does not identify a bug.
4. A known-good reference can help separate this served configuration from the underlying model. W8A8 on another runtime/hardware is useful context, but changes quantization and backend together and cannot identify a single cause.

[vLLM troubleshooting](https://docs.vllm.ai/en/latest/usage/troubleshooting/) recommends eager mode to isolate operations when a crash occurs around graph replay. Our observed failure is semantic and has no graph exception. That documentation does not prescribe eager mode as the first retrieval diagnostic.

There is a confirmed [Ascend V4.1 graph correctness issue](https://github.com/vllm-project/vllm-ascend/issues/17729), fixed in linked PR #17750, involving captured sparse-attention metadata. Its model, backend and context-parallel path differ from this MetaX V4 deployment. It demonstrates a possible failure mechanism, not applicability to this host.

The [MetaX release notes](https://github.com/MetaX-MACA/vLLM-metax/releases) document W4A8 support and several DeepSeek attention fixes. No matching, confirmed MetaX W4A8 retrieval defect was found in the searches performed.

The separate [PPU W8A8 report](../20261115-ppu-zw810-deepseek-v4-flash-0731-vllm/README.md) records 41/41 exact retrieval answers for this planted-record workload through near-1M context. It shows that this test can succeed on a deployment of the 0731 model family. It changes checkpoint quantization, hardware, backend and KV dtype together, so it cannot distinguish the W4A8 export from MetaX execution or establish a graph defect.

## Live continuation

Reconnected to the original host on 15 November at 14:12 CST. API healthy, no active/waiting requests before continuation, original RAM keeper 7803 alive and original server 20451 running. No restart, package change, runtime patch or model-file verification performed. Started the unchanged 32K/C4 case with the existing remote benchmark tool, output `/root/results/0731-w4a8/correctness-resumed`, log `correctness-resumed.log`, PID 877444. Original interrupted evidence is preserved.

The resumed C4 case completed with zero exact answers: three natural stops (two wrong nonempty answers and one empty final answer), and one 8,192-token length limit. A tokenize/detokenize inspection of the original failed C1 prompt returned 32,771 tokens, retained all three planted codes and showed BOS/User/Assistant markers ending in `<think>`, with no high/max effort prefix. No model files were compared or hashed.

Completed-case accounting reconciles all raw/summary/server token totals, with no preemptions. Prefix-cache hits were 65,280 input tokens for resumed 32K/C4, zero for 4K/C1 and 768 for 16K/C1. The resumed case reused an existing process and earlier interrupted requests had already populated cache entries; it is not a cold-cache control. The fresh graph-NONE process recorded zero prefix-cache hits through the partial probe. The negative graph result does not depend on treating these runs as matched cache-state experiments. See [accounting and exact-answer audit](diagnostic-accounting-audit.json).

The earlier performance matrix also contains accuracy evidence: of 60 capped context responses through 262K, seven stopped naturally and three were exact. All three exact responses were at 4K. The other 53 reached the 256-token cap, so they do not supply complete answers. See [per-request grading](performance-retrieval-audit.csv). These small samples suggest a length-dependent problem but do not identify its cause.

Shorter 4K/16K C1 controls with the original 8,192-token budget are running in `correctness-short`, PID 883181. The helper package list now includes jq; its absence interrupted the first read-only prompt audit. Installing it through the existing helper added jq/libjq/libonig, without dependency upgrades or removals. Original helper saved in diagnostic evidence before updating the installed helper. Empty files from the failed audit attempt were populated by the successful retry; original benchmark records were untouched.

The 4K control completed: request 2 returned the exact object in 83 generated tokens, request 3 stopped naturally after 7,105 tokens but copied beta's value into gamma, and requests 0/1 each exhausted 8,192 tokens with no final answer. Thus failure is intermittent even at approximately 4K; longer context is not a necessary condition. These runs use sampled decoding (temperature 1, seed 42), so answer variation alone cannot demonstrate memory corruption or implicate graph replay.

The 16K control completed with zero exact answers: three length limits and one natural stop returning invented numeric values instead of the planted codes. Both baseline control stages are terminal before the next server start.

Graph-only isolation is starting through the existing controller's `EXTRA_ARGS='--compilation-config {"cudagraph_mode":"NONE"}'` override. The on-disk model profile stays unchanged. This uses the live RAM stage and preserves compilation settings; startup logs will establish the effective configuration before requests run. A restart resets caches and process state as well, so any improvement needs a restored-graph comparison before attributing it to graph replay.

Graph-NONE startup completed in 95 seconds, loading weights from the existing RAM stage in 19.15 seconds. Both original and diagnostic engine logs report `CompilationMode.NONE`, `enforce_eager=False`, backend `inductor`; graph mode changes from FULL_DECODE_ONLY to NONE. A matched 32K/C4 probe used the original 8,192-token budget. Request index 3 stopped naturally after 162 generated tokens with `{"alpha":"AUDIT","beta":"AUDIT","gamma":"occurring"}`. This is a completed wrong answer without graph replay. Graph replay is therefore not a necessary condition for the observed class of retrieval failure; this does not exclude additional graph-dependent defects.

The remaining diagnostic requests were terminated after that decisive counterexample, rather than spending further time on long reasoning streams. The partial directory and metrics snapshot are preserved; this is not a completed four-request case and must not be scored 0/4 or claimed to have reconciled token accounting. Restoring the original graph profile before uncapped coverage. No runtime patch or permanent profile change made.

## Output budgets

An 8,192-token limit can explain length-limited reasoning-only responses, but it cannot explain naturally finished wrong answers. No explicit output cap is the appropriate separate control for truncation. The existing serving tool sends null output limits when invoked without `--max-output-tokens`; the model's total context limit still applies. See [vLLM model configuration](https://docs.vllm.ai/en/v0.28.0/api/vllm/config/model/). Keep output budgets matched when isolating graph replay; do not change both at once.

Original graph settings restored successfully in 110 seconds, with the same RAM keeper and no permanent profile changes. Startup generation defaults list temperature/top_p only, and the checkpoint's generation configuration specifies no maximum output length. Installed `get_max_tokens` clamps to remaining context, optional request/default/override limits and the platform limit; the installed MetaX platform does not override the base effectively-unbounded platform limit. Thus the subsequent null-limit request has remaining context as its effective token budget, rather than a hidden 8K/32K default.

The uncapped 131K request ran through the unchanged `serving_sweep.py` CLI, concurrency 1, low reasoning, no `--max-output-tokens`, output `uncapped-131k`, PID 942415. Prepared inputs for 262K and 1M are also preserved. The input preparation used the tokenizer, without accessing weights for verification.

Terminal diagnostic evidence was copied locally with a matching archive SHA-256; see [transfer receipt](diagnostic-transfer.json). Fifty-three additional raw-file records were appended to the project manifest. The active uncapped run is excluded from that immutable snapshot. Diagnostic prompts, tokenized/rendered input, raw logs and transfer archives are git-ignored.

The uncapped 131K request exceeded 48,000 generated tokens after about 15 minutes without reaching a natural stop. That observation was not a completed accuracy score. The model context limit remained the ultimate token bound.

## Final stop and evidence

The user requested termination; benchmark 942415 stopped at 14:58:46 SGT. Final API health was HTTP 200, with zero running/waiting requests and zero preemptions. Server 922515 and keeper 7803 remain live. The uncapped request used 131,121 input tokens and generated 66,255 tokens before cancellation. Response text was held in collector memory until completion and was not flushed; metrics, telemetry, the empty response file and the stop receipt remain. Uncapped 262K/1M and the four-long rounds were not run.

An optional validator round-selector change was reverted without remote execution. The original validator hash, `c4fa407a98ca05bffcffae9392de74ecfec922817ce49194c343f4dd86e561b4`, is restored. The final archive matched its remote SHA-256, and 11 additional raw records were appended. All 186 run records now verify against the project-relative manifest. See [final transfer](final-transfer.json) and [server state](final-serving-state.txt). No further inference tests or commits were made.
