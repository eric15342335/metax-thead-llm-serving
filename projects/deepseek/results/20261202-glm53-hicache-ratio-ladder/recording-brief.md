You are recording a finished experiment in the workspace at C:\Users\123er\Downloads\zju-connect-windows-amd64 (this is the current directory). Read AGENTS.md first and follow it.

## The question the experiment answered

The user runs GLM-5.3-Flash (a large language model, quantized to 8-bit integers, "W8A8 INT8") on two 8-GPU MetaX C550 servers, served by SGLang (the inference server). Every GPU has 64 GiB of memory.

The experiment tested "HiCache" (SGLang's CPU-RAM prefix cache, also called the host tier). Its size is set by `--hicache-ratio N`: the host tier holds N times as many tokens as the GPU KV cache (KV cache = the stored attention state for each token; a token is one word-piece of text). The host tier's memory is "pinned" (page-locked) RAM, which the GPUs copy to directly. Each GPU rank needs its own pinned buffer. The question: what is the largest ratio that starts and stays correct under 64k-token agentic coding traffic, with speculative decoding (a draft model that proposes tokens, verified by the main model) switched on?

## What a "cycle" is

`replay_test.py cycles` runs 8 cycles per ratio. In each cycle:
1. A fresh agent run: the model reads a source file and runs tests in 3 steps (tool calls).
2. A flood of 10 prompts of about 67,600 tokens each, to push older cache out of GPU memory.
3. A replay of the same agent run, so cached prefixes come back from the host tier.
4. A "planted fact" run: a 64k document with the sentence "the vault passphrase is KESTREL-4471-ZULU", then a question asking for it.

A cycle fails on any of: a tool call with an unknown name or invalid JSON arguments; a reply that loops (an 8-word phrase repeated 6 or more times); a reply cut off by the length limit; the run not ending in 3 steps; a final answer missing "parser_3", the whole word "201", or "len(header)"; or a planted-fact answer that is not exactly KESTREL-4471-ZULU.

## Results (all values are per GPU rank; the logs say "GB" and mean decimal gigabytes; times are UTC, the server box's clock)

| ratio | host tokens per rank | pinned RAM per rank | startup | 8-cycle result |
|---|---|---|---|---|
| 2 | 979,392 | 12.03 GB | ok | PASS 8/8 |
| 8 | 3,917,376 | 48.14 GB | ok | PASS 8/8 |
| 10 | 4,896,704 | 60.17 GB | ok; serving production on 30253 since about 06:35 | PASS 8/8 |
| 11 | 5,386,368 | 66.19 GB | attempt 1 failed (warm-up timeout, not memory); attempt 2 ok | PASS 8/8 |
| 12 | 5,876,032 | 72.20 GB | failed: cudaErrorMemoryAllocation on the pinned buffer | not run |
| 16 | 7,834,688 | 96.27 GB | failed: same error (also on a second box, since reset) | not run |
| no host tier (control) | 0 | 0 | ok | PASS 8/8 |

Per-ratio figures were read from the "Allocating kv hierarchical KV host pool" lines in the server logs. Each ratio step is about 489,670 host tokens and about 6.017 GB per rank. 1 GiB = 1.0737 GB.

Ratio 11 detail (second box, 30673): attempt 1 (log sglang-20261202-064212.log) reported "Application startup complete" at 07:04:48, then its warm-up request hit a 600-second read timeout at 07:14:49 and the server shut down. Attempt 2 (log sglang-20261202-071821.log) reported startup complete at 07:38:58, and health returned 200 by 07:41:13. The start script's 1200-second health wait expired at 07:38:44, 14 seconds before the server came up. The 8-cycle test ran from about 07:41 to 08:03. Kernels were still compiling after serving started ("Serving-time compilation can stall the engine" in the log), which explains the 20-minute startup.

Ratio 12 (log sglang-20261202-061908.log, production box 30253) and ratio 16 (log sglang-20261201-235334.log, 30253, failure at 00:01:43 on 2026-12-02): both failed at startup with the same pinned-allocation error. Check the logs to confirm which log holds which run before you cite it.

## Interpretation (say these exact limits in the record)

- Largest ratio that passed: 11. Ratio 12 cannot start on this hardware. So the pinned limit lies between 66.19 GB and 72.20 GB per rank.
- Hypothesis, NOT confirmed: the pinned buffer per rank may be capped by the GPU's own memory, 65,536 MiB = 68.72 GB. Ratio 11 (66.19) fits under that; ratio 12 (72.20) does not. Both observations fit it, but no test checks the mechanism directly. Label it as a hypothesis.
- Container RAM is not the limit: the container's memory ceiling is 1,502.2 GB and the second box used about 538 GB while ratio 11 ran.
- Plain-language reason for ratio 16 being unusable: it is above 12, which already fails.
- A first-start failure at ratio 11 came from the warm-up timeout, not from memory. Record it as a startup-timing issue: a start takes about 20 minutes, and the start script's 1200-second health wait is shorter than that.

## What to write, and where

1. CREATE `projects/deepseek/results/20261202-glm53-hicache-ratio-ladder/README.md`: the test report. Sections, in this order: the question; the answer (ratio 11 is the largest that passed 8/8; production still runs 10); the ladder table above; the method (the cycles, the failure rules, the scoring, with the scorer `score_cycles.py` and its output `scores.txt` in the same folder); startup details and the timeout issue; the pinned-limit hypothesis and what is not known; what the raw folders contain (`raw-30253/` is the production box's records, `raw-30673/` the second box's records, including `deepseek-w8a8-copy/` with the exact profile and `dsctl.sh` that ran; `.log` files are git-ignored by the repo, which is expected); the state of each box (30253 production at ratio 10, not changed by this report; 30673 test server still running, its RAM copy held by process 12209; the box is waiting for the user's decision on wiping it).
   Write for a reader with no context. Define each term the first time it appears (pinned memory, host tier, rank, KV cache, speculative decoding, cycle). Give the exact figures and say how each was derived. Plain sentences; no slogans; no "not X but Y" framing.

2. EDIT `projects/deepseek/server/models/glm-5.3-flash-w8a8-int8-v2-sglang-nodcp-hicache.env`:
   - Change the default `HICACHE_RATIO=${HICACHE_RATIO-16}` to `${HICACHE_RATIO-11}`.
   - The header comment is wrong and out of date: it says the ratio is "untested at 16" and gives "964,928 tokens and about 94.9 GB" for ratio 2. Correct figures: ratio 2 = 979,392 tokens and 12.03 GB per rank. Rewrite only the comment lines that say this, so the comment states: 11 is the largest ratio that passed 8 cycles (66.19 GB per rank); 12 and 16 failed at startup with the pinned-allocation error; production ran 10 (set with HICACHE_RATIO=10 in its environment; verify that in the production log, which is in raw-30253/sglang-logs/sglang-20261202-063340.log). Keep the other lines as they are.
   - Diff rule from the user's CLAUDE.md: change only the lines whose meaning changes; keep the existing structure, order and blank lines.

3. EDIT `projects/deepseek/server/README.md`: the profile table row (about line 132) that says `HICACHE_RATIO=16 (untested; 2 was measured)`. Change that text to `HICACHE_RATIO=11 (8 cycles pass; 12 and 16 fail at startup)`. Change nothing else in that file.

## Hard limits

- Edit only the three files above, plus creating the README and the folder's files that already exist. Do not edit any other file.
- No git commit, push, branch change, stash, or reset. Do not run `git add`.
- No remote commands at all: no ssh, scp, or server work. Read-only local commands (grep, ls, cat, head, tail) are fine.
- Do not delete any file. Do not touch `projects/qwen38/`, or any other uncommitted file that is not one of the three above.
- Do not change the production profile's runtime behaviour beyond the default in step 2.

## When you finish

Reply with: the three files you changed (with what changed in each, in one line each), the paths of any files you created, and anything you could not verify from the logs. Keep the reply under 15 lines.
