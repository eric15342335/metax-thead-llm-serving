# Why more draft steps wins at one client and loses at eight (8 December 2026)

Companion to [README.md](README.md), which measured the settings but left this open: "Why 3 steps
wins at one client and loses at eight was not instrumented. The accept lengths say the drafts are
good at both ends; what was not measured is the verify cost per step as the batch grows."

This file closes that gap from the same runs, with no extra server time. It also answers a
follow-up question: could more *drafted tokens* help, rather than more steps?

## The answer

**The verify pass is memory-bandwidth bound at 1 client and compute bound by 8.** An extra drafted
token costs 12% of a plain decode step at 1 client and 38-46% at 32. Acceptance does not change
with concurrency, so the crossover is entirely a cost effect.

**Drafted tokens is not a separate knob on this profile.** With `--speculative-eagle-topk 1` the
engine pins `num_draft_tokens` to `num_steps + 1`, and the profile's `--enable-linear-replayssm-spec`
refuses the tree that would lift that limit.

**A width-2 draft tree would buy about 4-5% TPOT at 1-2 clients and cannot win from 8 up.** At 24
and 32 clients it is ruled out by arithmetic, not estimation: it needs an accept length above the
hard ceiling. One 15-minute control run decides whether even the 4-5% is reachable; see
[The one run worth doing](#the-one-run-worth-doing).

## The cost model

One decode step at S draft steps, verifying D = S + 1 tokens:

```
step(S) = F + O + S*d + D*v
```

- `F` the unspeculated forward pass
- `O` the one-off cost of entering the speculative path: the wider verify graph and draft bookkeeping
- `d` one sequential draft pass
- `v` one extra token in the target's verify batch

A step commits `accept` tokens, so `step(S) = TPOT(S) * accept(S)`, which is how the four sweeps
(no speculation, 1, 2, 3 steps) give the fit. They give `d + v` but not the split, because topk 1
moves S and D together. `d` is therefore estimated from the architecture: the draft is one
transformer layer plus the lm_head, against 45 layers plus the same lm_head, which is about 9% of a
target pass by active bytes read.

| Clients | F no spec | O spec | d + v | d draft | v token |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 17.40 | 3.68 | 2.13 | 1.57 | 0.56 |
| 2 | 19.03 | 4.43 | 2.19 | 1.71 | 0.48 |
| 4 | 20.93 | 3.95 | 3.76 | 1.88 | 1.88 |
| 8 | 22.91 | 4.92 | 6.29 | 2.06 | 4.23 |
| 16 | 28.01 | 9.22 | 8.87 | 2.52 | 6.35 |
| 24 | 37.32 | 5.12 | 16.43 | 3.36 | 13.08 |
| 32 | 38.44 | 6.61 | 16.17 | 3.46 | 12.71 |

All in milliseconds. The 12-client row is left out of the table and kept in the script's output: it
runs the 16 decode graph, which inflates its cost per verify token. The 24-client row runs the 31
graph and carries the same caveat.

Read the last two columns across. At 1 client the sequential draft pass is 74% of the marginal cost
and a verify token costs 0.56 ms. By 32 clients that has inverted: the verify token costs 12.71 ms
and the draft pass is a rounding error.

**Held-out check.** The fit uses 0 to 3 draft steps only. Asked to predict 5 draft steps at one
client it gives 32.27 ms against a measured 32.85 ms, an error of 1.8%. The model is linear in S
over the whole range tested.

## Where the knee is

The verify pass carries `batch * D` tokens, so adding one token per request adds a 1/D share of
them. A pass whose time scaled with token count would charge that share of the pass. What it
actually charges says how compute bound the level is.

| Clients | Tokens per verify pass | v charged | If fully compute bound | Share |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 0.56 | 6.15 | 9% |
| 2 | 6 | 0.48 | 7.11 | 7% |
| 4 | 12 | 1.88 | 8.37 | 22% |
| 8 | 24 | 4.23 | 9.82 | 43% |
| 16 | 48 | 6.35 | 12.73 | 50% |
| 32 | 96 | 12.71 | 21.76 | 58% |

**The knee is at 4 to 8 clients, not at 32.** Two thirds of the move happens by 8 clients, with only
24 tokens in the verify pass, and it flattens out near 60% above that.

It arrives early because the token count climbs three times faster than the client count at the
current geometry. A likely contributing mechanism, not instrumented here: with 288 routed experts
at 8 active per token, 24 tokens touch almost every expert, so each expert's weight read is already
amortised over several tokens, which is the condition for leaving the bandwidth-bound regime.
Confirming that needs a per-kernel profile.

## Acceptance does not move with load

Per-position acceptance of the draft chain, derived from the accept lengths: `accept(S) = 1 + p1 +
p1*p2 + p1*p2*p3`.

| Clients | p1 | p2 | p3 |
| ---: | ---: | ---: | ---: |
| 1 | 0.765 | 0.582 | 0.550 |
| 4 | 0.751 | 0.583 | 0.612 |
| 8 | 0.732 | 0.626 | 0.553 |
| 16 | 0.759 | 0.592 | 0.507 |
| 32 | 0.743 | 0.620 | 0.499 |

p1 holds at 0.73 to 0.77 across the whole range and p2 at 0.58 to 0.65. The model drafts no worse
under load; only the price of checking its drafts changes. Acceptance falls with depth, as a
conditional chain must.

## Drafted tokens is not a knob here

Two constraints in the installed SGLang `0.5.19+512ddff883.maca3.10.1.13`:

- `sglang/srt/speculative/base_spec_worker.py:161` asserts
  `speculative_num_draft_tokens == speculative_num_steps + 1` whenever `speculative_eagle_topk`
  is 1. A linear chain of S drafts produces exactly S tokens, so there is nothing to put in extra
  verify slots.
- More drafted tokens per step requires a draft tree, `--speculative-eagle-topk > 1`. The profile
  sets `--enable-linear-replayssm-spec`, and `sglang/srt/server_args.py:5920` rejects the
  combination: that flag "requires a linear draft chain (`--speculative-eagle-topk in {None, 1}`);
  the chunked verify kernel uses a strictly-lower causal mask and is invalid for EAGLE tree
  verify."

So on this profile "more drafted tokens" means a different verify implementation, not a different
number. `--enable-linear-replayssm-spec` exists to give the checkpoint's 34 linear-attention layers
a fast chunked verify instead of the recurrent one.

## What a draft tree would have to deliver

A width-K tree at the same depth keeps the same S sequential draft passes and only widens them, so
against the chain it pays the extra verify tokens plus the widening:

```
extra = (D - S - 1)*v + S*(K - 1)*(cost of widening one draft pass)
```

Take depth 2, width 2, pruned to D = 5 against the current 3. The widening term brackets the
answer. While the draft pass is bandwidth bound, pushing 2 tokens through reads the same weights as
1 and the widening is close to free, which is the regime at 1 client. Once it is compute bound the
widening costs a whole extra pass, which is the regime at 32.

`lift` below is the factor by which per-position acceptance must rise when the draft offers 2
candidates instead of 1. The accept-length ceiling at depth 2 is 3.000.

| Clients | Accept now | Needed, widening free | Lift | Needed, widening full | Lift |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.210 | 2.308 | 1.058 | 2.582 | 1.213 |
| 2 | 2.194 | 2.266 | 1.043 | 2.523 | 1.191 |
| 4 | 2.189 | 2.440 | 1.148 | 2.691 | 1.286 |
| 8 | 2.190 | 2.671 | 1.271 | 2.905 | near-perfect |
| 16 | 2.208 | 2.742 | 1.298 | 2.955 | near-perfect |
| 24 | 2.220 | 2.996 | near-perfect | 3.196 | **over the ceiling** |
| 32 | 2.204 | 2.914 | near-perfect | 3.108 | **over the ceiling** |

The 24- and 32-client rows in the pessimistic column are the firmest result here: they need an
accept length above 3.000, which is unreachable at depth 2 even if every draft token were accepted
every time. No estimate of the draft model's quality enters that conclusion.

**The expected lift is the one number not measured.** For a draft whose top-1 hit rate is 0.765,
the top-2 rate usually lands near 0.84 to 0.88, a lift of 1.10 to 1.15. That figure comes from how
draft-model acceptance curves generally behave, not from this hardware. It clears the bar at 1 and
2 clients, sits on the bar at 4, and fails from 8 up.

At a lift of 1.12 and one client the accept length is 2.415 and the step costs 26.37 ms, giving a
TPOT of 10.92 ms against 11.43 ms now: **4.5% better, and that is the whole prize.**

`spec_trace_dir` appears in the server arguments and may be able to dump draft and target
distributions, which would measure the top-2 hit rate without running a tree at all. What it writes
was not checked.

## The one run worth doing

Not a tree. A control: the current geometry (topk 1, 2 steps, 3 draft tokens) with
`--enable-linear-replayssm-spec` removed and nothing else changed. One restart plus one sweep,
about 15 minutes.

1. `cd /root/deepseek-w8a8 && ./dsctl.sh stop`
2. Start without the flag. The profile adds it unconditionally when `SPEC` is not 0, so this needs a
   profile edit or a one-off launch line rather than an `EXTRA_ARGS` override: argparse keeps a
   flag's last value, and there is no negated form to pass.
3. Sweep with `sweep.sh` as the other cases did, then compare TPOT p50 at 1, 2 and 4 clients.

If dropping the flag costs under 1-2%, a width-2 tree is worth one run at 1 to 4 clients. If it
costs 5% or more, the tree cannot win at any concurrency and the question is closed. The flag's
penalty has never been measured on its own.

## What is not known

- **The split between `d` and `v` is estimated, not measured.** Topk 1 moves S and D together, so no
  run here separates them. The 9% figure comes from active bytes read, and the sensitivity table in
  the script shows the 1-client required lift moving between 1.004 and 1.111 across a 6% to 12%
  band. The pessimistic tree column does not depend on the split at all, because its extra cost is
  `2*(d + v)`.
- **Top-2 acceptance was not measured**, as above. It decides the 4-client row.
- **Every full-sweep number is one sample**, inheriting the main report's caveat. The 1-client cases
  were measured twice and agree within about 1%.
- **The expert-coverage mechanism is an inference**, not a profile. The compute-bound ladder itself
  is measured; the reason for its shape is not.
- **Prompts are 34 tokens.** Both the cost decomposition and the acceptance figures come from short
  synthetic prompts, not the agentic-coding traffic this endpoint serves.

## Reproducing

```
python projects/glm/evidence/20261208-glm53-mtp-tuning/draft_geometry.py \
  projects/glm/evidence/20261208-glm53-mtp-tuning
```

It reads the same `bench-*` folders as the main report, prints every table above including the
12-client row and the sensitivity band, and ends with the held-out 5-step check. Nothing in it
touches the server.

## Architecture, for the record

Read from the served checkpoint's `config.json`: 45 hidden layers, of which 34 are
`linear_attention` and 11 are DSA full attention with `index_topk` 2048 and 32 index heads; 288
routed experts with 8 active per token and 1 shared expert; `moe_intermediate_size` 2048; the first
3 layers dense at `intermediate_size` 12288; hidden size 4096; vocabulary 154,880 with untied
embeddings; 1 NeXtN predict layer, which is the MTP draft.
