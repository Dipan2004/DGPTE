# Token Budget and Training Stages

## Purpose
Stage the token budget against real compute, rather than assuming a large budget is feasible.

## Basis
Calculator throughput band (10-25% MFU on 2xT4, assumption), Kaggle quota of ~30 GPU-hours per week (secondary sources, unverified: G-06), and Chinchilla's tokens-scale-with-parameters finding [CHINCHILLA].

## Stages [Proposal, D6]

| Stage | Tokens per run | Tokens / param | Runs | S0 hours per run | L6 hours per run | Purpose | Gate to continue |
|---|---|---|---|---|---|---|---|
| Debug | 20M | 0.7 | ~10 short | 0.04-0.10 | 0.08-0.19 | Overfit one batch, resume test, causality, memory | All Phase 2 tests pass |
| LR sweep | 100M | 3.3 | 3 per family | 0.21-0.52 | 0.39-0.97 | Choose LR | One LR clearly best |
| Pilot | 300M | 10 | Tier 1: 6, Tier 2: 7 | 0.63-1.56 | 1.16-2.91 | Screen arms | Stable training; ranking |
| Meaningful | 1.2B | 40 | S0 + best Loop, 2 seeds each | 2.50-6.25 | 4.66-11.65 | Experiment A | Decision rules applied |
| Equal compute | 2.24B (S0 only) | 74 | 1 (2 if close) | 4.7-11.6 | — | Experiment B | — |
| Extended | 6B | 200 | Only if Experiment A shows a clear, stable gap | 12.5-31.3 | 23.3-58.3 | Check whether the gap persists | Owner approval + extra compute |

## Totals (calculator)
| Plan | GPU-hours (2xT4) | Weeks at 30 h/week |
|---|---|---|
| Tier 1 only | 28.7-71.7 | 1.0-2.4 |
| All tiers | 36.2-90.5 | 1.2-3.0 |

The extended stage is **not** in these totals. Queueing, reruns after failures and debugging are also excluded; a 30% contingency is advisable.

## Is the earlier "2B tokens" plan feasible?
Partly. Tokenising 2.3B tokens is cheap (CPU sessions, ~4.3 GiB of shards). Training on them is expensive only for the equal-compute Standard run (2.24B tokens, 4.7-11.6 h). Prepare data in three stages so nothing is tokenised before it is needed: A 0.37B, B 1.32B, C 2.32B (C only if Experiment B is approved).

## Data reuse across arms
Every arm consumes the same prefix of the same window order. A 300M pilot sees exactly the first 300M tokens of the 1.2B run's data.
