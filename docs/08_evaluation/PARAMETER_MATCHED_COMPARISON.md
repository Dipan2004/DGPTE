# Parameter-Matched and Compute-Matched Comparison

## Purpose
Define "comparable" precisely and fix the decision rules before any run.

## What is held equal
Tokenizer, data and order, validation and test sets, evaluation code, layer definition, context, global batch, schedule shape, warmup, weight decay, precision, hardware type, LR selection procedure.

## What differs, reported next to every result
| Quantity | S0 | L6 |
|---|---|---|
| Unique parameters | 30,292,352 | 30,736,256 (+1.47%) |
| Executed parameter-applications / token | 30,292,352 | 55,179,136 |
| Training FLOPs / token | 0.2194 G | 0.4089 G |
| Training FLOPs at 1.2B tokens | 2.63 x 10^17 | 4.91 x 10^17 |
| KV cache / token | 8 KiB | 16 KiB |
| Measured GPU-hours, tokens/s, peak memory | Phase 5 | Phase 5 |

## Parameter-matching policy (D10)
- Arms within +1.5% of S0's unique parameters count as parameter-matched. The layer definition is never altered to force equality (that would confound the comparison).
- The Loop's extra parameters are worth about **0.006 nats per token** at 1.2B tokens by a Chinchilla-fit sensitivity estimate [CHINCHILLA] (`../02_research/SCALING_LAWS_RESEARCH.md`). This allowance `a` is added to the threshold for arms with more parameters than S0.
- If the owner prefers tighter matching: L6 with gate rank 8 (+0.82%) or rank 4 (+0.49%) are prepared alternatives.

## Decision rules (pre-registered)
Let Δ = bpb(S0) − bpb(Loop) on the validation set (positive: Loop better), σ = the larger of the two models' seed-to-seed standard deviations (2 seeds each), and a = the allowance converted to bits per byte.

| Outcome | Rule (Experiment A, 1.2B tokens) |
|---|---|
| Loop more parameter-efficient | mean Δ > 2σ + a, and Δ > 0 for both seed pairs |
| Standard better | mean Δ < −2σ |
| Inconclusive | otherwise → third seed for both; re-apply |

| Outcome | Rule (Experiment B, equal FLOPs) |
|---|---|
| Loop more compute-efficient | bpb(Loop @ 1.2B) < bpb(S0 @ 2.24B) − 2σ |
| Compute better spent on data | bpb(S0 @ 2.24B) < bpb(Loop @ 1.2B) − 2σ |
| Inconclusive | otherwise |

Test-set numbers are reported once for the final claim and must agree in sign with validation.

## Interpretation matrix
| A | B | Conclusion |
|---|---|---|
| Loop wins | Loop wins | Looping is a better use of both parameters and compute at 30M |
| Loop wins | Standard wins | Looping helps memory-bound settings only; more data would be the better use of compute |
| Inconclusive / Standard | any | No evidence for looping at this scale; report as negative |
