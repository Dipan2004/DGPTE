# Scaling Laws Research

## Purpose
Use scaling-law evidence to set realistic token budgets, to interpret a 1.5% parameter gap, and to frame what a 30M result can and cannot say.

## Research basis
[CHINCHILLA], [PARCAE], [ISODEPTH], [WSD], [SMOLLM2-135M].

## 1. Parameters and tokens [Verified]
Chinchilla: for compute-optimal training, model size and training tokens should grow together; "for every doubling of model size the number of training tokens should also be doubled" [CHINCHILLA]. The common rule of thumb of ~20 tokens per parameter is derived from that paper's fits; the abstract itself states no ratio.

| Budget for a 30.3M model | Tokens | Tokens / parameter |
|---|---|---|
| Chinchilla rule of thumb | ~0.6B | 20 |
| DGPT pilot | 0.3B | 10 |
| DGPT meaningful | 1.2B | 40 |
| DGPT extended (conditional) | 6B | 200 |
| SmolLM2-135M actual | 2T | ~15,000 |

[Finding] Small deployed models are deliberately trained far beyond compute-optimal (SmolLM2) because inference cost, not training cost, dominates. DGPT's research question does not need that; it needs both models trained identically and long enough for differences to be stable.

## 2. Sensitivity of loss to a small parameter gap [Estimate]
Using the Chinchilla Approach-3 fit L = E + A/N^α + B/D^β (E 1.69, A 406.4, B 410.7, α 0.34, β 0.28) as a rough sensitivity model — our tokenizer, data and scale are outside its fit, so only the *difference* is used:

| Quantity | Value |
|---|---|
| L6 extra parameters vs S0 | 443,904 (+1.47%) |
| Predicted loss advantage from parameters alone, D = 1.2B | ≈ 0.0057 nats |

This sets the **parameter-gap allowance** in decision D10: the Loop must beat Standard by more than seed noise *plus* ~0.006 nats before the win is attributed to looping rather than to its extra 1.5% parameters.

## 3. Looped-model scaling [Finding]
- Parcae fits iso-parameter laws: at fixed parameters and FLOPs, increasing mean recurrence while reducing tokens lowers loss, and FLOP-optimal training scales looping and data together; test-time looping follows a saturating exponential [PARCAE].
- The iso-depth paper argues that iso-parameter and iso-depth comparisons impose different inference constraints, and that a law matching parameters, FLOPs and memory simultaneously is still open [ISODEPTH] (snippet only).
- Consequence for DGPT: report both comparisons (A: parameter-matched, B: compute-matched) and never claim the Loop is "better" from one alone.

## 4. Schedules and scaling experiments [Verified]
Constant LR with a cooldown matches cosine at the same length and allows one run to be extended or branched at several lengths; a 1-sqrt cooldown beats linear [WSD]. DGPT uses WSD so pilot runs can be extended into meaningful runs without restarting.

## 5. What a 30M result can say
- It can show whether looping helps *at this scale and budget*.
- It cannot be extrapolated to 100M-1B without new runs: Parcae's gains shrink as size grows [PARCAE], and the direction below 140M is unmeasured.

## Open questions
- Optimal tokens per parameter for a looped model at fixed FLOPs (Parcae suggests fewer tokens, more recurrence; untested at 30M).
