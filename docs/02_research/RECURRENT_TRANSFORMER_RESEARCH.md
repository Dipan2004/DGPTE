# Recurrent and Shared-Weight Transformer Research

## Purpose
Summarise the evidence on shared-weight depth recurrence relevant to a 30M model, and record which mechanisms DGPT Loop tests.

## Scope
Universal Transformers, MobileLLM layer sharing, Relaxed Recursive Transformers, Huginn, Parcae, Inkling 2 Mini, OpenMythos (historical), iso-depth scaling. Dedicated documents exist for Parcae, Huginn/UT, Attention Residuals and Inkling.

## Research basis
[UT], [MOBILELLM], [RRT], [HUGINN], [PARCAE], [ISODEPTH], [INK-ANN], [OPENMYTHOS].

## 1. Taxonomy

| Design | Shared unit | State between iterations | Examples |
|---|---|---|---|
| Fully recurrent stack | All layers | Carried | Universal Transformer [UT] |
| Immediate block repeat | Each block run twice in a row | Carried | MobileLLM-LS [MOBILELLM] |
| Recursive with LoRA relaxation | Block of K layers | Carried | Relaxed Recursive Transformer [RRT] |
| Prelude / recurrent core / coda with input injection | Middle block | Carried + re-injected input | Huginn [HUGINN], Parcae [PARCAE], OpenMythos |
| Prelude / core / coda with restart + messages | Middle block | Restart from prelude output + gated messages | Inkling 2 Mini [INK-ANN] |

## 2. Evidence at a glance

| Source | Scale | Comparison type | Finding |
|---|---|---|---|
| UT | Small (2018) | Task accuracy | Beats Transformer on algorithmic tasks, LAMBADA SOTA at the time, +0.9 BLEU WMT14 [UT] |
| MobileLLM | 125M / 350M | Parameter-matched | Block-wise sharing +0.7 / +0.8 points on zero-shot commonsense [MOBILELLM] |
| RRT | 1B-2B | Converted from pretrained models | Recursive models beat similar-size vanilla models; LoRA relaxation closes more of the gap [RRT] |
| Huginn | 3.5B, 800B tokens | Test-time compute | More iterations improve reasoning benchmarks, up to the compute of ~50B parameters [HUGINN] |
| Parcae | 140M-1.3B | Parameter- and data-matched | Lower val perplexity than Transformers at every size; gap shrinks with scale [PARCAE] |
| Inkling 2 Mini | 26.4B MoE | Developer-reported | 1.5-1.9x compute-equivalent gain for middle looping [INK-ANN] |
| Iso-depth laws | Various | Methodological | Iso-parameter and iso-depth comparisons answer different questions; a law matching params, FLOPs and memory together is open [ISODEPTH] |

**What the evidence supports [Finding]:** a parameter-matched gain from looping is plausible at small scale. **What it does not establish:** a compute-matched gain at 30M. No source above trains a 30M model and compares at equal FLOPs.

## 3. Mechanisms and DGPT decisions

| Mechanism | Purpose | Evidence | DGPT |
|---|---|---|---|
| Weight sharing across passes | More depth per stored parameter | All sources | Core of the study |
| Input re-injection (carry + e) | Prevents drift from the input | Huginn, Parcae | Arm L1b (Parcae form) |
| Stability constraint on A | Prevents residual explosion | Parcae | Arm L1b |
| Prelude norm | Prevents late loss spikes | Parcae | All Loop arms except L1 |
| Restart from prelude + messages | Each pass is a fresh read with controlled communication | Inkling | L3, L5, L6, L8, L9 |
| Pass / loop-index signal | Lets shared weights tell iterations apart | OpenMythos (speculative); Inkling uses a pass index for routing replay | L5 vs L6 |
| Attention Residuals | Depth-wise selective aggregation | [ATTNRES]; used by Inkling | S1, L4, L5, L6 |
| Random iteration count during training | Enables test-time depth scaling | Huginn, Parcae | Deferred (fixed 3 passes) |
| Truncated backprop through loops | Memory at high recurrence | Parcae (half the loops) | Not needed at 3 passes |
| Per-position halting (ACT) | Adaptive compute | UT, OpenMythos | Deferred |
| Layer-wise LoRA relaxation | Specialise each pass cheaply | RRT | Deferred |

## 4. OpenMythos (historical) — lessons only
Its code (audited in the earlier report) loops a single block, adds `norm(h+e)` through the inner residual so its stability argument does not describe the real update, lacks a GradScaler for fp16, and never balances its MoE router. DGPT keeps two ideas: a pass signal and the stable-injection arm. It is not a source of evidence.

## 5. Failure modes to watch
- **Residual explosion** across passes (Parcae: divergent runs learn ρ(A) ≥ 1).
- **Pass collapse**: passes 2 and 3 learn to do nothing (gate stays closed). Detected by logging gate gain and per-pass state change.
- **Overthinking**: later passes degrade predictions; checked by evaluating with 2 and 4 passes.
- **Memorisation deficit**: looped models may store fewer facts per FLOP; compare per-source bpb (factual web text vs synthetic textbook text).

## Open questions
- Do restart + messages beat carry at 30M? (L6 vs L7)
- Does the gain survive equal compute? (Experiment B)
