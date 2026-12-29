# Huginn and Universal Transformers

> File name follows the Phase 0 brief ("HUGGIN"); the model is called **Huginn**.

## Purpose
Summarise the two earliest and largest demonstrations of shared-weight depth recurrence and extract what applies to DGPT Loop.

## Research basis
[UT] abstract (opened); [HUGINN] abstract (opened) and model card snippet [HUGINN-CARD].

## 1. Universal Transformers (Dehghani et al., 2018) [Verified]
- A "parallel-in-time self-attentive recurrent sequence model" that generalises the Transformer: the same transition is applied repeatedly across depth.
- Adds a dynamic per-position halting mechanism (ACT-style) that improved accuracy on several tasks.
- Claimed Turing-complete under certain assumptions, unlike the standard Transformer.
- Reported results: better than Transformers on algorithmic and language-understanding tasks; state of the art on LAMBADA at the time; +0.9 BLEU on WMT14 En-De.

**Relevance:** establishes weight sharing across depth and per-position halting. DGPT defers halting (D4): at 30M with fixed 3 passes, halting adds a ponder loss and a confound, and its compute saving only appears with per-token exit kernels at inference.

## 2. Huginn (Geiping et al., 2025) [Verified at abstract level]
- Recurrent-depth language model: a recurrent block is iterated a randomly sampled number of times during training, then unrolled to arbitrary depth at test time.
- Proof-of-concept: 3.5B parameters, 800B tokens. Improves on reasoning benchmarks with more test-time iterations, "sometimes dramatically", up to a compute load equivalent to ~50B parameters.
- Supports per-token adaptive compute, KV-cache sharing and speculative decoding without special training (abstract).
- The model card notes ~1.5B parameters in non-recurrent parts (snippet).

**Relevance:**
| Huginn idea | DGPT decision |
|---|---|
| Prelude / recurrent block / coda with input injection | Same skeleton; injection form tested in L1b (Parcae variant) |
| Random iteration count in training | Deferred: fixed 3 passes keeps compute equal across arms and keeps DDP simple |
| Test-time iteration scaling | Measured only as a diagnostic (evaluate with 2 and 4 passes); a variable-pass study needs random-depth training first |
| Gains concentrated on reasoning tasks | DGPT's primary metric is LM loss; benefits may be smaller there |

## 3. Limits of transfer to DGPT
- Neither work trains at 30M or compares at equal training FLOPs.
- Huginn's gains are at test time on reasoning; DGPT's question is training-time LM quality.

## Open questions
- Would random-depth training (mean 3) help or hurt a 30M model's LM loss? Candidate Phase 5+ experiment, not Tier 1.
