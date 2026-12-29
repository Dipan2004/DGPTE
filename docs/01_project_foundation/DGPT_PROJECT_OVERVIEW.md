# DGPT Project Overview

## Purpose
State what DGPT is, the research question, the two models and how the project is organised.

## Research question
**Can DGPT Loop achieve better language-model quality than DGPT Standard at comparable parameter counts and training budgets?**

Two sub-questions, because "budget" has two meanings:

| Comparison | Held equal | Loop wins if | Why it matters |
|---|---|---|---|
| Parameter-matched (Experiment A) | Unique parameters (within 1.5%), training tokens | Lower validation bits per byte (bpb) by more than the noise + parameter-gap allowance | Tests parameter efficiency: memory-bound deployment |
| Compute-matched (Experiment B) | Training FLOPs | Loop at 1.2B tokens matches or beats Standard at 2.24B tokens | Tests whether the extra compute is better spent on looping than on more data |

[Finding] Published looped-model gains are mostly parameter-matched, not compute-matched (Parcae states that looping adds FLOPs) [PARCAE]. Experiment B is therefore the stricter test.

## The two models

```mermaid
flowchart LR
  subgraph S[DGPT Standard S0]
    S1[Embedding 16,384 x 384] --> S2[16 decoder layers] --> S3[Final RMSNorm] --> S4[Tied LM head]
  end
  subgraph L[DGPT Loop candidate L6]
    L1[Embedding] --> L2[Prelude: 4 layers]
    L2 --> L3[Core: 8 shared layers x 3 passes]
    L3 --> L4[Coda: 4 layers] --> L5[Tied LM head]
  end
```

Both use the same layer definition (GQA 6/2 heads of 64, SwiGLU 960, RMSNorm, RoPE, QK-norm), the same tokenizer and the same data. Only the schedule of layers differs, plus the Loop's cross-pass messages and Attention Residuals.

| | Standard | Loop (L6) |
|---|---|---|
| Unique parameters [Estimate, exact count] | 30,292,352 | 30,736,256 |
| Layer applications per token | 16 | 32 |
| Training GFLOP per token | 0.219 | 0.409 |

## Inspirations and what each contributes

| Source | Contribution to DGPT | Treated as |
|---|---|---|
| SmolLM2 [SMOLLM2] | Llama-style small-model architecture, WSD, data choices, SFT recipe | Primary template for Standard |
| nanoGPT [NANOGPT] | Code structure, training-loop skeleton, AMP handling | Implementation reference |
| Inkling 2 Mini [INK-ANN] | Prelude/core/coda split, 3 passes, restart from prelude, gated messages, AttnRes | Inspiration; message internals unpublished |
| Parcae [PARCAE] | Stable recurrence, prelude norm | Ablation arm L1b and stability design |
| Attention Residuals [ATTNRES] | Depth-wise softmax over earlier block outputs | Mechanism under test |
| Universal Transformers, Huginn [UT, HUGINN] | Shared-weight depth recurrence, test-time iteration | Background; variable passes deferred |
| OpenMythos [OPENMYTHOS] | Pass signal idea, injection arm; 15 defects documented | Historical reference only |

## Constraints
2 x T4 (16 GB each, fp16 only, no FlashAttention-2), Kaggle sessions that can end at any time, roughly 30 GPU-hours per week (unverified), limited storage. See `DGPT_REQUIREMENTS.md`.

## Phases
0 research (this repository) → 1 freeze architectures → 2 shared infrastructure → 3 Standard → 4 Loop → 5 comparisons → 6 chat models → 7 multimodal design. Details and gates: `DGPT_ROADMAP.md`.

## What DGPT is not
Not a reproduction of Inkling 2 Mini, SmolLM2 or any closed model; not a VLM at 30M; not a claim that looping works. The project is set up so a negative result is reportable.
