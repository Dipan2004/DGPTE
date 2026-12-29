# DGPT Loop Architecture

## Purpose
Specify the DGPT Loop family and its current candidate **L6**: the same 16 layer definitions as DGPT Standard, scheduled as 4 prelude + 8 shared core layers x 3 passes + 4 coda (32 layer applications), with restart-from-prelude passes, gated cross-pass messages, Block Attention Residuals and a pass embedding. Unique parameters: 30,736,256 (+1.47% vs Standard).

## Scope
Architecture and the reasoning behind each choice. Detailed specifications: configuration, parameter budget, forward pass, cross-pass communication, Attention Residuals, stability, inference and ablations (sibling documents).

## Research basis
Inkling 2 Mini structure and gate behaviour [INK-ANN], [INK-CONFIG]; message machinery as described by NVIDIA NeMo docs [NEMO-INK-LAYERS], [NEMO-INK-MODEL]; Parcae stability [PARCAE]; Attention Residuals [ATTNRES], [ATTNRES-REPO]; Huginn and Universal Transformers [HUGINN], [UT]; nanoGPT correctness lessons [NANOGPT].

**Status:** layout and pass count follow verified Inkling facts. Message read-out, gate form and injection sites are **DGPT proposals** because Inkling's internals are unpublished (`../02_research/INKLING2_TECHNICAL_AUDIT.md`).

## Overview

```mermaid
flowchart TD
  ids[token ids] --> emb[Embedding, tied]
  emb --> pre[Prelude: layers P1-P4, run once]
  pre --> pn[Prelude RMSNorm -> e]
  pn --> p1[Pass 1: core C1-C8, input e + pass_emb 1]
  pn --> p2[Pass 2: core C1-C8, input e + pass_emb 2]
  pn --> p3[Pass 3: core C1-C8, input e + pass_emb 3]
  p1 -->|bank: 3 states| p2
  p2 -->|bank: 3 states| p3
  p3 --> coda[Coda: layers D1-D4, run once; AttnRes reads all pass blocks]
  coda --> fn[Final RMSNorm] --> head[LM head = embedding^T, softcap 30]
```

## Design questions and answers [Proposal unless marked]

| Question | Answer | Reason |
|---|---|---|
| Prelude / coda | 4 layers each, run once | Inkling's 25% / 25% split [Verified]; prelude maps tokens into the space the core iterates in, coda maps back |
| Shared core | 8 layers | Inkling loops the middle 50%; looping the middle beat looping the end on 27 of 28 evals (developer-reported) |
| Passes | 3 | Inkling default; its variable-loop model flattened after 3 (developer-reported) |
| Restart vs carry | Restart in L6; carry tested in L7, L1, L4; Parcae carry in L1b | Inkling restarts every pass from the prelude output [Verified]; carry is the classic recurrent alternative |
| Pass embedding | Learned 384-vector per pass, added to the pass input; tested L5 vs L6 | Without it, restart passes with closed gates compute identical functions |
| Messages | Read from the previous pass's 3-state bank with learned queries; injected into the normalised inputs of the attention and FFN sublayers of each core layer | Structure consistent with NeMo docs; exact Inkling form unknown |
| Learned queries | One 384-vector per (core layer, site): 16 in L6, 32 in L9 | 2 vs 4 per layer is unresolved (G-01) |
| Read-out | Depth-wise softmax over bank states; keys and values RMS-normalised | Same machinery as AttnRes, as NeMo's `residual_mix` |
| Injection | x' = f ⊙ x + g ⊙ m with a rank-16 controller per site | NeMo `MessageController` forget/gain structure |
| Gate init | f = 1, g = 0 exactly | Inkling: gate initially blocks the whole message [Verified behaviour] |
| Attention Residuals | Block AttnRes, 4 layers per block; core passes see embedding, prelude and current-pass blocks; the coda sees every block | Keeps messages the only cross-pass channel inside the core, so the two mechanisms can be separated |
| Residual pathways | Standard pre-norm residuals inside blocks; AttnRes mixes block summaries | — |
| Normalisation | Pre-norm RMSNorm, QK-norm, prelude norm, RMS-normalised message sources | Parcae prelude norm prevents late spikes |
| Gradient flow | Full backprop through all 3 passes; shared weights accumulate 3 gradient contributions | 3 passes fit memory at micro-batch 8 |
| Init for repeated layers | Residual-writing projections N(0, 0.02/sqrt(2·32)) | Depth = layer applications, not stored layers |
| Causal correctness | Messages and AttnRes mix only across depth at the same position; attention is causal per pass | Proven by the perturbation test |
| Inference recurrence | Fixed 3 passes; KV cache per (layer, pass) = 32 caches | `DGPT_LOOP_INFERENCE_DESIGN.md` |

## What stays identical to Standard
Embedding, tokenizer, layer definition (GQA 6/2, QK-norm, RoPE, SwiGLU 960, RMSNorm), final norm, tied head, softcap, context 1,024, training recipe. Only the schedule and the Loop-specific modules differ.

## Counts (from `dgpt_calc.py`)
| | Standard S0 | Loop L6 |
|---|---|---|
| Unique parameters | 30,292,352 | 30,736,256 |
| Executed parameter-applications / token | 30,292,352 | 55,179,136 |
| Layer applications / token | 16 | 32 |
| Training GFLOP / token | 0.2194 | 0.4089 (1.86x) |
| Est. peak memory per T4 | 6.45 GiB (micro-batch 16) | 9.55 GiB (micro-batch 8) |

## Trade-off: parameters, compute and effective depth
The Loop stores the same layers but runs twice as many. It buys effective depth 32 for the storage of depth 16, at 1.86x the training FLOPs per token and 2x the KV cache. Two baselines bound the result: S0 (same storage, half the compute) and R32 (an untied 32-layer Standard: same compute per token, 54.3M parameters). If L6 matches R32, sharing cost nothing; if it only matches S0, the extra compute bought nothing. Experiment B (S0 trained to 2.24B tokens) asks whether that compute would have been better spent on data.

## Risks and limitations
- Message internals are guesses; a null result for messages may reflect our design, not Inkling's.
- 1.86x compute per token means equal-token comparisons favour the Loop; Experiment B corrects for this.
- See `DGPT_LOOP_STABILITY.md` for failure modes.

## Open questions
G-01 to G-05, G-11 in `../02_research/RESEARCH_GAPS_AND_UNVERIFIED_CLAIMS.md`.
