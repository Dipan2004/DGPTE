# DGPT Standard Initialization

## Purpose
Specify weight initialisation and the checks that confirm it.

## Research basis
nanoGPT `model.py:140-145, 162-168` [NANOGPT]; SmolLM2-135M init std 0.0417 [SMOLLM2-NANOTRON].

## Scheme [Proposal]
| Parameter | Initialisation |
|---|---|
| Token embedding (= LM head) | N(0, 0.02) |
| wq, wk, wv, ffn gate, ffn up | N(0, 0.02) |
| wo, ffn down (residual-writing projections) | N(0, 0.02 / sqrt(2 · L_apps)), L_apps = 16 → std 0.00354 |
| RMSNorm, QK-norm gains | 1 |
| AttnRes pseudo-queries (S1 only) | 0 |

`L_apps` is the number of layer applications per token, so the same rule covers the Loop (L_apps = 32). For Standard it equals the layer count, which is exactly nanoGPT's GPT-2 rule.

## Why
- The residual stream sums 2 · L_apps sublayer outputs; scaling their output projections by 1/sqrt(2 · L_apps) keeps the stream's variance roughly constant with depth (GPT-2 practice, reproduced in nanoGPT).
- Init happens once through `model.apply`, then the scaled projections and zero-init parameters are overwritten in a second pass, so the general rule never clobbers them.

## Alternative considered
SmolLM2-135M uses a single std of 1/sqrt(576) = 0.0417 [SMOLLM2-NANOTRON]; the same rule at d = 384 gives 0.051. It has no explicit depth scaling. Not adopted because the Loop needs an explicit dependence on applied depth; kept as a fallback if the smoke test shows poor early loss.

## Checks (Phase 2)
| Check | Expected |
|---|---|
| Initial loss on random data | ≈ ln(16,384) = 9.70 nats (uniform prediction); softcap does not change this materially at init |
| Residual-stream RMS after each layer at init | Grows slowly, no blow-up across 16 layers |
| Gradient norm at step 0 | Finite, same order across layers |
