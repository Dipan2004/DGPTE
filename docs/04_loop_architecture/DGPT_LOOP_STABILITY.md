# DGPT Loop Stability

## Purpose
List how a 3-pass shared-weight model can fail in training, the design measures against each failure, and the monitoring that detects it.

## Research basis
[PARCAE] (residual explosion, ρ(Ā) ≥ 1 in divergent runs, LR sensitivity, prelude norm), [INK-ANN] (closed gate at init), [ATTNRES] (PreNorm magnitude growth), [OPENMYTHOS] audit (double-counted residual, missing GradScaler), [NANOGPT] (AMP order).

## Failure modes and measures

| Failure | Mechanism | Design measure | Detection |
|---|---|---|---|
| Residual explosion across passes | Carried state grows each pass | Restart from normalised e (L6); Parcae constraint Ā ∈ (0,1) (L1b); pre-norm everywhere | Hidden RMS per pass logged every 250 steps |
| Late loss spikes | Unnormalised injection | Prelude norm (Parcae) | Spike detector (3x running mean) |
| fp16 overflow | Large logits or attention scores | QK-norm, logit softcap 30, fp32 softmax/loss, GradScaler | Scaler scale and inf-skip count logged |
| Gradient amplification in shared weights | Each core weight receives the sum of 3 pass gradients | Global clip at 1.0; depth-scaled init using 32 applications | Per-pass gradient norm via activation hooks; per-group parameter gradient norm |
| Vanishing pass contribution | Gate never opens; passes 2-3 idle | Gate gradients flow at step 0 (u ≠ 0) | Mean |g| per layer; loss with 1 vs 3 passes |
| Message noise amplification | Unbounded g | Messages RMS-normalised | Max |g| per layer |
| Overthinking | Later passes degrade predictions | Fixed passes; coda AttnRes can down-weight passes | Evaluate with 2 and 4 passes |
| LR sensitivity | Parcae baselines diverged at LR ≥ 4e-4 | Equal-budget LR sweep per arm family; WSD warmup 200 steps | Divergence protocol |
| Double-counted identity (OpenMythos defect) | Core returns input + update and the carry adds input again | Carry/Parcae arms use R(h) = core_output − core_input | Unit test: zero-update core leaves h unchanged under carry |

## Initialisation for repeated layers [Proposal]
Residual-writing projections (wo, FFN down) use N(0, 0.02/sqrt(2·32)) = std 0.0025, because each token passes through 32 layer applications (64 residual writes). Prelude and coda layers use the same rule, so every layer within a Loop arm shares one init scale; S0 uses 2·16 (its own layer-application count). Message gates and AttnRes queries are zero; pass embeddings N(0, 0.02).

Check at step 0: loss ≈ ln(16,384) = 9.70; hidden RMS per pass similar across passes; no NaN after 100 steps at the highest swept LR.

## Gradient flow
Full backprop through all 3 passes. Autograd accumulates each shared weight's gradient over passes; nothing special is needed and nothing must be copied. Truncated backprop (Parcae uses ⌈μ/2⌉ loops) is unnecessary at 3 passes and would change the comparison.

## Divergence protocol
Same as Standard (`../06_training/TRAINING_FAILURE_RECOVERY.md`): skip non-finite steps; three spikes in 100 steps → roll back to the last verified checkpoint, halve the LR, log the event. A Loop arm that needs more rollbacks than Standard at the same LR is itself a reported result.
