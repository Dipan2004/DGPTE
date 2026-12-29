# Attention Residuals Research

## Purpose
Explain Attention Residuals (AttnRes), assess them at 30M scale, and fix how DGPT tests them.

## Research basis
[ATTNRES] paper (abstract), [ATTNRES-REPO] README and pseudocode, [INK-CONFIG] (Inkling's use), [RASCHKA-ATTNRES] (secondary).

## 1. The mechanism [Verified]
Standard pre-norm residuals accumulate every sublayer output with weight 1:

```latex
h_l = h_{l-1} + f_l(\mathrm{Norm}(h_{l-1})) = h_0 + \sum_{i<l} f_i(\cdot)
```

The paper argues this uniform aggregation makes hidden-state magnitude grow with depth and dilutes each layer's contribution [ATTNRES]. AttnRes replaces the fixed sum with a softmax over earlier outputs, using one learned pseudo-query per sublayer:

```latex
h_l = \sum_{i=0}^{l-1} \alpha_{i\to l}\, v_i, \qquad \alpha_{i\to l} = \mathrm{softmax}_i\big(w_l^\top \mathrm{RMSNorm}(v_i)\big)
```

- Keys are the RMS-normalised values (`K = norm(V)` in the reference pseudocode); the softmax runs over the depth dimension [ATTNRES-REPO].
- **Full AttnRes** attends over every earlier sublayer output. **Block AttnRes** keeps ordinary residual additions inside a block and attends over block summaries; the README states that about 8 blocks recover most of Full AttnRes's gains, and that block size counts attention and MLP sublayers separately (2 per layer) [ATTNRES-REPO].
- Inkling 2 Mini uses Block AttnRes with 6 layers per block and normalised values (`attn_res_normalize_values: true`) [INK-CONFIG].

## 2. Unknowns [Open]
- Pseudo-query initialisation is **not stated** in the README [ATTNRES-REPO]. DGPT proposes zero init, which makes every source equally weighted at step 0 (a uniform average, not the standard residual sum).
- Reported overhead: the README says "marginal"; a secondary summary gives ~4% training / ~2% inference cost [RASCHKA-ATTNRES]. Not verified.
- Gains at 30M: the paper reports consistent gains across its scaling study; whether they hold at 16 layers is untested.

## 3. Cost at DGPT scale [Estimate, from `dgpt_calc.py`]
| Item | Value |
|---|---|
| Parameters per layer | 1,536 (2 sublayers x (query 384 + key-norm gain 384)) |
| Added to Standard (S1) | 24,576 (+0.08%) |
| Added FLOPs | S1 training 0.2202 vs 0.2194 GFLOP/token (+0.4%) |
| Activation memory | ~4.6 KB per token per layer application (mixed output + normalised keys) |

Parameter and FLOP costs are negligible. The real cost is memory traffic and extra kernels; measure tokens/s in the smoke test.

## 4. DGPT design [Proposal]
| Choice | Value | Reason |
|---|---|---|
| Variant | Block AttnRes | Full AttnRes over 64 sublayer applications in the Loop is unnecessary; Block recovers most gains [ATTNRES-REPO] |
| Block size | 4 layers (8 sublayers) | Standard: 4 blocks + embedding = 5 sources. Loop: prelude 1 + 2 per pass x 3 + coda 1 = 8 blocks + embedding = 9 sources, close to the "~8 blocks" guidance |
| Value normalisation | On (as Inkling) | Bounds magnitude of the mix |
| Query init | Zero | Uniform start; a proposal, see §2 |
| Interaction with loop | The coda's sublayers can attend to all three passes' blocks; core layers see only blocks completed so far in the current forward pass | Lets the coda pick the most useful pass without extra machinery |

## 5. How it is tested
S1 (Standard + AttnRes) separates the AttnRes effect from looping. L4 (carry + AttnRes) and L5 (restart + messages + AttnRes) measure interaction. See `docs/04_loop_architecture/DGPT_ATTENTION_RESIDUALS.md` and `docs/08_evaluation/ABLATION_STUDY_PLAN.md`.

## Risks
- Zero-init uniform mixing at step 0 differs from a standard residual and could slow early training; check early-loss curves of S1 vs S0.
- fp16: softmax over depth must be computed in fp32 (NeMo also mixes in FP32 [NEMO-INK-LAYERS]).
