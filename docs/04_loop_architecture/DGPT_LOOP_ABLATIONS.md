# DGPT Loop Ablations (Experiment Matrix)

## Purpose
Define every Loop experiment with its hypothesis, what changes, what stays fixed, parameter count, compute, metrics, success criterion and how to read a failure. Arms are defined in `configs/experiment_matrix.yaml`; counts come from `dgpt_calc.py`.

## Fixed for every arm
Tokenizer, data and data order, validation set, layer definition, context 1,024, global batch 128 x 1,024, WSD schedule shape, warmup, weight decay, precision, evaluation code, token budget per stage. LR: the best of {1e-3, 2e-3, 4e-3} from the arm family's sweep (one sweep for Standard, one for the Loop family using L6; reused by all Loop arms to keep cost bounded).

## Metrics (all arms)
Primary: validation bits per byte (bpb) on the frozen 10M-token set. Secondary: per-source bpb, BLiMP, HellaSwag/ARC-Easy/PIQA/LAMBADA with chance levels, tokens/s, peak memory, training FLOPs. Loop diagnostics: gate |g| and f per layer, message-weight entropy, hidden RMS and gradient norm per pass, loss with 2 and 4 passes.

Δ = bpb(baseline) − bpb(arm), positive means the arm is better. σ = seed spread of S0 (estimated from its two seeds). Allowance a = 0.006 nats per token (0.0087 bits per token), converted to bits per byte using the measured bytes-per-token of the validation set; it applies only to arms with more parameters than S0 (D10).

## 30M experiment matrix

| Arm | Tier | Hypothesis | Changes vs reference | Unique params (vs S0) | Train GFLOP/tok | Success criterion | If it fails |
|---|---|---|---|---|---|---|---|
| S0 | 1 | Baseline | — | 30,292,352 | 0.2194 | — | — |
| S1 | 2 | AttnRes helps a plain Standard | S0 + Block AttnRes | +0.08% | 0.2202 | Δ(S1 vs S0) > 2σ | AttnRes gains in L-arms come from looping interaction, or AttnRes does not help at 30M |
| L1 | 1 | Plain weight sharing (carry) beats Standard at equal tokens | 3 passes, carry, no extras | +0.00% | 0.4011 | Δ(L1 vs S0) > 2σ | Bare looping is not enough at 30M; extras must carry any gain |
| L1b | 2 | Parcae stable injection beats plain carry | L1 + Parcae update + prelude norm | +0.01% | 0.4011 | Δ(L1b vs L1) > 2σ, or L1 unstable and L1b stable | Stability not a problem at 3 passes |
| L2 | 2 | Sanity: restart without communication ≈ a 16-application model | restart, no messages | +0.00% | 0.4011 | bpb within 2σ of S0 (expected) | If clearly better than S0, investigate a bug (passes 1-2 cannot affect the loss) |
| L3 | 1 | Gated learned-query messages make restart work | L2 + messages | +1.38% | 0.4062 | Δ(L3 vs L2) > 2σ and Δ(L3 vs S0) > 2σ + a | Messages (as designed by DGPT) do not transfer useful information |
| L4 | 2 | AttnRes helps a carried-state loop | L1 + prelude norm + AttnRes | +0.08% | 0.4037 | Δ(L4 vs L1) > 2σ | AttnRes and carry do not combine usefully |
| L5 | 1 | Messages and AttnRes are complementary | L3 + AttnRes | +1.46% | 0.4089 | Δ(L5 vs L3) > 2σ | AttnRes adds nothing once messages exist |
| L6 | 1 | A pass embedding helps shared weights specialise per pass | L5 + pass embedding | +1.47% | 0.4089 | Δ(L6 vs L5) > 2σ | Passes are already distinguishable through messages; drop the embedding |
| L7 | 1 | Restart beats carry with all mechanisms on | L6 with carry | +1.47% | 0.4089 | Δ(L6 vs L7) > 2σ (restart better) or < −2σ (carry better) | No difference: choose the simpler (carry) for later scales |
| L8 | 2 | The low-rank gate matters, not just message content | L6 with vector (ungated) messages | +0.15% | 0.4042 | Δ(L6 vs L8) > 2σ | A per-channel gain is enough; saves 400k params |
| L9 | 2 | Four injection sites (Q, K, V, FFN) beat two | L6 with 4 sites, rank 8 | +1.55% | 0.4093 | Δ(L9 vs L6) > 2σ | Two sites suffice; also informs G-01 |
| R32 | 2 | Ceiling: untied model with the Loop's per-token FLOPs | S0 with 32 layers | +79.23% | 0.4011 | Reports the fraction of the (R32 − S0) gap that the best Loop closes | — |

Pass embedding vs none: L5 vs L6. State restart vs carry: L6 vs L7 (and L2/L3 vs L1/L4). Messages: L3 vs L2; L5 vs L4 (cross-design). Gates: L6 vs L8. AttnRes: S1 vs S0, L4 vs L1, L5 vs L3.

## Stage plan
| Stage | Arms | Tokens | Seeds |
|---|---|---|---|
| Pilot, Tier 1 | S0, L1, L3, L5, L6, L7 | 300M | 1 |
| Pilot, Tier 2 (if budget) | S1, L1b, L2, L4, L8, L9, R32 | 300M | 1 |
| Meaningful | S0 + best Loop arm (default L6) | 1.2B | 2 |
| Equal compute | S0 at 2.24B tokens | 2.24B | 1 (2 if close) |

Pilot results only rank arms. Final claims use the meaningful stage and the decision rules in `../08_evaluation/STATISTICAL_RELIABILITY.md`. If no Loop arm beats S0 at the pilot stage, L6 still goes to the meaningful stage so a negative result is not decided at 10 tokens per parameter.

Estimated cost (calculator): Tier 1 pilots 6.4-16.1 h; Tier 2 pilots 7.5-18.8 h.

## Deferred to larger models or later phases

| Mechanism | Why not at 30M |
|---|---|
| MoE (any routing) | At d = 384 an 8-expert split gives experts of 120-240 width: poor tensor-core use on T4, balance loss and collapse risk, and it breaks the parameter match |
| MLA | Benefit is long-context KV compression; context is 1,024 |
| ACT / halting | Needs a ponder loss and per-token exit kernels; confounds compute comparisons |
| Depth-wise LoRA (RRT) | Strongest when converting pretrained models; adds parameters |
| Variable / random pass counts | Needs random-depth training; complicates DDP and compute matching |
| Sliding-window attention | No effect at 1,024 context |
| Attention output gate (Inkling) | +147k params per layer (+2.4M total) |
| Relative-position bias instead of RoPE | Unproven against RoPE at small scale |
| MTP head | Extra parameters and loss term |
| Core sees earlier passes through AttnRes | Second cross-pass channel; would confound messages |
| Cross-attention between passes | Extra FLOPs Standard does not get |

## Open questions
G-01 (2 vs 4 sites) is partly answered by L9; G-05 (AttnRes init) by S1's early curve.
