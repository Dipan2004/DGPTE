# Compute Feasibility Report

**Conclusion: the 30M study is feasible on 2 x T4 within about 1-3 weeks of an assumed 30 GPU-hour weekly Kaggle quota. Memory is not the constraint; GPU-hours are.** All numbers are estimates from `research/calculations/dgpt_calc.py` until Phase 2 measures them.

## Hardware facts
| Fact | Value | Status |
|---|---|---|
| T4 fp16 mixed precision peak | 65 TFLOPS | Verified [T4-SPEC] |
| T4 memory | 16 GB GDDR6 (~15 GiB usable assumed) | Spec verified; usable amount to measure |
| bf16, FlashAttention-2 | Not supported on Turing | Verified [FA-REPO] |
| Kaggle quota / session | ~30 GPU-h/week, 12 h sessions | Secondary sources only (G-06) |

## Memory (per GPU, context 1,024, chunked loss)
| Arm | Micro-batch | Peak (est.) | Fits |
|---|---|---|---|
| S0 | 16 | 6.45 GiB | yes |
| L6 | 8 | 9.55 GiB | yes |
| L6 | 16 | 17.46 GiB | **no** |
| L9 (4-site messages) | 8 | 11.41 GiB | yes |
| R32 | 16 | 11.71 GiB | yes |

Peak = weights + gradients + AdamW + fp16 weight cache + activations + live logits chunk + CUDA context, x 1.10. Weights + optimizer alone are only ~0.45 GiB; activations dominate. If SDPA falls back to the math kernel on T4 (G-07), S0 gains ≈ 3 GiB and still fits.

## Throughput (assumed MFU 10-25%, 90% DDP scaling)
| Arm | Tokens/s | 300M pilot | 1.2B run |
|---|---|---|---|
| S0 | 53k-133k | 0.6-1.6 h | 2.5-6.3 h |
| L6 | 29k-72k | 1.2-2.9 h | 4.7-11.7 h |

## Study budget
| Plan | GPU-hours | Weeks at 30 h/week |
|---|---|---|
| Tier 1 only | 28.7-71.7 | 1.0-2.4 |
| All tiers | 36.2-90.5 | 1.2-3.0 |

Excludes extended 6B runs, reruns and queueing (add ~30%). Possible saving: branching the first meaningful seed from a pilot's stable-phase checkpoint (~20% of one 1.2B run per finalist).

## What would need more compute
6B-token extended runs for both models with seeds (≈ 70-180 GPU-hours); context ≥ 2,048 studies; MoE at a size where experts are efficient; any 100M+ model; vision-language work.

## Risks to feasibility
| Risk | Effect | Response |
|---|---|---|
| MFU below 10% | Budget grows proportionally | Drop Tier 2; run one arm per GPU instead of DDP |
| Quota smaller than 30 h/week | Calendar stretches | Tier 1 first; data prep in CPU sessions |
| Memory estimate off by > 30% | OOM or idle capacity | Adjust micro-batch, keep global batch |
