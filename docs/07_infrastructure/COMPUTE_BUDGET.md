# Compute Budget

## Purpose
Total GPU-hours for the Phase 2-6 study, by item, from `dgpt_calc.py` (estimates; assumptions in `FLOPS_AND_THROUGHPUT_ESTIMATES.md`).

| Item | GPU-hours on 2 x T4 (low-high) |
|---|---|
| Debug, smoke and resume tests (~10 x 20M tokens) | 0.6-1.5 |
| LR sweeps: 3 LRs x (S0, L6) x 100M tokens | 1.8-4.5 |
| Tier 1 pilots at 300M: S0, L1, L3, L5, L6, L7 | 6.4-16.1 |
| Tier 2 pilots at 300M: S1, L1b, L2, L4, L8, L9, R32 | 7.5-18.8 |
| Meaningful: S0 and best Loop at 1.2B, 2 seeds each | 14.3-35.8 |
| Equal compute: S0 at 2.24B tokens, 1 seed | 4.7-11.6 |
| SFT for both finalists (~150M tokens each) | 0.9-2.2 |
| **Total, all tiers** | **36.2-90.5** |
| **Total, Tier 1 only** | **28.7-71.7** |

## In weeks of Kaggle quota
At ~30 GPU-hours per week (unverified, G-06): all tiers 1.2-3.0 weeks; Tier 1 only 1.0-2.4 weeks. Add ~30% for reruns, debugging and queueing.

## Not included
- Extended 6B-token runs (S0 12.5-31.3 h, L6 23.3-58.3 h per run).
- The ~20% saving from branching the first meaningful seed off a pilot's stable-phase checkpoint (`../06_training/OPTIMIZER_AND_SCHEDULER.md`).
- Data preparation (CPU sessions).

## Priorities if the budget is tight
1. Tier 1 pilots + meaningful S0 vs L6 (2 seeds) + equal-compute S0.
2. Then Tier 2 in this order: R32 (ceiling), L2 (sanity), S1, L8, L9, L1b, L4.
