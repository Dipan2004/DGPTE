# Statistical Reliability

## Purpose
How DGPT separates real differences from noise with only a few runs.

## Sources of noise
| Source | Estimated by |
|---|---|
| Initialisation seed | Repeat seeds (seed 1337 + k) with identical data order |
| Evaluation sampling | Bootstrap over validation documents (1,000 resamples) |
| GPU nondeterminism | Folded into seed variation |

Data order is held fixed across seeds so the seed spread measures initialisation noise only; this underestimates total noise slightly (recorded limitation).

## Seeds
| Stage | Seeds per arm |
|---|---|
| Pilot | 1 (screening only) |
| Meaningful | 2 for S0 and the finalist |
| Inconclusive result | 3rd seed for both |

## Decision rules
Defined in `PARAMETER_MATCHED_COMPARISON.md`: a win needs mean Δ > 2σ (+ allowance a for extra parameters) and the same sign for every seed pair. With 2 seeds, σ is a rough estimate; that is why a third seed is triggered for close calls rather than claiming significance.

## Multiple comparisons
Up to 13 pilot arms are compared. Pilot differences are used only to choose one finalist; no pilot difference is reported as a finding. The final claim involves one pre-registered comparison per experiment (A and B), so no multiple-comparison correction is applied to it.

## Pre-registration
Hypothesis, metric, threshold and arms are written in the experiment template before the run starts and are not edited afterwards; any deviation is logged as an amendment with a date.

## Reporting
Report mean, both seed values, σ, bootstrap CI of each evaluation, Δ with its threshold, and the decision. Negative and inconclusive outcomes are reported with the same detail.
