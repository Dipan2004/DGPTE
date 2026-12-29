# Training Curves and Metrics

## Purpose
What is logged during training and which plots are produced, so arms can be compared on more than final numbers.

## Logged every step (`logs/metrics.jsonl`)
step, tokens_seen, consumed_windows, LR, train loss (exact mean over micro-batches and ranks), gradient norm (pre-clip), GradScaler scale, skipped-step flag, step time, tokens/s, peak memory (every 50 steps).

## Logged every 250 steps
Val loss and bpb on the fixed 2M-token subset; Loop diagnostics:
| Diagnostic | Definition | Warns of |
|---|---|---|
| Gate gain | mean and max |g| per core layer and site | Gate stuck closed or exploding |
| Forget | mean f per core layer and site | Destination suppressed |
| Message entropy | entropy of read-out weights over the 3 bank sources | Collapse to one source |
| AttnRes entropy | entropy of mixing weights per sublayer | Collapse or uniform stagnation |
| Hidden RMS per pass | RMS of the state after each pass | Residual explosion |
| Gradient norm per pass | via activation hooks on pass outputs | Gradient amplification |

## Logged at each checkpoint
Full 10M val bpb, per-source bpb.

## Plots (generated from logs, Phase 5)
1. Val bpb vs **tokens** (Experiment A view).
2. Val bpb vs **training FLOPs** (Experiment B view).
3. Val bpb vs **measured GPU-hours** (practical view).
4. Per-source bpb at the final checkpoint, bar chart per arm.
5. Loop diagnostics over training for each Loop arm.
6. Seed spread bands for finalists.

All three x-axes are shown for the final comparison so no single framing hides the compute difference.
