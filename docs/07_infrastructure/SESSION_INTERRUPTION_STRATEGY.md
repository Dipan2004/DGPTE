# Session Interruption Strategy

## Purpose
Lose at most ~10 minutes of work when a Kaggle session ends, whether planned (12 h limit) or not.

## Measures
| Measure | Detail |
|---|---|
| Wall-clock checkpoints | Every ≤ 10 minutes plus at each eval |
| Watchdog | Saves and exits cleanly when elapsed time reaches (session limit − 20 min); the limit is a config value (default 12 h, to confirm per G-06) |
| SIGTERM handler | Triggers the same save |
| Off-machine mirror | Background upload of each verified checkpoint to a private Hub repo (D7) |
| Batch-mode runs | Long runs launched as non-interactive saved versions, which avoid the interactive idle timeout |
| Idempotent launcher | The notebook always runs `train.py --resume auto`, so re-running it continues the same run |

## Recovery flow

```mermaid
flowchart TD
  A[Session ended] --> B[Start new T4 x2 session, same notebook]
  B --> C[Launcher: clone repo at pinned commit, attach dataset version]
  C --> D{Local run dir present?}
  D -- no --> E[Download latest verified checkpoint from mirror]
  D -- yes --> F[Verify LATEST manifest]
  E --> F
  F -- ok --> G[train.py --resume auto]
  F -- fails --> H[Fall back to previous verified step]
  H --> G
  G --> I[Continue at saved consumed_windows]
```

## Planning rule
No single training invocation assumes it will finish. A 1.2B Loop run (4.7-11.7 h estimated on 2 GPUs, 9-23 h on one) spans at least one session boundary in most scenarios.
