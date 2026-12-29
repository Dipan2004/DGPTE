# Pretraining Methodology

## Purpose
How both models are pretrained: one trainer, one recipe, only the `model` block differs.

## Research basis
SmolLM2 recipe [SMOLLM2-NANOTRON]; nanoGPT training loop [NANOGPT]; WSD [WSD]; T4 constraints [T4-SPEC], [FA-REPO].

## Lifecycle

```mermaid
flowchart TD
  C[Config + data manifest + tokenizer hash] --> V{Hashes match?}
  V -- no --> X[Refuse to start]
  V -- yes --> R{Resume target?}
  R -- auto / dir --> L[Load latest verified checkpoint: weights, optimizer, scheduler, scaler, RNG, data position]
  R -- none --> I[Initialise model, seed everything]
  L --> T[Training loop]
  I --> T
  T --> S[Every step: LR from WSD, accumulate micro-batches, unscale, clip, step, update scaler]
  S --> E{Eval step?}
  E -- every 250 steps --> EV[Val bpb on fixed 2M subset; log diagnostics]
  E -- checkpoint due --> CK[Atomic checkpoint + verify + LATEST + mirror]
  EV --> S
  CK --> S
  S --> D{Tokens target reached?}
  D -- yes --> F[Final checkpoint, full 10M val, experiment record]
```

## Recipe summary [Proposal]
| Item | Value | Document |
|---|---|---|
| Objective | Next-token cross-entropy, targets shifted by one | `LOSS_AND_EVALUATION.md` |
| Optimizer | AdamW (0.9, 0.95), eps 1e-8, weight decay 0.01 on matrices | `OPTIMIZER_AND_SCHEDULER.md` |
| LR | Best of {1e-3, 2e-3, 4e-3} from a 100M-token sweep per family | `TRAINING_HYPERPARAMETERS.md` |
| Schedule | WSD: 200 warmup steps, constant, 1-sqrt decay to 0 over the last 20% | |
| Batch | 128 x 1,024 = 131,072 tokens per step | |
| Precision | fp16 autocast, fp32 master weights, GradScaler | `MIXED_PRECISION_STRATEGY.md` |
| Clip | Global norm 1.0 | |
| Parallelism | DDP over 2 T4s | `../07_infrastructure/DISTRIBUTED_TRAINING.md` |
| Data | Fixed windows, deterministic order, `consumed_windows` saved | `../05_data_engineering/DATA_STORAGE_FORMAT.md` |
| Checkpoints | Atomic, verified, every ≤ 10 minutes of wall-clock | `CHECKPOINT_AND_RESUME.md` |

## Stages
`TOKEN_BUDGET_AND_TRAINING_STAGES.md`: debug (20M) → LR sweep (3 x 100M per family) → pilot (300M) → meaningful (1.2B, 2 seeds) → equal-compute Standard (2.24B) → extended (6B, conditional).

## What changes between Standard and Loop
Only `model.*` and `train.micro_batch_sequences` (16 vs 8). Gradient accumulation adjusts so the global batch is identical; micro-batch size does not change the optimisation mathematically (up to floating-point order).

## Early stopping
None for comparison runs: every arm trains to its fixed token target, because WSD's decay phase produces most of the final loss drop and stopping early would compare different schedule phases. Runs are stopped only by the divergence protocol (`TRAINING_FAILURE_RECOVERY.md`).
