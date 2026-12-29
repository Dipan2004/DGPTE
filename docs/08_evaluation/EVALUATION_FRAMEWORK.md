# Evaluation Framework

## Purpose
How DGPT measures model quality and decides whether DGPT Loop beats DGPT Standard.

## Central question
Can DGPT Loop achieve better language-model quality than DGPT Standard at comparable parameter counts and training budgets?

## Metric hierarchy
| Level | Metric | Role |
|---|---|---|
| Primary | Validation bits per byte (bpb), frozen 10M-token set, at the end of the WSD decay | Decides comparisons |
| Final | Test bpb (touched once per finalist) | Reported result |
| Secondary | Per-source bpb (web, Cosmopedia, FineMath) | Where the difference comes from |
| Secondary | Zero-shot benchmarks: BLiMP, HellaSwag, ARC-Easy, PIQA, LAMBADA | External sanity; mostly near chance at 30M |
| Efficiency | Training FLOPs, measured GPU-hours, tokens/s, peak memory, inference latency, KV bytes per token | Reported next to every quality number |
| Loop diagnostics | Gate statistics, message-weight entropy, per-pass hidden RMS and gradient norm, bpb with 2 and 4 passes | Explain behaviour |
| Chat (Phase 6) | `../09_post_training/CHAT_EVALUATION.md` | — |

**Never compare on training loss** (different LR phases, no held-out guarantee).

## Two comparisons
| | Experiment A: parameter-matched | Experiment B: compute-matched |
|---|---|---|
| Held equal | Unique parameters (within +1.5%), tokens (1.2B) | Training FLOPs |
| Standard | S0 at 1.2B | S0 at 2.24B (1.86 x 1.2B) |
| Loop | Best Loop arm at 1.2B | Same run |
| Question | Is looping a better use of the same stored parameters? | Is looping a better use of the same compute than more data? |

Details and decision rules: `PARAMETER_MATCHED_COMPARISON.md`, `STATISTICAL_RELIABILITY.md`.

## Workflow

```mermaid
flowchart TD
  P[Pre-register experiment from template] --> R[Run to fixed token target]
  R --> E[Full val eval + benchmarks at final checkpoint]
  E --> Q{Stage?}
  Q -- pilot --> K[Rank arms; choose finalists]
  Q -- meaningful --> S[Apply decision rules with 2 seeds]
  S --> T[Test-set eval once per finalist]
  T --> W[Write-up: positive, negative or inconclusive]
  K --> R
```

## Evaluation implementation rules
- One evaluation code path for every arm; same fixed windows; deterministic order; fp32 accumulation.
- Benchmarks through one harness version (lm-evaluation-harness or lighteval, pinned in Phase 2) with zero-shot log-likelihood scoring.
- Every reported number carries: arm, run id, seed, tokens seen, training FLOPs, checkpoint step.
