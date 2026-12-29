# Storage and Artifact Management

## Purpose
Where each artifact lives, what must be backed up outside Kaggle, and retention.

| Artifact | Size (est.) | Primary location | Backup | Retention |
|---|---|---|---|---|
| Code, docs, configs | small | Git repository (private GitHub recommended) | Local clone | Forever |
| Tokenizer + data shards + manifest | 0.7-4.3 GiB per stage | Private Kaggle Dataset (versioned) | Private Hub dataset repo (optional) | Until study ends |
| Checkpoints | ≈ 0.35 GiB each | `/kaggle/working/experiments/...` during a session | **Private Hub model repo per run (D7)** | Last 3 + best + milestones; final checkpoints forever |
| Logs, metrics, experiment records | small | Run directory | Mirrored with checkpoints; records copied into git under `experiments_index/` (Phase 2) | Forever |
| Evaluation outputs | small | Run `eval/` directory | Mirrored | Forever |
| Released models | ≈ 60 MB fp16 | Hub (private until approved) | — | Forever |

## What must be backed up outside Kaggle
Every verified checkpoint, the experiment record, logs and evaluation outputs. Anything only in `/kaggle/working` is lost if a session dies before a version is saved.

## Mirror choice (D7)
| Option | Pros | Cons |
|---|---|---|
| **Private Hugging Face Hub repo** | Versioned, resumable downloads, usable from any machine | Needs an HF token in Kaggle Secrets |
| Kaggle Dataset versions | No extra account | Version creation is slower; tied to Kaggle |
| Download to laptop | Simple | Manual, slow |

## Secrets
Tokens (HF, GitHub) live only in Kaggle Secrets or local environment variables, never in the repository, notebooks' saved output or logs. `scripts/validation/check_secrets.py` scans the repository.

## Naming
`run_<NNN>_<model>_<stage>_s<seed>`, e.g. `run_007_l6_pilot_s0`; Hub repo per run: `<user>/dgpt-<run name>` (private).
