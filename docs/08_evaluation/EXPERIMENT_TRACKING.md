# Experiment Tracking

## Purpose
Every run, including failed ones, is recorded in a form that can be audited and reproduced.

## Records
| Item | Format | Where |
|---|---|---|
| Pre-registration | `templates/experiment_template.md` filled before the run | `experiments_index/<run>.md` in git |
| Run record | JSON valid against `schemas/experiment_record.schema.json` | Run directory; copied to git after the run |
| Metrics | JSONL | Run directory; mirrored |
| Events | Plain log: resumes, spikes, rollbacks, LR changes | `logs/events.log` |
| Index | `experiments_index/INDEX.md`: run id, arm, seed, stage, status, final val bpb, GPU-hours | git |

## Naming
`run_<NNN>_<arm>_<stage>_s<seed>`, NNN from a global counter (never reused). Example: `run_012_l6_meaningful_s1`.

## Status values
planned → running → (interrupted ↔ running) → completed | diverged | abandoned. Diverged and abandoned runs stay in the index with the reason.

## Tooling
Local JSONL plus plotting scripts (Phase 2) need no external service. A hosted tracker (e.g. Weights & Biases) is optional and not assumed; if used, it is a copy, never the only record.

## Rules
- No run is used in a comparison unless its record shows a clean git commit and matching tokenizer and manifest hashes.
- Results are never deleted; superseded runs are marked, not removed.
