# Phase 0 Scope

## In scope
- Research and verification of every source that shapes DGPT, with verification level recorded.
- Proposed architectures for DGPT Standard and DGPT Loop, with exact parameter counts.
- Runnable calculations for parameters, FLOPs, memory, throughput, token budgets and storage.
- Experiment matrix, evaluation framework and pre-registered decision rules.
- Data, tokenizer and licence plan; training, checkpointing and recovery design.
- Post-training (SFT, chat template, evaluation; DPO roadmap).
- Implementation blueprint: modules, interfaces, tensor shapes, tests, acceptance criteria.
- Validation scripts for documents and configurations; cross-document consistency audit.

## Out of scope (prohibited in Phase 0)
- Implementing either model, training, or downloading large datasets.
- Fabricated logs, benchmark numbers or hardware measurements.
- Presenting estimates as measurements or proposals as verified reproductions.
- Modifying historical material (nanoGPT, OpenMythos zips; the unsupplied 28M experiment).
- Starting Phase 1.

## Inputs used
| Input | Use |
|---|---|
| Earlier DGPT research report (Claude doc, 2026-12-25) | Starting point; corrections listed in `CHANGELOG.md` |
| `NANOGPT_TECHNICAL_AUDIT.md`, `RESEARCH_REFERENCES.md` | Re-checked and consolidated into `docs/02_research/` |
| nanoGPT and OpenMythos zips | Source inspected; not modified |
| Web sources | Listed with verification level in `references/bibliography.md` |

## Inputs not available
- The previous ~28M recurrent experiment (code, logs, data). Its claimed result cannot be verified and is recorded as a hypothesis only.
- Official Kaggle documentation text (the page returned only metadata).

## Definition of done
Every required file exists, has no unfinished sections, passes `scripts/validation/run_all_checks.py`; the calculator self-test passes; the consistency audit is written; the ZIP is built, re-opened and checksummed.
