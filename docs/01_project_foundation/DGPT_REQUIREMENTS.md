# DGPT Requirements

## Purpose
Testable requirements for Phases 1-6. Each has an ID referenced by `docs/10_implementation_blueprint/ACCEPTANCE_CRITERIA.md`.

## Functional requirements

| ID | Requirement | Verified by |
|---|---|---|
| FR-01 | Two model classes, `standard` and `loop`, built from one shared layer definition | Unit test: layer state-dict keys identical |
| FR-02 | Built-model parameter counts equal `dgpt_calc.py` exactly for every arm in `configs/experiment_matrix.yaml` | `tests/test_param_counts.py` |
| FR-03 | Strict causality: logits at position t do not depend on tokens > t, for every arm, in training and cached inference | Perturbation test |
| FR-04 | Shared core weights stored and registered once | `len({id(p)})` and optimizer-group assertions |
| FR-05 | Training from a YAML config; resume with `--resume auto` or a run directory | Kill-and-resume test |
| FR-06 | Checkpoints are atomic, hashed and verified before becoming `LATEST` | Crash-injection test |
| FR-07 | Resume restores model, optimizer, scheduler, GradScaler, step, tokens seen, data position and every RNG | Bitwise data-order test + loss match |
| FR-08 | Evaluation on a frozen validation set reports loss and bits per byte | Golden-value test on a tiny model |
| FR-09 | Chat SFT with assistant-only loss and ChatML special tokens | Mask unit test |
| FR-10 | KV-cached generation matches uncached generation (greedy) for both models | Equality test |
| FR-11 | Every run writes an experiment record valid against `schemas/experiment_record.schema.json` | Schema validation |

## Non-functional requirements

| ID | Requirement | Target |
|---|---|---|
| NFR-01 | Runs on 2 x T4, fp16 autocast + GradScaler, no bf16 or FlashAttention-2 dependency | Smoke test on Kaggle |
| NFR-02 | Peak memory per GPU within 15 GiB at the configured micro-batch | Measured `torch.cuda.max_memory_allocated` |
| NFR-03 | Work lost on an unannounced session end ≤ one checkpoint interval (target ≤ 10 minutes) | Checkpoint cadence |
| NFR-04 | Reproducibility: same config + seed + commit reproduces data order exactly and loss to fp16 tolerance | Re-run test |
| NFR-05 | No credentials, datasets or weights in the repository | `check_secrets.py`, `.gitignore` |
| NFR-06 | Code readable top to bottom: one model file per architecture, nanoGPT-style | Review |
| NFR-07 | Every number in documents traceable to the calculator or a measured run | Consistency audit |

## Research requirements

| ID | Requirement |
|---|---|
| RR-01 | Same tokenizer, data, data order, validation set and evaluation code for every arm |
| RR-02 | Decision rules fixed before the first comparison run (`docs/08_evaluation/STATISTICAL_RELIABILITY.md`) |
| RR-03 | Compute differences reported alongside every quality comparison |
| RR-04 | At least two seeds for any arm used in a final claim |
| RR-05 | Failed and diverged runs recorded |
| RR-06 | Proposals never presented as verified reproductions of other models |

## Out of scope for the 30M study
MoE, MLA, ACT, depth-wise LoRA, sliding-window attention, multi-token prediction, variable pass counts, vision. Rationale: `docs/04_loop_architecture/DGPT_LOOP_ABLATIONS.md` (deferred list).
