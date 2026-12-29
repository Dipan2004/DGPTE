# Train / Validation / Test Split

## Purpose
Define the held-out sets every comparison uses, and how they are protected.

## Splits [Proposal]
| Split | Size | Mixture | Use |
|---|---|---|---|
| Validation | 10M tokens (8M web, 1.5M Cosmopedia, 0.5M FineMath) | 80/15/5 | Every eval during training; model and LR selection |
| Test | 10M tokens, same mixture | 80/15/5 | Touched **once**, for the final Standard vs Loop numbers |
| Train | Everything else drawn | 80/15/5 | Training only |

## Rules
1. Split at document level by a hash of a stable document id; a document is never split across sets.
2. Validation and test are carved out **before** tokenizer training; the tokenizer never sees them.
3. Exact dedup runs before splitting (no duplicate crosses sets).
4. A fixed 2M-token subset of validation (same mixture) is used for frequent evals (every 250 steps); the full 10M at each checkpoint.
5. Windows for evaluation are fixed, non-overlapping 1,024-token windows; the same windows for every arm and every eval.
6. The test set's SHA-256 is recorded; any code path that reads it logs the access.

## Why 10M tokens
At ~1.5 nats per token, the standard error of mean loss over 10M correlated tokens is small relative to the expected Standard-vs-Loop differences (~0.01 nats); 2M is enough for trend tracking. The exact precision is estimated from data in Phase 3 (bootstrap over documents).
