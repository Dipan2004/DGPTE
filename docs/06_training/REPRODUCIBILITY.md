# Reproducibility

## Purpose
Make every run reproducible from its record: same config + commit + data + seed → same data order and, within floating-point nondeterminism, the same curve.

## What identifies a run
| Item | Recorded in |
|---|---|
| Git commit (clean tree required for comparison runs) | `meta.json`, experiment record |
| Resolved config + its SHA-256 | `config.yaml`, record |
| Tokenizer SHA-256 | config, manifest, checkpoint |
| Data manifest SHA-256 (shards, mixture, interleave seed) | record |
| Seed | config, record |
| PyTorch, CUDA, driver versions, GPU type | `meta.json` |

## Seed management
| RNG | Seeded with |
|---|---|
| Python `random`, NumPy, torch CPU | `seed` |
| torch CUDA (per rank) | `seed + 1000 * rank` |
| Data order | Manifest interleave seed (independent of `seed`, so every arm and seed sees the same data order) |
| Repeat seeds | `seed = 1337 + k` for k = 0, 1, 2: changes initialisation only |

Every RNG state is saved per rank in checkpoints and restored on resume.

## Determinism limits
- cuBLAS/SDPA kernels on GPU are not bitwise deterministic across runs; curves match to noise, not bitwise. Deterministic algorithms are enabled only in CPU tests.
- Different micro-batch sizes (Standard 16, Loop 8) change summation order but not the mathematics.

## Reproduction checklist
1. Check out the commit from the record.
2. Attach the dataset version whose manifest hash matches.
3. Run with the recorded config and seed.
4. Compare val bpb at the recorded steps; differences beyond the seed spread indicate an environment change.
