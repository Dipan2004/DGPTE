# Data Storage Format

## Purpose
Specify on-disk format, sample indexing and storage locations so data position is resumable and identical for every arm.

## Format [Proposal]
| Item | Specification |
|---|---|
| Token dtype | uint16 little-endian (vocab 16,384 < 65,536) |
| Shard size | ≤ 2^28 tokens (512 MiB) per file |
| Files | `train_<source>_<k>.bin`, `val_<source>.bin`, `test_<source>.bin`, `tokenizer.json`, `data_manifest.json` |
| Manifest | JSON: tokenizer SHA-256, sources, per-shard token count and SHA-256, mixture shares, interleave schedule seed, filter statistics |
| Reading | `np.memmap` (read-only), as nanoGPT does [NANOGPT] |

## Sample indexing
- A training **window** is 1,025 consecutive tokens of one source stream: inputs = first 1,024, targets = last 1,024 (shifted by one).
- Windows do not overlap except for that one token; window k of a source covers tokens [1024·k, 1024·k + 1025).
- The global order of windows (interleaving sources at 80/15/5 and shuffling within blocks) is a deterministic permutation from the manifest seed.
- **Data position = one integer `consumed_windows`.** Resume restarts exactly at the next window. Under DDP, rank r takes windows r, r+2, r+4, … of each global step's slice.
- Unlike nanoGPT's random offsets, every window is seen exactly once per pass over the data.

## Storage needs [Estimate]
| Stage | Tokens | Size |
|---|---|---|
| A | 0.37B (incl. val + test) | 0.69 GiB |
| B | 1.32B | 2.46 GiB |
| C | 2.32B | 4.32 GiB |

## Locations
| Where | What |
|---|---|
| Private Kaggle Dataset (e.g. `dgpt-shards-v1`) | Shards, manifest, tokenizer; mounted read-only in training sessions |
| Private Hugging Face Hub dataset repo (optional mirror) | Same files, versioned |
| Git repository | Only `data_manifest.json` schema and scripts; never shards |

Paths are passed to the trainer by config (`data.root`); no machine-specific paths in code.
