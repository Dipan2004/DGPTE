# Data Deduplication

## Purpose
State what deduplication is inherited from upstream and what DGPT adds.

## Inherited [Finding]
| Source | Upstream deduplication |
|---|---|
| fineweb-edu-dedup | Deduplicated copy of FineWeb-Edu prepared for SmolLM [SMOLLM-CORPUS] (method not re-read in Phase 0) |
| FineMath | Deduplicated during construction [FINEMATH] |
| Cosmopedia v2 | Synthetic generation; duplicates not documented |

## Added by DGPT [Proposal]
1. **Exact cross-source dedup:** SHA-256 of each document after whitespace normalisation and lowercasing; keep the first occurrence by source priority (FineMath > fineweb-edu-dedup > Cosmopedia).
2. **Split-boundary guarantee:** dedup runs before the train/val/test split, so no exact duplicate crosses splits.
3. **Benchmark decontamination:** 13-gram overlap filter (FineMath already applies it for GSM8k, MATH, MMLU, ARC).

## Not done in v1
Near-duplicate (MinHash) dedup across sources. At ≤ 2.3B tokens drawn from a 250B-token pool, the chance of near-duplicates mattering is small; cost on Kaggle CPU is not justified. Revisit if validation loss is suspiciously low on one source.

## Reporting
The manifest records documents removed per step and per source.
