# Dataset Selection

## Purpose
Choose pretraining datasets for a 30M model trained from scratch on Kaggle, with each claim traced to the dataset card.

## Research basis
[FINEWEB-EDU], [SMOLLM-CORPUS], [SMOLLM-BLOG], [FINEMATH], [SMOLLM2].

## Candidates

| Dataset | Size | Language | Construction | Licence | Kaggle feasibility | Verdict |
|---|---|---|---|---|---|---|
| FineWeb-Edu (score ≥ 3) | ~1.3T tokens; samples of 10B / 100B / 350B GPT-2 tokens | English | FineWeb filtered by an educational-quality regressor (Snowflake-arctic-embed-m fine-tuned on ~500k Llama-3-70B annotations); threshold 3 removed 92% of FineWeb [FINEWEB-EDU] | ODC-By 1.0 + CommonCrawl ToU | Parquet via `datasets` streaming; no credentials | **Use** (via the deduplicated copy below) |
| SmolLM-Corpus `fineweb-edu-dedup` | ~220B tokens, 190M rows [SMOLLM-CORPUS], [SMOLLM-BLOG] | English | FineWeb-Edu deduplicated by Hugging Face | ODC-By | Streaming | **Use (80%)** |
| SmolLM-Corpus `cosmopedia-v2` | ~28B tokens, 39.1M rows | English | Synthetic textbooks, stories and articles | ODC-By | Streaming | **Use (15%)** |
| FineMath `finemath-4plus` | ~9.6B tokens, 6.7M docs (3+: ~34B) | English | Re-extracted CommonCrawl math pages, classifier trained on Llama-3.1-70B annotations, deduplicated, 13-gram decontaminated against GSM8k, MATH, MMLU, ARC [FINEMATH] | ODC-By 1.0 + CommonCrawl ToU | Streaming | **Use (5%)** |
| SmolLM-Corpus `python-edu` | ~4B tokens, 7.68M rows | Python (English comments) | Filtered Stack Python, score ≥ 4 | Refers to The Stack v2 terms | **Only metadata (blob ids)**; contents must be downloaded from Software Heritage's S3 bucket [SMOLLM-CORPUS] | **Exclude in v1** |
| DCLM, TinyStories, others | — | — | Not examined in Phase 0 | — | — | Not considered (no verification done) |

## Why this selection
- **Quality per token** matters most when the token budget is ~1B: FineWeb-Edu was built for exactly this and is the core of SmolLM2's pretraining [SMOLLM2].
- **Cosmopedia v2** adds clean, explanatory synthetic text that small models learn grammar and structure from quickly.
- **FineMath-4+** adds mathematical text and is already decontaminated against common math and reasoning benchmarks.
- **No code in v1:** Python-Edu needs a separate S3 download per blob under The Stack v2 terms, and a 30M model with 1,024 context gains little from code. Revisit at 100M+.
- **All English:** matches the evaluation suite; multilingual data would dilute a 30M model.

## Required token volumes [Estimate]
| Stage | Tokens to prepare | uint16 size |
|---|---|---|
| A: debug + LR sweeps + pilots | 0.35B (+10M val, +10M test) | 0.65 GiB |
| B: meaningful runs | 1.3B cumulative | 2.42 GiB |
| C: equal-compute Standard (only if Experiment B approved) | 2.3B cumulative | ~4.3 GiB |

Source volumes needed are far below dataset sizes (e.g. 80% of 2.3B = 1.84B tokens of a 220B corpus), so the first shards of each source suffice. To avoid order effects, documents are drawn by a seeded shuffle of row groups, not the first rows.

## Risks
- Synthetic data (Cosmopedia) can make validation loss on synthetic text look better than real-web loss: report per-source bpb.
- CommonCrawl-derived data may contain personal information; upstream filtering is relied on; no further PII scrubbing in v1.

## Open questions
Exact tokens per byte for our tokenizer on each source (G-09).
