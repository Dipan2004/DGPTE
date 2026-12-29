# Data Preprocessing

## Purpose
The pipeline from Hugging Face datasets to verified uint16 shards, designed to run in Kaggle CPU sessions so it does not consume GPU quota.

## Pipeline

```mermaid
flowchart LR
  A[HF datasets streaming per source] --> B[Seeded row-group shuffle]
  B --> C[Clean: UTF-8 check, length filter]
  C --> D[Exact dedup: SHA-256 of normalised text]
  D --> E[Decontaminate: 13-gram vs eval sets]
  E --> F[Split by doc-hash: train / val / test]
  F --> G[Tokenize with frozen tokenizer]
  G --> H[Append EOS id 0 per document]
  H --> I[Pack to uint16 source shards]
  I --> J[Interleave schedule + manifest with SHA-256]
  J --> K[Upload as private Kaggle Dataset / Hub dataset]
```

## Steps
| Step | Detail |
|---|---|
| Download | `datasets.load_dataset(..., streaming=True)` per source; no full download |
| Shuffle | Seeded shuffle over row groups / shards (not just the first rows) |
| Clean | Drop documents that fail UTF-8 decoding or have < 200 characters |
| Dedup | Exact duplicates across sources by SHA-256 of whitespace-normalised, lowercased text (`DATA_DEDUPLICATION.md`) |
| Decontaminate | Drop documents sharing any 13-gram with HellaSwag, ARC, PIQA, LAMBADA, BLiMP or the smol-smoltalk test split |
| Split | Document-level by hash of a stable id: val and test take 10M tokens each before any training text is used |
| Tokenize | Frozen tokenizer (SHA-256 recorded); batched, multi-process |
| Pack | Concatenate documents with EOS; one continuous uint16 stream per source per split |
| Manifest | Per shard: source, split, token count, document count, SHA-256; global: tokenizer hash, mixture, interleave seed |

## Cost [Estimate]
Tokenisation throughput on Kaggle CPUs is not measured yet (G-13).
- **Earlier assumption:** 0.5-1M tokens/s with a batched Rust tokenizer, giving Stage A (0.37B) in ~6-12 minutes and Stage C (2.3B) in ~40-80 minutes.
- **Proxy measurement (2026-12-28):** the chosen Rust engine (`tokenizers` 1.0.1, D11) encoded 209 MB/s on one thread, about 59M tokens/s on a 2-vCPU machine (`RUST_TOKENIZER_EVALUATION.md`). At that speed, encoding Stage C (~8 GB of text) takes about a minute.
- **The real bottleneck:** downloading, Parquet decoding, filtering and deduplication, all unmeasured (TK-M4, B-06).
- **Planning figure:** the earlier 40-80 minutes stays as the upper bound for Stage C, plus download time.

Each stage runs once, resumable per shard (`dgpt-tok encode --resume`); its outputs are reused by every arm.

## Outputs
`data_manifest.json`, `tokenizer.json`, `train_<source>_<k>.bin`, `val_<source>.bin`, `test_<source>.bin`. Nothing is committed to git.
