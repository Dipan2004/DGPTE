# DGPT Implementation Progress

Main notebook: `DGPT1.ipynb` (Colab T4 via VS Code). Status values: DONE (executed and verified), PARTIAL, TODO, BLOCKED.

## Milestone log

### M0 — Repository audit and knowledge graph — DONE (2026-12-29)
- Git initialised; Phase 0 baseline committed unchanged (`21ac489`).
- Graphify (Python 3.11 install) indexed 103 docs + 5 code files → 395 nodes, 627 edges, 16 communities (`graphify-out/`).

### M1 — Rust tokenizer (`tokenizer/`, crate `dgpt-tokenizer`, CLI `dgpt-tok`) — DONE locally (Windows, rustc 1.101.0) (`9b4b4c9`)
- `cargo check --all-targets`: pass, 0 warnings after fix. `cargo build --release`: pass.
- `cargo test --release`: **7/7 integration tests pass** (specials ids 0-15; Unicode/multilingual/empty/200 kB/digit round trip and id bounds; literal special strings are text; deterministic training; batch == single; prepare filter/dedup/disjoint splits + train-only sampler; uint16 shards with EOS, hashes and resume).
- Not yet verified on Colab Linux (DGPT1.ipynb stages 4-5 do this).

### M2 — Real-data pipeline (small subset) — DONE locally (`9b4b4c9`)
Real documents downloaded with `python -m dgpt.data fetch artifacts/local/raw 20e6` (pinned revisions, ODC-By):

| Source | Revision | Docs | Bytes |
|---|---|---|---|
| fineweb-edu-dedup (smollm-corpus) | 3ba9d605 | 3,584 | 16.6 MB |
| cosmopedia-v2 (smollm-corpus) | 3ba9d605 | 1,024 | 3.9 MB |
| finemath-4plus | e92b25a6 | 256 | 1.3 MB |

- `dgpt-tok prepare` (min 200 chars, exact dedup, 5%/5% val/test by doc-id hash): 2 short docs removed, 0 duplicates.
- `dgpt-tok train` 16,384 vocab on the train split only: 5.0 s, 12 threads; retrain → identical SHA-256 `834ae7ab…`.
- Held-out validation (val split): 0 round-trip failures, 0 out-of-range ids; bytes/token web 4.19, Cosmopedia 4.76, FineMath 2.56.
- Shards: train 4.72M tokens, val 228k, test 266k; rerun is a no-op (resume verified); Python `tokenizers` wheel ids equal the Rust shard.
- Encode benchmark (in-sample train docs, 12 threads): 125.9 MB/s, 30.2 Mtok/s; decode 105 MB/s single-thread.
- `tests/test_data.py` (WindowLoader): 3/3 pass.
- Results: `results/local_pipeline/`.

### M3 — Models (Standard S0, Loop L6 + arms) — TODO
### M4 — Trainer, checkpoint/resume — TODO
### M5 — Notebook stages in DGPT1.ipynb — PARTIAL: 20 cells appended (Stages 0-8; 0-4 implemented, 5-8 print PENDING). Not yet executed on Colab.
### M6 — GPU smoke test and pilots on T4 — BLOCKED until code is on GitHub (Colab cannot see local files)

## Blockers
- GitHub remote URL not yet provided; the notebook clones the repository from GitHub.
