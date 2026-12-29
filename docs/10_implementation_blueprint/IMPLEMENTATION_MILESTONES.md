# Implementation Milestones

## Purpose
Ordered milestones after Phase 0 approval, each with a deliverable and an exit check. No milestone starts before the previous one exits.

There are two tracks:
- **Tokenizer track TK-M0 … TK-M6.** These are the M0-M6 of the Rust tokenizer brief, prefixed `TK-` so they do not collide with the model milestones. It runs first and ends at `TOKENIZER_READY`.
- **Model track M1 … M8.** It may run in parallel with TK-M0 to TK-M4, because M1 to M3 use synthetic token IDs. M4 needs `TOKENIZER_READY`.

## Tokenizer track (Rust-first, D11) [Proposal]
**Requirement: every tokenizer milestone is delivered in Rust** (`tokenizer/`, crate `dgpt-tokenizer`). A Python replacement for any step is not an acceptable fallback: a failure stops the track instead.

**Resumable Kaggle preprocessing.** Every long job is resumable:
- it writes outputs to `*.tmp`, hashes them, then renames them;
- it records finished units in `progress.json`;
- it restarts with `--resume`, which skips finished units and rehashes them.

Outputs go to `/kaggle/working/` and are published as a private Kaggle Dataset version after each milestone (`../05_data_engineering/DATA_STORAGE_FORMAT.md`).

### TK-M0: Environment inspection
- **Deliverables:** `env_report.json`, containing:
  - CPU count and model, RAM, disk free;
  - Rust and cargo versions, Python and wheel versions;
  - Kaggle session limits observed;
  - whether `cargo build --release` of the crate works offline from a vendored registry.
- **Acceptance:**
  - the crate builds on Kaggle within 10 minutes;
  - `cargo test` passes;
  - the dataset files planned for the sample are reachable;
  - free disk ≥ 2× the planned shard size.
- **Tests:** `cargo test` (unit tests); `dgpt-tok --version`.
- **Artifacts:** `env_report.json`, `Cargo.lock` hash.
- **Failure handling:** if Rust is missing on Kaggle, install it with rustup into `/kaggle/working`, or build a static `x86_64-unknown-linux-musl` binary locally and attach it as a Kaggle Dataset.
- **Stop condition:** no way to run a Rust binary on Kaggle. Then stop and report; do not switch to Python.

### TK-M1: Rust tokenizer architecture and engine
- **Deliverables:** the crate skeleton of `MODULE_SPECIFICATIONS.md`:
  - `config`, `special_tokens`, `pretokenizer`, `byte_encoder`, `bpe/*`, `decoder`, `serialization`;
  - engines pinned `=0.22.2` (train) and `=1.0.1` (encode/decode);
  - the `dgpt-tok` CLI with `train`, `validate` and `inspect`.
- **Acceptance:**
  - a toy training run (1 MB) is reproducible: SHA-256 identical across 2 runs and across 1 and N threads;
  - 0.22.2-format and canonical 1.0 files give identical IDs;
  - special IDs are 0-15 in the stated order.
- **Tests:** unit tests listed in `TESTING_STRATEGY.md` ("Tokenizer tests", rows T-01 to T-08).
- **Artifacts:** a toy `tokenizer.json` and its manifest (test fixtures, a few kB).
- **Failure handling:** if canonicalisation is not identical, keep the 0.22 file as the frozen artifact and record that in the decision log.
- **Stop condition:** non-deterministic training with fixed inputs.

### TK-M2: BPE vocabulary training
- **Deliverables:**
  - `dgpt-tok sample`, which gives a deterministic ~2 GB sample from the **train** split only, in the 80/15/5 mix;
  - `dgpt-tok train` with vocabulary 16,384;
  - `tokenizer.json`, `vocab.json`, `merges.txt`, `tokenizer_manifest.json` (dataset revisions, file hashes, seed, sample SHA-256, engine versions, thread count).
- **Acceptance:**
  - the sample contains no val/test document (a hash check against the split lists);
  - a retrain gives an identical SHA-256;
  - vocabulary size is exactly 16,384;
  - peak RSS stays below 60% of session RAM.
- **Tests:** T-09 (split leakage), T-10 (determinism on the real sample).
- **Artifacts:** the four files above. They are small enough to commit, with hashes recorded in the decision log.
- **Failure handling:** if RAM or time is exceeded, halve the sample, record it, and re-check bytes per token at TK-M3. The sampler resumes per source file.
- **Stop condition:** any leakage of val/test text into the sample.

### TK-M3: Validation
- **Deliverables:** `validation_report.json`, covering:
  - round trip on 10,000 random held-out documents;
  - the full test suite;
  - bytes per token and words per token per source;
  - the same metrics for the SmolLM2 tokenizer;
  - the 8,192 / 16,384 / 32,768 comparison repeated on real data.
- **Acceptance:**
  - 0 round-trip failures;
  - 0 special IDs from plain text;
  - every ID below 16,384;
  - Rust and Python IDs identical on 1,000 documents.
  - **D1 reopens only if** 32,768 gives more than 10% more bytes per token than 16,384.
- **Tests:** T-01 to T-16.
- **Artifacts:** `validation_report.json`.
- **Failure handling:** a failing case is added as a fixture. Fix the configuration and repeat TK-M2.
- **Stop condition:** any round-trip failure that changes bytes.

### TK-M4: Performance benchmarking
- **Deliverables:** `dgpt-tok bench` results on Kaggle:
  - tokens/s and MB/s for encode and decode;
  - BPE training time;
  - peak RSS;
  - scaling over 1, 2 and all threads;
  - preprocessing time (download + decompress + filter + encode) per GB.
- **Acceptance:** the report exists and explains any deviation of more than 2× from the proxy figures in `../05_data_engineering/RUST_TOKENIZER_EVALUATION.md`. Projected Stage C preprocessing time fits within one 12-hour session, or is split into resumable sessions.
- **Tests:** B-01 to B-06 (`TESTING_STRATEGY.md`).
- **Artifacts:** `bench_report.json`.
- **Failure handling:** if encode is below 20 MB/s, profile before changing engines. A switch to option B needs a new decision record.
- **Stop condition:** none; this milestone only reports.

### TK-M5: Full corpus tokenization and uint16 shards
- **Deliverables:**
  - `dgpt-tok encode --resume` over Stage A, then Stage C, on the pinned dataset files;
  - `train_<source>_<k>.bin`, `val_<source>.bin`, `test_<source>.bin`;
  - `data_manifest.json` (per-shard tokens, documents, SHA-256; tokenizer SHA-256; interleave seed).
- **Acceptance:**
  - token counts match the stage budgets within 1%;
  - every shard hash verifies after reload;
  - a decode spot-check of 100 random windows matches the source text;
  - a session killed mid-run resumes without duplicate or missing documents.
- **Tests:** T-17 (shard format), T-18 (resume), T-19 (document boundaries).
- **Artifacts:** shards and manifest in a private Kaggle Dataset, never in git.
- **Failure handling:** a corrupt or partial shard is deleted and rebuilt from `progress.json`.
- **Stop condition:** a manifest hash mismatch that cannot be rebuilt.

### TK-M6: TOKENIZER_READY
- **Deliverables:** `TOKENIZER_READY.md`, which records:
  - the tokenizer SHA-256, data manifest SHA-256 and Kaggle Dataset version;
  - the validation and benchmark report hashes;
  - the decision log entries updated (D1 and D11 marked validated or amended).
- **Acceptance:** owner sign-off; `WindowLoader` reads the shards with the manifest check on.
- **Stop condition:** any open TK-M3 failure.

## Model track
| # | Milestone | Deliverable | Exit check |
|---|---|---|---|
| M1 | Shared layer + configs | `config.py`, `model/layers.py`, `loss.py` | Attention oracle, causality, loss-chunking tests pass |
| M2 | Standard model | `standard.py`, `kv_cache.py` | Param count == calculator; KV-cache equality; overfit one batch (CPU) |
| M3 | Loop model, all arms | `loop.py`, `attnres.py`, `messages.py` | Param counts for all 13 arms; shared-registration, closed-gate, AttnRes-init, Parcae tests; overfit one batch for L1, L6, L9 |
| M4 | Data pipeline (Python side) | loader, `dgpt/tokenizer.py`, manifest check; consumes TK-M6 shards | Requires `TOKENIZER_READY`; loader order/resume tests; Python/Rust ID consistency test |
| M5 | Trainer + checkpointing | `trainer.py`, `optim.py`, `schedule.py`, `checkpoint.py`, CLIs | Kill-and-resume equality; crash injection; record schema |
| M6 | Evaluation | `lm_eval.py`, `benchmarks.py` | bpb golden test; harness runs on a tiny model and on SmolLM2-135M for calibration |
| M7 | Kaggle smoke test | launcher notebook, overlays | T4 checks, memory per arm, throughput, DDP equivalence, mirror resume; calculator constants updated |
| M8 | Phase 3 start | S0 LR sweep | Gate in `../01_project_foundation/DGPT_ROADMAP.md` |

Phase 6 adds: SFT data and template (`sft/`), chat evaluation, HF wrappers and release packaging.

Estimated GPU use before M8: 1.5-4 GPU-hours (M7 only; M1-M6 and the tokenizer track run on CPU).
