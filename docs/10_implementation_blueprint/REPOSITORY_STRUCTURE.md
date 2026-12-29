# Repository Structure (Phase 1 onward)

## Purpose
Where implementation code will live, extending this Phase 0 repository without moving its documents.

Top-level separation [Proposal, D11]:
- `tokenizer/`: **Rust**, tokenizer and shard writer;
- `dgpt/`: Python/PyTorch package, models, training and evaluation;
- `data/`: local data workspace, git-ignored;
- `configs/`;
- `tests/`;
- `scripts/`;
- `experiments/`: run outputs, git-ignored;
- `checkpoints/`: git-ignored.

```
DGPT/                               (this repository, continued)
├── docs/ research/ configs/ schemas/ templates/ references/ reports/   Phase 0, kept
├── tokenizer/                      Rust crate dgpt-tokenizer (binary dgpt-tok); see MODULE_SPECIFICATIONS.md
│   ├── Cargo.toml  Cargo.lock      engines pinned =0.22.2 (train) and =1.0.1 (encode/decode); lock committed
│   ├── src/                        lib.rs main.rs config.rs corpus.rs normalization.rs pretokenizer.rs
│   │                               byte_encoder.rs bpe/{mod,trainer,encoder,vocabulary,merges}.rs decoder.rs
│   │                               special_tokens.rs batch.rs shard.rs manifest.rs serialization.rs benchmarks/
│   ├── tests/                      Rust integration tests + small fixtures (< 1 MB)
│   ├── benches/                    criterion benchmarks
│   └── target/                     build output (git-ignored)
├── dgpt/                           Python package (Phase 1-2)
│   ├── __init__.py
│   ├── config.py                   ModelConfig, TrainConfig, load_config()
│   ├── tokenizer.py                thin wrapper over the official tokenizers wheel (hash check, collision policy)
│   ├── model/
│   │   ├── layers.py               RMSNorm, Rotary, GQAttention, SwiGLU, DecoderLayer
│   │   ├── attnres.py              BlockAttnRes mixing
│   │   ├── messages.py             MessageReader, LowRankGate, VectorGate
│   │   ├── loss.py                 chunked softcap cross-entropy
│   │   ├── kv_cache.py             KVCache
│   │   ├── standard.py             DGPTStandard
│   │   └── loop.py                 DGPTLoop
│   ├── data/
│   │   ├── decontaminate.py
│   │   └── loader.py               np.memmap over uint16 shards written by dgpt-tok
│   ├── train/
│   │   ├── trainer.py
│   │   ├── optim.py
│   │   ├── schedule.py
│   │   └── checkpoint.py
│   ├── eval/
│   │   ├── lm_eval.py
│   │   ├── benchmarks.py
│   │   └── chat_eval.py
│   ├── sft/
│   │   ├── template.py
│   │   └── data.py
│   └── infer/
│       └── generate.py
├── train.py  evaluate.py  generate.py   CLIs (thin wrappers)
├── data/                           local workspace: raw/, sample/, tok/, shards/ (git-ignored except README)
├── scripts/                        validation (Phase 0), kaggle_tokenize.sh (calls dgpt-tok with --resume)
├── kaggle/
│   ├── launcher.ipynb              clone at commit, install, run (no model code)
│   └── kernel-metadata.json        optional, for the Kaggle CLI
├── configs/overlays/
│   ├── local.yaml                  paths for local CPU tests
│   └── kaggle.yaml                 /kaggle/input/..., /kaggle/working/...
├── configs/tokenizer.toml          TokenizerConfig for dgpt-tok (vocab 16,384, seed, sample quotas)
├── tests/                          pytest suite (CPU), including Python/Rust ID consistency
├── experiments/                    run outputs (git-ignored)
├── experiments_index/              pre-registrations, run records (small JSON/MD only)
├── checkpoints/                    model weights (git-ignored; mirrored per D7)
└── requirements-train.txt          pinned (includes tokenizers==1.0.1)
```

`dgpt/data/train_tokenizer.py` and `prepare_shards.py` from the original plan are **removed**: their work is done by `dgpt-tok train` and `dgpt-tok encode` (D11). The Phase 0 proof of concept in `research/benchmarks/tokenizer_bench/` stays as research evidence; it is not the production crate.

The brief names the Python package `src/`. This repository keeps the importable package name `dgpt/`, already used throughout the Phase 0 documents, for the same role.

## Rules
- Large artifacts are git-ignored: `experiments/`, `checkpoints/`, `data/` (except its README), shards, weights, `tokenizer/target/`.
- The frozen `tokenizer.json`, `vocab.json`, `merges.txt` and `tokenizer_manifest.json` (a few MB) are committed after TK-M2, together with their hashes.
- Phase 0 documents are updated, not replaced, when decisions change; the decision log records why.
- `research/calculations/dgpt_calc.py` stays the single source for planned counts; `tests/test_param_counts.py` imports it and compares against built models.
- CI runs `cargo test --release` in `tokenizer/` and `pytest -q`.
