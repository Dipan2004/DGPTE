# Changelog

All dates are 2026 (Asia/Calcutta). Format: date · change · reason.

## 2026-12-28 — Rust tokenizer integration (targeted update; nothing removed)

### Added
- `docs/05_data_engineering/RUST_TOKENIZER_EVALUATION.md`: options A (HF engine), B (custom Rust BPE) and C (hybrid) measured on one proxy corpus; vocabulary study 8k/16k/32k; recommendation C.
- `research/benchmarks/tokenizer_bench/`: Rust benchmark crate (`src/main.rs`, `src/custom_bpe.rs`, `Cargo.toml`, `Cargo.lock`), `build_proxy_corpus.py`, `run_benchmarks.sh`, `python_overhead.py`, `vocab_study.py`, `corpus/manifest.json`, and 25 result files in `results/`. The corpus text and trained artifacts are regenerable and git-ignored.
- Decisions D11 (Rust-first architecture C) and D12 (Python boundary); research gaps G-13 (real-data and Kaggle measurements) and G-14 (upstream training API split).
- Tokenizer milestones TK-M0 to TK-M6; tokenizer tests T-01 to T-19; benchmarks B-01 to B-06; the Rust crate layout and interfaces in `MODULE_SPECIFICATIONS.md`.

### Changed
| Item | Before | Now | Why |
|---|---|---|---|
| Tokenizer implementation | HF `tokenizers` (language unspecified); `dgpt/data/train_tokenizer.py`, `prepare_shards.py` | Rust crate `tokenizer/` (`dgpt-tok train`, `dgpt-tok encode --resume`); the Python scripts are removed from the plan | Rust-first requirement; measured speed |
| Engine version | unpinned | `tokenizers` =0.22.2 (train) and =1.0.1 (encode/decode) | 1.0.1 has no trainer [HF-TOKENIZERS-RS] |
| Special-token handling | "never produced from ordinary text" | Explicit collision policy: `encode_special_tokens = true` on every data-path encode | Measured: the default maps literal `<|endoftext|>` to ID 0 |
| Tokenisation cost estimate | 0.5-1M tokens/s assumed | Proxy measurement of ~59M tokens/s on one thread; the old figure kept as the upper bound | `DATA_PREPROCESSING.md` |
| Milestone M4 | Builds tokenizer and shards | Python loader only; consumes TOKENIZER_READY | Tokenizer track split out |
| Decision count | D1-D10 (PHASE_0_STATUS said "eight decisions") | D1-D12 | D11-D12 added; earlier miscount corrected |

### Unchanged
Vocabulary 16,384, special IDs 0-15, pre-tokenisation, no normalisation, all model configurations and parameter counts (calculator self-test re-run: passed).

## 2026-12-25 — Phase 0 repository (this release)

### Added
- Full Phase 0 documentation set (`docs/01` to `docs/10`), reports, templates, schemas and validation scripts.
- `research/calculations/dgpt_calc.py`: config-driven parameter, FLOP, memory and budget calculator; validated against SmolLM2-135M (134,515,008 parameters).
- `configs/experiment_matrix.yaml`: 13 arms (S0, S1, L1, L1b, L2-L9, R32), Tier 1 and Tier 2.

### Changed versus the earlier research report (same day, superseded)
| Item | Earlier | Now | Why |
|---|---|---|---|
| Inkling message queries | "2 per core layer" stated as fact | Unresolved: NeMo docs say 2 per core layer in one class and 4 per layer (Q, K, V, MoE inputs) in another | Re-checked NVIDIA NeMo AutoModel documentation |
| Message read-out sources | 9 per-layer states of the previous pass | A bank of 3 states (pass input + every 4 core layers) | NeMo: the bank holds "residual blocks the previous loop pass wrote" |
| Message gate | One rank-32 controller per core layer | One rank-16 controller per read site (2 sites per core layer) | Matches NeMo's "one layer input" per controller; similar parameter cost |
| Loop L6 parameters | 30,730,112 | 30,736,256 (+1.47% vs Standard) | Follows from the gate change |
| Loop / Standard FLOP ratio | 1.83 | 1.86 for L6 (1.83 for plain loop L1) | Mixing FLOPs now counted |
| Weight decay | 0.1 | 0.01 | SmolLM2-135M official nanotron config |
| WSD decay shape | Linear | 1-sqrt (linear as fallback) | Hägele et al. 2024 |
| Loop micro-batch | 16 | 8 (global batch unchanged) | Recalculated activation memory: ~17.5 GiB at 16, over the T4 budget |
| Loop peak memory estimate | ~11.5 GB | ~9.6 GiB at micro-batch 8 with chunked loss | Explicit per-tensor activation model |
| Study budget | 31-90 GPU-hours | 36-91 h all tiers; 29-72 h Tier 1 | 13 arms, new throughput formula, 100M-token LR sweeps |
| Global batch / warmup | 256 x 1,024 tokens, 300 warmup steps | 128 x 1,024 = 131,072 tokens, 200 warmup steps | At 262k tokens/step, 300 warmup steps used 26% of a 300M pilot; now 8.7% of a pilot and 2.2% of a 1.2B run |
| LR sweep length | 50M tokens | 100M tokens per point | 50M tokens = 381 steps, too close to the warmup length |
| Python-Edu | "Revisit later" | Excluded from v1 | Corpus stores only blob ids; contents must be downloaded from Software Heritage S3 under The Stack v2 terms |
| FineMath licence | "Verify" | ODC-By verified | Dataset card |

### Not done (by design)
- No model implementation, no training, no dataset download.
