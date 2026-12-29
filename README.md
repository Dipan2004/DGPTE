# DGPT (Dipan GPT) — Phase 0 Research Repository

DGPT studies one question: **can a shared-weight looping Transformer (DGPT Loop) beat a conventional decoder-only Transformer (DGPT Standard) at a comparable parameter count and training budget?** Both start at about 30M parameters and are trained from scratch on 2 x NVIDIA T4 (Kaggle).

This repository is the **Phase 0 deliverable**: research, verified calculations, proposed configurations and an implementation blueprint. **No model has been implemented or trained.** Every architecture number here is a proposal awaiting approval (`reports/PHASE_0_APPROVAL_CHECKLIST.md`).

## Start here

| If you want | Read |
|---|---|
| The whole picture in one document | [reports/DGPT_PHASE0_FINAL_RESEARCH_REPORT.md](reports/DGPT_PHASE0_FINAL_RESEARCH_REPORT.md) |
| What needs your decision | [reports/PHASE_0_APPROVAL_CHECKLIST.md](reports/PHASE_0_APPROVAL_CHECKLIST.md) |
| Every document, grouped | [DOCUMENTATION_INDEX.md](DOCUMENTATION_INDEX.md) |
| Where Phase 0 stands | [PHASE_0_STATUS.md](PHASE_0_STATUS.md) |
| The numbers, reproducibly | [research/calculations/README.md](research/calculations/README.md) |

## Proposed models at a glance

| | DGPT Standard (S0) | DGPT Loop candidate (L6) |
|---|---|---|
| Unique parameters | 30,292,352 | 30,736,256 (+1.47%) |
| Layers stored / applied per token | 16 / 16 | 16 / 32 (4 prelude + 8 core x 3 passes + 4 coda) |
| Training GFLOP per token (ctx 1,024) | 0.219 | 0.409 (1.86x) |
| Estimated peak memory per T4 | 6.5 GiB (micro-batch 16) | 9.6 GiB (micro-batch 8) |

All values come from `research/calculations/dgpt_calc.py` reading `configs/`. Memory and throughput are estimates until measured in Phase 2.

## Tokenizer: Rust-first (proposal D11, D12)
- **Shared tokenizer.** Both models share one byte-level BPE tokenizer: 16,384 tokens, special IDs 0-15, uint16 shards.
- **Rust implementation.** It is built in **Rust** (`tokenizer/`, crate `dgpt-tokenizer`, CLI `dgpt-tok`) around pinned Hugging Face `tokenizers` engines.
- **Benchmark.** The engine choice comes from a benchmark of three options on one proxy corpus. See [docs/05_data_engineering/RUST_TOKENIZER_EVALUATION.md](docs/05_data_engineering/RUST_TOKENIZER_EVALUATION.md); to reproduce it, run `research/benchmarks/tokenizer_bench/run_benchmarks.sh`.
- **Training loop.** No tokenizer is loaded; the loader memory-maps the uint16 shards.
- **Milestones.** Tokenizer milestones TK-M0 to TK-M6 run before the data-pipeline milestone M4.

```bash
# Reproduce the tokenizer benchmark (needs Rust >= 1.85 and Python 3.11+; about 3 minutes on 2 vCPUs)
cd research/benchmarks/tokenizer_bench
python3 build_proxy_corpus.py --shakespeare tinyshakespeare.txt   # builds corpus/ locally; not committed
cargo build --release && bash run_benchmarks.sh
```

## Setup (local, for the calculations and validation only)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python research/calculations/dgpt_calc.py             # parameters, FLOPs, memory, budget
python scripts/validation/run_all_checks.py           # files, links, configs, Mermaid lint, secrets
```

No GPU, dataset or model weights are needed for Phase 0. Training (Phase 2 onward) runs on Kaggle; see [docs/07_infrastructure/VS_CODE_KAGGLE_WORKFLOW.md](docs/07_infrastructure/VS_CODE_KAGGLE_WORKFLOW.md).

## Repository layout

```
docs/                 10 numbered documentation areas (foundation -> implementation blueprint)
research/calculations runnable parameter / FLOP / memory / budget calculator and its outputs
research/benchmarks/tokenizer_bench  Rust tokenizer benchmark (options A/B), proxy corpus builder, results
research/source_notes per-source verification notes
research/comparison_tables  machine-readable comparison tables
configs/              proposed YAML configs and the experiment matrix
schemas/              JSON Schemas for configs and experiment records
templates/            experiment, research-note and decision-record templates
scripts/validation/   documentation and configuration checks
references/           bibliography
reports/              final report, architecture comparison, compute feasibility, approval checklist
```

## Labels used in every document

**[Verified]** checked against a primary source · **[Finding]** from research, with source · **[Proposal]** a DGPT design choice awaiting approval · **[Estimate]** a calculation with stated assumptions · **[Hypothesis]** to be tested by experiment · **[Open]** unresolved.

## Historical material

OpenMythos (a third-party speculative reconstruction) and nanoGPT were audited as references. The earlier ~28M recurrent experiment was not supplied, so it could not be inspected; its reported result is treated as an unverified hypothesis. Nothing historical was modified.
