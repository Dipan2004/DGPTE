# Cross-Document Consistency Audit

**Date:** 2026-12-25 · **Method:** automated checks (`scripts/validation/run_all_checks.py`) plus a manual read of every number against `research/calculations/outputs/calc_report.txt` and the YAML configs.

## 1. Automated checks
| Check | Result |
|---|---|
| Required files (all sections of the Phase 0 brief) | All present |
| Empty / placeholder / stub documents | None |
| Internal relative links | All resolve |
| Mermaid diagrams | All parse with mermaid 11 (Node + jsdom) |
| Configs: schema, structural rules, memory budget (15 configurations incl. all arms) | All valid |
| Calculator self-test (SmolLM2-135M, S0, L6, per-layer totals, micro-batch fit, batch split) | Passed |
| Stale values from superseded drafts (`30,730,112`, `262,144`, `global batch 256`, `weight_decay: 0.1`, `~11.5 GB`) | Absent outside this report and the changelog |
| Credentials, files > 5 MiB | None |
| Wording claiming training or implementation happened | None |

## 2. Issues found and corrections made

| # | Issue | Where | Correction |
|---|---|---|---|
| 1 | Loop micro-batch 16 estimated at ~11.5 GB in the earlier report; recalculated at ≈ 17.5 GiB (does not fit) | Earlier report | Micro-batch 8 for Loop arms; config + calculator assertion |
| 2 | Weight decay 0.1 claimed to follow SmolLM2; official 135M config uses 0.01 | Earlier report, nanoGPT audit | D9 = 0.01; configs and docs updated |
| 3 | 262k-token batch with 300 warmup steps put 26% of a pilot in warmup | First draft of this repository | 131,072-token batch, 200 warmup steps, 100M-token LR sweeps; all documents updated |
| 4 | "2 learned queries per core layer" stated as fact | Earlier RESEARCH_REFERENCES | Conflict recorded (2 vs 4); L9 added |
| 5 | Message read-out over 9 per-layer states; rank-32 controller per layer | Earlier report | 3-state bank and per-site rank-16 controllers (closer to NeMo docs); L6 = 30,736,256 |
| 6 | Embedding share for a 49,152 vocabulary written as 41.7% | Decision log draft | 44% (calculator) |
| 7 | Parcae relative gain at 140M written as 10% | Parcae research draft | 11% (19.06 vs 21.48) |
| 8 | QK-norm logit bound written as ≤ 1 | Standard attention draft | ≤ 8 (|q|·|k|/sqrt(64) with unit-RMS vectors of norm 8) |
| 9 | SFT time for S0 written as 0.3-0.7 h | SFT draft | 0.3-0.8 h (calculator band) |
| 10 | Message FLOP overhead stated as +1.9% (L6 vs L2, which also includes AttnRes) | Cross-pass draft | +1.3% (L3 vs L2) |
| 11 | Loop init wording implied identical init across all arms | Stability draft | Clarified: one scale within each architecture (2·32 Loop, 2·16 Standard) |
| 12 | Mermaid labels with slashes/colons unquoted | Workflow doc draft | Quoted; parser passes |
| 13 | `.gitignore` pattern `*token*` would have ignored tokenizer files and docs | First draft | Replaced with specific secret patterns |
| 14 | nanoGPT audit still cited the superseded L6 count 30,730,112 | `NANOGPT_TECHNICAL_AUDIT.md` §10 | Updated to 30,736,256 (caught by the stale-value check) |
| 15 | Two documents contained phrases matched by the placeholder check | Workflow and scope docs | Reworded |

## 3. Cross-checks performed (all consistent after corrections)
- Model names: "DGPT Standard" and "DGPT Loop" everywhere; arm ids S0, S1, L1, L1b, L2-L9, R32 match `configs/experiment_matrix.yaml`.
- Parameter counts in docs 01, 03, 04, 08, reports and README equal the calculator (30,292,352; 30,736,256; arm table).
- FLOPs (0.2194 / 0.4089 / ratio 1.86; 1.83 for plain loops) use one convention everywhere.
- Memory figures in docs 06, 07 and reports equal the calculator (6.45 / 9.55 / 17.46 GiB).
- Budget figures (28.7-71.7 / 36.2-90.5 GPU-hours) identical in roadmap, compute budget, token-budget doc, feasibility report and final report.
- Training recommendations are T4-compatible (fp16 + GradScaler, SDPA, no bf16/FA2).
- Dataset recommendations agree with the licence audit (Python-Edu excluded in both).
- Experiment matrix agrees between the Loop ablations doc, the evaluation plan, the configs and the CSV.
- Implementation blueprint covers every arm (pass_state modes, 2/4 sites, vector gate, Parcae parameters).
- Diagrams agree with configs (4/8/4, 3 passes, 16,384 x 384 embedding).

## 4. Remaining uncertainties
G-01..G-12 in `docs/02_research/RESEARCH_GAPS_AND_UNVERIFIED_CLAIMS.md`; the most consequential are Inkling's message internals, Kaggle limits, the SDPA backend on T4 and real throughput.

## 5. Documents that depend on unresolved decisions
| Decision | Documents to update if changed |
|---|---|
| D1 tokenizer | TOKENIZER_DESIGN, DGPT_STANDARD_ARCHITECTURE, both parameter budgets, configs, calculator outputs, reports |
| D2 Loop candidate | All of `docs/04_loop_architecture/`, evaluation plan, configs, reports |
| D3 context | Standard/Loop configs, memory and FLOP docs, data storage format |
| D5 data mix | Dataset selection, licence audit, mixture strategy, preprocessing |
| D6 budgets | Token budget, compute budget, roadmap, feasibility report |
| D9 weight decay | Optimizer doc, hyperparameters, configs |
| D10 matching policy | Parameter-matched comparison, statistical reliability, Loop ablations |
