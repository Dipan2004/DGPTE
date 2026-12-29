# Phase 0 Status

**Status: COMPLETE WITH UNRESOLVED ITEMS.** Research, calculations, proposed configurations, experiment design and the implementation blueprint are done. Phase 0 cannot be marked COMPLETE because twelve decisions (D1-D12) need the project owner's approval and five research facts could not be verified from primary sources. None of the unresolved items blocks writing Phase 1/2 code once the decisions are approved; two of them (Kaggle quota, SDPA backend on T4) must be measured in the Phase 2 smoke test.

## Done

| Area | State |
|---|---|
| Source audits (nanoGPT, SmolLM2, SmolVLM, Inkling 2 Mini, OpenMythos, AttnRes, Parcae, Huginn, UT, MobileLLM, RRT, WSD) | Done; verification level per source in `references/bibliography.md` |
| Parameter counts (both models, 13 experiment arms) | Done; calculator validated on SmolLM2-135M |
| FLOPs, memory, throughput and study budget | Done as estimates with explicit assumptions |
| Configurations and schema | Proposed; validated by `scripts/validation/validate_configs.py` |
| Experiment matrix and decision rules | Done (`docs/08_evaluation/ABLATION_STUDY_PLAN.md`) |
| Data, tokenizer, licence audit | Done; FineWeb-Edu, Cosmopedia v2, FineMath (ODC-By); Python-Edu excluded |
| Training, checkpoint and recovery design | Done |
| Post-training (SFT; DPO deferred) | Done |
| Implementation blueprint, tests and acceptance criteria | Done |
| Cross-document consistency audit | Done (`reports/CONSISTENCY_AUDIT_REPORT.md`) |

## Decisions awaiting approval (details: `reports/PHASE_0_APPROVAL_CHECKLIST.md`)

D1 tokenizer (16,384 custom BPE) · D2 Loop candidate L6 and the Tier 1 matrix · D3 context 1,024 · D4 postponed features · D5 data mix · D6 token budgets · D7 checkpoint mirror target · D8 DPO deferred · D9 weight decay 0.01 · D10 parameter-matching policy (≤1.5% with a stated loss allowance) · D11 Rust-first tokenizer, architecture C (2026-12-28) · D12 tokenizer Python boundary (2026-12-28).

## Unresolved research items (details: `docs/02_research/RESEARCH_GAPS_AND_UNVERIFIED_CLAIMS.md`)

1. Inkling 2 Mini message read-out formula, query usage (2 vs 4 per layer), gate initial values and injection point.
2. Exact Kaggle quota and session limits for the account (official docs page did not render).
3. Which SDPA backend PyTorch selects on T4 for fp16 GQA with `is_causal` (affects memory).
4. Parcae table values were read through a summarising tool, not from the PDF.
5. Real throughput (MFU) on T4 for d=384 matrices.

## Not started (by design)

Model code, training, dataset download, Phase 1.
