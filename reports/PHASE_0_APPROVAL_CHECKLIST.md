# Phase 0 Approval Checklist

**Phase 0 status: COMPLETE WITH UNRESOLVED ITEMS.** Approve, amend or reject each decision. Phase 1 starts only after every row in section A has a decision.

## A. Decisions requiring approval

| ID | Decision | Recommendation | Alternative | Approve? |
|---|---|---|---|---|
| D1 | Tokenizer | Custom byte-level BPE, 16,384 tokens | SmolLM2 tokenizer (49,152): leaves ~11M parameters for layers | [ ] approve [ ] amend |
| D2 | Loop candidate and Tier 1 matrix | L6 (4/8x3/4, restart, 2-site gated messages, Block AttnRes, pass embedding); Tier 1 = S0, L1, L3, L5, L6, L7 | Carry-based main design (L7) | [ ] approve [ ] amend |
| D3 | Context length | 1,024 | 2,048 (+17% training FLOPs for S0) | [ ] approve [ ] amend |
| D4 | Postponed features | MoE, MLA, ACT, depth-LoRA, sliding window, attention output gate, MTP, variable passes | Add one as an extra arm | [ ] approve [ ] amend |
| D5 | Data mixture | FineWeb-Edu-dedup 80%, Cosmopedia v2 15%, FineMath-4+ 5%, no code | Add Python code 5-10% | [ ] approve [ ] amend |
| D6 | Token budgets | Debug 20M, sweep 3 x 100M, pilot 300M, meaningful 1.2B x 2 seeds, equal-compute S0 2.24B, extended 6B only if justified | Larger pilots, fewer arms | [ ] approve [ ] amend |
| D7 | Checkpoint mirror | Private Hugging Face Hub repo (HF token in Kaggle Secrets) | Kaggle Dataset versions | [ ] approve [ ] amend |
| D8 | DPO | Deferred until SFT passes its gate | DPO right after SFT | [ ] approve [ ] amend |
| D9 | Weight decay | 0.01 (SmolLM2-135M official) | 0.1 (nanoGPT) | [ ] approve [ ] amend |
| D10 | Parameter-matching policy | Within +1.5% counts as matched; Loop must beat S0 by 2σ + 0.006-nat allowance | Exact match via gate rank 4 (+0.49%) | [ ] approve [ ] amend |
| D11 | Rust-first tokenizer architecture | C: Rust crate `dgpt-tokenizer` around pinned HF `tokenizers` engines (0.22.2 trains, 1.0.1 encodes at 209-217 MB/s on proxy); DGPT code for sampling, collision policy, validation, uint16 shards | B: custom Rust BPE (trains 1.9× faster, encodes ~9× slower, all code ours) | [ ] approve [ ] amend |
| D12 | Python boundary for the tokenizer | No tokenizer in training (memmap shards); bulk jobs via `dgpt-tok` CLI; official Python wheel on the same `tokenizer.json` for eval/SFT/generation; own PyO3 extension deferred | Own PyO3/maturin module now | [ ] approve [ ] amend |

## B. Items the owner should know (no decision needed now)
- [ ] Inkling message internals are unpublished; DGPT Loop's messages are a proposal (G-01..G-04).
- [ ] The earlier ~28M recurrent result is unverified and will be re-tested, not reused (G-12).
- [ ] Kaggle limits and real throughput are assumptions until the first Phase 2 session (G-06, G-08).
- [ ] The Rust tokenizer benchmark used a 47.9 MB proxy corpus on 2 vCPUs (Hugging Face Hub was unreachable); absolute speeds and bytes/token are re-measured on Kaggle at TK-M3/TK-M4 (G-13).
- [ ] Upstream `tokenizers` 1.0.1 cannot train; D11 pins 0.22.2 for training (G-14).
- [ ] Estimated study cost: 29-72 GPU-hours (Tier 1), 36-91 (all tiers).

## C. Phase 0 completion checks
| Check | Result |
|---|---|
| Every required file exists, no placeholders | See `scripts/validation/run_all_checks.py` output in `reports/CONSISTENCY_AUDIT_REPORT.md` |
| Calculator self-test (SmolLM2-135M reproduced; S0, L6 counts) | Passed |
| All 15 configurations valid and within memory budget | Passed |
| Mermaid diagrams parse | Passed (real parser) |
| Internal links resolve | Passed |
| No credentials or large files | Passed |
| Cross-document consistency audit | Done; remaining uncertainties listed |
| Rust tokenizer benchmark reproducible (`research/benchmarks/tokenizer_bench/run_benchmarks.sh`) | Passed on proxy corpus (25 result files; determinism, round trip, Python/Rust ID equality) |

## D. Sign-off
| Role | Name | Date | Decision |
|---|---|---|---|
| Project owner | | | Approve Phase 0 / request changes |
