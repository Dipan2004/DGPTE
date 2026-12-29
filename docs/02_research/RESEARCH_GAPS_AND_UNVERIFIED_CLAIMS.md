# Research Gaps and Unverified Claims

## Purpose
One place for everything DGPT does not know, cannot verify, or found wrong. Every other document links here instead of silently assuming.

## A. Open research gaps

| ID | Gap | Why it matters | Current DGPT handling | How to close |
|---|---|---|---|---|
| G-01 | Inkling message query count: 2 per core layer (`MessageQueries`) vs 4 per layer for Q, K, V, MoE inputs (`forward` docstring) | Determines injection sites | Proposal: 2 sites (L6); 4 sites tested in L9 | Read NeMo AutoModel `inkling2` source code (not API docs) |
| G-02 | Inkling message read-out formula and bank composition | Read-out design | Proposal: depth softmax with RMS-normalised keys and values over a 3-state bank | Same as G-01 |
| G-03 | Inkling gate activations and initial values | Stability at step 0 | Proposal: f = 2·sigmoid(·), g = linear, all zero-init → f = 1, g = 0 exactly | Same as G-01 |
| G-04 | Inkling restart rule (docstring truncated) | Restart vs carry semantics | Both tested (L6 vs L7) | Same as G-01 |
| G-05 | AttnRes pseudo-query initialisation | Early training behaviour | Proposal: zero init | Read the Moonshot reference code |
| G-06 | Kaggle weekly GPU quota, session limit, output limit for the account | Calendar planning | 30 h/week, 12 h sessions, 20 GB saved output assumed (secondary sources) | Check the account's quota page; official docs page did not render |
| G-07 | SDPA backend chosen on T4 for fp16 GQA + `is_causal` in Kaggle's PyTorch version | Memory: math fallback adds ~3 GiB at S0 micro-batch 16 | Memory estimate assumes memory-efficient kernel with K/V expansion | Phase 2 smoke test with `torch.nn.attention.sdpa_kernel` forcing each backend |
| G-08 | Real MFU on T4 for d = 384 | Every time estimate | 10-25% band assumed | Phase 2 throughput benchmark |
| G-09 | Tokens per byte for a 16,384 BPE on our mix | Token budgets in bytes | Not assumed; bpb used for comparison | Tokenizer evaluation in Phase 2 |
| G-10 | Parcae Table 5 and Appendix P values (read via summary) | Citation accuracy | Used only as context, labelled | Read the PDF |
| G-11 | Whether zero-init AttnRes or closed message gates slow early training | Pilot interpretation | Compared by early-loss curves | Pilot runs |
| G-12 | The earlier ~28M recurrent experiment | Claimed prior advantage | Treated as unverified; no files supplied | Supply code and logs, or re-run as L1/L6 vs S0 |
| G-13 | Tokenizer speed, RAM and bytes/token on real FineWeb-Edu and Kaggle CPUs | Preprocessing time per stage; D1 confirmation | Proxy measurements only (47.9 MB local corpus, 2 vCPUs); HF Hub unreachable from the research workspace | TK-M3 and TK-M4 on Kaggle |
| G-14 | Stability of upstream BPE training: `tokenizers` 1.0.1 has no trainer; `tk-train` 0.1.x declares its API unstable | Long-term maintenance of D11 | Pin 0.22.2 for training; canonicalise artifacts so encoding does not depend on it | Re-evaluate `tk-train` at TK-M1 and at each tokenizer version |

## B. Claims found incorrect or unsupported

| Claim | Where it appeared | Finding |
|---|---|---|
| FineWeb-Edu is Apache 2.0 | OpenMythos `docs/datasets.md` | ODC-By 1.0 [FINEWEB-EDU] |
| "Looped model reached equal loss 2.5x faster than nanoGPT" | OpenMythos docs | No artefact supports it |
| OpenMythos LTI stability guarantees bound the update | OpenMythos README | The inner residual adds `norm(h+e)`, so the bound does not describe the actual update |
| Inkling uses exactly 2 learned queries per core layer | Earlier DGPT report | Conflicting docstrings; unresolved (G-01) |
| Loop L6 fits micro-batch 16 (earlier estimate: 11.5 GB) | Earlier DGPT report | Recalculated ~17.5 GiB with chunked loss; does not fit; micro-batch 8 adopted |
| Weight decay 0.1 "follows SmolLM2" | Earlier DGPT report | SmolLM2-135M uses 0.01 |
| A k-layer model looped L times matches a kL-layer model | OpenMythos README | Stronger than any cited source; Parcae reports partial gap closure at equal parameters |

## C. Claims accepted with caution

| Claim | Basis | Caution |
|---|---|---|
| Inkling: 1.5-1.9x compute-equivalent gain; "over 50% more compute-efficient" | Developer announcement | Not independent; 26B MoE |
| AttnRes ~4% train / ~2% inference overhead | Secondary summary | Official README gives no number |
| Kaggle retired P100 in Sept 2026 | One third-party blog | Irrelevant to DGPT (T4 x2 used either way); unverified |
| SmolLM2 RoPE theta change 10,000 → 100,000 is a context extension | Inference from two configs | No primary statement read |

## D. Documents that depend on unresolved items
| Gap | Dependent documents |
|---|---|
| G-01..G-04 | `DGPT_CROSS_PASS_COMMUNICATION.md`, `DGPT_LOOP_ARCHITECTURE.md`, `DGPT_LOOP_CONFIG.md`, `DGPT_LOOP_ABLATIONS.md` |
| G-05 | `DGPT_ATTENTION_RESIDUALS.md`, `DGPT_LOOP_STABILITY.md` |
| G-06 | `COMPUTE_BUDGET.md`, `SESSION_INTERRUPTION_STRATEGY.md`, `DGPT_ROADMAP.md` |
| G-07, G-08 | `GPU_MEMORY_ESTIMATES.md`, `FLOPS_AND_THROUGHPUT_ESTIMATES.md`, `COMPUTE_FEASIBILITY_REPORT.md` |
| G-09 | `TOKEN_BUDGET_AND_TRAINING_STAGES.md`, `TOKENIZER_DESIGN.md` |
| G-13, G-14 | `RUST_TOKENIZER_EVALUATION.md`, `TOKENIZER_DESIGN.md`, `DATA_PREPROCESSING.md`, `IMPLEMENTATION_MILESTONES.md` |
