# DGPT Decision Log

Each entry: ID · decision · status · reason · alternative · evidence · validating experiment. Status values: **Proposed** (awaiting owner approval), **Approved**, **Superseded**, **Rejected**. Template: `templates/decision_record_template.md`.

## Decisions awaiting approval

| ID | Decision | Status | Reason | Main alternative | Evidence | Validated by |
|---|---|---|---|---|---|---|
| D1 | Custom byte-level BPE, vocabulary 16,384 | Proposed | Embeddings = 20.8% of 30M (as in SmolLM2-135M); 49,152 would take 44% of a Standard model with the same layers | SmolLM2 tokenizer (49,152) | Calculator vocab sweep; [SMOLLM2-135M]; proxy vocabulary study 8k/16k/32k (`RUST_TOKENIZER_EVALUATION.md`, 2026-12-28): 16k→32k gives +3.4% prose bytes/token for +6.3M parameters | Tokenizer bytes/token report (TK-M3: reopen only if 32k beats 16k by > 10%); optional S0 ablation with 49k |
| D2 | Loop candidate L6 (4/8x3/4, restart, 2-site gated messages, Block AttnRes, pass embedding) and the Tier 1 matrix | Proposed | Closest testable design to Inkling's published structure; each mechanism isolated by an arm | OpenMythos-style carry as main design (L7) | [INK-ANN], [NEMO-INK-*], [ATTNRES] | Tier 1 pilots |
| D3 | Context 1,024 | Proposed | Attention is 17% of training FLOPs at 1,024 and 29% at 2,048 | 2,048 | Calculator context sweep | — |
| D4 | Defer MoE, MLA, ACT, depth-LoRA, sliding window, attention output gate, MTP, variable passes | Proposed | Each adds a confound or cost without 30M-scale evidence | Add one as an extra arm | `DGPT_LOOP_ABLATIONS.md` | — |
| D5 | Data mix: FineWeb-Edu-dedup 80%, Cosmopedia v2 15%, FineMath-4+ 5%; no code | Proposed | All ODC-By, English, Kaggle-downloadable without extra credentials | Add Python code | `DATA_LICENSE_AUDIT.md` | Per-source validation loss |
| D6 | Staged token budgets: 20M debug, 300M pilot, 1.2B meaningful, 2.24B equal-compute Standard, 6B only if justified | Proposed | Fits 1-3 weeks of ~30 h/week quota | Larger pilot with fewer arms | `COMPUTE_BUDGET.md` | — |
| D7 | Mirror checkpoints to a private Hugging Face Hub repo | Proposed | Survives Kaggle session loss; versioned | Kaggle Dataset versions | `STORAGE_AND_ARTIFACT_MANAGEMENT.md` | Resume-from-mirror test |
| D8 | DPO deferred until SFT passes its gate | Proposed | Base capability, not preference alignment, limits a 30M model | DPO right after SFT | `DPO_AND_ALIGNMENT_ROADMAP.md` | SFT evaluation |
| D9 | AdamW weight decay 0.01 | Proposed | SmolLM2-135M official config uses 0.01 with LR 3e-3; our LR range is similar | 0.1 (nanoGPT/GPT-3) | [SMOLLM2-NANOTRON] | Optional 2-point check during LR sweep |
| D10 | Parameter-matching policy: arms within +1.5% of S0 count as matched; Loop must beat S0 by the noise margin plus 0.006 nats | Proposed | Changing the shared layer to force exact equality would confound the comparison | Exact match via gate rank 4 (+0.49%) | Chinchilla-fit sensitivity in `PARAMETER_MATCHED_COMPARISON.md` | — |
| D11 | Rust-first tokenizer, architecture C: Rust crate `dgpt-tokenizer` wrapping pinned HF `tokenizers` engines (=0.22.2 trains, =1.0.1 encodes/decodes); DGPT Rust code for sampling, special-token collision policy, validation, resumable uint16 shards and manifests | Proposed (2026-12-28) | Measured on one proxy corpus and machine: HF 1.0.1 encodes 209-217 MB/s vs 18-24 MB/s for a custom Rust BPE; both deterministic and byte-exact; upstream format readable by Rust and Python with identical IDs; custom code limited to pipeline logic | B: custom native Rust BPE (training 1.9× faster on 2 vCPUs, all engine code ours); A alone (no DGPT crate) | `RUST_TOKENIZER_EVALUATION.md`; [HF-TOKENIZERS-RS] | TK-M3 validation, TK-M4 Kaggle benchmark; reverse if 0.22.2 training fails RAM/time on the real sample |
| D12 | Tokenizer Python boundary: no tokenizer in the training loop (uint16 memmap); bulk jobs through the `dgpt-tok` CLI (one process per job, resumable); official Python wheel `tokenizers` 1.0.1 on the same `tokenizer.json` for evaluation, SFT and generation; own PyO3/maturin module deferred | Proposed (2026-12-28) | Same Rust core in Python gave identical IDs; Python call overhead (~3×) only matters for interactive use; no extra build toolchain on Kaggle | Own PyO3/maturin extension now; per-batch subprocess (rejected: process start-up per batch) | `RUST_TOKENIZER_EVALUATION.md` | T-14 Python/Rust consistency test |

## Design decisions recorded during Phase 0 (follow from the above; revisit only if D-items change)

| ID | Decision | Status | Reason |
|---|---|---|---|
| DL-01 | Identical layer definition across all arms | Approved for design | Isolates the effect of scheduling |
| DL-02 | fp16 autocast + GradScaler, fp32 master weights | Approved for design | T4 has no bf16 [T4-SPEC], [FA-REPO] |
| DL-03 | SDPA with `is_causal=True`; K/V expansion fallback for GQA | Approved for design | FlashAttention-2 does not support Turing [FA-REPO] |
| DL-04 | Loop micro-batch 8, Standard 16, same global batch 128 x 1,024 | Approved for design | Memory estimate: L6 at 16 ≈ 17.5 GiB |
| DL-05 | Chunked LM-head + cross-entropy (2,048 tokens per chunk) | Approved for design | Saves ~2.6 GiB at micro-batch 16 |
| DL-06 | WSD with 1-sqrt decay over the last 20% | Approved for design | Extendable; matches cosine [WSD] |
| DL-07 | Messages read from a 3-source bank; closed gate init | Proposal (Inkling internals unpublished) | [NEMO-INK-MODEL] "residual blocks the previous loop pass wrote"; [INK-ANN] gate starts closed |
| DL-08 | Weights-only `safetensors` via `save_model` / `load_model` (tied tensors) | Approved for design | `save_file` rejects shared tensors |

## Superseded
| ID | Earlier decision | Replaced by | Date |
|---|---|---|---|
| X-01 | Weight decay 0.1 | D9 | 2026-12-25 |
| X-02 | Message read-out over 9 per-layer states; rank-32 controller per layer | DL-07; per-site rank 16 | 2026-12-25 |
| X-03 | Loop micro-batch 16 | DL-04 | 2026-12-25 |
