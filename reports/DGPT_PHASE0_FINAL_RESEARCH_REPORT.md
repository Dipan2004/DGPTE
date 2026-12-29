# DGPT Phase 0 Final Research Report

**Date:** 2026-12-25 · **Status:** COMPLETE WITH UNRESOLVED ITEMS · **Nothing has been implemented or trained.**

## 1. Executive summary

DGPT asks whether a shared-weight looping Transformer (DGPT Loop) beats a conventional decoder (DGPT Standard) at about 30M parameters, trained from scratch on 2 x NVIDIA T4. Phase 0 delivers verified research, exact parameter counts, memory/FLOP/budget estimates, proposed configurations, a 13-arm experiment matrix with pre-registered decision rules, and an implementation blueprint.

**Proposed models (decisions D1-D12 await approval):**

| | DGPT Standard (S0) | DGPT Loop candidate (L6) |
|---|---|---|
| Layout | 16 layers | 4 prelude + 8 shared core x 3 passes + 4 coda |
| Shared layer | d 384, GQA 6/2 heads of 64, SwiGLU 960, RMSNorm, QK-norm, RoPE 10k, ctx 1,024, softcap 30, tied 16,384 vocab | identical |
| Loop mechanisms | — | restart from normalised prelude output; pass embeddings; 2-site gated messages (learned queries, rank-16 closed-at-init gates); Block AttnRes (4 layers) |
| Unique parameters | 30,292,352 | 30,736,256 (+1.47%) |
| Executed parameter-applications / token | 30,292,352 | 55,179,136 |
| Training GFLOP / token | 0.2194 | 0.4089 (1.86x) |
| Est. peak memory per T4 | 6.45 GiB (micro-batch 16) | 9.55 GiB (micro-batch 8) |
| Est. tokens/s on 2 x T4 | 53k-133k | 29k-72k |

**Key findings:**
1. **Inkling 2 Mini's message internals are not published.** Verified: 6/12/6 layout, 3 passes, every pass starts from the prelude output, the gate starts fully closed, `gate_rank` 64, AttnRes blocks of 6. NVIDIA NeMo's third-party docs describe a bank of the previous pass's residual blocks and a low-rank forget/gain controller, but disagree with themselves on query count (2 per core layer vs 4 per layer for Q, K, V, MoE inputs). DGPT Loop's messages are therefore a labelled proposal, and both 2-site (L6) and 4-site (L9) variants are tested.
2. **Published looped-model gains are parameter-matched, not compute-matched** (Parcae; MobileLLM). DGPT runs both comparisons; Experiment B (Standard trained to equal FLOPs, 2.24B tokens) is the stricter test.
3. **Corrections to earlier drafts:** Loop at micro-batch 16 does not fit a T4 (≈17.5 GiB) → micro-batch 8; SmolLM2-135M uses weight decay 0.01, not 0.1; global batch reduced to 131k tokens so warmup is not 26% of a pilot; Python-Edu excluded (blob ids only).
4. **Budget is feasible:** 29-72 GPU-hours for Tier 1, 36-91 for all tiers ≈ 1-3 weeks of an assumed 30 h/week Kaggle quota.

**Status:** COMPLETE WITH UNRESOLVED ITEMS. Twelve decisions need approval (D11-D12 added by the Rust tokenizer update); five research facts are unverified (Inkling message internals, Kaggle limits, the SDPA backend on T4, Parcae table values, real T4 throughput).

## 2. Research findings by source

| Source | What DGPT takes | Verification | Detail |
|---|---|---|---|
| nanoGPT | Code structure; AMP order; optimizer groups; memmap data; lessons from its checkpoint flaws (overwrite, RNG not saved, data replay on resume, `_orig_mod.` keys from saving the compiled module) | Code inspected | `docs/02_research/NANOGPT_TECHNICAL_AUDIT.md` |
| SmolLM2 | Llama-style small model; WSD; LR 3e-3, wd 0.01, 20% decay (135M official config); smol-smoltalk SFT | Official config + cards | `SMOLLM2_TECHNICAL_AUDIT.md` |
| Inkling 2 Mini | Layout, passes, restart, closed gate, AttnRes, softcap | Config/announcement; no code shipped | `INKLING2_TECHNICAL_AUDIT.md` |
| Parcae | Prelude norm; stable injection (arm L1b); gap-closed metric | Paper (summary) | `PARCAE_RESEARCH.md` |
| Attention Residuals | Block variant; ~8 blocks recover most gains; normalised keys | Abstract + repo | `ATTENTION_RESIDUALS_RESEARCH.md` |
| Huginn, Universal Transformers | Recurrent-depth background; variable depth deferred | Abstracts | `HUGGIN_AND_UNIVERSAL_TRANSFORMERS.md` |
| MobileLLM | Depth over width; +0.7/0.8 points from block sharing at 125M/350M | Abstract | `RECURRENT_TRANSFORMER_RESEARCH.md` |
| Chinchilla, WSD paper | Tokens scale with parameters; WSD matches cosine, 1-sqrt cooldown | Abstracts | `SCALING_LAWS_RESEARCH.md` |
| OpenMythos (historical) | Pass signal idea; injection arm; 15 defects documented | Code inspected | `research/source_notes/historical_material_notes.md` |

All unverified or conflicting items: `docs/02_research/RESEARCH_GAPS_AND_UNVERIFIED_CLAIMS.md`.

## 3. Architecture decisions

### DGPT Standard
Every dimension is justified in `docs/03_standard_architecture/DGPT_STANDARD_ARCHITECTURE.md`. In short: 16,384 vocabulary keeps embeddings at 21% (as SmolLM2-135M); d 384 x 16 layers is the deepest shape that fits ~30M with a 2.5x FFN and matches the Loop's stored layers; GQA 3:1 and head dim 64 follow SmolLM2; QK-norm and softcap 30 protect fp16; SDPA is used because FlashAttention-2 does not support Turing.

### DGPT Loop

```mermaid
flowchart LR
  E[Embedding] --> P[Prelude x4] --> N[RMSNorm e]
  N --> C1[Core x8 pass 1]
  N --> C2[Core x8 pass 2]
  N --> C3[Core x8 pass 3]
  C1 -->|gated messages| C2
  C2 -->|gated messages| C3
  C3 --> D[Coda x4, AttnRes over all passes] --> H[Tied head]
```

Specification: `docs/04_loop_architecture/`. Messages read a 3-state bank of the previous pass with learned queries and inject into normalised sublayer inputs through a low-rank gate that is exactly closed at step 0 (f = 1, g = 0). Core AttnRes sees only the current pass, so messages are the only cross-pass channel inside the core; the coda sees every pass.

### Parameter matching
Loop's extra 443,904 parameters are its mechanisms. Forcing equality by shrinking the shared layer would confound the study, so arms within +1.5% count as matched and the Loop's win must exceed seed noise plus ~0.006 nats (Chinchilla-fit value of +1.47% parameters at 1.2B tokens) (D10). Tighter options exist (gate rank 8: +0.82%; rank 4: +0.49%).

### Parameters, compute and effective depth
L6 gets effective depth 32 for the storage of depth 16, at 1.86x training FLOPs per token and 2x KV cache. S0 (same storage) and R32 (untied 32 layers, same per-token FLOPs, 54.3M parameters) bracket it.

## 4. Data and tokenizer
FineWeb-Edu-dedup 80%, Cosmopedia v2 15%, FineMath-4+ 5% (all ODC-By, English); Python-Edu excluded. Byte-level BPE, 16,384 tokens, ChatML tokens reserved. uint16 fixed-window shards with a deterministic order, so data position is one integer. Frozen 10M-token validation and test sets; 13-gram decontamination. Tokenisation staged: 0.37B → 1.32B → 2.32B tokens (0.7 → 4.3 GiB). `docs/05_data_engineering/`.

**Rust-first tokenizer (D11, D12; Rust update of 2026-12-28).** The tokenizer is implemented in Rust (`tokenizer/`, crate `dgpt-tokenizer`). Three options were benchmarked on one proxy corpus (47.9 MB; Hugging Face Hub was unreachable) and one 2-vCPU machine: **A** the HF engine, **B** a custom Rust BPE, **C** a hybrid.
- **The engine split.** `tokenizers` 1.0.1 no longer trains, so A means pinning 0.22.2 to train and 1.0.1 to encode.
- **Training** (45.7 MB, 16,384): A takes 6.4 s; B takes 3.3 s.
- **Encoding:** A reaches 209-217 MB/s; B reaches 18-24 MB/s.
- **Correctness:** both are deterministic across repeats and thread counts, and both round-trip all 2,087 held-out documents byte-exactly.
- **Consistency:** Python and Rust IDs are identical.
- **Special-token collisions:** the engine's default turns literal `<|endoftext|>` in data into ID 0, so the data path must set `encode_special_tokens = true`.

Recommendation **C**: the upstream engines inside a DGPT crate that owns sampling, the collision policy, validation and resumable uint16 sharding. The training loop never loads a tokenizer.

The vocabulary study keeps 16,384: from 16k to 32k, prose bytes per token rise only 3.4%, at a cost of +6.3M parameters. Numbers must be re-measured on FineWeb-Edu on Kaggle (TK-M3, TK-M4). Details: `docs/05_data_engineering/RUST_TOKENIZER_EVALUATION.md`.

## 5. Training
AdamW (0.9, 0.95), wd 0.01 on matrices; LR swept {1e-3, 2e-3, 4e-3} over 100M tokens per point; WSD (200 warmup steps, 1-sqrt decay over the last 20%); 131,072 tokens per step; fp16 autocast + GradScaler; clip 1.0; DDP or one run per GPU. Checkpoints are atomic, hashed, verified, mirrored off Kaggle, and include optimizer, schedule, GradScaler, data position and every RNG. `docs/06_training/`.

## 6. Hardware feasibility
See `reports/COMPUTE_FEASIBILITY_REPORT.md`. Both models fit a T4 at the chosen micro-batches with chunked loss; the binding constraint is GPU-hours, not memory.

## 7. Evaluation
Primary metric: validation bits per byte at the end of the WSD decay. Experiment A (equal tokens, 1.2B, 2 seeds) and Experiment B (equal FLOPs: S0 at 2.24B). Pre-registered rules: Loop wins A if mean Δ > 2σ + allowance with consistent signs; wins B if bpb(L @ 1.2B) < bpb(S0 @ 2.24B) − 2σ. 13 arms isolate recurrence, restart vs carry, messages, gates, injection sites, AttnRes and pass embeddings. `docs/08_evaluation/`.

## 8. Post-training
SFT on smol-smoltalk with ChatML and assistant-only loss; chat evaluation by assistant-token loss, format compliance (gate ≥ 90%), a 100-prompt probe set and IFEval. DPO deferred (D8). `docs/09_post_training/`.

## 9. Implementation blueprint
Modules, interfaces, tensor shapes, 17 model unit tests, 19 tokenizer tests and 6 tokenizer benchmarks, tokenizer milestones TK-M0-TK-M6 (Rust, ending at TOKENIZER_READY), model milestones M1-M8 and acceptance criteria in `docs/10_implementation_blueprint/`. Highest-risk correctness items have dedicated tests: shared-parameter registration, causality across passes, closed-gate equivalence, checkpoint crash safety, KV-cache equality.

## 10. Unresolved items
| ID | Item | Blocks Phase 1? |
|---|---|---|
| G-01..G-04 | Inkling message read-out, query count, gate form, restart rule | No (labelled proposal; L9 tests 4 sites; read NeMo source in Phase 1) |
| G-05 | AttnRes query init | No (S1 early curve) |
| G-06 | Kaggle quota/limits | No (verify in first session) |
| G-07 | SDPA backend on T4 | No (smoke test; memory estimate is conservative) |
| G-08 | Real throughput | No (smoke test) |
| G-10 | Parcae table values | No (context only) |
| G-12 | Earlier 28M experiment | No (re-tested) |
| G-13 | Tokenizer speed and bytes/token on real data and Kaggle CPUs | No (TK-M3, TK-M4) |
| G-14 | Upstream BPE training API split (`tokenizers` 1.0.1 has no trainer) | No (0.22.2 pinned; re-evaluate at TK-M1) |

## 11. Recommended next step
Owner reviews `reports/PHASE_0_APPROVAL_CHECKLIST.md` and approves or amends D1-D12. On approval, Phase 1 begins with tokenizer milestone TK-M0 (Kaggle environment inspection) and model milestone M1 (shared layer and configs, CPU tests only) and a read of NeMo's `inkling2` source to close G-01..G-04.
