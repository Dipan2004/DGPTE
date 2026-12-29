# Research Comparison Matrix

## Purpose
Side-by-side comparison of the reference models and DGPT's two proposals. Machine-readable copy: `../../research/comparison_tables/architecture_comparison.csv`.

## Architecture

| | nanoGPT (GPT-2 124M preset) | SmolLM2-135M | Inkling 2 Mini | Parcae (140M-1.3B) | OpenMythos (historical) | **DGPT Standard (S0)** | **DGPT Loop (L6)** |
|---|---|---|---|---|---|---|---|
| Type | Dense decoder | Dense decoder | Looped MoE decoder | Looped dense decoder | Looped MoE decoder | Dense decoder | Looped dense decoder |
| Parameters | 124M | 134.5M | 26.4B total | 140M-1.3B | configurable | 30.29M | 30.74M unique |
| Layers stored / applied | 12 / 12 | 30 / 30 | 24 / 48 | not retrieved | prelude + 1 block x T + coda | 16 / 16 | 16 / 32 |
| Width | 768 | 576 | 2,304 | — | — | 384 | 384 |
| Attention | MHA | GQA 9/3 | Gated GQA 24/8, sliding window 5:1 | — | MLA or GQA | GQA 6/2 | GQA 6/2 |
| Positions | Learned absolute | RoPE | Relative-position bias | — | RoPE | RoPE 10k | RoPE 10k |
| Norm | LayerNorm | RMSNorm | RMSNorm-family (eps 1e-6) | LayerNorm on prelude output | RMSNorm | RMSNorm + QK-norm | RMSNorm + QK-norm |
| FFN | GELU 4x | SwiGLU 2.67x | MoE 8/128, capped SwiGLU | — | MoE | SwiGLU 2.5x | SwiGLU 2.5x |
| Pass state | — | — | Restart from prelude + messages | Carry + stable injection | Carry + injection | — | Restart + messages |
| Cross-pass messages | — | — | Yes (internals unpublished) | No | No | — | Yes (proposal) |
| Attention Residuals | No | No | Block, 6 layers | No | No | No (S1 tests it) | Block, 4 layers |
| Vocabulary | 50,304 | 49,152 | 201,024 | — | 32,000 default | 16,384 | 16,384 |
| Logit softcap | No | No | 30 | — | No | 30 | 30 |

## Training

| | nanoGPT | SmolLM2-135M | Parcae | **DGPT** |
|---|---|---|---|---|
| Schedule | Warmup + cosine | WSD, 20% linear decay | not retrieved | WSD, 20% 1-sqrt decay |
| Peak LR | 6e-4 | 3e-3 | not retrieved | sweep {1e-3, 2e-3, 4e-3} |
| Weight decay | 0.1 | 0.01 | — | 0.01 |
| Tokens per step | ~0.49M | 1.05M | — | 0.13M |
| Precision | bf16 / fp16 + scaler | bf16 | — | fp16 + scaler |
| Tokens | ~9B (OWT) | 2T | matched to baselines | 0.3B / 1.2B / 2.24B |
| Checkpoint | Single file, overwritten | Sharded, includes RNG | — | Atomic, verified, versioned, mirrored |

## Evidence relevance to DGPT's question

| Source | Parameter-matched evidence | Compute-matched evidence | Scale near 30M |
|---|---|---|---|
| MobileLLM | Yes (+0.7 / +0.8 points) | No | 125M |
| Parcae | Yes (lower PPL at all sizes) | No | 140M |
| Inkling 2 Mini | Developer-reported | Developer-estimated | No (26B) |
| Huginn | No (test-time) | No | No |
| Universal Transformers | Task-level | No | Small, older setting |

Dashes mean the detail was not retrieved in Phase 0, not that it is absent.
