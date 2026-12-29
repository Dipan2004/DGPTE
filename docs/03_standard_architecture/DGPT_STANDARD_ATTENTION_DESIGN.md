# DGPT Standard Attention Design

## Purpose
Specify the attention block and justify GQA + QK-norm + RoPE + SDPA on T4.

## Research basis
[TORCH-SDPA], [FA-REPO], [SMOLLM2-135M], [INK-CONFIG], [NANOGPT].

## Design [Proposal]
| Element | Choice |
|---|---|
| Heads | 6 query heads, 2 KV heads, head dim 64 |
| Projections | Separate `wq` (384→384), `wk` (384→128), `wv` (384→128), `wo` (384→384); no bias |
| QK-norm | RMSNorm over the head dimension on q and k, learned gain of size 64 each (shared across heads), applied before RoPE |
| RoPE | theta 10,000, applied to all 64 dims of q and k, rotate-half convention; cos/sin cached up to 1,024 positions |
| Kernel | `F.scaled_dot_product_attention(..., is_causal=True)` |
| Scale | 1/sqrt(64) (default) |

## Why not the alternatives
| Option | Reason against at 30M on T4 |
|---|---|
| MHA (6/6) | +98,304 params per layer (+1.57M total), 3x KV cache, no evidence of benefit at this size |
| MLA | Benefit is KV-cache compression at long context; at 1,024 tokens the GQA cache is 16 layers x 256 values x 2 bytes = 8 KiB per token. Adds three projections and RoPE decoupling. The OpenMythos version also loses most of its saving (it caches RoPE keys per head) |
| Sliding-window attention | Window ≥ context at 1,024; no effect |
| Fused QKV (nanoGPT) | Awkward with unequal Q and KV widths; no speed need at this size |
| Manual masked softmax | Materialises B x H x T x T; ~3 GiB extra at micro-batch 16 |

## SDPA on T4 [Verified + Open]
- FlashAttention-2 supports Ampere, Ada and Hopper; Turing is not supported (the README points Turing users to a separate repository) [FA-REPO].
- PyTorch SDPA lists FlashAttention-2, memory-efficient attention and a C++ math implementation as its fused/fallback paths; GQA (`enable_gqa=True`) works with FlashAttention, cuDNN, math and, per the docs, memory-efficient attention on NVIDIA CUDA; GQA is marked experimental [TORCH-SDPA].
- **Open (G-07):** which backend Kaggle's PyTorch picks on T4 for fp16 + GQA + causal. The design therefore expands K/V to 6 heads before SDPA by default (memory cost included in estimates) and uses `enable_gqa=True` only if the smoke test confirms the memory-efficient backend is selected with it.

## KV cache
Per layer per token: K and V for 2 heads x 64 = 256 fp16 values = 512 bytes; 16 layers = 8 KiB per token; 1,024 tokens = 8 MiB per sequence. Details: `DGPT_STANDARD_INFERENCE_DESIGN.md`.

## Risks
- QK-norm fixes the scale of attention logits: with gains at 1, each normalised q and k has L2 norm sqrt(64) = 8, so |q·k| ≤ 64 and the scaled logit |q·k|/8 ≤ 8 at init. This bound prevents fp16 overflow; if it proves too tight later, the learned gains can grow. Monitored by attention-entropy logging in the smoke test.
