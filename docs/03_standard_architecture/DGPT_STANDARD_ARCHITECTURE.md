# DGPT Standard Architecture

## Purpose
Specify the proposed DGPT Standard (arm S0): a 16-layer, 384-wide Llama-style decoder with 30,292,352 parameters. It is the baseline against which every Loop arm is judged, so it must be a strong, ordinary model, not a weakened one.

## Scope
Architecture only. Configuration values: `DGPT_STANDARD_CONFIG.md`; counts: `DGPT_STANDARD_PARAMETER_BUDGET.md`; forward pass: `DGPT_STANDARD_FORWARD_PASS.md`.

## Research basis
SmolLM2 architecture and training config [SMOLLM2-135M], [SMOLLM2-NANOTRON]; deep-and-thin evidence [MOBILELLM]; nanoGPT code structure [NANOGPT]; Inkling 2 Mini's logit softcap and QK clipping [INK-CONFIG]; T4 constraints [T4-SPEC], [FA-REPO].

## Overview

```mermaid
flowchart TD
  T[token ids B x T] --> E[Embedding 16,384 x 384]
  E --> B1[Layer 1]
  B1 --> Bdots[Layers 2 to 15]
  Bdots --> B16[Layer 16]
  B16 --> N[Final RMSNorm]
  N --> H[LM head = embedding transposed]
  H --> C[softcap 30 tanh]
  C --> O[logits B x T x 16,384]
  subgraph Layer[Each layer, pre-norm]
    x0[x] --> n1[RMSNorm] --> att[GQA attention: QK-norm, RoPE, SDPA causal] --> a1((+))
    x0 --> a1
    a1 --> n2[RMSNorm] --> ffn[SwiGLU 384 to 960 to 384] --> a2((+))
    a1 --> a2
  end
```

## Every dimension, justified [Proposal]

| Component | Value | Justification | Alternative rejected |
|---|---|---|---|
| Vocabulary | 16,384 | Embedding share 20.8%, close to SmolLM2-135M's 21.0%; uint16-storable; multiple of 64 | 49,152: 44% of parameters; only 7 layers would fit in 30M (D1) |
| Hidden size d | 384 | Multiple of 64 for tensor cores; 6 heads of 64; same width as nanoGPT's "baby GPT" and well inside the deep-thin regime | 512 x 8 layers (30.16M): contradicts depth-over-width finding [MOBILELLM] |
| Layers | 16 | Deepest shape that fits 30M at d = 384 with a 2.5x FFN; equals the Loop's unique layer count, so both models store identical layers | 24 x 320 (30.33M, 5/1 heads): KV head of one; 12 x 448 (31.44M) |
| Query / KV heads | 6 / 2 (GQA 3:1) | SmolLM2-135M ratio; KV cache 2 x 2 x 64 = 256 values per token per layer | MHA 6/6: +98k params per layer, 3x cache, no evidence of gain at this size |
| Head dim | 64 | Standard; supported by SDPA kernels; RoPE pairs fit evenly | 96 / 128: only 4 or 3 heads at d = 384 |
| FFN | SwiGLU, 960 (2.5 d) | SmolLM2 uses 2.67 d; 960 lands the model at ~30M and is a multiple of 64 | 1,024 (2.67 d): 31.47M |
| Normalisation | Pre-norm RMSNorm (eps 1e-5) + final norm | Llama/SmolLM2 standard | LayerNorm (nanoGPT): extra mean subtraction, no benefit shown |
| QK-norm | RMSNorm on q and k per head (shared gains, 128 params per layer) | Bounds attention logits; cheap fp16 protection. Inkling uses per-head L2 clipping for the same purpose [INK-CONFIG] | No norm: higher fp16 overflow risk |
| Positions | RoPE, theta 10,000 | SmolLM2-135M pretrained with 10,000 at 2,048 context [SMOLLM2-NANOTRON]; our context is 1,024 | Learned absolute (nanoGPT): hard length cap |
| Attention implementation | SDPA, `is_causal=True` | Memory-efficient kernel runs on T4; FlashAttention-2 does not support Turing [FA-REPO] | Manual masked softmax: stores T x T |
| Residuals | Plain additive, pre-norm | Baseline; AttnRes is tested separately (S1) | — |
| Weight tying | Embedding = LM head | Saves 6.29M parameters (21% of the model) | Untied: 36.6M total |
| Context | 1,024 | Attention is 17% of training FLOPs at 1,024 vs 29% at 2,048 (calculator) | 2,048 (D3) |
| Logits | Softcap 30 (c·tanh(z/c)) | Inkling uses 30; bounds fp16 logits | None |
| Bias, dropout | None, 0.0 | Standard for single-epoch pretraining | — |
| Initialisation | `DGPT_STANDARD_INITIALIZATION.md` | | |

## Risks and limitations
- QK-norm and softcap are not in SmolLM2; they change the baseline slightly. They are applied to both models, so the comparison stays fair.
- 1,024 context limits long-document modelling; acceptable for the research question.

## Open questions
- Whether SmolLM2's init std (1/sqrt(d)) beats 0.02 here (untested; see `DGPT_STANDARD_INITIALIZATION.md`).
