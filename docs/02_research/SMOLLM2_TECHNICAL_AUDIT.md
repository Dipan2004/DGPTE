# SmolLM2 Technical Audit

## Purpose
Extract what DGPT Standard should adopt from SmolLM2, with each value traced to a source and its verification level.

## Scope
SmolLM2-135M, 360M and 1.7B (architecture, pretraining configuration, data, post-training, evaluation). SmolVLM only where relevant to Phase 7.

## Research basis
[SMOLLM2] paper; [SMOLLM2-135M] and [SMOLLM2-360M] configs and model cards; the official [SMOLLM2-NANOTRON] 135M training config; [SMOLLM-BLOG]; [ALIGN-HANDBOOK]; [SMOL-SMOLTALK].

## 1. Architecture [Verified, primary-summarised]

| Field | 135M | 360M | 1.7B | Source |
|---|---|---|---|---|
| Layers | 30 | 32 | 24 | configs; paper |
| Hidden size | 576 | 960 | 2,048 | configs |
| FFN (SwiGLU) | 1,536 | 2,560 | 8,192 | configs |
| Query / KV heads | 9 / 3 | 15 / 5 | 32 / 32 | configs; third-party table for 1.7B |
| Head dim | 64 | 64 | 64 | derived |
| Vocabulary | 49,152 | 49,152 | 49,152 | configs |
| Tied embeddings | yes | yes | yes | configs |
| Norm | RMSNorm, eps 1e-5 | same | same | configs |
| Positions | RoPE | RoPE | RoPE (theta 10,000 in paper table) | configs, paper |
| BOS = EOS id | 0 | 0 | — | configs |

**Independent recount [Verified]:** `dgpt_calc.py` reproduces the 135M total exactly: 49,152 x 576 + 30 x 3,540,096 + 576 = 134,515,008.

## 2. Pretraining configuration of the 135M model [Verified, official nanotron config]

| Setting | Value |
|---|---|
| Optimizer | AdamW, betas (0.9, 0.95), eps 1e-8 |
| Peak LR | 3e-3 |
| Warmup | 2,000 steps |
| Schedule | WSD: constant, then linear decay over the last 400,000 of 2,000,000 steps (20%) to 0 |
| Weight decay | 0.01 |
| Gradient clip | 1.0 |
| Init std | 0.041666 (= 1/24 = 1/sqrt(576)) |
| Sequence length | 2,048 |
| Batch | micro-batch 8 x data-parallel 64 x accumulation 1 = 512 sequences = 1,048,576 tokens per step |
| Steps / tokens | 2,000,000 steps ≈ 2.1T tokens (model card: 2T) |
| RoPE theta / positions | 10,000 / 2,048 |
| Precision | bf16 |

[Finding] The released HF `config.json` lists RoPE theta 100,000 and 8,192 positions. Together with the 2,048 pretraining length this indicates a context-extension stage; the extension recipe was not read in Phase 0.

## 3. Data [Finding]
- Multi-stage training with manual rebalancing; specialised math/code/instruction data added late so it is not drowned by web text [SMOLLM2].
- 1.7B: ~11T tokens. 135M: 2T tokens (about 15,000 tokens per parameter).
- Sources include FineWeb-Edu, DCLM, The Stack and new math/code sets [SMOLLM2-135M]. SmolLM (v1) used SmolLM-Corpus: Cosmopedia v2 (28B tokens), Python-Edu (4B), FineWeb-Edu-dedup (220B) [SMOLLM-BLOG].
- Tokenizer: trained on SmolLM-Corpus, 49,152 tokens [SMOLLM-BLOG].

## 4. Post-training [Finding]
- 135M/360M-Instruct: SFT on smol-smoltalk, then DPO on UltraFeedback [SMOL-SMOLTALK].
- Alignment-handbook small-model SFT recipe: LR 1e-3, 2 epochs, max sequence 8,192 [ALIGN-HANDBOOK, secondary].
- Self-reported 135M-Instruct scores: IFEval 29.9, MT-Bench 1.98 [SMOLLM2-135M]. These are model-card numbers, not independent evaluations.

## 5. What DGPT adopts, adapts or rejects

| SmolLM2 practice | DGPT decision | Reason |
|---|---|---|
| Llama decoder: RMSNorm, SwiGLU, RoPE, GQA, tied embeddings, no biases | Adopt | Modern, proven at small scale |
| GQA ratio 3:1, head dim 64 | Adopt (6 Q / 2 KV) | Same ratio, smaller width |
| Deep and thin (30 x 576) | Adapt (16 x 384) | Same direction as MobileLLM; 30M budget |
| 49,152 vocabulary | Reject for 30M (D1) | Would consume 44% of parameters |
| WSD schedule | Adopt, with 1-sqrt cooldown | Extendable runs [WSD] |
| Peak LR 3e-3 | Adapt: sweep {1e-3, 2e-3, 4e-3} | Our batch is 8x smaller (131k vs 1M tokens) |
| Weight decay 0.01 | Adopt (D9) | Official value at similar LR |
| Init std 1/sqrt(d) | Not adopted; use 0.02 with depth-scaled output projections | nanoGPT/GPT-2 scheme handles the Loop's repeated applications explicitly. Std for d=384 under SmolLM2's rule would be 0.051; to be compared only if the smoke test shows init problems |
| 2,048 pretraining context | Adapt to 1,024 (D3) | Attention cost on T4 |
| bf16 | Replace with fp16 + GradScaler | T4 |
| Multi-trillion-token overtraining | Not possible | Budget: 1.2B tokens main runs |
| SFT on smol-smoltalk, assistant-only loss | Adopt | Built for small models |
| DPO on UltraFeedback | Defer (D8) | Base capability is the bottleneck at 30M |

## Risks and limitations
- SmolLM2's quality comes mostly from data scale DGPT cannot match; architecture copying will not reproduce its scores.
- Our 4x smaller batch and 6.5% warmup fraction change the optimal LR; hence the sweep.

## Open questions
- Context-extension recipe (not read).
- Whether SmolLM2's init std (1/sqrt(d)) would beat 0.02 at 30M: untested.
