# DGPT Standard Parameter Budget

## Purpose
Exact, hand-checkable parameter count for S0, computed independently by `research/calculations/dgpt_calc.py` (which first reproduces SmolLM2-135M's published 134,515,008).

## Per layer (d = 384, 6 Q / 2 KV heads of 64, SwiGLU 960)

| Tensor | Shape | Parameters |
|---|---|---|
| wq | 384 x 384 | 147,456 |
| wk | 384 x 128 | 49,152 |
| wv | 384 x 128 | 49,152 |
| wo | 384 x 384 | 147,456 |
| ffn gate | 384 x 960 | 368,640 |
| ffn up | 384 x 960 | 368,640 |
| ffn down | 960 x 384 | 368,640 |
| RMSNorm gains (attention, FFN) | 2 x 384 | 768 |
| QK-norm gains (q, k) | 2 x 64 | 128 |
| **Layer total** | | **1,500,032** |

Attention: 393,216 (26.2%); FFN: 1,105,920 (73.7%); norms: 896.

## Model

```latex
N = V\,d + L \cdot N_{layer} + d = 16384 \cdot 384 + 16 \cdot 1{,}500{,}032 + 384 = 30{,}292{,}352
```

| Component | Parameters | Share |
|---|---|---|
| Token embedding (tied with LM head) | 6,291,456 | 20.8% |
| 16 layers | 24,000,512 | 79.2% |
| Final RMSNorm | 384 | 0.0% |
| **Unique = total = active** | **30,292,352** | 100% |
| Non-embedding | 24,000,896 | |
| Executed parameter-applications per token | 30,292,352 | each used once |

## FLOPs per token (context 1,024) [Estimate]
Forward = 2 x 1,499,136 matmul parameters x 16 + causal attention 2·2·512·384·16 + head 2·384·16,384 = 0.0731 GFLOP; training = 3 x forward = **0.2194 GFLOP/token**. The LM head is 17% of forward FLOPs; attention 17%.

## Alternatives at ~30M (same calculator)

| Shape | Parameters | Training GFLOP/token | Why not chosen |
|---|---|---|---|
| **16 x 384, 6/2, FFN 960** | **30,292,352** | **0.2194** | Chosen |
| 16 x 384, FFN 1,024 | 31,472,000 | 0.2265 | 3.9% over 30M |
| 15 x 384, FFN 1,024 | 29,898,240 | 0.2147 | Breaks the 4/8/4 Loop split |
| 8 x 512, 8/2, FFN 1,344 | 30,156,288 | 0.2060 | Shallow; against depth-over-width evidence |
| 24 x 320, 5/1, FFN 832 | 30,329,152 | 0.2290 | Single KV head; awkward Loop split |
| 12 x 448, 7/1, FFN 1,152 | 31,437,248 | 0.2216 | Over budget; single KV head |
| 7 x 384, V 49,152 | 29,374,976 | 0.1927 | Embedding-dominated (D1) |

## Vocabulary sensitivity (16 x 384 layers fixed)
| Vocabulary | Unique parameters | Embedding share |
|---|---|---|
| 8,192 | 27,146,624 | 12% |
| 16,384 | 30,292,352 | 21% |
| 32,768 | 36,583,808 | 34% |
| 49,152 | 42,875,264 | 44% |
