# DGPT Loop Parameter Budget

## Purpose
Exact parameter accounting for L6 and every Loop arm, separating the four counts that are easy to confuse, and stating what would be needed for an exact parameter match.

## Four different counts
| Count | Definition | S0 | L6 |
|---|---|---|---|
| Unique stored | Distinct trainable scalars in the checkpoint | 30,292,352 | 30,736,256 |
| Total | Equal to unique for dense models (no MoE) | 30,292,352 | 30,736,256 |
| Active per token | Used at least once per token (dense: all) | 30,292,352 | 30,736,256 |
| Executed parameter-applications per token | Each use counted: core x 3, messages x 2 | 30,292,352 | 55,179,136 |

## L6 breakdown

| Component | Formula | Parameters |
|---|---|---|
| Embedding (tied head) | 16,384 x 384 | 6,291,456 |
| 16 layers incl. AttnRes | 16 x 1,501,568 | 24,025,088 |
| — per layer: Standard layer | | 1,500,032 |
| — per layer: AttnRes query + key-norm gain, 2 sublayers | 2 x (384 + 384) | 1,536 |
| Prelude norm | 384 | 384 |
| Pass embeddings | 3 x 384 | 1,152 |
| Message queries | 8 layers x 2 sites x 384 | 6,144 |
| Message key-norm gains | 8 x 2 x 384 | 6,144 |
| Message controllers | 16 sites x (16·768 + 2·384·16 + 2·384) | 405,504 |
| Final norm | 384 | 384 |
| **Unique total** | | **30,736,256** |

```latex
N_{exec} = Vd + d + 32 \cdot 1{,}501{,}568 + 1{,}536 + 2 \cdot 417{,}792 = 55{,}179{,}136
```

(32 layer applications; the 417,792 message parameters run in passes 2 and 3 only; prelude norm and pass embeddings once.)

## All arms
| Arm | Unique | vs S0 | Layer apps | Training GFLOP/token |
|---|---|---|---|---|
| S0 | 30,292,352 | 0.00% | 16 | 0.2194 |
| S1 | 30,316,928 | +0.08% | 16 | 0.2202 |
| L1 | 30,292,352 | 0.00% | 32 | 0.4011 |
| L1b | 30,293,888 | +0.01% | 32 | 0.4011 |
| L2 | 30,292,736 | +0.00% | 32 | 0.4011 |
| L3 | 30,710,528 | +1.38% | 32 | 0.4062 |
| L4 | 30,317,312 | +0.08% | 32 | 0.4037 |
| L5 | 30,735,104 | +1.46% | 32 | 0.4089 |
| L6 | 30,736,256 | +1.47% | 32 | 0.4089 |
| L7 | 30,736,256 | +1.47% | 32 | 0.4089 |
| L8 | 30,336,896 | +0.15% | 32 | 0.4042 |
| L9 | 30,760,832 | +1.55% | 32 | 0.4093 |
| R32 | 54,292,864 | +79.23% | 32 | 0.4011 |

## Parameter matching
The Loop's extra parameters are its mechanisms (controllers 405,504; queries and norms 12,288; AttnRes 24,576; pass embedding and prelude norm 1,536). Options to close the 443,904 gap:

| Option | L6 unique | vs S0 | Assessment |
|---|---|---|---|
| Keep rank 16 (recommended, D10) | 30,736,256 | +1.47% | Mechanism intact; gap handled by a loss allowance |
| Gate rank 8 | 30,539,648 | +0.82% | Viable if the owner wants tighter matching |
| Gate rank 4 | 30,441,344 | +0.49% | May starve the gate |
| Vector (ungated) messages | 30,336,896 | +0.15% | That is arm L8, a different mechanism |
| FFN 944 in Loop only | 30,441,344 | +0.49% | **Rejected**: changes the shared layer and confounds the comparison |
| Grow Standard | — | — | Smallest clean increment is one layer (+1.5M); not proportionate |

**Recommendation (D10):** treat arms within +1.5% as parameter-matched, and require the Loop's win to exceed seed noise plus 0.006 nats, the Chinchilla-fit estimate of what +1.47% parameters is worth at 1.2B tokens (`../02_research/SCALING_LAWS_RESEARCH.md`). Dimensions are not reduced blindly.
