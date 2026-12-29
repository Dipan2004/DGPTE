# Ablation Study Plan

## Purpose
The order in which arms run, how pilot results select finalists, and what each comparison isolates. Per-arm hypotheses, criteria and failure interpretations are in `../04_loop_architecture/DGPT_LOOP_ABLATIONS.md`.

## Comparisons that isolate each mechanism
| Mechanism | Comparison | Notes |
|---|---|---|
| Recurrence (weight sharing) | L1 vs S0 | Equal tokens; L1 has 1.83x FLOPs |
| Stable injection | L1b vs L1 | |
| Restart without communication | L2 vs S0 | Sanity; expected equal |
| Cross-pass messages | L3 vs L2 | Main test of messages |
| Attention Residuals | S1 vs S0; L4 vs L1; L5 vs L3 | Separates plain effect from interaction |
| Both mechanisms | L5 vs L3 and L5 vs L4 | |
| Pass embeddings | L6 vs L5 | |
| Restart vs carry | L6 vs L7 | All other mechanisms on |
| Gate architecture | L6 vs L8 | Low-rank forget/gain vs per-channel gain |
| Injection sites | L9 vs L6 | 4 vs 2 sites |
| Sharing cost | best Loop vs R32 | Gap-closed metric |

## Run order
1. Phase 3: S0 LR sweep → S0 pilot.
2. Phase 4: L6 LR sweep → Tier 1 Loop pilots (L1, L3, L5, L6, L7), two at a time (one per GPU).
3. If budget allows: Tier 2 pilots in priority order R32, L2, S1, L8, L9, L1b, L4.
4. Phase 5: choose the finalist = Loop arm with the lowest pilot val bpb (default L6 if within 0.005 bpb of the best, to keep the candidate stable). Run S0 and the finalist at 1.2B with 2 seeds, then S0 at 2.24B.

## Decision tree after pilots

```mermaid
flowchart TD
  A[Tier 1 pilots done] --> B{Any Loop arm better than S0 by more than 0.01 bpb?}
  B -- yes --> C[Finalist = best Loop arm]
  B -- no --> D[Finalist = L6 anyway: test at 40 tokens/param before concluding]
  C --> E[Meaningful runs: S0 + finalist, 2 seeds]
  D --> E
  E --> F[Equal-compute S0 at 2.24B]
  F --> G[Apply decision rules; report]
```

## What runs only at larger scale
Variable pass counts, MoE, ACT, depth-LoRA, sliding window, long context, MTP: see the deferred list in `../04_loop_architecture/DGPT_LOOP_ABLATIONS.md`.

## Limitations
- One seed per pilot: pilots only rank; they cannot establish small effects.
- One LR per family (chosen on S0 and L6) may disadvantage other Loop arms slightly.
