# DGPT Roadmap

## Purpose
Phases, their gates and estimated cost. A phase starts only after its predecessor's gate passes and the owner approves.

```mermaid
flowchart TD
  P0[Phase 0: research and documentation] -->|Owner approves D1-D12| P1[Phase 1: freeze architectures]
  P1 -->|Built counts equal calculator| P2[Phase 2: shared infrastructure]
  P2 -->|Overfit, causality, resume, memory tests pass| P3[Phase 3: Standard LR sweep + pilot]
  P3 -->|Stable loss, BLiMP above chance| P4[Phase 4: Loop arms + pilots]
  P4 -->|All Tier 1 arms stable| P5[Phase 5: meaningful + equal-compute runs]
  P5 -->|Decision rules applied, write-up| P6[Phase 6: SFT chat models]
  P6 -->|Format compliance >= 90%| P7[Phase 7: multimodal design only]
```

| Phase | Work | Gate | GPU-hours (estimate) |
|---|---|---|---|
| 0 | This repository | Approval checklist signed | 0 |
| 1 | Freeze configs; implement model modules without training | FR-01..FR-04 pass on CPU | 0 |
| 2 | Tokenizer, shards, loader, trainer, checkpointing, evaluation | FR-05..FR-08, NFR-02 measured, throughput measured | 1.5-4 |
| 3 | Standard LR sweep and 300M pilot | No divergence; bpb falls; BLiMP > chance | 1-3 |
| 4 | Loop arms (Tier 1 first) and their pilots | Each arm stable; closed-gate equivalence test | 5-14 |
| 5 | 1.2B runs (2 seeds), equal-compute Standard, optional R32 | Pre-registered rules applied | 19-47 |
| 6 | SFT both finalists; DPO only if D8 gate passes | Chat evaluation recorded | 1-3 |
| 7 | VLM design document; separate parameter budget | Owner approval | 0 |

Totals from the calculator: 36-91 GPU-hours for all tiers, 29-72 for Tier 1 only. At ~30 h/week (unverified quota) that is roughly 1-3 weeks of quota, not counting queueing or reruns.

## Longer-term (not planned in detail)
| Stage | Condition to start |
|---|---|
| 100M-500M models | A clear 30M result (positive or negative) and a compute source beyond free Kaggle |
| 1B | Paid compute; revisit MoE and long context |
| Vision-language | Phase 7 document approved; encoder budget accounted separately (SigLIP-B/16 alone is ~93M [SMOLVLM-500M]) |
