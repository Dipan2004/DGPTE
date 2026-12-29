# SFT Strategy

## Purpose
How the pretrained base models become chat models, and how the four stages differ.

## Stages
| Stage | Input | Objective | Output | DGPT status |
|---|---|---|---|---|
| Pretraining | Raw text (FineWeb-Edu mix) | Next-token prediction on all tokens | Base model | Phases 3-5 |
| Supervised fine-tuning (SFT) | Conversations in ChatML | Next-token prediction on **assistant tokens only** | Chat model | Phase 6 |
| Preference optimisation (DPO) | Prompt + preferred + rejected responses | Increase preferred vs rejected likelihood relative to a reference | Aligned chat model | Deferred (D8) |
| Inference | Prompt + chat template | Sampling with stop token | Responses | Phase 6 packaging |

## SFT recipe [Proposal]
| Item | Value | Source / reason |
|---|---|---|
| Data | smol-smoltalk, 460k train / 24k test conversations, Apache-2.0 | Built for SmolLM2-135M/360M-Instruct [SMOL-SMOLTALK] |
| Format | ChatML with reserved special tokens | `CHAT_TEMPLATE_SPECIFICATION.md` |
| Length | Drop (not truncate) conversations > 1,024 tokens after templating; report the fraction dropped | Truncated answers teach unfinished replies |
| Loss | Cross-entropy on assistant content + its `<|im_end|>`; all other labels -100 | Learns to answer and to stop |
| Packing | Pack several conversations per 1,024-token window, EOS between them, labels masked per conversation | Throughput; attention across packed examples is allowed in v1 (document masking deferred) |
| LR | Sweep {3e-4, 1e-3}; cosine decay; warmup 3% | Alignment-handbook small-model recipe uses 1e-3 [ALIGN-HANDBOOK] |
| Epochs | 2 | Same recipe |
| Weight decay | 0 | Common SFT practice |
| Batch | 64 conversations-equivalent windows (65,536 tokens) | Smaller than pretraining; tuned in Phase 6 |
| Forgetting control | Optional 5% pretraining windows mixed in | Monitor base val bpb during SFT |
| Code path | DGPT's own trainer (same checkpointing), not TRL | Identical resume semantics; TRL used as a cross-check of masking |

## Cost [Estimate]
~150M tokens per finalist including 2 epochs (actual count after filtering measured in Phase 6): 0.3-0.8 h (S0), 0.6-1.5 h (L6).

## Loop-specific notes
No change: SFT trains all parameters including messages and gates. Check that gate statistics do not collapse during SFT.
