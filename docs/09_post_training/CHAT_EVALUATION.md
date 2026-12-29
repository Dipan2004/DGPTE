# Chat Evaluation

## Purpose
Evaluate chat models in ways that give signal at 30M, without paid APIs.

| Metric | Definition | Target / use |
|---|---|---|
| Assistant-token val loss | Mean CE on assistant tokens of the smol-smoltalk test split | Primary SFT metric; compares S0 vs Loop chat models |
| Format compliance | Share of 500 test prompts whose reply ends with `<|im_end|>` within 512 tokens and never emits a role token | Gate: ≥ 90% |
| Probe set | 100 fixed prompts (factual, instruction, refusal-free tasks), scored blind on a 0-2 rubric by the owner | Qualitative comparison |
| IFEval | Standard instruction-following benchmark | Reported; expected near floor |
| Base-capability retention | Base val bpb before vs after SFT | Detect forgetting |
| Optional local judge | An open model run locally on Kaggle scoring pairwise preferences | Labelled noisy; never decisive |

## Procedure
Greedy decoding for metrics; temperature 0.7, top-p 0.9 for the probe set (3 samples, majority score). Same prompts and settings for both models.

## Reporting
All metrics side by side for S0-chat and Loop-chat, with base bpb, and the cost of generation (tokens/s, KV bytes per token: Loop 2x).
