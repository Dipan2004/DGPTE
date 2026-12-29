# DPO and Alignment Roadmap

## Purpose
Explain why preference optimisation is deferred and when it would be worth one experiment.

## Decision (D8): defer
- At 30M parameters and ~1.2B pretraining tokens, base capability is the limiting factor, not preference alignment.
- SmolLM2-135M-Instruct, with SFT and DPO on 2T pretraining tokens, still scores only 29.9 on IFEval (self-reported) [SMOLLM2-135M].
- UltraFeedback responses are often longer than the 1,024-token context; much of it would be filtered.
- DPO doubles memory per step (policy + reference model) — affordable at 30M, but it is another pipeline to build and test.

## Gate to run DPO (one experiment)
1. SFT format compliance ≥ 90% for the model.
2. The probe set shows preference-type failures (rambling, ignoring constraints) rather than knowledge failures.
3. Owner approval.

## If run [Proposal]
| Item | Value |
|---|---|
| Data | UltraFeedback binarized, filtered to ≤ 1,024 tokens (licence to be checked first) |
| Reference model | The SFT checkpoint |
| beta | 0.1 |
| Epochs | 1 |
| LR | 5e-7 to 5e-6 sweep (small models in public recipes use low LRs; to be set in Phase 6) |
| Evaluation | Chat evaluation suite, plus win rate on the probe set vs the SFT model |

## Later alignment work (not planned)
Safety evaluation and red-teaming become relevant only if a model is released publicly; at minimum, the model card states that the model is a research artefact, not safe for deployment.
