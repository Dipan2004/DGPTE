# Instruction Tuning

## Purpose
Practical details of turning each base model into an instruction-following model, and what to expect at 30M.

## Procedure (Phase 6)
1. Start from the final (fully decayed) base checkpoint of each finalist (S0 and the best Loop arm), seed 0.
2. Run the SFT LR sweep {3e-4, 1e-3} on 10% of the SFT data; pick by assistant-token validation loss.
3. Full SFT: 2 epochs.
4. Evaluate (`CHAT_EVALUATION.md`) and package (`../10_implementation_blueprint/MODEL_SERIALIZATION.md`).

## Fairness between models
Same data, same template, same LR candidates, same epochs, same evaluation. The chat comparison is secondary: base-model bpb answers the research question; SFT shows whether any advantage survives into a usable model.

## Expectations [Hypothesis]
A 30M model after ~1.2B pretraining tokens should learn the chat format, stop correctly and produce short, grammatical, often inaccurate answers. SmolLM2-135M-Instruct, with 4.5x the parameters and 2T pretraining tokens, scores 29.9 on IFEval (self-reported) [SMOLLM2-135M]; DGPT models will score lower.

## Failure signs
| Sign | Likely cause | Response |
|---|---|---|
| Never emits `<|im_end|>` | Stop token masked out | Check the mask test |
| Repeats the user turn | Loss on user tokens | Check the mask test |
| Base val bpb rises sharply | Forgetting | Mix 5% pretraining data; lower LR |
| Gibberish after a few tokens | LR too high | Use 3e-4 |
