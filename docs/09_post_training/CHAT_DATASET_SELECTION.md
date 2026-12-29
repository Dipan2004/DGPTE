# Chat Dataset Selection

## Purpose
Select SFT (and later preference) data appropriate for a 30M model.

| Dataset | Size | Licence | Suits 30M? | Decision |
|---|---|---|---|---|
| smol-smoltalk | ~485k rows (460k train, 24k test) | Apache-2.0 | Yes: shorter Magpie-Ultra conversations, less task-specific data, no function calling, no advanced math, made for SmolLM2-135M/360M [SMOL-SMOLTALK] | **Use** |
| SmolTalk (full) | Larger; includes function calling and math | Not re-checked | Too demanding for 30M | Not used |
| UltraFeedback binarized | Preference pairs | Not re-checked | Long responses; used by SmolLM2 for DPO | Deferred with DPO (D8) |

## smol-smoltalk composition [Finding]
Sources include smol-magpie-ultra-short, self-oss-instruct, openhermes-50k, smol-constraints, smollm-rewrite-30k and smol-summarize-20k; English; synthetic.

## Preparation
1. Apply the chat template; tokenize with the DGPT tokenizer.
2. Drop conversations > 1,024 tokens; report counts per source subset.
3. Decontaminate against chat evaluation prompts (13-gram).
4. Keep the official test split as the SFT validation set.

## Risks
Synthetic conversations from larger models carry their style and errors; a 30M model will imitate format more than content. Evaluation focuses on format and basic helpfulness accordingly.
