# Source note: SmolLM2-135M official training configuration

- **Source:** SMOLLM2-NANOTRON, file `135M/final/config.yaml`
- **Accessed:** 2026-12-25 (WebFetch summary)

| Field | Value |
|---|---|
| learning_rate | 0.003 |
| lr_warmup_steps | 2000 |
| lr_decay_starting_step / lr_decay_steps | 1,600,000 / 400,000 |
| lr_decay_style / min_decay_lr | linear / 0 |
| weight_decay | 0.01 |
| adam_beta1 / adam_beta2 / adam_eps | 0.9 / 0.95 / 1e-8 |
| clip_grad | 1.0 |
| init std | 0.041666… |
| sequence_length | 2048 |
| micro_batch_size x dp x accumulation | 8 x 64 x 1 = 512 sequences |
| train_steps | 2,000,000 |
| rope_theta / max_position_embeddings | 10000.0 / 2048 |
| tie_word_embeddings | true |
| dtype | bfloat16 |
| dataset | folder `datasets/smollm2-corpus`, weight 1.0 (mixture not visible) |

## Differences from earlier DGPT notes
- Weight decay is 0.01 (earlier DGPT report used 0.1 and said it followed SmolLM2): corrected (D9).
- The HF `config.json` lists rope_theta 100,000 and 8,192 positions: likely a later context-extension stage (not confirmed).
- Earlier, the 3e-3 LR came from a third-party copy; now confirmed in the official file.
