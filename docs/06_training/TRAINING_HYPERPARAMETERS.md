# Training Hyperparameters

## Purpose
Every training hyperparameter with its value, source and reason.

| Hyperparameter | Value | Source / reason |
|---|---|---|
| Peak LR | Sweep {1e-3, 2e-3, 4e-3} | SmolLM2-135M used 3e-3 at 1M tokens/step [SMOLLM2-NANOTRON]; our batch is 8x smaller, so the optimum may be lower; nanoGPT's baby GPT (d 384) used 1e-3 [NANOGPT] |
| Min LR | 0 | SmolLM2 decays to 0 |
| Warmup | 200 steps (26.2M tokens) | 8.7% of a pilot, 2.2% of a 1.2B run |
| Decay | Last 20% of steps, 1-sqrt shape | SmolLM2 uses 20% linear; 1-sqrt beats linear [WSD] |
| Global batch | 128 sequences x 1,024 = 131,072 tokens | Enough optimizer steps at small budgets: 2,289 steps for 300M, 9,155 for 1.2B. SmolLM2's 1M-token batch would give only 286 steps for a pilot |
| Micro-batch per GPU | Standard 16; Loop 8 | Memory estimates: S0 6.45 GiB, L6 9.55 GiB; L6 at 16 ≈ 17.5 GiB (does not fit) |
| Gradient accumulation | Standard 4; Loop 8 (2 GPUs) | 128 / (2 x micro-batch) |
| Sequence length | 1,024 | D3 |
| Weight decay | 0.01, on 2-D weight matrices only | SmolLM2-135M official value (D9); norms, gains, queries, pass embeddings, biases excluded |
| Betas / eps | (0.9, 0.95) / 1e-8 | SmolLM2 and nanoGPT |
| Gradient clip | 1.0 (global L2 norm, after GradScaler unscale) | SmolLM2, nanoGPT |
| Dropout | 0.0 | Single pass over data |
| Precision | fp16 autocast + GradScaler (init scale 2^16, growth interval 2,000) | T4 |
| Seed | 1337 (+ seed index for repeat seeds) | `REPRODUCIBILITY.md` |
| Eval interval | 250 steps on a fixed 2M-token val subset; full 10M val at each checkpoint and at the end | |
| Checkpoint interval | Wall-clock ≤ 10 minutes (≈ 250 S0 steps or 130 L6 steps at the low throughput estimate) plus every eval | `CHECKPOINT_AND_RESUME.md` |

## LR sweep protocol
1. For each family (Standard: S0; Loop: L6), run each LR for 100M tokens (763 steps) with the full WSD shape scaled to that length.
2. Pick the LR with the lowest final val bpb. Ties within 0.005 bpb → pick the lower LR (safer at longer horizons).
3. All Loop arms use the L6-chosen LR; R32 uses the Standard LR. Using one LR per family is a cost compromise; it slightly favours L6 among Loop arms (recorded as a limitation).
4. Optional (D9 check): repeat the winning LR with weight decay 0.1 for S0 only.

## Steps per stage
| Stage | Tokens | Steps |
|---|---|---|
| Debug | 20M | 153 |
| LR sweep point | 100M | 763 |
| Pilot | 300M | 2,289 |
| Meaningful | 1.2B | 9,155 |
| Equal-compute Standard | 2.24B | 17,066 |
