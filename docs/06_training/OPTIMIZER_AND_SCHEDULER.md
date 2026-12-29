# Optimizer and Scheduler

## Purpose
Specify AdamW parameter groups and compare WSD with cosine.

## AdamW [Proposal]
| Group | Parameters | Weight decay |
|---|---|---|
| decay | All 2-D weight matrices: embedding (= head), wq, wk, wv, wo, FFN, message controller W_down / W_f / W_g | 0.01 |
| no_decay | RMSNorm and QK-norm gains, AttnRes queries and key-norm gains, message queries and key-norm gains, pass embeddings, gate biases, Parcae log_A / log_Δ / B | 0 |

- Groups are built from `named_parameters()`, which de-duplicates shared tensors (tied embedding, shared core) [NANOGPT]. An assertion checks the summed group sizes equal the unique parameter count from the calculator.
- Fused AdamW when available on CUDA.
- Optimizer state: 8 bytes per parameter (two fp32 moments) ≈ 231 MiB for S0.

## Weight decay value
SmolLM2-135M: 0.01 at LR 3e-3 [SMOLLM2-NANOTRON]. nanoGPT/GPT-2 presets: 0.1 at 6e-4 [NANOGPT]. In AdamW the per-step shrink is LR x wd: 3e-5 (SmolLM2) vs 6e-5 (nanoGPT). DGPT's LR range (1e-3 to 4e-3) is SmolLM2-like, so 0.01 is the closer analogue (D9).

## WSD vs cosine

| | Cosine (nanoGPT) | WSD (SmolLM2) |
|---|---|---|
| Shape | Warmup → cosine decay to min LR at a fixed end step | Warmup → constant → short decay (cooldown) |
| Final loss at a given length | Reference | Matches cosine; 1-sqrt cooldown slightly better than linear [WSD] |
| Changing the run length | Requires a new run | Branch the decay from any stable-phase checkpoint |
| LR sensitivity | Reference | Slightly lower; optimum ~half the cosine optimum in their study [WSD] |
| Fit for DGPT | Every stage would be a separate run | Pilots can be extended into meaningful runs |

**Decision:** WSD with 200 warmup steps, constant LR, then 1-sqrt decay to 0 over the last 20% of steps:

```latex
\eta(s) = \begin{cases}
\eta_{max}\, s / 200 & s < 200 \\
\eta_{max} & 200 \le s < 0.8\,S \\
\eta_{max}\,\big(1 - \sqrt{(s - 0.8S)/(0.2S)}\big) & 0.8\,S \le s \le S
\end{cases}
```

## Branching saves compute [Estimate]
A meaningful run (S = 9,155) can start from a pilot's stable-phase checkpoint if the pilot used the same LR and data order and saved its state at step 1,831 (80% of 2,289) before decaying. That saves ~240M tokens of compute per finalist (20% of a 1.2B run). Only the first seed can branch; the second seed is trained from scratch. This saving is **not** included in the budget estimates.

## Scheduler state
The schedule is a pure function of `(step, total_steps, η_max)`; the checkpoint stores those three values so resume reproduces the exact LR.
