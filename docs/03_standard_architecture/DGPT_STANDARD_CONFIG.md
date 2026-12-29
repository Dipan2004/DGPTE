# DGPT Standard Configuration

## Purpose
Human-readable mirror of `configs/standard/dgpt_standard_30m.yaml`. The YAML is authoritative; `scripts/validation/validate_configs.py` checks it against `schemas/model_config.schema.json`, and `dgpt_calc.py --selftest` checks the parameter count.

## Model
| Key | Value | Notes |
|---|---|---|
| `type` | standard | |
| `vocab_size` | 16,384 | D1 |
| `d_model` | 384 | |
| `n_layers` | 16 | |
| `n_heads` / `n_kv_heads` / `head_dim` | 6 / 2 / 64 | n_heads x head_dim = d_model |
| `ffn_type` / `ffn_dim` | swiglu / 960 | |
| `norm` / `norm_eps` | rmsnorm / 1e-5 | |
| `qk_norm` | true | |
| `positional` / `rope_theta` | rope / 10,000 | |
| `context_length` | 1,024 | D3 |
| `tie_embeddings` | true | |
| `logit_softcap` | 30.0 | |
| `bias` / `dropout` | false / 0.0 | |
| `attnres.enabled` | false | true only in arm S1 |

## Training (shared by every arm)
| Key | Value | Document |
|---|---|---|
| `precision` | fp16_amp (GradScaler) | `MIXED_PRECISION_STRATEGY.md` |
| `optimizer`, `betas`, `eps` | AdamW, (0.9, 0.95), 1e-8 | `OPTIMIZER_AND_SCHEDULER.md` |
| `weight_decay` | 0.01 | D9 |
| `lr_sweep` | 1e-3, 2e-3, 4e-3 | `TRAINING_HYPERPARAMETERS.md` |
| `schedule` | WSD; warmup 200 steps; decay over last 20%; 1-sqrt shape; min LR 0 | |
| `grad_clip` | 1.0 | |
| `global_batch_sequences` | 128 (131,072 tokens) | `TRAINING_HYPERPARAMETERS.md` |
| `micro_batch_sequences` | 16 (Standard); Loop overrides to 8 | `GPU_MEMORY_ESTIMATES.md` |
| `seed` | 1337 | `REPRODUCIBILITY.md` |

Gradient accumulation = 128 / (2 GPUs x micro-batch) = 4 for Standard, 8 for Loop.

## Validity rules (enforced)
- `n_heads % n_kv_heads == 0`, `n_heads * head_dim == d_model`, `head_dim` even (RoPE).
- `vocab_size ≤ 65,535` (uint16 shards) and a multiple of 64.
- `global_batch_sequences % (2 * micro_batch_sequences) == 0`.
- Estimated peak memory at the configured micro-batch ≤ 15 GiB.
