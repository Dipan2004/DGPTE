# GPU Memory Estimates

## Purpose
Estimate peak training memory per T4, component by component, so micro-batch sizes are chosen before the first run. **All values are estimates** from `research/calculations/dgpt_calc.py`; Phase 2 replaces them with measurements.

## Model of memory [Estimate]
Peak = (static + activations + logits + attention temporaries + CUDA context) x 1.10 fragmentation.

| Component | Formula | S0 | L6 |
|---|---|---|---|
| Weights (fp32) | 4N | 0.11 GiB | 0.11 GiB |
| Gradients (fp32) | 4N | 0.11 GiB | 0.11 GiB |
| AdamW moments (fp32) | 8N | 0.23 GiB | 0.23 GiB |
| Autocast fp16 weight copies | 2N | 0.06 GiB | 0.06 GiB |
| Activations saved for backward | tokens x bytes/token/application x applications | see below | see below |
| Logits + softcap + fp32 loss + grad | 12 bytes x V per token in the live chunk | chunked: 0.38 GiB | chunked: 0.38 GiB |
| SDPA temporaries | memory-efficient kernel: O(T) per head (≈ 0) | ≈ 0 | ≈ 0 |
| CUDA context, cuBLAS workspace | assumption | 0.6 GiB | 0.6 GiB |

Activation bytes per token per layer application (fp16 activations, fp32 residual stream, K/V expanded for SDPA): attention ≈ 7,960 bytes; FFN ≈ 9,984 bytes; AttnRes ≈ 4,608 bytes when enabled. Loop messages add ≈ 18·d = 6,912 bytes per read (32 reads per token in L6).

## Results (context 1,024)

| Arm | Micro-batch | Loss | Static | Activations | Logits | Peak | Fits 15 GiB |
|---|---|---|---|---|---|---|---|
| S0 | 8 | chunked | 0.51 | 2.19 | 0.38 | 4.04 | yes |
| **S0** | **16** | **chunked** | 0.51 | 4.38 | 0.38 | **6.45** | **yes** |
| S0 | 16 | full logits | 0.51 | 4.38 | 3.00 | 9.34 | yes |
| S0 | 32 | chunked | 0.51 | 8.76 | 0.38 | 11.27 | yes |
| **L6** | **8** | **chunked** | 0.52 | 7.19 | 0.38 | **9.55** | **yes** |
| L6 | 16 | chunked | 0.52 | 14.39 | 0.38 | 17.46 | **no** |
| R32 | 16 | chunked | 0.91 | 8.76 | 0.38 | 11.71 | yes |

All values in GiB. If SDPA falls back to the math kernel, S0 at micro-batch 16 adds ≈ 3.0 GiB of stored attention scores (peak ≈ 9.75 GiB, still fits); L6 would add proportionally more.

## Context-length trade-off
At a fixed 16,384 tokens per micro-batch, peak memory barely changes with context (the memory-efficient kernel stores no T x T matrix), but compute does: attention is 9% of S0's training FLOPs at 512, 17% at 1,024 and 29% at 2,048.

## Recommendations
1. Standard micro-batch 16, Loop micro-batch 8; global batch 128 sequences in both.
2. Chunked LM head + loss (2,048 tokens) in both models: saves ~2.6 GiB at micro-batch 16.
3. Activation checkpointing is not needed at these settings; keep it available as a fallback (≈ 30% throughput cost).
4. Measure in Phase 2: `torch.cuda.max_memory_allocated()` and `max_memory_reserved()` after 20 steps, per arm; update this table.

## Limitations
The per-tensor activation model is an approximation; autograd may keep extra intermediates (RoPE, QK-norm, softcap) or fewer (in-place ops). Treat ±30% as the expected error.
