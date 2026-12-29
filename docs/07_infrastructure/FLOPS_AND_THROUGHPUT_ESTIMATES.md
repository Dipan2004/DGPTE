# FLOPs and Throughput Estimates

## Purpose
Per-token FLOPs (exact under stated conventions) and throughput (estimated from an assumed utilisation band).

## FLOP convention
Forward FLOPs per token:

```latex
F_{fwd} = 2\,P_{matmul}\,A + 2\cdot 2\cdot \tfrac{T}{2}\,(H_q D_h)\,A + 2\,d\,V + F_{mix}
```

P_matmul = matmul parameters per layer (1,499,136), A = layer applications, T = context (causal average T/2 keys per query), F_mix = AttnRes and message mixing. Training = 3 x forward (backward ≈ 2 x forward). This is the PaLM / nanoGPT `estimate_mfu` convention [NANOGPT].

| Arm | Forward GFLOP/token | Training GFLOP/token | Ratio to S0 |
|---|---|---|---|
| S0 | 0.0731 | 0.2194 | 1.00 |
| L1 (plain loop) | 0.1337 | 0.4011 | 1.83 |
| L6 | 0.1363 | 0.4089 | 1.86 |
| R32 | 0.1337 | 0.4011 | 1.83 |

The ratio is below 2 because the LM head (17% of S0's forward FLOPs) runs once in every model.

## Throughput [Estimate]
Assumed model FLOPs utilisation (MFU) of 10-25% of the T4's 65 TFLOPS fp16 peak, and 90% two-GPU scaling:

| Arm | Tokens/s on 2 x T4 | Seconds per optimizer step (131,072 tokens) |
|---|---|---|
| S0 | 53,000-133,000 | 1.0-2.5 |
| L6 | 29,000-72,000 | 1.8-4.6 |
| R32 | 29,000-73,000 | 1.8-4.5 |

Why such a low MFU band: d = 384 matrices are small, so kernel-launch overhead and memory bandwidth dominate; the 65 TFLOPS peak is reached only by large fp16 GEMMs. This band is a planning assumption (G-08), not a measurement.

## How to measure (Phase 2)
`bench`-style script (pattern from nanoGPT's `bench.py`): 50 warm-up steps, then 100 timed steps per arm, report tokens/s, MFU against 65 TFLOPS and peak memory, with and without `torch.compile`. Update the calculator constants `MFU_LOW`/`MFU_HIGH` to bracket the measurements.
