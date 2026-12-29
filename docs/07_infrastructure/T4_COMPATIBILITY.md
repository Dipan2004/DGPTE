# T4 Compatibility

## Purpose
Feature-by-feature compatibility of the DGPT design with the NVIDIA T4 (Turing, compute capability 7.5).

| Feature | T4 support | Source | DGPT decision |
|---|---|---|---|
| fp16 tensor cores | Yes, 65 TFLOPS mixed precision | [T4-SPEC] | Train in fp16 autocast |
| fp32 | 8.1 TFLOPS | [T4-SPEC] | Master weights and reductions only |
| bf16 | No (Ampere or newer) | [FA-REPO] | Not used; GradScaler required |
| FlashAttention-2 | No (Ampere, Ada, Hopper only; Turing pointed to a separate repo) | [FA-REPO] | Not used |
| PyTorch SDPA memory-efficient backend | Yes (xFormers-derived kernel) | [TORCH-SDPA] | Default attention path |
| SDPA `enable_gqa` | Documented for FlashAttention, cuDNN, math and memory-efficient on NVIDIA CUDA; experimental | [TORCH-SDPA] | Used only if the smoke test confirms the memory-efficient backend runs with it; otherwise expand K/V |
| cuDNN attention | Not established for sm_75 | — | Not relied upon |
| fp8 / NVFP4 / MXFP8 | No | — | Not applicable |
| NCCL over PCIe (2 GPUs) | Yes | — | DDP |
| `torch.compile` (Triton) | Expected to work on sm_75; not verified for this model | — | Optional; tested in smoke test; never required |
| Memory | 16 GB GDDR6, 320+ GB/s | [T4-SPEC] | Micro-batch 16 (Standard), 8 (Loop) |

## Smoke-test checks (Phase 2)
1. `torch.cuda.get_device_capability() == (7, 5)`.
2. Force each SDPA backend with `torch.nn.attention.sdpa_kernel` and record which ones run for fp16 + causal + GQA at B = 16, T = 1,024, Hq = 6, Hk = 2, Dh = 64, and the peak memory of each.
3. Confirm GradScaler skips no more than a handful of steps in the first 500.
4. Measure tokens/s with and without `torch.compile`.
