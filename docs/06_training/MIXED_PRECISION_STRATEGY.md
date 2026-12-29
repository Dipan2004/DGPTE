# Mixed Precision Strategy

## Purpose
Specify fp16 training on T4 safely.

## Research basis
T4: 65 TFLOPS fp16 mixed precision, 8.1 TFLOPS fp32, Turing tensor cores [T4-SPEC]; bf16 requires Ampere or newer (flash-attention README) [FA-REPO]; nanoGPT's AMP pattern [NANOGPT]; OpenMythos's missing GradScaler [OPENMYTHOS].

## Design [Proposal]
| Element | Choice |
|---|---|
| Autocast | `torch.autocast("cuda", dtype=torch.float16)` around forward and loss |
| Master weights | fp32 parameters and AdamW states |
| Loss scaling | `torch.amp.GradScaler("cuda")`, dynamic; state saved in checkpoints |
| Order per step | `scaler.scale(loss).backward()` per micro-batch → `scaler.unscale_(opt)` → clip 1.0 → `scaler.step(opt)` → `scaler.update()` → `zero_grad(set_to_none=True)` |
| Kept in fp32 | RMSNorm statistics, softmax inside SDPA, AttnRes and message mixing, logits after softcap for the loss, cross-entropy, residual stream |
| Logit bound | Softcap 30 keeps logits well inside fp16 range |
| Attention bound | QK-norm bounds scaled attention logits by 8 at init |

## Why not alternatives
| Option | Reason |
|---|---|
| bf16 | Not supported on T4 |
| Pure fp32 | ~8x lower peak throughput (8.1 vs 65 TFLOPS) |
| fp16 without GradScaler (OpenMythos) | Small gradients underflow to zero |
| fp8 / NVFP4 (Inkling) | Not available on Turing |

## Monitoring
Scaler scale and number of skipped steps logged every step; > 1% skipped steps over 1,000 steps triggers investigation.
