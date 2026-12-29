# DGPT Loop Inference Design

## Purpose
Specify cached generation for the Loop, its cost relative to Standard, and how pass counts behave at inference.

## KV cache [Proposal]
Attention in every layer application needs its own keys and values, because a shared core layer sees different inputs in different passes. Cache key = (layer, pass):

| Part | Caches |
|---|---|
| Prelude | 4 |
| Core | 8 layers x 3 passes = 24 |
| Coda | 4 |
| **Total** | **32** (Standard: 16) |

Per token: 32 x 2 (K, V) x 2 heads x 64 x 2 bytes = **16 KiB** (Standard 8 KiB); 16 MiB per 1,024-token sequence.

## What does not need caching
Messages and AttnRes mix states **at the same position**. During decoding, the new token's bank and block summaries are produced within its own forward pass, so no per-position message or block state needs to be stored for earlier tokens. (Earlier tokens affect the new one only through attention, which is cached.)

## Decode step
1. Prelude (4 cached attentions) → e.
2. For p = 1..3: core layers with cache keys (l, p); messages from this token's pass p-1 bank.
3. Coda (4 cached attentions), AttnRes over this token's blocks.
4. Final norm, head, softcap, sample.

Compute per generated token: 32 layer applications (2x Standard), plus negligible mixing.

## Pass count at inference
- The model is trained with exactly 3 passes. Default inference uses 3.
- As a **diagnostic** only, evaluation may run 2 or 4 passes (recomputing without a cache) to test overthinking or extrapolation. Using pass 4 requires a pass embedding for p = 4, which does not exist; for that diagnostic the last pass embedding is reused, and results are labelled as out-of-distribution.
- Variable-pass serving (Huginn-style) needs random-depth training and is out of scope.

## Tests
- Cached vs uncached greedy generation equal for 64 tokens (fp32, CPU), for L6, L7, L9.
- Cache-key uniqueness: a test asserts no two (layer, pass) pairs share a cache tensor.
- Causality perturbation test also run through the cached path.

## Packaging
Same as Standard (`../03_standard_architecture/DGPT_STANDARD_INFERENCE_DESIGN.md`), plus Loop fields in `config.json`. Shared core weights are stored once; `safetensors.torch.save_model` handles the tied embedding.
