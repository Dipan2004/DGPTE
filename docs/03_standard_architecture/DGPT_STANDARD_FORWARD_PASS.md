# DGPT Standard Forward Pass

## Purpose
Tensor-level specification of the forward pass, so the implementation can be checked line by line. B = micro-batch, T = sequence length (≤ 1,024), d = 384, Hq = 6, Hk = 2, Dh = 64, F = 960, V = 16,384.

## Steps

| # | Operation | Output shape | dtype under autocast |
|---|---|---|---|
| 1 | `x = embed[ids]` | B x T x d | fp32 (parameter dtype) |
| 2 | For each of 16 layers: |  |  |
| 2a | `h = rmsnorm(x) * g_attn` | B x T x d | fp32 compute, cast to fp16 at the linear |
| 2b | `q = h Wq`, `k = h Wk`, `v = h Wv` | B x T x 384, B x T x 128, B x T x 128 | fp16 |
| 2c | reshape: q → B x Hq x T x Dh; k, v → B x Hk x T x Dh | | fp16 |
| 2d | `q = rmsnorm_head(q) * g_q`, `k = rmsnorm_head(k) * g_k` | same | norm in fp32 |
| 2e | RoPE on q and k with positions `start_pos .. start_pos+T-1` | same | fp32 rotation, back to fp16 |
| 2f | GQA: expand k, v from 2 to 6 heads (repeat each KV head 3 times) unless the SDPA backend accepts `enable_gqa` | B x 6 x T x 64 | fp16 |
| 2g | `a = SDPA(q, k, v, is_causal=True)` (scale 1/sqrt(64)) | B x 6 x T x 64 | fp16, softmax accumulates in fp32 inside the kernel |
| 2h | `x = x + reshape(a) Wo` | B x T x d | fp32 residual stream |
| 2i | `h = rmsnorm(x) * g_ffn` | B x T x d | |
| 2j | `x = x + (silu(h Wgate) ⊙ (h Wup)) Wdown` | B x T x d | fp16 matmuls, fp32 add |
| 3 | `x = rmsnorm(x) * g_final` | B x T x d | |
| 4 | Training: chunked over 2,048-token slices: `z = x E^T`; `z = 30·tanh(z/30)`; cross-entropy vs targets in fp32 | scalar | fp32 loss |
| 5 | Inference: logits only for the last position | B x 1 x V | |

## Loss
Targets are the input shifted by one token, prepared by the data loader (`y[t] = ids[t+1]`). Positions with target -100 are ignored (SFT masks, padding). Reported loss is the token-mean cross-entropy in nats; evaluation also reports bits per byte (`docs/06_training/LOSS_AND_EVALUATION.md`).

## Causality
Only step 2g mixes positions, and it is causal by `is_causal=True`. RoPE, norms and FFN are per-position. Test: perturb token t+1 and assert logits at 0..t are unchanged (`docs/10_implementation_blueprint/TESTING_STRATEGY.md`).

## Notes
- `is_causal=True` must not be combined with an explicit mask (PyTorch raises an error if both are set [TORCH-SDPA]). In cached decoding with T = 1, `is_causal=False` is used because the single query may attend to every cached key.
- The residual stream stays fp32 because embedding and parameters are fp32 and autocast only casts matmul inputs.
