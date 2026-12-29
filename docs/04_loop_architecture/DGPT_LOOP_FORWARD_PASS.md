# DGPT Loop Forward Pass

## Purpose
Tensor-level forward pass for L6 and the per-arm differences. Notation as in `../03_standard_architecture/DGPT_STANDARD_FORWARD_PASS.md`; `Layer(x, msg, sources)` is the shared layer with optional message injection and AttnRes.

## L6 pseudocode (specification, not implementation)

```python
x = embed[ids]                                   # B x T x d, fp32
blocks = [x]                                     # AttnRes block summaries (embedding block)
x = run_layers(prelude, x, visible=blocks)       # 4 layers = 1 AttnRes block; appends prelude block
e = rms_norm(x) * g_prelude                      # Parcae prelude norm
prev_bank = None
for p in range(3):                               # fixed 3 passes
    z = e + pass_emb[p]                          # restart (L6); carry: z = last pass output
    bank = [z]                                   # bank of this pass: pass input + every 4 core layers
    pass_blocks = []                             # AttnRes blocks of this pass
    for l, layer in enumerate(core):             # the SAME 8 modules every pass
        msgs = None if prev_bank is None else read_messages(l, prev_bank)   # 2 messages, B x T x d
        z = layer(z, msgs=msgs, visible=blocks[:2] + pass_blocks)          # embedding + prelude + current pass
        if (l + 1) % 4 == 0:
            bank.append(z); pass_blocks.append(close_block(z))
    blocks += pass_blocks                        # coda will see all passes
    prev_bank = bank
x = run_layers(coda, z, visible=blocks)          # coda attends over all 8 blocks + embedding
x = rms_norm(x) * g_final
loss = chunked_softcap_cross_entropy(x, embed, targets)
```

## Inside a core layer with messages (2 sites)

| # | Step | Shape |
|---|---|---|
| 1 | AttnRes input mix: `x_in = mix(visible sources + partial block)` | B x T x d |
| 2 | `h = rmsnorm(x_in) * g_attn` | B x T x d |
| 3 | If messages: `h = f1 ⊙ h + g1 ⊙ m1` (controller 1) | B x T x d |
| 4 | Attention as in Standard (QK-norm, RoPE, SDPA causal) → `a` | B x T x d |
| 5 | `partial = partial + a` | |
| 6 | AttnRes input mix for the FFN sublayer → `y_in`; `h2 = rmsnorm(y_in) * g_ffn` | B x T x d |
| 7 | If messages: `h2 = f2 ⊙ h2 + g2 ⊙ m2` (controller 2) | |
| 8 | `partial = partial + SwiGLU(h2)` | |

With 4 sites (L9), step 3 becomes three separate mixes producing `h_q`, `h_k`, `h_v`, which feed `Wq`, `Wk`, `Wv` respectively.

## Per-arm differences
| Arm | Pass input `z` | Messages | AttnRes |
|---|---|---|---|
| L1 | pass 1: prelude output (no norm); later: previous pass output | none | none (plain residuals) |
| L1b | `h ← Ā⊙h + B̄⊙e + R(h)` where R returns the core stack's update (output − input) | none | none |
| L2 | `e` every pass (passes 1-2 cannot affect the output: sanity control) | none | none |
| L3 | `e` | yes | none |
| L4 | carry | none | yes |
| L5 | `e` | yes | yes |
| L6 | `e + pass_emb[p]` | yes | yes |
| L7 | carry + `pass_emb[p]` | yes | yes |
| L8 | as L6 | vector gain: `h = h + g ⊙ m`, g zero-init | yes |
| L9 | as L6 | 4 sites | yes |

## Correctness requirements
1. `core` is one `nn.ModuleList` of 8 layers, built once and iterated in every pass. No `deepcopy`, no `ModuleList([layer] * 3)`.
2. RoPE positions are identical in every pass (the same tokens at the same positions).
3. Messages and AttnRes read states at the **same position** only; no operation pools over the sequence axis.
4. Only the coda output reaches the head. No per-pass auxiliary losses in v1.
5. L2's passes 1-2 have no path to the loss; under DDP their parameters still receive gradient from pass 3 (shared weights), so DDP works without `find_unused_parameters`. Pass embeddings 1-2 would be unused in L2, which is why L2 has `pass_embedding: false`.
