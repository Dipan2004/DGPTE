# DGPT Cross-Pass Communication

## Purpose
Specify how information moves between passes in DGPT Loop: the bank, the learned-query read-out, the gated injection and the alternatives they are tested against.

## Research basis and status
- [Verified] Inkling 2 Mini: passes 2-3 receive a message from the previous pass; a learned gate initially blocks the entire message [INK-ANN]; `gate_rank` 64 [INK-CONFIG].
- [Finding, third-party docs] NeMo: a bank of "residual blocks the previous loop pass wrote"; per-layer queries `[4, hidden]` for attention Q, K, V and MoE inputs; a separate `MessageQueries` class holding two per core layer; `MessageController` = low-rank forget/gain gate over normalised destination and message [NEMO-INK-MODEL], [NEMO-INK-LAYERS].
- [Open] Read-out formula, query roles, gate activations and initial values (G-01 to G-04).

**Everything below is a DGPT proposal consistent with those facts, not a reproduction.**

## 1. Bank [Proposal]
For pass p, the bank holds 3 states at every position t:

```latex
\mathcal{B}_p = \{\, z_p^{(0)},\ z_p^{(4)},\ z_p^{(8)} \,\}
```

z_p^(0) is the pass input; z_p^(4) and z_p^(8) are the states after core layers 4 and 8. This matches NeMo's "residual blocks" with our 4-layer AttnRes blocks. Pass 1 has no incoming bank.

## 2. Read-out with learned queries [Proposal]
Each (core layer l, site j) owns a query q_{l,j} ∈ R^384 and a key-norm gain γ_{l,j}:

```latex
m_{l,j} = \sum_{i=1}^{3} \mathrm{softmax}_i\!\left( q_{l,j}^\top \, \gamma_{l,j} \odot \mathrm{rms}(b_i) \right) \mathrm{rms}(b_i), \qquad b_i \in \mathcal{B}_{p-1}
```

- Keys and values are RMS-normalised (values without gain), as AttnRes does with `attn_res_normalize_values`.
- Queries are zero-initialised: the first read is the uniform average of the 3 bank states.
- Computed in fp32 (3 sources, trivial cost).

## 3. Injection with a low-rank gate [Proposal]
The destination is the **normalised sublayer input** h (the tensor that feeds `Wq/Wk/Wv` or the FFN), not the residual stream, so messages change what a sublayer computes without writing into the residual directly.

```latex
u = W_{down}\,[\,\mathrm{rms}(h);\ \mathrm{rms}(m)\,] \in \mathbb{R}^{r}, \quad
f = 2\,\sigma(W_f u + b_f), \quad g = W_g u + b_g, \quad
h' = f \odot h + g \odot m
```

| Parameter | Shape | Init |
|---|---|---|
| W_down | r x 2d | N(0, 0.02) |
| W_f, W_g | d x r | 0 |
| b_f, b_g | d | 0 |

At step 0: f = 2σ(0) = 1 and g = 0 exactly, so h' = h (gate closed, as Inkling describes). Gradients reach W_g immediately because u ≠ 0. f is bounded in (0, 2) so the destination can be suppressed or amplified; g is unbounded but multiplies an RMS-normalised message.

| Setting | L6 | L9 |
|---|---|---|
| Sites per core layer | 2 (attention input, FFN input) | 4 (Q, K, V inputs, FFN input) |
| Rank r | 16 | 8 |
| Controller parameters | 405,504 | 417,792 + queries/norms |

## 4. Alternatives considered
| Option | Description | Cost | Status |
|---|---|---|---|
| Simple hidden-state recurrence | Next pass starts from previous output (carry) | 0 params | Tested: L1, L4, L7 |
| Stable injection (Parcae) | h ← Ā⊙h + B̄⊙e + R(h) | 1,152 params | Tested: L1b |
| Gated messages, no learned query (fixed: last state of previous pass) | Gate only | ~400k | Not tested separately; the zero-init query starts as a fixed uniform read |
| Ungated messages (vector gain) | h' = h + g ⊙ m, g zero-init | 6,144 | Tested: L8 |
| Learned-query gated messages | This design | ~418k | L3, L5, L6, L9 |
| Attention-based retrieval across positions of the previous pass | Cross-attention from pass p to all positions of pass p-1 | +1 attention per core layer; doubles attention FLOPs | Rejected: must be causally masked, adds a confound and FLOPs that Standard does not get |

## 5. Causality
All reads are at the same position t; the bank at t depends only on tokens ≤ t (each state is a causal function). No pooling across positions → causality preserved. Covered by the perturbation test for L3, L5-L9.

## 6. Cost [Estimate]
Reads per token: 2 passes x 8 layers x 2 sites = 32. FLOPs: L3 0.4062 vs L2 0.4011 GFLOP/token (+1.3%). Activations: ~18·d bytes per read per token, ≈3.4 GiB at micro-batch 16 (one reason L6 uses micro-batch 8).

## Risks
- The gate may stay closed (passes 2-3 become useless): monitored via mean |g| per layer.
- An unbounded g could amplify noise: monitored; if needed, switch to g = tanh(·) (a one-line change recorded as a new arm).

## Open questions
G-01 to G-04. If NeMo's source shows a different read-out or gate form, add it as a new arm rather than silently changing L6.
