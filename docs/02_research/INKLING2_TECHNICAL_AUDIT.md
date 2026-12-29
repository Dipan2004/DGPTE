# Inkling 2 Mini Technical Audit

## Purpose
Establish exactly what is known, and what is not, about Inkling 2 Mini's looping architecture, so DGPT Loop never presents a guess as a reproduction.

## Scope
Layout, passes, cross-pass communication, gates, Attention Residuals, attention, MoE and other components. Training results only as developer-reported context.

## Research basis
[INK-ANN] announcement, [INK-CARD] model card, [INK-CONFIG] config.json, [INK-REPO] file list, NVIDIA NeMo AutoModel API docs [NEMO-INK-LAYERS], [NEMO-INK-MODEL], Raschka's gallery [RASCHKA-INK] (secondary).

**Primary-source gap:** Thinking Machines ships no modeling code [INK-REPO]. The only implementation-level description found is NVIDIA's NeMo AutoModel documentation, which is a third-party implementation, read through API docstrings, not source code.

## 1. Verified facts

| Detail | Value | Source | Level |
|---|---|---|---|
| Layers | 24 decoder layers; hidden 2,304 | INK-CARD, INK-CONFIG | Primary-summarised |
| Loop | `core_start` 6, `core_end` 18, `num_passes` 3: layers 6-17 run 3 times; 48 layer applications per token | INK-CONFIG, INK-CARD | Primary-summarised |
| Split | 6 before / 12 looped / 6 after (inferred from core_start/core_end; the card does not name prelude/coda) | INK-CONFIG | Inference |
| Pass start | Every pass starts from the output of the first block (prelude) | INK-ANN | Primary-summarised |
| Gate behaviour | Initially blocks the entire message; each loop starts like a non-looping model, then message gain grows | INK-ANN | Primary-summarised |
| Gate config | `gate_rank` 64, `use_gate_bias` true, `is_varloop` false | INK-CONFIG | Primary-summarised |
| Attention Residuals | Used; `n_layers_per_attn_res_block` 6; `attn_res_normalize_values` true | INK-ANN, INK-CONFIG | Primary-summarised |
| Attention | 24 Q / 8 KV heads, head dim 128; 20 of 24 layers sliding-window (1,024), layers 5, 11, 17, 23 not listed as local | INK-CONFIG | Primary-summarised |
| Attention extras | Sigmoid output gate on attended heads; value norm without gain; per-head L2 clipping (`qk_l2_clip_threshold`); relative-position bias (`d_rel` 16); no RoPE field in `text_config` | INK-CONFIG, NEMO-INK-LAYERS | Primary-summarised |
| MoE | 128 routed experts, top-8, no shared experts, expert FFN 1,152, route scale 8; pruned from 384 experts mid-training | INK-CONFIG, INK-ANN | Primary-summarised |
| Other | MTP head (3 layers); final logit softcap 30; MoE gate/up softcaps 4 / 25; vision encoder 23 layers; 1M context; vocab 201,024 padded | INK-CONFIG | Primary-summarised |
| Parameters | 26.4B total; 3.4B active per token with one pass; ~1.0B more per extra pass; 5.4B weight activations with 3 passes | INK-CARD | Primary-summarised |

## 2. What NeMo's implementation documentation says about messages

| NeMo element | Docstring content (as summarised) | Source |
|---|---|---|
| `MessageQueries(hidden_size, core_layers)` | FP32 owner of the cross-pass queries, **two per loop core layer**; returns `[2 x core_layers, hidden]` | NEMO-INK-LAYERS |
| Layer `forward(message_queries=…)` | "FP32 tensor of shape **[4, hidden]** with this layer's queries for the attention **Q, K, V and MoE inputs**" | NEMO-INK-MODEL |
| `bank` | "Residual blocks the previous loop pass wrote"; None in the first pass and outside the core | NEMO-INK-MODEL |
| `MessageController(hidden_size, rank)` | Low-rank gate that mixes a message from the previous pass into **one layer input**: "Keep part of the destination and add part of the message, per channel and token." Weights: `down [rank, 2·hidden]` over both normalised inputs, `gain [hidden, rank]` (message gate), `forget [hidden, rank]` (destination gate) | NEMO-INK-LAYERS |
| `residual_mix(state, queries, normalize_values)` | Mixes depth sources per token in FP32; one or three pseudo-queries | NEMO-INK-LAYERS |
| Other names | `message_kv_queries`, `output_query`, `reuse_attention_on_recompute`: types only, no description | NEMO-INK-MODEL |
| Restart rule | "A later loop pass restarts from the state that…" (docstring truncated in the retrieved copy) | NEMO-INK-MODEL |

### Interpretation [Hypothesis, not verified]
The most consistent reading is: in passes 2 and 3, each core layer reads messages from a bank of the previous pass's AttnRes residual blocks, using learned queries in a depth-wise softmax (the same `residual_mix` machinery as AttnRes). Messages are injected separately into the inputs that form Q, K, V and the MoE input, each through a low-rank forget/gain controller. The "two per core layer" `MessageQueries` may correspond to `message_kv_queries` or to a different role; **the docs do not say**. The count of queries per layer (2 vs 4) is therefore **unresolved**.

## 3. Unavailable details (state as unknown, do not fill in)
1. The exact read-out formula (softmax temperature, key normalisation, value normalisation for messages).
2. What each of the "two per core layer" queries does, and how they relate to the 4 per-layer queries.
3. Gate initial values (only the behaviour "initially blocks the entire message" is stated) and the activation used for gain/forget.
4. Whether the forget gate can exceed 1 or is bounded.
5. The restart rule's full text.
6. How AttnRes blocks span the pass boundary.

## 4. Developer-reported results [Finding, not independent]
- Looping the middle 12 layers beat looping the last 12 on 27 of 28 evaluations; at step 2,000 the middle loop was estimated at 1.51-1.91x compute-equivalent gain vs 1.24-1.36x [INK-ANN].
- The non-looped model cost 7.5% less to train; the looped model was described as over 50% more compute-efficient [INK-ANN].
- A variable-loop research model (1-5 passes) improved from 1 to 3 passes, then roughly flattened [INK-ANN].

## 5. Consequences for DGPT

| Inkling element | DGPT Loop | Status |
|---|---|---|
| 25 / 50 / 25 split, 3 passes | 4 / 8 / 4, 3 passes | Adopted (structure verified) |
| Restart from prelude output | `pass_state: restart` (L3, L5, L6) vs carry (L7) | Adopted and ablated |
| Gate fully closed at init | g = 0, f = 1 exactly | Behaviour verified; exact form is a DGPT proposal |
| Low-rank forget/gain controller | Rank 16 per site | Structure from NeMo; rank scaled; proposal |
| Bank of previous-pass residual blocks | 3 sources: pass input + after core layers 4 and 8 | Proposal consistent with NeMo |
| Query sites: 2 or 4 per layer | 2 sites in L6; 4 sites (Q, K, V, FFN) in L9 | Open; ablated |
| Block AttnRes (6 of 24 layers) | Blocks of 4 of 16 | Adopted, scaled; ablated (L4, L5, S1) |
| GQA | Yes | Adopted |
| Sliding window, relative-position bias, output gate, value norm, L2 clip, MTP, MoE, NVFP4 | Not used | Deferred: see `DGPT_LOOP_ABLATIONS.md` |
| Logit softcap 30 | Used in both models | Adopted |

**DGPT Loop is "Inkling-inspired", not an Inkling reproduction.** Every document that describes messages labels them as a proposal.

## Open questions
Listed in `RESEARCH_GAPS_AND_UNVERIFIED_CLAIMS.md` (G-01 to G-04). The fastest way to close them is to read NeMo AutoModel's `inkling2` source code (not just API docs) in Phase 1.
