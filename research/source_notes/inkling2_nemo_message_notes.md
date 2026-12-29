# Source note: Inkling 2 Mini message mechanism (NeMo AutoModel docs)

- **Sources:** NEMO-INK-LAYERS, NEMO-INK-MODEL, INK-ANN, INK-CONFIG, INK-REPO (`references/bibliography.md`)
- **Accessed:** 2026-12-24 / 2026-12-25
- **Method:** WebFetch of documentation pages (returns a model-written summary of the page). NeMo **source code was not read**.

## Extracted statements
| Statement (paraphrased from docstrings) | Page |
|---|---|
| `MessageController(hidden_size, rank, dtype)`: low-rank gate mixing a message from the previous pass into one layer input; keeps part of the destination and adds part of the message, per channel and token | layers |
| `_control_core`: `down_weight [rank, 2*hidden]` projects both normalised inputs; `gain_weight [hidden, rank]` (message gate) and `forget_weight [hidden, rank]` (destination gate); FP32 inputs | layers |
| `MessageQueries(hidden_size, core_layers)`: FP32 owner of cross-pass queries, two per loop core layer; returns `[2*core_layers, hidden]` | layers |
| `residual_mix(state, queries, normalize_values)`: mixes depth sources per token in FP32; one or three pseudo-queries | layers |
| Layer `forward` argument `message_queries`: FP32 `[4, hidden]`, this layer's queries for attention Q, K, V and MoE inputs; given with `bank` | model |
| `bank`: residual blocks the previous loop pass wrote; None in the first pass and outside the loop core | model |
| `_run_layers`: runs the loop core once per pass with messages between passes; return docstring truncated ("A later loop pass restarts from the state that…") | model |
| Names without descriptions: `message_kv_queries`, `output_query`, `reuse_attention_on_recompute` | model |

## Conflicts
2 queries per core layer (layers page) vs 4 per layer (model page). Possible reconciliation (unverified): the 2 are key/value-side queries (`message_kv_queries`) and the 4 are per-input injection queries. Not resolvable from docs alone.

## Action
Phase 1: read the NeMo AutoModel `inkling2` Python source; update `docs/04_loop_architecture/DGPT_CROSS_PASS_COMMUNICATION.md` and add arms if the real mechanism differs.
