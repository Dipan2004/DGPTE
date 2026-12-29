# DGPT Loop Configuration

## Purpose
Human-readable mirror of `configs/loop/dgpt_loop_30m.yaml` (arm L6) and of the Loop arms in `configs/experiment_matrix.yaml`. The YAML files are authoritative.

## L6 model block
| Key | Value | Notes |
|---|---|---|
| Layer fields | identical to Standard | vocab 16,384; d 384; 6/2 heads of 64; SwiGLU 960; RMSNorm 1e-5; QK-norm; RoPE 10,000; ctx 1,024; tied; softcap 30 |
| `prelude_layers` / `core_layers` / `passes` / `coda_layers` | 4 / 8 / 3 / 4 | 32 layer applications |
| `pass_state` | restart | `carry` (L1, L4, L7), `parcae` (L1b) |
| `prelude_norm` | true | false only in L1 |
| `pass_embedding` | true | false in L1-L5 |
| `messages.enabled` | true | false in L1, L1b, L2, L4 |
| `messages.sites` | 2 | 4 in L9 |
| `messages.bank_every_layers` | 4 | bank = pass input + states after core layers 4 and 8 |
| `messages.gate` | lowrank | `vector` in L8 |
| `messages.gate_rank` | 16 | 8 in L9 |
| `messages.gate_init` | closed | f = 1, g = 0 exactly |
| `attnres.enabled` | true | false in L1, L1b, L2, L3 |
| `attnres.layers_per_block` | 4 | |
| `attnres.normalize_values` | true | |
| `attnres.query_init` | zero | proposal (G-05) |

## Training block
Inherits the Standard training block unchanged except `micro_batch_sequences: 8` (gradient accumulation 8 on 2 GPUs; global batch still 128 x 1,024). LR is chosen by the Loop's own sweep over the same three values.

## Arms (summary; full design in `DGPT_LOOP_ABLATIONS.md`)
| Arm | pass_state | prelude_norm | pass_emb | messages | AttnRes | Unique params |
|---|---|---|---|---|---|---|
| L1 | carry | no | no | no | no | 30,292,352 |
| L1b | parcae | yes | no | no | no | 30,293,888 |
| L2 | restart | yes | no | no | no | 30,292,736 |
| L3 | restart | yes | no | 2-site low-rank | no | 30,710,528 |
| L4 | carry | yes | no | no | yes | 30,317,312 |
| L5 | restart | yes | no | 2-site low-rank | yes | 30,735,104 |
| **L6** | restart | yes | yes | 2-site low-rank | yes | **30,736,256** |
| L7 | carry | yes | yes | 2-site low-rank | yes | 30,736,256 |
| L8 | restart | yes | yes | 2-site vector (ungated) | yes | 30,336,896 |
| L9 | restart | yes | yes | 4-site low-rank (rank 8) | yes | 30,760,832 |

## Validity rules (enforced by `validate_configs.py`)
Schema validity; `core_layers % bank_every_layers == 0`; `(prelude + core + coda) % layers_per_block == 0` when AttnRes is on; `messages.enabled` implies `passes ≥ 2`; estimated peak memory ≤ 15 GiB at the configured micro-batch.
