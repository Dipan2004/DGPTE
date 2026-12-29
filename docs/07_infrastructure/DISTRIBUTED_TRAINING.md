# Distributed Training

## Purpose
Decide how to use two T4s.

## Options
| Option | How | Memory | Throughput | When |
|---|---|---|---|---|
| **Two independent runs, one per GPU** | `CUDA_VISIBLE_DEVICES=0` and `=1`, separate processes | Full model per GPU | ~2x (no communication) | Several runs pending: LR sweeps, Tier 1/2 pilots, second seeds |
| **DDP (2 ranks)** | `torchrun --standalone --nproc_per_node 2` | Full model per GPU; memory is **not** pooled | ~1.8x (90% scaling assumed) for one run | One long run is the bottleneck (meaningful, equal-compute) |
| FSDP | Shards parameters/optimizer | Saves < 0.5 GiB at 30M | Adds communication | Not used: pointless at this size |
| Single GPU | One process | — | 1x | Debugging |

Two 16 GB GPUs never behave like one 32 GB GPU: each holds a full copy of the model under DDP.

## DDP specifics
- Global batch 128 sequences = 2 ranks x micro-batch x accumulation (S0: 2 x 16 x 4; L6: 2 x 8 x 8).
- Gradient sync only on the last micro-step (`no_sync()` or nanoGPT's `require_backward_grad_sync` toggle [NANOGPT]).
- `find_unused_parameters=False`: every parameter receives gradient every step in all arms (L2 has no pass embeddings for this reason).
- Data: rank r takes windows r, r+2, … of each step's slice of the global order, so the union over ranks equals the single-GPU order.
- Rank 0 alone writes checkpoints and logs; every rank writes its own RNG file.
- Evaluation: all ranks evaluate disjoint halves of the fixed windows and all-reduce the sums (avoids nanoGPT's rank-0-only eval through the DDP wrapper).
- Gradient all-reduce volume ≈ 4N bytes = 116 MiB per optimizer step over PCIe; small next to 4-8 micro-steps of compute.

## Recommendation
Use one GPU per run when two or more runs are queued (most of the study), and DDP for single long runs. FLOP budgets are identical either way; only wall-clock changes.
