# System Design

## Purpose
The components to be implemented in Phases 1-2 and how they connect. Nothing here is implemented yet.

## Components

```mermaid
flowchart TD
  CFG["config.py: YAML + schema + inherit/overrides"] --> M["model: standard.py / loop.py"]
  CFG --> TR["train/trainer.py"]
  TOK["dgpt-tok train (Rust, tokenizer/)"] --> PREP["dgpt-tok encode --resume (Rust)"]
  PREP --> SH[("uint16 shards + manifest")]
  SH --> LD["data/loader.py: fixed windows, consumed_windows"]
  LD --> TR
  M --> TR
  TR --> OPT["train/optim.py: AdamW groups"]
  TR --> SCH["train/schedule.py: WSD"]
  TR --> CK["train/checkpoint.py: atomic, verified, mirrored"]
  TR --> LOG["logs: metrics.jsonl, events.log, record.json"]
  CK --> EV["eval/lm_eval.py: loss, bpb"]
  EV --> BM["eval/benchmarks.py: harness wrapper"]
  CK --> SFT["sft/: template, masks, SFT stage"]
  CK --> GEN["infer/generate.py: KV cache, sampling"]
```

## Design principles
1. **nanoGPT-style readability:** one model file per architecture, readable top to bottom; no framework beyond PyTorch.
2. **One layer definition** in `model/layers.py`, used by both models.
3. **Config-driven:** every number from YAML validated against `schemas/model_config.schema.json`; `dgpt_calc.py` must agree with the built model.
4. **Same trainer for pretraining and SFT** (`--stage pretrain|sft`), so checkpointing and resume are identical.
5. **No hard-coded paths:** data root, run root and mirror repo come from config overlays (local vs Kaggle).

## Dependencies (to pin in Phase 2)
| Package | Use |
|---|---|
| torch (Kaggle's preinstalled version, recorded) | Model, training, SDPA, DDP |
| numpy | memmap shards |
| pyyaml, jsonschema | Configs |
| safetensors | Weights |
| tokenizers (Python wheel ==1.0.1) | Encoding/decoding for evaluation, SFT and generation only; training and bulk encoding are done by the Rust crate `tokenizer/` (crates `tokenizers` =0.22.2 and =1.0.1), see `MODULE_SPECIFICATIONS.md` |
| datasets | Streaming source data (preparation only) |
| huggingface_hub | Mirror upload/download |
| lm-eval or lighteval (one, pinned) | Benchmarks |
| tqdm | Progress |

## Interfaces between components
| From → To | Contract |
|---|---|
| config → model | `ModelConfig` dataclass; model raises on invalid combinations |
| loader → trainer | Iterator of `(x, y)` LongTensors B x T; `state_dict()` = `{consumed_windows}` |
| model → trainer | `forward(ids, targets=None) -> (logits or None, loss or None)`; `param_groups(weight_decay)` |
| trainer → checkpoint | `save(step, model, optimizer, scaler, schedule_args, loader_state, rng_states, metrics)`; `load(run_dir) -> state` |
| checkpoint → eval / generate | `load_weights(path) -> model` |
