# Checkpoint and Resume

## Purpose
A checkpoint system that survives a Kaggle session dying at any moment and resumes bit-exactly in data order.

## Research basis
nanoGPT's single overwritten `ckpt.pt`, unsaved RNG and data replay on resume [NANOGPT]; OpenMythos's atomic `os.replace` pattern [OPENMYTHOS]; SmolLM2 nanotron checkpoints with separate model, optimizer, LR scheduler and RNG parts [SMOLLM2-NANOTRON].

## Directory layout

```
experiments/run_<NNN>_<model>_<stage>_s<seed>/
  config.yaml            resolved config, frozen at start
  meta.json              git commit, config/tokenizer/manifest SHA-256, seed, GPU, torch version
  LATEST                 one line, e.g. "step_0002289"
  checkpoints/
    step_0002289/
      model.safetensors  weights (shared tensors handled by save_model)
      optimizer.pt       AdamW state
      trainer.pt         step, tokens_seen, consumed_windows, LR schedule args, GradScaler state, best val
      rng_rank0.pt       python, numpy, torch CPU, torch CUDA RNG states
      rng_rank1.pt
      metrics.json       val loss/bpb at this step
      MANIFEST.json      SHA-256 and size of every file above
  logs/metrics.jsonl
  logs/events.log
  record.json            experiment record (schemas/experiment_record.schema.json)
```

## Checkpoint lifecycle

```mermaid
sequenceDiagram
  participant R0 as Rank 0
  participant R1 as Rank 1
  participant FS as Local disk
  participant M as Mirror (Hub)
  R0->>R1: barrier (checkpoint step)
  R1->>FS: write rng_rank1.pt into step_X.tmp
  R0->>FS: write model, optimizer, trainer, rng_rank0, metrics into step_X.tmp, fsync each
  R0->>FS: write MANIFEST.json (SHA-256)
  R0->>FS: verify: re-hash files, load weights on CPU, check names and shapes
  R0->>FS: os.replace(step_X.tmp, step_X)
  R0->>FS: write LATEST.tmp, os.replace onto LATEST
  R0->>FS: prune (keep last 3, best, milestones at 25/50/75/100%)
  R0-->>M: background upload of step_X
  R0->>R1: barrier
```

## Resume
| Command (Phase 2 CLI) | Behaviour |
|---|---|
| `python train.py --config configs/standard/dgpt_standard_30m.yaml` | New run; refuses if tokenizer or manifest hashes differ from the config |
| `python train.py --resume auto` | Newest run whose `LATEST` verifies; if the local disk is empty, download from the mirror; else start fresh from the config |
| `python train.py --resume experiments/run_001_.../` | That run from `LATEST`; falls back to the previous verified step if `LATEST` fails verification |
| `python evaluate.py --checkpoint experiments/run_001_.../` | Evaluates `LATEST` or a named step |

Restored on resume: weights, optimizer, schedule arguments and step, GradScaler, tokens seen, `consumed_windows`, best val, every RNG per rank. Model or data config changes refuse to resume unless `--allow-config-change` is given (logged as an event).

## Cadence and size [Estimate]
| Item | Value |
|---|---|
| Interval | ≤ 10 minutes of wall-clock (≈ 250 S0 steps or 130 L6 steps at the low throughput estimate), plus at each eval |
| Size | ≈ 0.35 GiB (fp32 weights 116 MiB + AdamW 231 MiB + small files) |
| Kept locally | last 3 + best + 4 milestones ≈ 2.8 GiB, within Kaggle's ~20 GB saved output (unverified limit) |

## Tests (acceptance)
1. Kill-and-resume: 200 straight steps vs 100 + kill + 100 resumed → identical `consumed_windows` sequence; loss equal to fp16 tolerance (bitwise in fp32 on CPU).
2. Crash injection: kill during step 1 of the write protocol → `LATEST` still points to the previous good checkpoint; `.tmp` cleaned on next start.
3. Corrupted file: flip one byte → verification fails → resume falls back.
4. Mirror resume: empty local disk → resume from the Hub copy.
