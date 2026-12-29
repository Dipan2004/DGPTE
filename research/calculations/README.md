# Calculations

`dgpt_calc.py` produces every planned number in the documentation from the YAML configs.

## Run
```bash
pip install -r requirements.txt          # PyYAML, jsonschema
python research/calculations/dgpt_calc.py            # full report, writes outputs/
python research/calculations/dgpt_calc.py --selftest # assertions only (CI)
```

## What it computes
| Section | Content |
|---|---|
| Validation | Reproduces SmolLM2-135M's published 134,515,008 parameters |
| Standard / Loop breakdown | Per-tensor layer counts, embedding and output projection, extras (messages, AttnRes, pass embeddings, prelude norm), unique / total / active / executed counts, layer applications |
| Experiment matrix | Unique params, % vs S0, layer applications and training FLOPs for all 13 arms |
| Parameter matching | Gap, Chinchilla-fit sensitivity, alternative gate ranks / ungated / FFN options |
| Memory | Weights, gradients, AdamW states, fp16 weight cache, activations, logits (full and chunked), SDPA math-fallback scenario, CUDA context, peak; micro-batch 8/16/32 for S0, L6, R32 |
| Context sweep | Peak memory and FLOPs at 512 / 1,024 / 2,048 context |
| Throughput | Tokens/s band on 2 x T4 from the assumed MFU band |
| Budget | Hours per stage and for the full study; weeks of quota |
| Storage | Shard sizes per token budget |

## Assumptions (constants at the top of the script)
T4 peak 65 TFLOPS fp16 (datasheet); usable memory 15 GiB; CUDA context 0.6 GiB; fragmentation 1.10; MFU 10-25%; DDP scaling 0.90; Kaggle 30 GPU-hours/week; loss chunk 2,048 tokens; Chinchilla Approach-3 constants. Only the T4 peak is a cited specification; the rest are planning assumptions to be replaced by Phase 2 measurements.

## Self-test assertions
SmolLM2-135M count; S0 = 30,292,352; L6 = 30,736,256; per-layer totals; L1 has no messages; each config's micro-batch fits the memory budget; the global batch splits evenly across 2 GPUs.

## Outputs
`outputs/calc_report.txt` (human-readable) and `outputs/calc_results.json` (machine-readable), regenerated on every run.
