# Architecture Comparison: DGPT Standard vs DGPT Loop

All numbers from `research/calculations/dgpt_calc.py` (estimates where marked).

## Side by side

| Property | DGPT Standard (S0) | DGPT Loop (L6) | Difference |
|---|---|---|---|
| Layer definition | GQA 6/2 x 64, SwiGLU 960, RMSNorm, QK-norm, RoPE 10k | identical | none |
| Stored layers | 16 | 16 (4 + 8 + 4) | none |
| Layer applications per token | 16 | 32 | 2x |
| Unique parameters | 30,292,352 | 30,736,256 | +443,904 (+1.47%) |
| — of which Loop mechanisms | — | controllers 405,504; queries + norms 12,288; AttnRes 24,576; pass embeddings + prelude norm 1,536 | |
| Executed parameter-applications / token | 30,292,352 | 55,179,136 | 1.82x |
| Training GFLOP / token (ctx 1,024) | 0.2194 | 0.4089 | 1.86x |
| Training FLOPs at 1.2B tokens | 2.63e17 | 4.91e17 | |
| KV cache per token | 8 KiB | 16 KiB | 2x |
| Est. peak memory per T4 | 6.45 GiB @ mb 16 | 9.55 GiB @ mb 8 | |
| Est. tokens/s (2 x T4) | 53k-133k | 29k-72k | ~0.54x |
| Inference weights (fp16) | 60.6 MB | 61.5 MB | +1.5% |
| Cross-pass communication | — | gated learned-query messages (proposal) | |
| Residual aggregation | additive | Block AttnRes (4 layers) | |

## Where each could win

| Setting | Favoured by | Why |
|---|---|---|
| Fixed parameter budget (memory-bound deployment) | Loop, if Experiment A succeeds | More effective depth per stored weight |
| Fixed training compute | Unknown; Experiment B decides | Loop spends compute on depth; Standard on data |
| Inference latency / throughput | Standard | Half the layer applications and KV cache |
| Engineering simplicity | Standard | No messages, banks, AttnRes or pass logic |

## Brackets for interpreting a Loop result

```mermaid
flowchart LR
  S0["S0: 30.3M params, 0.219 GF/token"] --- L6["L6: 30.7M params, 0.409 GF/token"]
  L6 --- R32["R32: 54.3M params, 0.401 GF/token"]
  S0 --- S0B["S0 at 2.24B tokens: same total FLOPs as L6 at 1.2B"]
```

- L6 vs S0 (same storage): does looping beat no looping?
- L6 vs R32 (same per-token compute): how much does weight sharing cost?
- L6 vs S0 at 2.24B (same total compute): is looping a better use of compute than more data?

## Risks specific to each
| Standard | Loop |
|---|---|
| QK-norm and softcap differ from SmolLM2 (shared by both models, so fair) | Message design is a proposal; possible pass collapse; 2x inference cost; more hyperparameter sensitivity (Parcae) |
