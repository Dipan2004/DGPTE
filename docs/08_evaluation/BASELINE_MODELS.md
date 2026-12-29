# Baseline Models

## Purpose
Define the baselines that bracket any Loop result.

| Baseline | What it is | Unique params | Training GFLOP/token | Question it answers |
|---|---|---|---|---|
| **S0** | DGPT Standard, 16 layers | 30,292,352 | 0.2194 | Same storage, half the compute per token |
| **S0 @ 2.24B tokens** | S0 trained to the Loop's training FLOPs | 30,292,352 | 0.2194 | Same compute spent on data instead of looping (Experiment B) |
| **R32** | Untied 32-layer Standard | 54,292,864 | 0.4011 | Same per-token compute with no sharing: the ceiling for sharing |
| **L2** | Restart loop without communication | 30,292,736 | 0.4011 | Sanity: wasted passes should equal a 16-application model |
| Unigram model | Token frequencies from the training set | — | — | Floor: bpb of a model with no context |
| SmolLM2-135M (inference only) | Public model evaluated on our validation text in bpb | 134.5M | — | Calibration: what a much larger, heavily trained model reaches on the same text |

## Notes
- SmolLM2-135M is used only as a calibration point in bits per byte (its tokenizer differs, so per-token loss is not comparable). It costs only inference.
- The "gap closed" metric (as in Parcae): (bpb(S0) − bpb(Loop)) / (bpb(S0) − bpb(R32)). 1.0 means sharing costs nothing; 0 means the extra compute bought nothing.
- R32 is Tier 2; if not run, the Loop result is reported without the ceiling.
