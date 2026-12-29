# Experiment: <arm> <stage> seed <k>

> Fill every section **before** the run starts. After the run, add results below the line; never edit the pre-registered sections (add a dated amendment instead).

## Identity
| Field | Value |
|---|---|
| Run id | run_<NNN>_<arm>_<stage>_s<seed> |
| Arm | (from `configs/experiment_matrix.yaml`) |
| Stage | debug / lr_sweep / pilot / meaningful / equal_compute / extended / sft |
| Config file + SHA-256 | |
| Git commit | |
| Tokenizer SHA-256 / data manifest SHA-256 | |
| Seed | |

## Hypothesis
One sentence, falsifiable.

## What changes vs the reference arm
## What stays fixed
## Planned budget
| Tokens | Steps | Unique params | Training FLOPs/token | Estimated GPU-hours |
|---|---|---|---|---|

## Metrics
Primary: validation bpb at end of decay. Secondary: …

## Success criterion
(e.g. Δ bpb vs reference > 2σ + allowance)

## Failure interpretation
What a null or negative result would mean.

---

## Results (after the run)
| Final val bpb | Per-source bpb | Benchmarks | Measured GPU-hours | tokens/s | Peak memory |
|---|---|---|---|---|---|

## Events
Resumes, spikes, rollbacks, LR changes (copy from `logs/events.log`).

## Conclusion
Supported / not supported / inconclusive, with the numbers.

## Amendments
Dated changes to the plan, with reasons.
