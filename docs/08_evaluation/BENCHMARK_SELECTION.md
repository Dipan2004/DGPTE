# Benchmark Selection

## Purpose
Choose zero-shot benchmarks that can show any signal at 30M parameters, with chance levels and the precision each can deliver.

## Selection [Proposal]
| Benchmark | Format | Chance | Approx. items (standard split; verify at eval time) | 95% CI half-width at 50% accuracy | Why |
|---|---|---|---|---|---|
| BLiMP | Grammatical vs ungrammatical sentence pairs, 67 phenomena | 50% | ~67,000 pairs | ±0.4 pp | Most sensitive for small models: tests grammar, not knowledge |
| HellaSwag | 4-way sentence completion (length-normalised log-likelihood) | 25% | ~10,000 (validation) | ±1.0 pp | Standard; SmolLM2-135M scores 42.1 [SMOLLM2-135M] |
| ARC-Easy | 4-way science questions | 25% | ~2,400 (test) | ±2.0 pp | Standard |
| PIQA | 2-way physical commonsense | 50% | ~1,800 (validation) | ±2.3 pp | Standard |
| LAMBADA (OpenAI) | Last-word prediction | ~0% | ~5,150 | — | Report accuracy and perplexity; tests long-range context |
| WinoGrande | 2-way coreference | 50% | ~1,270 (validation) | ±2.7 pp | Reported only; expected at chance |

Excluded: MMLU (near chance below ~1B parameters; SmolLM2-135M's MMLU-cloze is 31.5 after 2T tokens), GSM8K (1.4% for SmolLM2-135M).

## Expectations
At 1.2B tokens, a 30M model will likely score near chance on most of these. Benchmarks are secondary evidence; a Loop advantage must show in bpb first. Differences below the CI half-width are not reported as differences.

## Implementation
One harness, pinned version, zero-shot, log-likelihood scoring; length-normalised accuracy where the harness defines it (HellaSwag, ARC). The same harness evaluates SmolLM2-135M once for calibration. Contamination: these sets are in the 13-gram decontamination list.
