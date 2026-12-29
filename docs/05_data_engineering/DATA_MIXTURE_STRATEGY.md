# Data Mixture Strategy

## Purpose
Fix the token mixture and how it is sampled, so every arm sees identical data.

## Mixture [Proposal, D5]
| Source | Share of training tokens | Role |
|---|---|---|
| fineweb-edu-dedup | 80% | General educational web text |
| cosmopedia-v2 | 15% | Clean synthetic explanatory text |
| finemath-4plus | 5% | Mathematical text |

## Sampling
- Documents from each source are tokenized and packed **separately** into source shards, then interleaved at the window level by a deterministic schedule that hits the target shares in every block of 1,000 windows. Result: the share is constant through training, and any prefix of the data (300M, 1.2B) has the same mixture.
- The interleaving schedule and its seed are written to the data manifest; every arm consumes windows in the same order.

## Constant mixture vs staged mixture
| Option | Evidence | Decision |
|---|---|---|
| Constant mixture | Simple; identical for pilot prefixes and full runs | **Use** |
| SmolLM2-style staged rebalancing (specialised data upweighted late) | Helps at trillion-token scale [SMOLLM2] | Not used: it would interact with the WSD decay and complicate comparisons at 1.2B tokens |

## Why not more math or code
A 30M model's capacity is the constraint; math is kept small so it does not crowd out language. Code is excluded in v1 (`DATASET_SELECTION.md`).

## Validation and test mixtures
Validation (10M tokens) and test (10M tokens) use the same 80/15/5 shares and are reported overall and per source.

## Risks
Per-source losses move differently; a model can improve on synthetic text while worsening on web text. Report all three.
