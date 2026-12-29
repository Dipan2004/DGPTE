# Data Quality and Filtering

## Purpose
Record the quality filters applied upstream and the light filters DGPT adds.

## Upstream filters [Finding]
| Source | Filter |
|---|---|
| FineWeb-Edu | Educational-quality regressor (Snowflake-arctic-embed-m trained on ~500k Llama-3-70B scores); keep score ≥ 3 of 5; removes 92% of FineWeb [FINEWEB-EDU] |
| FineMath-4+ | Math-quality classifier trained on Llama-3.1-70B-Instruct annotations; keep score ≥ 4; English filter [FINEMATH] |
| Cosmopedia v2 | Generated content; no classifier filter documented on the card |

## DGPT filters [Proposal]
| Filter | Rule | Reason |
|---|---|---|
| Encoding | Valid UTF-8 | Byte-level tokenizer would accept garbage silently |
| Minimum length | ≥ 200 characters | Very short pages are mostly boilerplate |
| Maximum length | None (long documents are split by packing) | Keep long coherent text |
| Language | Inherit English filtering | Sources are English |
| Contamination | 13-gram filter vs evaluation sets | Keep benchmarks clean |

## Quality checks (Phase 2)
- Random sample of 200 documents per source read by a human; record problems in `research/source_notes/`.
- Token-length histogram per source.
- Fraction of documents removed by each filter (manifest).

## Risks
Classifier-filtered data favours an "educational" style; the model may underperform on conversational or informal text. Acceptable for this study; SFT data covers conversation.
