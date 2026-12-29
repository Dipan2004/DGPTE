# Rust Tokenizer Evaluation

## Purpose
Choose the Rust architecture for the DGPT tokenizer from measurements, not assumptions. Three options were compared on the same corpus and the same machine: **A** the Hugging Face `tokenizers` Rust engine, **B** a custom native Rust byte-level BPE, **C** a hybrid of A's engine inside a DGPT-specific Rust crate. Result: **C is recommended** (decision D11, awaiting approval). Specification: `TOKENIZER_DESIGN.md`. Crate layout: `../10_implementation_blueprint/MODULE_SPECIFICATIONS.md`.

## Status of the evidence [Measured, proxy]
- **Measured**, not theoretical: every number below comes from `research/benchmarks/tokenizer_bench/results/*.json`, reproducible with `bash run_benchmarks.sh` (a Rust benchmark binary plus two Python scripts).
- **Proxy corpus.** Hugging Face Hub is unreachable from the research workspace (HTTP 403), so FineWeb-Edu could not be used. The corpus is 47.9 MB of local text: Python docstrings and tiny-shakespeare (prose), Python stdlib source (code), and TeX Live `.po` translations (multi). It was built by `build_proxy_corpus.py` (seed 20261228, 5% of documents held out). Hashes: train `9fc0f49d0b38…25c1f7`, held-out `5cc779cbbd72…6c4248`.
- **Proxy hardware.** The workspace has 2 vCPUs and 7 GB RAM; it is not a Kaggle session. Kaggle CPU sessions are reported to have 4 vCPUs (unverified, checked at TK-M0).
- Relative results (A versus B, 1 versus 2 threads, the vocabulary trend) are the decision basis. Absolute speeds, bytes per token and peak memory **must be re-measured on Kaggle with real FineWeb-Edu** at TK-M3 and TK-M4 (`../10_implementation_blueprint/IMPLEMENTATION_MILESTONES.md`). The single "multi" held-out document (15.9 KB) is too small to support any conclusion.

## A finding that changes option A
The current Rust crate `tokenizers` **1.0.1** (Apache-2.0) only encodes and decodes. Its crate documentation says training is not in this crate yet, because the training API will still change, and points to a separate `tk-train` crate (0.1.1) [HF-TOKENIZERS-RS]. The Python package `tokenizers` 1.0.1 has no `trainers` module either (checked in the workspace). The last release that trains through the stable API is `tokenizers` **0.22.2**. Option A therefore means pinning two releases:
- 0.22.2 to train;
- 1.0.1 to encode and decode. It reads the 0.22-format `tokenizer.json` through its default `convert` feature.

This was verified: on both corpora, the IDs from 0.22.2, 1.0.1 and Python 1.0.1 are identical (see the consistency results below).

## Configuration benchmarked
- **Both engines:**
  - Byte-level BPE, vocabulary 16,384.
  - Special tokens at IDs 0-15 (`TOKENIZER_DESIGN.md`).
  - No normalisation.
  - GPT-2 regex with single-digit splitting.
  - `min_frequency` 0.
- **HF:** `Sequence[Digits(individual), ByteLevel(add_prefix_space=false, use_regex=true)]`, with the ByteLevel decoder.
- **Custom (B):**
  - The same regex in fancy-regex, with `\p{N}` as single digits.
  - rayon word counting, merged into a sorted list.
  - Incremental pair counts and a lazy max-heap.
  - Ties broken by the smallest (left, right) ID pair.
  - Rank-ordered encoding with a per-thread word cache.

  B is a proof of concept (about 200 lines), not a hardened implementation.

## Results

### BPE training (45.7 MB training split, vocabulary 16,384)
| Engine | Threads | Time | Peak RSS | Artifact SHA-256 (first 16) |
|---|---|---|---|---|
| A: HF 0.22.2 | 2 | 6.38 s; repeat 6.34 s | 237 MB | `624d7a3a29b2b108` |
| A: HF 0.22.2 | 1 | 11.53 s | 204 MB | `624d7a3a29b2b108` |
| B: custom | 2 | 3.29 s; repeat 3.11 s | 158 MB | `0928d88bc363708f` |
| B: custom | 1 | 3.48 s | 153 MB | `0928d88bc363708f` |

Both are **deterministic**: identical artifacts on repeat and across thread counts. A scales 1.81× from 1 to 2 threads. B scales only 1.06×, because its merge loop is serial. B is 1.9× faster at 2 threads, and it would lose that lead on more cores. HF training time barely depends on vocabulary size: 6.22 s at 8,192 and 6.76 s at 32,768.

### Encoding and decoding throughput (45.7 MB, 16,384 vocabulary)
| Engine | Encode, 1 thread | Encode, 2 threads | Decode, 2 threads | Peak RSS |
|---|---|---|---|---|
| A: HF 1.0.1 (Rust) | **208.7 MB/s** | **217.2 MB/s** | 377.0 MB/s | 253 MB |
| A: HF 0.22.2 (Rust, `encode_batch_fast`) | 2.6 MB/s | 4.5 MB/s | 39.3 MB/s | 1,292 MB |
| B: custom (Rust) | 18.4 MB/s | 24.1 MB/s | 359.2 MB/s | 229 MB |
| Python `tokenizers` 1.0.1 (same Rust core, one `encode_batch` call) | 72.3 MB/s | — | 133.4 MB/s | 598 MB |

At 3.56 bytes per token, HF 1.0.1 encodes about 59M tokens per second on one thread, roughly 9-11× faster than B and about 50× faster than 0.22.2. HF 1.0.1 hardly gains from a second thread on this machine, so the multi-thread scaling must be re-measured on 4 vCPUs (TK-M4). Python calls cost about 3× versus native Rust, mostly from building Python lists of IDs. That is irrelevant for bulk work, which stays in Rust.

### Correctness on held-out text (2,087 documents, 2.17 MB)
| Check | HF 1.0.1 | HF 0.22.2 | Python 1.0.1 | Custom |
|---|---|---|---|---|
| Byte-exact round trip failures | 0 | 0 | 0 | 0 |
| Max ID < 65,536 (uint16) | yes (16,381) | yes | — | yes (16,381) |
| IDs SHA-256 (first 16) | `4aa2249681e549e2` | `4aa2249681e549e2` | `4aa2249681e549e2` | `8d9a89a2109628e4` (different merges) |
| Bytes per token: all / prose / code | 3.572 / 3.554 / 3.798 | same | same | 3.564 / 3.547 / 3.782 |

On the 45.7 MB split the three HF bindings also match each other (`4f61d0f43db91f6f`), which confirms Python and Rust consistency. B compresses 0.2% worse; its tie-breaking and digit handling differ slightly.

### Special-token collisions
Encoding `a <|endoftext|> b <|im_start|>` with HF 1.0.1:
- **`encode_special_tokens = false`** (the library default): IDs `[80, 236, 0, 305, 236, 1]`. The literal strings in the data **become real special IDs 0 and 1**.
- **`encode_special_tokens = true`**: the strings are encoded as ordinary text, and no ID below 16 appears.

The data path must therefore always set `true`. Special IDs are inserted only by the shard writer (`TOKENIZER_DESIGN.md`). B never emits special IDs from text. The empty input gives 0 tokens.

## Comparison
| Criterion | A: HF engine | B: custom BPE | C: hybrid (recommended) |
|---|---|---|---|
| Training speed | 6.4 s / 45.7 MB; scales with cores | 3.3 s; serial merge loop | = A |
| Encode speed | 209-217 MB/s | 18-24 MB/s | = A |
| Decode speed | 377 MB/s | 359 MB/s | = A |
| RAM (train / encode) | 237 / 253 MB | 158 / 229 MB | = A |
| Multithreading, batching | rayon, built in | rayon over documents | = A, plus sharding over files |
| Python overhead | Official wheel, identical IDs, ~3× slower than Rust | Needs its own PyO3 binding | Official wheel for interactive use; Rust CLI for bulk work |
| Determinism | Verified | Verified | Verified (= A) |
| Correctness | Byte-exact; widely used format | Byte-exact on 2,087 documents; unaudited edge cases | = A, plus DGPT validation suite |
| Maintenance | Upstream; but training and encoding now in different releases | All code ours (trainer, encoder, serialisation, bindings) | Upstream engines; DGPT code limited to pipeline logic |
| Licence | Apache-2.0 | Ours (dependencies MIT / Apache-2.0) | Apache-2.0 + ours |
| Pipeline compatibility | `tokenizer.json` read by Rust and Python | Custom format; needs converters | `tokenizer.json`; uint16 shards written by DGPT code |

## Recommendation: C [Proposal, D11]
1. **Engines:** pin `tokenizers` = 0.22.2 for training and = 1.0.1 for encoding and decoding, in one Cargo workspace. They coexist in one `Cargo.lock` (verified by this build).
2. **DGPT crate `dgpt-tokenizer`** (in `tokenizer/`) owns everything upstream does not:
   - deterministic training-sample selection from the training split only;
   - the special-token policy;
   - validation;
   - uint16 sharding with resumable progress;
   - manifests and hashes;
   - the `dgpt-tok` CLI.
3. **Python boundary [Proposal, D12]:**
   - **Training:** no tokenizer in the training loop at all. `WindowLoader` memory-maps uint16 shards.
   - **Bulk preprocessing:** runs as one `dgpt-tok` process per job. No per-batch subprocess.
   - **Evaluation, SFT and generation:** use the official Python `tokenizers` 1.0.1 wheel on the same `tokenizer.json` (measured identical IDs).
   - **Deferred:** a DGPT PyO3/maturin extension, built only if a DGPT-specific Rust function must be called from Python in a loop.
4. **Not chosen.** B's faster training does not offset a 9× slower encoder plus an unaudited trainer, encoder and file format. The saving is a few minutes once per tokenizer version. B stays in the repository only as benchmark code.

**What would reverse this decision:**
- 0.22.2 trains too slowly or uses too much memory on the real 2 GB sample at TK-M4;
- 1.0.1 stops reading 0.22-format files;
- or `tk-train` stabilises (G-14).

## Vocabulary study (held-out, HF engine)
| Vocab | Embedding params (share of S0-shaped model) | Prose bytes/token | Code bytes/token | Prose bytes per 1,024-token window | Prose tokens/word | Prose words ≥ 3 tokens | Fwd head GFLOP/token |
|---|---|---|---|---|---|---|---|
| 8,192 | 3,145,728 (11.6%); total 27,146,624 | 3.357 | 3.560 | 3,437 | 1.898 | 19.4% | 0.0063 |
| **16,384** | **6,291,456 (20.8%); total 30,292,352** | **3.554** | **3.798** | **3,640** | **1.779** | **16.8%** | **0.0126** |
| 32,768 | 12,582,912 (34.4%); total 36,583,808 | 3.675 | 3.955 | 3,764 | 1.710 | 15.4% | 0.0252 |

Totals keep the 16-layer S0 body fixed: 24,000,896 non-embedding parameters, from `dgpt_calc.py`.

- **Diminishing returns.** Each doubling buys less compression:
  - 8k → 16k: 5.9% more prose bytes per token, for +3.1M parameters.
  - 16k → 32k: 3.4% more, for +6.3M parameters.
- **Fixed 30M budget.** At 32,768 the Standard model would have to drop about 4 of its 16 layers.
- **Fragmentation.** The share of prose words split into 3 or more tokens falls from 19.4% to 16.8% to 15.4%. Code follows the same trend: 27.9%, 25.5%, 23.9%.
- **Compute per byte of text** (training GFLOP/token ÷ prose bytes/token): 0.0597 / 0.0617 / 0.0700. The LM head grows with V, while longer tokens only partly compensate.
- **Memory.** The fp32 logits of one 2,048-token loss chunk take 64 / 128 / 256 MiB. AdamW state for the embedding takes 48 / 96 / 192 MiB. Both fit in a T4's 15 GiB at every size.
- **Conclusion: keep 16,384** (D1 unchanged). The proxy corpus is Python-heavy and small, so real FineWeb-Edu bytes per token are expected to be higher. The comparison is repeated on real data at TK-M3, and D1 is reopened only if 32,768 beats 16,384 by more than 10% bytes per token there.

## Limitations
- The proxy corpus differs from the D5 mix. The tokenizer was trained on 45.7 MB, against about 2 GB planned.
- The workspace CPU is not Kaggle's.
- Peak RSS is VmHWM of one process. It includes loading the whole corpus into memory, which the production streaming reader avoids.
- `tk-train` 0.1.1 was not benchmarked (G-14).
- Canonicalising 0.22 files into the 1.0 "2.0" format was not tested; it is a TK-M1 acceptance check.
