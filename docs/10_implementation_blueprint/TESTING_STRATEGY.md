# Testing Strategy

## Purpose
Tests that must exist and pass before any GPU time is spent, plus the Kaggle smoke tests.

## Unit tests (CPU, pytest, tiny configs: d 64, 4 layers, vocab 512)
| Test | Checks | Requirement |
|---|---|---|
| `test_param_counts` | Built model unique params == `dgpt_calc.count()` for every arm at full size (instantiated on the `meta` device to avoid allocation) | FR-02 |
| `test_shared_registration` | Loop: `len({id(p)})` equals parameter tensor count; core module objects identical across passes; optimizer groups disjoint and complete | FR-04 |
| `test_causality` | Perturb token t+1 → logits at 0..t unchanged (all arms, train and cached paths) | FR-03 |
| `test_attention_oracle` | SDPA output == manual masked-softmax reference (fp32) | — |
| `test_gqa_expand` | K/V expansion equals `enable_gqa` path where available | — |
| `test_closed_gate` | At init, L3/L6 outputs equal the same model with messages disabled (bitwise, fp32) | Stability design |
| `test_attnres_uniform_init` | Mixing weights = 1/S at init | — |
| `test_parcae_bounds` | Ā ∈ (0, 1) for extreme parameter values; zero-update core leaves h unchanged | — |
| `test_loss_chunking` | Chunked loss == unchunked loss | — |
| `test_wsd_schedule` | LR values at warmup end, decay start, end | — |
| `test_loader_order` | Same seed → same windows; resume at k reproduces windows k.. ; ranks partition the order | FR-07 |
| `test_checkpoint_roundtrip` | Save → load → identical logits and optimizer state | FR-06 |
| `test_checkpoint_crash` | Kill during write → LATEST unchanged; corrupted file → fallback | FR-06 |
| `test_kv_cache` | Cached greedy == uncached greedy, 64 tokens, both models | FR-10 |
| `test_chat_mask` | Labelled tokens = assistant content + `<|im_end|>` | FR-09 |
| `test_bpb` | bpb on a toy model matches hand computation | FR-08 |
| `test_record_schema` | Trainer output validates against the JSON schema | FR-11 |

## Tokenizer tests (Rust, `cargo test` in `tokenizer/`; Python consistency in pytest) [Proposal, D11]
Fixtures are small hand-written texts, kept under 1 MB in `tokenizer/tests/fixtures/`. "Real" means the TK-M2 tokenizer on held-out text.

| ID | Test | Checks | Milestone |
|---|---|---|---|
| T-01 | `byte_round_trip` | `decode(encode(x)) == x` byte-for-byte for all 256 single bytes embedded in text, random byte strings that are valid UTF-8, and 10,000 real held-out documents | TK-M1, TK-M3 |
| T-02 | `unicode` | NFC and NFD forms of the same word round-trip separately (no normalisation); emoji, ZWJ sequences, combining marks, BOM, U+FFFD | TK-M1 |
| T-03 | `non_english` | Chinese, Japanese, Arabic, Hindi, Russian, Bengali samples round-trip; bytes per token reported | TK-M1, TK-M3 |
| T-04 | `code` | Python, Rust and JSON snippets with tabs, mixed indentation and CRLF round-trip; indentation runs tokenised consistently | TK-M1 |
| T-05 | `whitespace_punctuation` | Leading and trailing spaces, runs of spaces and newlines, `\t\r\n`, long punctuation runs, contractions (`'s`, `'ll`) | TK-M1 |
| T-06 | `empty_and_tiny` | `""` → `[]` and decodes to `""`; one char; one space | TK-M1 |
| T-07 | `long_document` | 50 MB single document encodes without stack or memory blow-up and round-trips; time reported | TK-M1 |
| T-08 | `special_tokens` | IDs 0-15 map to the fixed names; plain-text encoding of every special string yields no ID < 16; `decode([0])` works; the shard writer inserts ID 0 between documents | TK-M1 |
| T-09 | `split_leakage` | Sampler output contains no document whose split is val or test | TK-M2 |
| T-10 | `determinism` | Train twice and with 1 vs N threads (`RAYON_NUM_THREADS`) → identical `tokenizer.json` SHA-256; encode IDs identical across thread counts | TK-M1, TK-M2 |
| T-11 | `id_bounds` | Every ID < `vocab_size` (16,384) | TK-M3 |
| T-12 | `uint16` | Shard writer rejects IDs ≥ 65,536; read back as `<u2` equals the written IDs | TK-M3 |
| T-13 | `batch_equals_single` | `encode_batch(docs)` == `[encode(d) for d in docs]` for 1,000 documents, any batch size | TK-M3 |
| T-14 | `python_rust_consistency` | Python wheel 1.0.1 and Rust 1.0.1 IDs identical (SHA-256 over all IDs) on 1,000 held-out documents; also 0.22.2 vs 1.0.1 and legacy vs canonical file | TK-M1, TK-M3 |
| T-15 | `digits` | Every digit is its own token (`2026` → 4 tokens) | TK-M1 |
| T-16 | `artifact_hashes` | Manifest hashes equal the files on disk; loading a modified file fails | TK-M3 |
| T-17 | `shard_format` | Little-endian uint16, no header; token count = file size / 2; matches manifest | TK-M5 |
| T-18 | `resume` | Kill `dgpt-tok encode` after k shards; `--resume` produces byte-identical shards and manifest to an uninterrupted run | TK-M5 |
| T-19 | `document_boundaries` | Exactly one EOS between consecutive documents and after the last; document counts equal input counts; same rule for train, val and test | TK-M5 |

## Tokenizer benchmarks (`dgpt-tok bench`, criterion in `tokenizer/benches/`)
Each benchmark reports the median of 3 runs, the thread count and the engine versions. The proxy baseline is in `../05_data_engineering/RUST_TOKENIZER_EVALUATION.md`.

| ID | Benchmark | Measures |
|---|---|---|
| B-01 | Encode throughput | tokens/s and MB/s, 1 / 2 / all threads |
| B-02 | Decode throughput | MB/s |
| B-03 | BPE training time | seconds for the real sample at 16,384 (and 8,192 / 32,768 for the vocabulary study) |
| B-04 | Peak RAM | VmHWM for train and for encode (streaming) |
| B-05 | Multithread scaling | speed-up from 1 to all threads for train and encode |
| B-06 | Preprocessing time | download + decompress + filter + encode, per GB of raw text |

## Integration tests (CPU)
- Overfit one batch to loss < 0.1 for S0 and L6 (tiny configs).
- 200 steps vs 100 + kill + 100: same windows, loss equal (bitwise in fp32 on CPU).

## Kaggle smoke tests (Phase 2, GPU)
- Capability 7.5, fp16, SDPA backend check (G-07).
- Peak memory per arm at the configured micro-batch ≤ 15 GiB (NFR-02).
- Throughput per arm (G-08); update the calculator band.
- DDP: 2-GPU loss equals 1-GPU loss over 20 steps within fp16 tolerance.
- Watchdog and SIGTERM save; resume from the Hub mirror on an empty disk.

## CI
`cargo test --release` (in `tokenizer/`), `pytest -q` and `scripts/validation/run_all_checks.py` on every commit (locally or GitHub Actions on CPU).
