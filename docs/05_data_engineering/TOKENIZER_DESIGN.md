# Tokenizer Design

## Purpose
Specify the shared DGPT tokenizer, justify its vocabulary size, and fix its Rust-first implementation and data pipeline.

## Research basis
- SmolLM2 tokenizer (49,152 tokens, trained on SmolLM-Corpus) [SMOLLM-BLOG].
- Calculator vocabulary sweep (`research/calculations`).
- Engine benchmark and vocabulary study: `RUST_TOKENIZER_EVALUATION.md` (measured on a proxy corpus) [HF-TOKENIZERS-RS].

## Rust-first requirement [Proposal, D11]
Tokenizer training, encoding, decoding, validation and shard writing are implemented in **Rust**, in the `tokenizer/` crate `dgpt-tokenizer`. Python never re-implements tokenization:
- the training loop reads uint16 shards;
- evaluation, SFT and generation use the official Python bindings of the same Rust engine.

Architecture **C (hybrid)**:
- upstream `tokenizers` **0.22.2** trains;
- upstream `tokenizers` **1.0.1** encodes and decodes;
- DGPT Rust code does sampling, the special-token policy, validation, sharding, manifests and the `dgpt-tok` CLI.

Evidence and the rejected options (A alone, B custom engine) are in `RUST_TOKENIZER_EVALUATION.md`.

## Specification [Proposal, D1]
| Item | Value |
|---|---|
| Algorithm | Byte-level BPE (Hugging Face `tokenizers` Rust engine; see Rust-first requirement) |
| Vocabulary | 16,384 total, including specials (multiple of 64; fits uint16) |
| Pre-tokenisation | `Sequence[Digits(individual_digits=true), ByteLevel(add_prefix_space=false, use_regex=true)]`: GPT-2-style regex, digits split into single digits |
| Normalisation | None: byte-level preserves all text exactly, and NFC/NFKC would make decode(encode(x)) ≠ x for some inputs |
| Decoder | ByteLevel |
| Training text | ~2 GB sampled deterministically from the **training** split only, in the 80/15/5 mixture |
| BOS | Not used; documents separated by EOS |
| Training options | `min_frequency` 0; ByteLevel 256-symbol initial alphabet; specials registered first so they take IDs 0-15 |

The single-digit split is a deliberate deviation from GPT-2. Each digit is its own token, which gives a consistent number representation for FineMath; SmolLM2 does the same. The pattern is otherwise GPT-2's, because it is the standard, well-tested choice for English web text.

## Special tokens (fixed ids)
| Id | Token | Use |
|---|---|---|
| 0 | `<|endoftext|>` | Document separator, EOS for base models |
| 1 | `<|im_start|>` | Chat turn start |
| 2 | `<|im_end|>` | Chat turn end; chat stop token |
| 3 | `<|pad|>` | Padding (always loss-masked) |
| 4-15 | `<|reserved_0|>` … `<|reserved_11|>` | Future: tool calls, image placeholder, system markers |

Chat tokens exist from the start, so their embeddings are allocated (and trained only through SFT) without resizing the model later. All 16,384 IDs are below 65,536, so they fit uint16.

### Special-token collision policy
The engine's default, `encode_special_tokens = false`, turns a literal `<|endoftext|>` in web text into ID 0; this was measured, see the evaluation. Rules:
1. Every data-path encode sets `encode_special_tokens = true` and `add_special_tokens = false`, so special strings in data are ordinary text.
2. Special IDs are inserted only by the shard writer (EOS between documents) and the SFT template (chat markers).
3. Validation (TK-M3) asserts that no ID below 16 comes out of plain-text encoding.

## Why 16,384
| Vocabulary | Embedding params at d = 384 | Share of a 16 x 384 model | Prose bytes/token (proxy, measured) |
|---|---|---|---|
| 8,192 | 3.1M | 12% | 3.357 |
| **16,384** | **6.3M** | **21%** | **3.554** |
| 32,768 | 12.6M | 34% | 3.675 |
| 49,152 | 18.9M | 44% | not measured |

21% matches SmolLM2-135M's embedding share. A larger vocabulary shortens sequences (more text per 1,024 tokens) but at 30M it takes layers away; a smaller one wastes context. On the proxy corpus:
- 8k → 16k gives 5.9% more prose bytes per token;
- 16k → 32k gives only 3.4% more, for twice the extra parameters;
- fragmentation (prose words of 3 or more tokens) is 19.4% / 16.8% / 15.4%.

Full trade-off table (parameters, sequence length, code, memory, FLOPs): `RUST_TOKENIZER_EVALUATION.md`. **[Hypothesis]** 16,384 needs roughly 10-20% more tokens per text than 49,152. It is measured on real data at TK-M3, not assumed (G-09).

## Pipeline [Proposal]
```mermaid
flowchart LR
  A["Raw corpus (pinned dataset revisions)"] --> B["Filter, dedup, split by document hash"]
  B --> C["Deterministic tokenizer sample (train split only)"]
  C --> D["Rust BPE training (0.22.2 engine)"]
  D --> E["tokenizer.json + vocab/merges + hashes"]
  E --> F["Validation suite (TK-M3)"]
  F --> G["Full encoding (1.0.1 engine, dgpt-tok encode)"]
  G --> H["uint16 shards + data manifest"]
  H --> I["PyTorch WindowLoader (np.memmap)"]
```

| Step | Rule |
|---|---|
| Inputs | Dataset names, revisions (commit hashes) and per-file SHA-256 recorded in `tokenizer_manifest.json`; only the files needed for the 2 GB sample and the planned token stages are downloaded, never a full multi-TB dataset |
| Split | Train/val/test assigned by document hash **before** sampling (`TRAIN_VALIDATION_SPLIT.md`); the sampler refuses any document whose split is not `train` |
| Sample | Seeded (`tokenizer_seed`) selection by document hash order until the per-source byte quota of the 80/15/5 mix is met; same seed + same inputs → byte-identical sample (its SHA-256 is recorded) |
| Train | Single run, fixed thread count recorded; determinism verified by retraining once and comparing `tokenizer.json` SHA-256 (measured identical across repeats and thread counts) |
| Artifacts | `tokenizer.json` (the frozen artifact), `vocab.json` and `merges.txt` exports, `tokenizer_manifest.json` (engine versions, seed, sample hash, dataset revisions, hashes of every artifact) |
| Encode | `encode_special_tokens = true`; documents joined as `doc ⟨EOS=0⟩ doc ⟨EOS⟩ …`; the same rule for train, val and test |
| Shards | Little-endian uint16, one continuous stream per source per split (`DATA_STORAGE_FORMAT.md`); each shard written to a temporary name, then hashed and renamed; a progress file lists finished shards so a killed Kaggle session resumes at the next unfinished shard |
| Loader | Reads shards through `np.memmap`; no tokenizer is loaded during training |

## Serialisation and compatibility
- **The frozen artifact** is `tokenizer.json` as written by the training engine. It is read by `tokenizers` 1.0.1 (Rust), the Python wheel 1.0.1 and 0.22.2; on the proxy corpus all three gave identical IDs.
- **Canonical copy.** TK-M1 also writes the 1.0 canonical ("2.0") form and asserts identical IDs, so the project no longer depends on legacy-format reading.
- **Plain exports.** `vocab.json` (token → id) and `merges.txt` (rank order) are exported for inspection and for any non-HF consumer. They are never used as the source of truth.
- **Shared by both models.** The same file and the same SHA-256 serve DGPT Standard and DGPT Loop.

## Evaluation (TK-M3, then Phase 2)
- Bytes per token and words per token on held-out text from each source; compared against the SmolLM2 tokenizer.
- Round-trip exactness on 10,000 random documents (byte-level BPE must decode to identical bytes).
- Special tokens never produced from ordinary text.
- The full validation suite is listed in `../10_implementation_blueprint/TESTING_STRATEGY.md`.

## Shared tokenizer
Both models must share it: different tokenizers would make per-token losses incomparable. Bits per byte is reported anyway, so a tokenizer change later does not invalidate results. Sharing would be the wrong choice only for comparisons with external models (use bpb) or a future VLM needing more special tokens than the 12 reserved.

## Versioning
The tokenizer file's SHA-256 is recorded in every data manifest, config and checkpoint; training refuses to start on a mismatch. Engine versions are pinned exactly (`=0.22.2`, `=1.0.1`) in `tokenizer/Cargo.toml` and `Cargo.lock` is committed. Any change of engine version, pre-tokenizer, sample or vocabulary produces a new tokenizer version, and all shards are rebuilt.

## Revision history
- Phase 0 (original): HF `tokenizers` byte-level BPE, 16,384, specials 0-15.
- Phase 0 Rust update (2026-12-28): Rust-first requirement (D11, D12); pipeline, collision policy and serialisation made explicit; proxy measurements added. Vocabulary, special IDs and pre-tokenisation are unchanged.
