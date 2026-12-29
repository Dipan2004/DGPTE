# Module Specifications

## Purpose
Responsibilities, interfaces and tensor shapes for every module to be implemented. Notation: B batch, T sequence (≤ 1,024), d = 384, Hq = 6, Hk = 2, Dh = 64, F = 960, V = 16,384, P = passes (3), S = AttnRes sources.

## tokenizer/ — Rust crate `dgpt-tokenizer` [Proposal, D11]
**Requirement: the tokenizer is implemented in Rust.**
- Architecture C (`../05_data_engineering/RUST_TOKENIZER_EVALUATION.md`):
  - the upstream `tokenizers` engines are pinned exactly, `=0.22.2` to train and `=1.0.1` to encode and decode;
  - DGPT code wraps them and owns sampling, the special-token policy, validation, sharding and manifests.
- Python never re-implements any of this.
- Crate details:
  - library `dgpt_tokenizer`, binary `dgpt-tok`;
  - edition 2024;
  - `Cargo.lock` committed;
  - `#![forbid(unsafe_code)]` in DGPT code;
  - errors through one `dgpt_tokenizer::Error` enum (`thiserror`), no panics on bad input.

```
tokenizer/
├── Cargo.toml  Cargo.lock
├── src/
│   ├── lib.rs              public API re-exports; crate docs
│   ├── main.rs             dgpt-tok CLI (clap): sample | train | validate | encode | bench | inspect
│   ├── config.rs           TokenizerConfig (TOML/JSON), validated
│   ├── corpus.rs           streaming JSONL/Parquet reader; split guard; deterministic sampler
│   ├── normalization.rs    identity normaliser + NFC-change detector (report only)
│   ├── pretokenizer.rs     builds the Digits + ByteLevel pre-tokenizer; exposes split() for tests
│   ├── byte_encoder.rs     GPT-2 byte <-> printable-char table (exports, inspection, tests)
│   ├── bpe/
│   │   ├── mod.rs          Engine facade: TrainEngine (0.22.2), EncodeEngine (1.0.1)
│   │   ├── trainer.rs      train(sample, cfg) -> TrainedTokenizer
│   │   ├── encoder.rs      encode_text / encode_batch with the collision policy enforced
│   │   ├── vocabulary.rs   Vocab: id<->bytes maps, size and uint16 checks
│   │   └── merges.rs       ordered merge list, export/import, hash
│   ├── decoder.rs          decode(ids) -> bytes; strict UTF-8 option
│   ├── special_tokens.rs   the 16 fixed specials, IDs 0-15, reserved names
│   ├── batch.rs            parallel document batching (rayon), back-pressure, thread count
│   ├── shard.rs            uint16 little-endian shard writer, temp-then-rename, progress file
│   ├── manifest.rs         tokenizer_manifest.json and data_manifest.json, SHA-256 of everything
│   ├── serialization.rs    tokenizer.json write/canonicalise, vocab.json, merges.txt
│   └── benchmarks/         mod.rs: timed runs and peak-RSS probe used by `dgpt-tok bench`
├── tests/                  integration tests (see TESTING_STRATEGY.md, "Tokenizer tests")
└── benches/                criterion: encode, decode, train-on-sample
```

| Module | Responsibility | Interface (Rust) |
|---|---|---|
| `config` | Every tunable in one validated struct; the hash goes into the manifest | `TokenizerConfig { vocab_size: u32 (=16_384), specials: SpecialTokens, digits_individual: bool, sample: SampleConfig { bytes_per_source, seed }, threads: usize }`; `TokenizerConfig::load(path) -> Result<Self>`; `validate()` rejects vocab_size ≥ 65,536 or not a multiple of 64 |
| `corpus` | Stream documents without loading a shard into RAM; refuse non-train splits when sampling; deterministic order | `DocStream::open(paths, format) -> impl Iterator<Item = Result<Doc>>`; `Doc { id: String, source: String, split: Split, text: String }`; `sample(stream, &SampleConfig) -> SampleReport { docs, bytes, sha256 }` |
| `normalization` | Documents that no normalisation is applied; reports how many documents NFC would change | `fn identity(s: &str) -> &str`; `nfc_change_rate(sample) -> f64` |
| `pretokenizer` | Builds the exact pre-tokenizer of `TOKENIZER_DESIGN.md` | `build() -> PreTokenizerWrapper`; `split(text) -> Vec<&str>` (tests only) |
| `byte_encoder` | GPT-2 byte-to-char table used by ByteLevel; makes vocab exports readable | `byte_to_char(u8) -> char`; `char_to_byte(char) -> Option<u8>`; bijection asserted in tests |
| `bpe::trainer` | Trains with the 0.22.2 engine; specials first; returns hashes | `train(sample: impl Iterator<Item=String> + Send, cfg) -> Result<TrainedTokenizer>` |
| `bpe::encoder` | The only encode path; always `add_special_tokens=false`, `encode_special_tokens=true` | `EncodeEngine::load(tokenizer_json) -> Result<Self>`; `encode_text(&str) -> Vec<u32>`; `encode_batch(&[String]) -> Vec<Vec<u32>>` |
| `bpe::vocabulary` | ID ↔ token bytes; size and bound checks | `Vocab::from_tokenizer(..)`; `len()`; `bytes(id) -> &[u8]`; `assert_fits_u16()` |
| `bpe::merges` | Ordered merges; export and import; SHA-256 | `Merges::export(path)`; `sha256()` |
| `decoder` | Decode to bytes; lossless for any ID sequence produced by the encoder | `decode(ids: &[u32]) -> Result<Vec<u8>>`; `decode_str(ids) -> Result<String>` |
| `special_tokens` | Fixed table of IDs 0-15; refuses any reordering | `const SPECIALS: [(&str, u32); 16]`; `EOS = 0`, `IM_START = 1`, `IM_END = 2`, `PAD = 3`; `is_special(id) -> bool` |
| `batch` | Parallel encoding over document batches with bounded memory | `encode_stream(engine, docs, batch_docs, threads, sink: impl FnMut(DocIds)) -> Result<Stats>` |
| `shard` | Writes `doc EOS doc EOS …` as little-endian u16; atomic finish; resume | `ShardWriter::create(dir, name) -> Result<Self>`; `push(&[u32]) -> Result<()>` (errors if any id ≥ 65,536); `finish() -> ShardInfo { tokens, docs, sha256 }`; `Progress::load(dir)` / `mark_done(shard)` |
| `manifest` | Provenance for reproducibility | `TokenizerManifest { engine_versions, config_sha256, sample_sha256, dataset_revisions, artifacts: {name: sha256}, seed, threads }`; `DataManifest` (schema in `schemas/`) |
| `serialization` | Writes and reads `tokenizer.json`; canonical-form round trip; plain exports | `save(&TrainedTokenizer, dir)`; `canonicalize(path) -> PathBuf`; `export_vocab_json`, `export_merges_txt` |
| `benchmarks` | Repeatable timing for TK-M4 | `run(cfg) -> BenchReport { train_s, encode_mb_s, decode_mb_s, tokens_s, peak_rss_mb, threads }` |

**CLI (`dgpt-tok`).** Every subcommand prints a JSON report and exits non-zero on any failed check.
- `sample --config c.toml --out sample/`
- `train --config c.toml --sample sample/ --out tok/`
- `validate --tok tok/ --heldout h.jsonl`
- `encode --tok tok/ --input <files> --out shards/ [--resume]`
- `bench --tok tok/ --input <files>`

**Python boundary [Proposal, D12]:**
- **Training:** no tokenizer is loaded (`data/loader.py` memory-maps shards).
- **Evaluation, SFT and generation:** `dgpt/tokenizer.py` is a thin wrapper around the official `tokenizers` 1.0.1 Python wheel. It loads the same `tokenizer.json`, checks its SHA-256 against the manifest, and enforces the same collision policy.
- **Bulk work:** runs as one `dgpt-tok` process per job, never a subprocess per batch.
- **Deferred:** a PyO3/maturin extension (`tokenizer/python/`), built only if a DGPT-specific Rust function is needed inside a Python loop.

## dgpt/tokenizer.py (Python, thin) [Proposal, D12]
| Function | Contract |
|---|---|
| `load(path, expected_sha256) -> Tok` | Raises if the file hash differs; compiles the official wheel's tokenizer |
| `Tok.encode(text) -> list[int]` | `add_special_tokens=False, encode_special_tokens=True` |
| `Tok.decode(ids) -> str` | Byte-exact inverse of `encode` for any text |
| `Tok.special(name) -> int` | IDs 0-15 from the fixed table; asserts the file agrees |

## model/layers.py
| Class | Interface | Shapes | Notes |
|---|---|---|---|
| `RMSNorm(dim, eps=1e-5)` | `forward(x)` | (..., dim) → same | fp32 statistics; learned gain init 1 |
| `Rotary(head_dim=64, theta=1e4, max_len=1024)` | `cos_sin(start, T)` | → (T, Dh/2) each | Buffers, not parameters |
| `GQAttention(cfg)` | `forward(h, rope, cache=None, start_pos=0, h_qkv=None)` | h: B x T x d → B x T x d | QK-norm before RoPE; SDPA `is_causal=(T > 1 and cache is empty)`; `h_qkv` = optional separate inputs for Q, K, V (4-site messages) |
| `SwiGLU(d, F)` | `forward(h)` | B x T x d → B x T x d | `down(silu(gate(h)) * up(h))` |
| `DecoderLayer(cfg)` | `forward(x, rope, *, sources=None, partial=None, msgs=None, cache=None, start_pos=0)` | returns updated residual (or partial in AttnRes mode) | Contains `attn_norm`, `attn`, `ffn_norm`, `ffn`, optional AttnRes queries |

## model/attnres.py
| Function / class | Interface | Shapes |
|---|---|---|
| `AttnResQuery(d)` | parameters `w` (d, zero-init), `key_gain` (d) | — |
| `mix(sources, partial, query)` | sources: list of S tensors B x T x d; returns B x T x d | softmax over S+1 in fp32 |

## model/messages.py
| Class | Interface | Shapes |
|---|---|---|
| `MessageReader(d)` | `forward(bank)`: bank list of 3 tensors B x T x d → m B x T x d | query (d, zero-init), key gain (d) |
| `LowRankGate(d, r)` | `forward(h, m)` → h' | W_down r x 2d (N(0, 0.02)); W_f, W_g d x r and b_f, b_g d (zero) → f = 1, g = 0 at init |
| `VectorGate(d)` | `forward(h, m)` → h + g ⊙ m | g (d, zero) |

## model/loss.py
`chunked_softcap_ce(x, weight, targets, cap=30.0, chunk=2048, ignore_index=-100) -> (loss_sum, n_tokens)`; x: B x T x d (after final norm), weight: V x d (tied). Computes logits per chunk in fp16, softcap and loss in fp32; returns sums so DDP can all-reduce exact means.

## model/standard.py — `DGPTStandard(cfg)`
| Method | Contract |
|---|---|
| `forward(ids, targets=None, cache=None, start_pos=0)` | ids B x T → (logits B x 1 x V at inference, loss scalar in training) |
| `param_groups(wd)` | two groups; asserts unique coverage |
| `num_params()` | unique count (must equal calculator) |

## model/loop.py — `DGPTLoop(cfg)`
Same interface as Standard. Internals: `prelude` (ModuleList of 4), `core` (ModuleList of 8, **built once**), `coda` (ModuleList of 4), `prelude_norm`, `pass_emb` (P x d) if enabled, `readers[l][site]`, `gates[l][site]`, Parcae `log_A`, `log_dt`, `B` if `pass_state == "parcae"`. Cache slots keyed by (layer index, pass). Diagnostics hook: `last_diagnostics` dict (gate stats, entropies, per-pass RMS).

## model/kv_cache.py — `KVCache(n_slots, B, Hk, T_max, Dh, dtype, device)`
`update(slot, k, v, start_pos) -> (k_all, v_all)`; pre-allocated tensors; `n_slots` = 16 (Standard) or 32 (L6).

## data/loader.py — `WindowLoader(manifest, split, batch, rank, world, consumed_windows=0)`
Yields `(x, y)` B x 1,024 int64 pinned tensors; deterministic order from manifest seed; `state_dict()` / `load_state_dict()`. Reads uint16 shards written by `dgpt-tok encode` through `np.memmap`; checks the manifest's tokenizer SHA-256; never loads a tokenizer.

## train/schedule.py
`wsd_lr(step, total, peak, warmup=200, decay_frac=0.2, shape="one_minus_sqrt") -> float` (pure function).

## train/checkpoint.py
`save(run_dir, state) -> step_dir` (protocol in `../06_training/CHECKPOINT_AND_RESUME.md`); `latest_verified(run_dir) -> step_dir | None`; `load(step_dir) -> state`; `verify(step_dir) -> bool`.

## eval/lm_eval.py
`evaluate(model, loader, bytes_per_window) -> {loss, bpb, per_source}`; fixed windows; DDP-aware sums.

## sft/template.py
`render(messages, add_generation_prompt) -> str`; `tokenize_with_mask(messages) -> (ids, labels)`. Uses `dgpt/tokenizer.py`; chat markers are inserted as IDs 1 and 2, never by encoding their strings.

## infer/generate.py
`generate(model, ids, max_new_tokens, temperature, top_k, top_p, stop_ids) -> ids`.
