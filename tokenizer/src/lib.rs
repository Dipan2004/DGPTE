//! DGPT Rust-first tokenizer and data preprocessing (docs/05_data_engineering/TOKENIZER_DESIGN.md, D11/D12).
//!
//! Architecture C: upstream `tokenizers` 0.22.2 trains byte-level BPE, upstream 1.0.1 encodes and
//! decodes; this crate owns filtering, exact dedup, document-hash splits, the deterministic training
//! sample, the special-token policy, validation, uint16 shards and manifests.
//!
//! Document JSONL format (one object per line): {"id": str, "source": str, "text": str}.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

pub const EOS_ID: u32 = 0;
pub const N_SPECIAL: u32 = 16;
pub const SPLITS: [&str; 3] = ["train", "val", "test"];
/// DATA_STORAGE_FORMAT.md: at most 2^28 tokens (512 MiB) per shard file.
pub const MAX_SHARD_TOKENS: usize = 1 << 28;

/// Special tokens with fixed ids 0-15 (TOKENIZER_DESIGN.md).
pub fn specials() -> Vec<String> {
    let mut v: Vec<String> = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>"]
        .iter().map(|s| s.to_string()).collect();
    v.extend((0..12).map(|i| format!("<|reserved_{i}|>")));
    v
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Doc {
    pub id: String,
    pub source: String,
    pub text: String,
}

pub fn sha256_hex(b: &[u8]) -> String {
    hex::encode(Sha256::digest(b))
}

pub fn sha_file(p: &Path) -> std::io::Result<String> {
    // Streamed so 512 MiB shards do not need to fit in memory twice.
    let mut h = Sha256::new();
    let mut r = BufReader::new(fs::File::open(p)?);
    loop {
        let buf = r.fill_buf()?;
        if buf.is_empty() { break; }
        h.update(buf);
        let n = buf.len();
        r.consume(n);
    }
    Ok(hex::encode(h.finalize()))
}

fn err<E: std::fmt::Display>(e: E) -> String { e.to_string() }

/// Read a JSONL file of documents. Lines that are not valid UTF-8 or not valid JSON are counted, not fatal.
pub fn read_docs(path: &Path) -> Result<(Vec<Doc>, usize), String> {
    let mut r = BufReader::new(fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let (mut docs, mut bad) = (Vec::new(), 0usize);
    let mut line = Vec::new();
    loop {
        line.clear();
        if r.read_until(b'\n', &mut line).map_err(err)? == 0 { break; }
        let Ok(s) = std::str::from_utf8(&line) else { bad += 1; continue };
        let s = s.trim_end_matches(['\n', '\r']);
        if s.is_empty() { continue; }
        match serde_json::from_str::<Doc>(s) { Ok(d) => docs.push(d), Err(_) => bad += 1 }
    }
    Ok((docs, bad))
}

pub fn write_docs(path: &Path, docs: &[Doc]) -> Result<(), String> {
    let tmp = path.with_extension("jsonl.tmp");
    let mut w = BufWriter::new(fs::File::create(&tmp).map_err(err)?);
    for d in docs {
        serde_json::to_writer(&mut w, d).map_err(err)?;
        w.write_all(b"\n").map_err(err)?;
    }
    w.flush().map_err(err)?;
    drop(w);
    fs::rename(&tmp, path).map_err(err)
}

/// Exact-dedup key: SHA-256 of lowercased text with whitespace runs collapsed (DATA_DEDUPLICATION.md).
pub fn dedup_key(text: &str) -> [u8; 32] {
    let norm: String = text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    Sha256::digest(norm.as_bytes()).into()
}

/// Document-level split from a hash of the stable document id (TRAIN_VALIDATION_SPLIT.md rule 1).
pub fn assign_split(source: &str, id: &str, val_frac: f64, test_frac: f64) -> &'static str {
    let h = Sha256::digest(format!("{source}\0{id}").as_bytes());
    let u = u64::from_be_bytes(h[..8].try_into().unwrap()) as f64 / u64::MAX as f64;
    if u < test_frac { "test" } else if u < test_frac + val_frac { "val" } else { "train" }
}

pub struct PrepareConfig {
    pub min_chars: usize,
    pub val_frac: f64,
    pub test_frac: f64,
}

/// Filter, exact cross-source dedup (priority = order of `inputs`), then split. Dedup runs before the
/// split so no duplicate crosses sets. Writes `<out>/<split>_<source>.jsonl` and returns statistics.
pub fn prepare(inputs: &[PathBuf], out: &Path, cfg: &PrepareConfig) -> Result<Value, String> {
    fs::create_dir_all(out).map_err(err)?;
    let mut seen: HashSet<[u8; 32]> = HashSet::new();
    let mut stats = serde_json::Map::new();
    for path in inputs {
        let (docs, bad) = read_docs(path)?;
        let source = docs.first().map(|d| d.source.clone())
            .ok_or_else(|| format!("{}: no documents", path.display()))?;
        let n_in = docs.len();
        let (mut short, mut dup, mut wrong_src) = (0usize, 0usize, 0usize);
        let mut by_split: BTreeMap<&str, Vec<Doc>> = SPLITS.iter().map(|s| (*s, Vec::new())).collect();
        for d in docs {
            if d.source != source { wrong_src += 1; continue; }
            if d.text.chars().count() < cfg.min_chars { short += 1; continue; }
            if !seen.insert(dedup_key(&d.text)) { dup += 1; continue; }
            let s = assign_split(&d.source, &d.id, cfg.val_frac, cfg.test_frac);
            by_split.get_mut(s).unwrap().push(d);
        }
        let mut kept = serde_json::Map::new();
        for (split, v) in &by_split {
            write_docs(&out.join(format!("{split}_{source}.jsonl")), v)?;
            kept.insert(split.to_string(), json!({
                "docs": v.len(), "bytes": v.iter().map(|d| d.text.len()).sum::<usize>()}));
        }
        stats.insert(source, json!({"input_docs": n_in, "invalid_lines": bad, "removed_short": short,
            "removed_exact_duplicate": dup, "removed_wrong_source": wrong_src, "kept": kept}));
    }
    let s = json!({"min_chars": cfg.min_chars, "val_frac": cfg.val_frac, "test_frac": cfg.test_frac,
                   "dedup": "exact sha256 of lowercased, whitespace-collapsed text; priority = input order",
                   "sources": stats});
    fs::write(out.join("prepare_stats.json"), serde_json::to_string_pretty(&s).unwrap()).map_err(err)?;
    Ok(s)
}

/// Deterministic tokenizer-training sample: train-split documents ordered by SHA-256(seed, source, id),
/// taken until each source's byte quota is met. Refuses any file that is not a train split.
pub fn sample(train_files: &[(PathBuf, u64)], seed: u64) -> Result<(Vec<String>, Value), String> {
    let mut texts = Vec::new();
    let mut per = serde_json::Map::new();
    for (path, quota) in train_files {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !name.starts_with("train_") {
            return Err(format!("refusing non-train file for tokenizer sample: {name}"));
        }
        let (mut docs, _) = read_docs(path)?;
        docs.sort_by_cached_key(|d| Sha256::digest(format!("{seed}\0{}\0{}", d.source, d.id).as_bytes()));
        let (mut bytes, mut n) = (0u64, 0usize);
        for d in docs {
            if bytes >= *quota { break; }
            bytes += d.text.len() as u64;
            n += 1;
            texts.push(d.text);
        }
        per.insert(name.to_string(), json!({"quota_bytes": quota, "bytes": bytes, "docs": n}));
    }
    let mut h = Sha256::new();
    for t in &texts { h.update(t.as_bytes()); h.update([0xFFu8]); }
    Ok((texts, json!({"seed": seed, "per_file": per, "sample_sha256": hex::encode(h.finalize())})))
}

/// Train byte-level BPE with the 0.22.2 engine. Specials registered first → ids 0-15.
pub fn train(texts: &[String], vocab_size: usize, out_json: &Path) -> Result<(), String> {
    use tk022::models::TrainerWrapper;
    use tk022::models::bpe::{BPE, BpeTrainer};
    use tk022::pre_tokenizers::{byte_level::ByteLevel, digits::Digits, sequence::Sequence};
    use tk022::{AddedToken, DecoderWrapper, PreTokenizerWrapper, Tokenizer};
    let mut tok = Tokenizer::new(BPE::default());
    tok.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        PreTokenizerWrapper::Digits(Digits::new(true)),
        PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, true, true)),
    ]))));
    tok.with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevel::default())));
    let sp: Vec<AddedToken> = specials().into_iter().map(|s| AddedToken::from(s, true)).collect();
    let mut trainer = TrainerWrapper::BpeTrainer(
        BpeTrainer::builder()
            .vocab_size(vocab_size)
            .min_frequency(0)
            .show_progress(false)
            .special_tokens(sp)
            .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
            .build(),
    );
    tok.train(&mut trainer, texts.iter()).map_err(err)?;
    tok.save(out_json, false).map_err(err)?;
    Ok(())
}

/// Export vocab.json and merges.txt from tokenizer.json (inspection only; never the source of truth).
pub fn export_vocab_merges(tok_json: &Path, out_dir: &Path) -> Result<(), String> {
    let v: Value = serde_json::from_str(&fs::read_to_string(tok_json).map_err(err)?).map_err(err)?;
    fs::write(out_dir.join("vocab.json"), serde_json::to_string(&v["model"]["vocab"]).unwrap()).map_err(err)?;
    let merges = v["model"]["merges"].as_array().ok_or("no merges")?;
    let mut s = String::from("#version: 0.2\n");
    for m in merges {
        match m {
            Value::String(x) => s.push_str(x),
            Value::Array(p) => s.push_str(&format!("{} {}", p[0].as_str().unwrap_or(""), p[1].as_str().unwrap_or(""))),
            _ => return Err("unexpected merge format".into()),
        }
        s.push('\n');
    }
    fs::write(out_dir.join("merges.txt"), s).map_err(err)
}

/// The 1.0.1 inference engine with the DGPT data-path policy:
/// `encode_special_tokens = true`, `add_special_tokens = false` (special strings in data are text).
pub struct Encoder {
    tok: tokenizers::Tokenizer,
    pub vocab_size: u32,
}

impl Encoder {
    pub fn load(tok_json: &Path) -> Result<Self, String> {
        let tok = tokenizers::from_file(tok_json.to_str().ok_or("bad path")?).map_err(err)?;
        let v: Value = serde_json::from_str(&fs::read_to_string(tok_json).map_err(err)?).map_err(err)?;
        let vocab = v["model"]["vocab"].as_object().ok_or("no vocab")?;
        let extra = v["added_tokens"].as_array().map(|a| a.iter()
            .filter(|t| !vocab.contains_key(t["content"].as_str().unwrap_or(""))).count()).unwrap_or(0);
        Ok(Self { tok, vocab_size: (vocab.len() + extra) as u32 })
    }

    pub fn encode_batch(&self, texts: Vec<String>) -> Result<Vec<Vec<u32>>, String> {
        if texts.is_empty() { return Ok(vec![]); }
        let mut o = tokenizers::EncodeOptions::default();
        o.add_special_tokens = false;
        o.encode_special_tokens = true;
        let enc = self.tok.encode(texts, &o).wait().map_err(err)?;
        Ok(enc.iter().map(|e| e.ids().to_vec()).collect())
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.encode_batch(vec![text.to_string()])?.pop().unwrap_or_default())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        self.tok.decode(ids, &tokenizers::DecodeOptions::default()).map_err(err)
    }
}

/// Plain-text ids must lie in [16, vocab): no special id may come out of ordinary text (TK-M3).
pub fn check_ids(ids: &[u32], vocab: u32) -> Result<(), String> {
    if let Some(&bad) = ids.iter().find(|&&i| i < N_SPECIAL || i >= vocab) {
        return Err(format!("token id {bad} out of plain-text range [{N_SPECIAL}, {vocab})"));
    }
    Ok(())
}

fn write_shard(out: &Path, name: &str, buf: &[u16]) -> Result<String, String> {
    let tmp = out.join(format!("{name}.tmp"));
    let mut w = BufWriter::new(fs::File::create(&tmp).map_err(err)?);
    for &t in buf { w.write_all(&t.to_le_bytes()).map_err(err)?; }
    w.flush().map_err(err)?;
    w.get_ref().sync_all().map_err(err)?;
    drop(w);
    let sha = sha_file(&tmp).map_err(err)?;
    fs::rename(&tmp, out.join(name)).map_err(err)?;
    Ok(sha)
}

/// Encode every `<split>_<source>.jsonl` in `clean` into little-endian uint16 shards:
/// `doc EOS doc EOS ...`, one stream per split per source, ≤ max_shard_tokens per file.
/// Shards are written to `.tmp`, hashed, then renamed; a `<stem>.done.json` marker makes reruns skip
/// finished streams (resume after a killed session).
pub fn encode_shards(tok_json: &Path, clean: &Path, out: &Path, batch: usize, max_shard_tokens: usize)
    -> Result<Value, String> {
    fs::create_dir_all(out).map_err(err)?;
    let enc = Encoder::load(tok_json)?;
    if enc.vocab_size > 65536 { return Err("vocab does not fit uint16".into()); }
    let mut files: Vec<PathBuf> = fs::read_dir(clean).map_err(err)?.filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "jsonl")).collect();
    files.sort();
    let mut shards = Vec::new();
    for f in files {
        let stem = f.file_stem().unwrap().to_string_lossy().to_string(); // e.g. train_fineweb_edu
        let split = stem.split('_').next().unwrap_or("").to_string();
        if !SPLITS.contains(&split.as_str()) { continue; }
        let source = stem[split.len() + 1..].to_string();
        let marker = out.join(format!("{stem}.done.json"));
        if marker.exists() {
            let v: Value = serde_json::from_str(&fs::read_to_string(&marker).map_err(err)?).map_err(err)?;
            shards.extend(v.as_array().cloned().unwrap_or_default());
            continue;
        }
        let (docs, _) = read_docs(&f)?;
        let mut file_shards: Vec<Value> = Vec::new();
        let mut buf: Vec<u16> = Vec::new();
        let mut n_docs = 0usize;
        let close = |buf: &mut Vec<u16>, n_docs: &mut usize, list: &mut Vec<Value>| -> Result<(), String> {
            if buf.is_empty() { return Ok(()); }
            let name = format!("{stem}_{:03}.bin", list.len());
            let sha = write_shard(out, &name, buf)?;
            list.push(json!({"file": name, "split": split, "source": source,
                             "tokens": buf.len(), "docs": *n_docs, "sha256": sha}));
            buf.clear();
            *n_docs = 0;
            Ok(())
        };
        for chunk in docs.chunks(batch.max(1)) {
            let ids = enc.encode_batch(chunk.iter().map(|d| d.text.clone()).collect())?;
            for (d, v) in chunk.iter().zip(ids) {
                check_ids(&v, enc.vocab_size).map_err(|e| format!("doc {}: {e}", d.id))?;
                if buf.len() + v.len() + 1 > max_shard_tokens {
                    close(&mut buf, &mut n_docs, &mut file_shards)?;
                }
                buf.extend(v.iter().map(|&x| x as u16));
                buf.push(EOS_ID as u16);
                n_docs += 1;
            }
        }
        close(&mut buf, &mut n_docs, &mut file_shards)?;
        fs::write(&marker, serde_json::to_string(&file_shards).unwrap()).map_err(err)?;
        shards.extend(file_shards);
    }
    let tok_sha = sha_file(tok_json).map_err(err)?;
    let mut totals: BTreeMap<String, u64> = BTreeMap::new();
    for s in &shards {
        *totals.entry(format!("{}/{}", s["split"].as_str().unwrap(), s["source"].as_str().unwrap()))
            .or_default() += s["tokens"].as_u64().unwrap();
    }
    let m = json!({"format": "uint16 little-endian, documents separated by EOS id 0",
                   "tokenizer_sha256": tok_sha, "vocab_size": enc.vocab_size, "eos_id": EOS_ID,
                   "shards": shards, "tokens_by_split_source": totals});
    if tok_json.canonicalize().ok() != out.join("tokenizer.json").canonicalize().ok() {
        fs::copy(tok_json, out.join("tokenizer.json")).map_err(err)?;
    }
    fs::write(out.join("data_manifest.json"), serde_json::to_string_pretty(&m).unwrap()).map_err(err)?;
    Ok(m)
}

/// Validation suite (TK-M3) on documents: round trip, special-id policy, id bounds, empty input.
pub fn validate(enc: &Encoder, texts: &[String]) -> Result<Value, String> {
    let ids = enc.encode_batch(texts.to_vec())?;
    let fails: usize = texts.par_iter().zip(ids.par_iter())
        .filter(|(t, v)| enc.decode(v).map(|d| &d != *t).unwrap_or(true)).count();
    let bad_ids = ids.iter().filter(|v| check_ids(v, enc.vocab_size).is_err()).count();
    let lit = enc.encode("a <|endoftext|> b <|im_start|>")?;
    let bytes: usize = texts.iter().map(|t| t.len()).sum();
    let toks: usize = ids.iter().map(|v| v.len()).sum();
    let lit_ok = lit.iter().all(|&i| i >= N_SPECIAL);
    let r = json!({"docs": texts.len(), "roundtrip_failures": fails, "docs_with_out_of_range_ids": bad_ids,
                   "literal_specials_are_text": lit_ok, "empty_input_tokens": enc.encode("")?.len(),
                   "bytes_per_token": bytes as f64 / toks.max(1) as f64, "vocab_size": enc.vocab_size});
    if fails > 0 || bad_ids > 0 || !lit_ok {
        return Err(format!("validation failed: {r}"));
    }
    Ok(r)
}
