//! dgpt-tok: DGPT tokenizer and data-preprocessing CLI. Every subcommand prints one JSON object.
//!
//!   prepare  <out_dir> <min_chars> <val_frac> <test_frac> <raw1.jsonl> [raw2.jsonl ...]
//!            (input order = dedup priority, e.g. finemath fineweb_edu cosmopedia)
//!   train    <out_dir> <vocab> <seed> <train_a.jsonl>=<quota_bytes> [...]
//!   encode   <tokenizer.json> <clean_dir> <shard_dir> [max_shard_tokens]
//!   validate <tokenizer.json> <docs.jsonl> [max_docs]
//!   bench    <tokenizer.json> <docs.jsonl>
use dgpt_tokenizer as dt;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Specials must hold ids 0-15 in the trained artifact.
fn special_ids_ok(tok_json: &Path) -> Result<bool, String> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(tok_json).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let vocab = &v["model"]["vocab"];
    Ok(dt::specials().iter().enumerate().all(|(i, s)| vocab[s].as_u64() == Some(i as u64)))
}

fn train_cmd(a: &[String]) -> Result<Value, String> {
    let out = PathBuf::from(&a[0]);
    let vocab: usize = a[1].parse().map_err(|_| "vocab must be an integer")?;
    let seed: u64 = a[2].parse().map_err(|_| "seed must be an integer")?;
    let files: Vec<(PathBuf, u64)> = a[3..].iter().map(|s| {
        let (p, q) = s.rsplit_once('=').ok_or(format!("expected <file>=<quota_bytes>, got {s}"))?;
        Ok((PathBuf::from(p), q.parse::<u64>().map_err(|_| format!("bad quota in {s}"))?))
    }).collect::<Result<_, String>>()?;
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let (texts, sample_info) = dt::sample(&files, seed)?;
    let tj = out.join("tokenizer.json");
    let t0 = Instant::now();
    dt::train(&texts, vocab, &tj)?;
    let secs = t0.elapsed().as_secs_f64();
    dt::export_vocab_merges(&tj, &out)?;
    let enc = dt::Encoder::load(&tj)?;
    let ok = special_ids_ok(&tj)?;
    if !ok { return Err("special tokens did not receive ids 0-15".into()); }
    let sha = |p: &Path| dt::sha_file(p).map_err(|e| e.to_string());
    let m = json!({
        "engines": {"train": "tokenizers 0.22.2", "encode_decode": "tokenizers 1.0.1"},
        "vocab_size_requested": vocab, "vocab_size": enc.vocab_size, "seed": seed,
        "threads": rayon::current_num_threads(), "train_seconds": secs,
        "sample": sample_info, "special_tokens": dt::specials(), "special_ids_0_15": ok,
        "artifacts": {"tokenizer.json": sha(&tj)?, "vocab.json": sha(&out.join("vocab.json"))?,
                      "merges.txt": sha(&out.join("merges.txt"))?},
    });
    std::fs::write(out.join("tokenizer_manifest.json"), serde_json::to_string_pretty(&m).unwrap())
        .map_err(|e| e.to_string())?;
    Ok(m)
}

fn load_texts(p: &str, max: usize) -> Result<Vec<String>, String> {
    Ok(dt::read_docs(Path::new(p))?.0.into_iter().take(max).map(|d| d.text).collect())
}

fn bench_cmd(a: &[String]) -> Result<Value, String> {
    let enc = dt::Encoder::load(Path::new(&a[0]))?;
    let texts = load_texts(&a[1], usize::MAX)?;
    let bytes: usize = texts.iter().map(|t| t.len()).sum();
    let t0 = Instant::now();
    let ids = enc.encode_batch(texts.clone())?;
    let enc_s = t0.elapsed().as_secs_f64();
    let toks: usize = ids.iter().map(|v| v.len()).sum();
    let t1 = Instant::now();
    for v in &ids { enc.decode(v)?; }
    let dec_s = t1.elapsed().as_secs_f64();
    Ok(json!({"docs": texts.len(), "bytes": bytes, "tokens": toks, "threads": rayon::current_num_threads(),
              "bytes_per_token": bytes as f64 / toks.max(1) as f64,
              "encode_MB_per_s": bytes as f64 / 1e6 / enc_s, "encode_Mtok_per_s": toks as f64 / 1e6 / enc_s,
              "decode_MB_per_s_single_thread": bytes as f64 / 1e6 / dec_s}))
}

fn run(a: &[String]) -> Result<Value, String> {
    let cmd = a.get(1).map(|s| s.as_str()).unwrap_or("");
    let need = |n: usize| if a.len() < n + 2 { Err(format!("{cmd}: missing arguments (see src/main.rs)")) } else { Ok(()) };
    match cmd {
        "prepare" => {
            need(5)?;
            let cfg = dt::PrepareConfig {
                min_chars: a[3].parse().map_err(|_| "min_chars")?,
                val_frac: a[4].parse().map_err(|_| "val_frac")?,
                test_frac: a[5].parse().map_err(|_| "test_frac")?,
            };
            let inputs: Vec<PathBuf> = a[6..].iter().map(PathBuf::from).collect();
            dt::prepare(&inputs, Path::new(&a[2]), &cfg)
        }
        "train" => { need(4)?; train_cmd(&a[2..]) }
        "encode" => {
            need(3)?;
            let max = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(dt::MAX_SHARD_TOKENS);
            dt::encode_shards(Path::new(&a[2]), Path::new(&a[3]), Path::new(&a[4]), 512, max)
        }
        "validate" => {
            need(2)?;
            let max = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(10_000);
            let enc = dt::Encoder::load(Path::new(&a[2]))?;
            dt::validate(&enc, &load_texts(&a[3], max)?)
        }
        "bench" => { need(2)?; bench_cmd(&a[2..]) }
        _ => Err("usage: dgpt-tok prepare|train|encode|validate|bench ... (see src/main.rs header)".into()),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match run(&a) {
        Ok(v) => println!("{}", serde_json::to_string_pretty(&v).unwrap()),
        Err(e) => { eprintln!("error: {e}"); std::process::exit(1) }
    }
}
