//! DGPT Phase 0 tokenizer benchmark (proof of concept; research only, not the production crate).
//! Subcommands print one JSON object of metrics to stdout.
//!   hf-train      <train.jsonl> <vocab> <out tokenizer.json>   (tokenizers 0.22.2: the release that still trains)
//!   hf-encode     <tokenizer.json> <heldout.jsonl>            (tokenizers 1.0.1 inference engine)
//!   hf022-encode  <tokenizer.json> <heldout.jsonl>            (tokenizers 0.22.2 encode_batch, cross-version check)
//!   custom-train  <train.jsonl> <vocab> <out merges.txt>       (option B)
//!   custom-encode <merges.txt> <heldout.jsonl>
//!   special-check <tokenizer.json>                            (special-token collision behaviour)
mod custom_bpe;

use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::time::Instant;

const SPECIALS: [&str; 4] = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>"];

fn specials() -> Vec<String> {
    let mut v: Vec<String> = SPECIALS.iter().map(|s| s.to_string()).collect();
    v.extend((0..12).map(|i| format!("<|reserved_{i}|>"))); // ids 4-15, as in TOKENIZER_DESIGN.md
    v
}

fn read_jsonl(path: &str) -> (Vec<String>, Vec<String>) {
    let data = std::fs::read_to_string(path).expect("read corpus");
    let (mut dom, mut txt) = (Vec::new(), Vec::new());
    for line in data.lines().filter(|l| !l.is_empty()) {
        let v: Value = serde_json::from_str(line).expect("valid jsonl");
        dom.push(v["domain"].as_str().unwrap().to_string());
        txt.push(v["text"].as_str().unwrap().to_string());
    }
    (dom, txt)
}

fn peak_rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).map(|l| l.to_string()))
        .and_then(|l| l.split_whitespace().nth(1).and_then(|n| n.parse().ok()))
        .unwrap_or(0)
}

fn sha_file(p: &str) -> String {
    hex::encode(Sha256::digest(std::fs::read(p).expect("read output")))
}

/// Shared metrics for every encoder: throughput, bytes/token per domain, round trip, id hash.
fn report(name: &str, dom: &[String], txt: &[String], ids: &[Vec<u32>], enc_s: f64,
          decoded: &[Vec<u8>], dec_s: f64, vocab: usize) -> Value {
    let bytes: usize = txt.iter().map(|t| t.len()).sum();
    let toks: usize = ids.iter().map(|v| v.len()).sum();
    let mut per: FxHashMap<&str, (usize, usize)> = FxHashMap::default();
    for i in 0..txt.len() {
        let e = per.entry(dom[i].as_str()).or_insert((0, 0));
        e.0 += txt[i].len();
        e.1 += ids[i].len();
    }
    let per_dom: std::collections::BTreeMap<&str, f64> =
        per.iter().map(|(d, (b, t))| (*d, *b as f64 / (*t).max(1) as f64)).collect();
    let fails = txt.iter().zip(decoded).filter(|(t, d)| t.as_bytes() != d.as_slice()).count();
    let max_id = ids.iter().flatten().copied().max().unwrap_or(0);
    let mut h = Sha256::new();
    for v in ids {
        for &x in v {
            h.update(x.to_le_bytes());
        }
        h.update(u32::MAX.to_le_bytes()); // document separator
    }
    json!({
        "engine": name, "threads": rayon::current_num_threads(), "docs": txt.len(),
        "bytes": bytes, "tokens": toks, "bytes_per_token": bytes as f64 / toks.max(1) as f64,
        "bytes_per_token_by_domain": per_dom,
        "encode_s": enc_s, "encode_MB_per_s": bytes as f64 / 1e6 / enc_s,
        "encode_Mtok_per_s": toks as f64 / 1e6 / enc_s,
        "decode_s": dec_s, "decode_MB_per_s": bytes as f64 / 1e6 / dec_s,
        "roundtrip_failures": fails, "max_id": max_id, "vocab_size": vocab,
        "fits_uint16": max_id < 65536, "ids_sha256": hex::encode(h.finalize()),
        "peak_rss_mb": peak_rss_kb() as f64 / 1024.0,
    })
}

fn hf_train(corpus: &str, vocab: usize, out: &str) -> Value {
    use tk022::models::TrainerWrapper;
    use tk022::models::bpe::{BPE, BpeTrainer};
    use tk022::pre_tokenizers::{byte_level::ByteLevel, digits::Digits, sequence::Sequence};
    use tk022::{AddedToken, DecoderWrapper, PreTokenizerWrapper, Tokenizer};
    let (_, txt) = read_jsonl(corpus);
    let t0 = Instant::now();
    let mut tok = Tokenizer::new(BPE::default());
    tok.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
        PreTokenizerWrapper::Digits(Digits::new(true)),
        PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, true, true)),
    ]))));
    tok.with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevel::default())));
    let sp: Vec<AddedToken> = specials().into_iter().map(|s| AddedToken::from(s, true)).collect();
    let mut trainer = TrainerWrapper::BpeTrainer(
        BpeTrainer::builder()
            .vocab_size(vocab)
            .min_frequency(0)
            .show_progress(false)
            .special_tokens(sp)
            .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
            .build(),
    );
    tok.train(&mut trainer, txt.iter()).expect("train");
    let secs = t0.elapsed().as_secs_f64();
    tok.save(out, false).expect("save");
    json!({"engine": "hf-tokenizers-0.22.2", "task": "train", "threads": rayon::current_num_threads(),
           "train_bytes": txt.iter().map(|t| t.len()).sum::<usize>(), "vocab": tok.get_vocab_size(true),
           "train_s": secs, "peak_rss_mb": peak_rss_kb() as f64 / 1024.0, "artifact_sha256": sha_file(out)})
}

fn hf_encode(tokjson: &str, corpus: &str) -> Value {
    use tokenizers::{DecodeOptions, EncodeOptions};
    let tok = tokenizers::from_file(tokjson).expect("load tokenizer.json in 1.0.1");
    let (dom, txt) = read_jsonl(corpus);
    let mut o = EncodeOptions::default();
    o.add_special_tokens = false;
    o.encode_special_tokens = true; // data path: literal special strings are plain text
    let t0 = Instant::now();
    let enc = tok.encode(txt.clone(), &o).wait().expect("encode");
    let enc_s = t0.elapsed().as_secs_f64();
    let ids: Vec<Vec<u32>> = enc.iter().map(|e| e.ids().to_vec()).collect();
    let t1 = Instant::now();
    let dec: Vec<Vec<u8>> = ids.par_iter()
        .map(|v| tok.decode(v, &DecodeOptions::default()).expect("decode").into_bytes()).collect();
    let dec_s = t1.elapsed().as_secs_f64();
    report("hf-tokenizers-1.0.1", &dom, &txt, &ids, enc_s, &dec, dec_s, 0)
}

fn hf022_encode(tokjson: &str, corpus: &str) -> Value {
    let mut tok = tk022::Tokenizer::from_file(tokjson).expect("load");
    tok.set_encode_special_tokens(true);
    let (dom, txt) = read_jsonl(corpus);
    let t0 = Instant::now();
    let enc = tok.encode_batch_fast(txt.clone(), false).expect("encode");
    let enc_s = t0.elapsed().as_secs_f64();
    let ids: Vec<Vec<u32>> = enc.iter().map(|e| e.get_ids().to_vec()).collect();
    let t1 = Instant::now();
    let dec: Vec<Vec<u8>> = ids.par_iter().map(|v| tok.decode(v, true).expect("decode").into_bytes()).collect();
    let dec_s = t1.elapsed().as_secs_f64();
    report("hf-tokenizers-0.22.2", &dom, &txt, &ids, enc_s, &dec, dec_s, tok.get_vocab_size(true))
}

fn custom_train(corpus: &str, vocab: u32, out: &str) -> Value {
    let (_, txt) = read_jsonl(corpus);
    let t0 = Instant::now();
    let bpe = custom_bpe::Bpe::train(&txt, vocab);
    let secs = t0.elapsed().as_secs_f64();
    std::fs::write(out, bpe.merges_text()).expect("write merges");
    json!({"engine": "custom-bpe", "task": "train", "threads": rayon::current_num_threads(),
           "train_bytes": txt.iter().map(|t| t.len()).sum::<usize>(), "vocab": bpe.tokens.len(),
           "train_s": secs, "peak_rss_mb": peak_rss_kb() as f64 / 1024.0, "artifact_sha256": sha_file(out)})
}

fn custom_encode(merges: &str, corpus: &str) -> Value {
    let pairs: Vec<(u32, u32)> = std::fs::read_to_string(merges).expect("read merges").lines()
        .map(|l| { let mut it = l.split(' ').map(|x| x.parse::<u32>().unwrap()); (it.next().unwrap(), it.next().unwrap()) })
        .collect();
    let bpe = custom_bpe::Bpe::from_merges(pairs);
    let (dom, txt) = read_jsonl(corpus);
    let t0 = Instant::now();
    let ids: Vec<Vec<u32>> = txt.par_iter().map_init(FxHashMap::default, |c, t| bpe.encode(t, c)).collect();
    let enc_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let dec: Vec<Vec<u8>> = ids.par_iter().map(|v| bpe.decode(v)).collect();
    let dec_s = t1.elapsed().as_secs_f64();
    report("custom-bpe", &dom, &txt, &ids, enc_s, &dec, dec_s, bpe.tokens.len())
}

fn special_check(tokjson: &str) -> Value {
    use tokenizers::EncodeOptions;
    let tok = tokenizers::from_file(tokjson).expect("load");
    let s = "a <|endoftext|> b <|im_start|>";
    let mut res = serde_json::Map::new();
    for flag in [false, true] {
        let mut o = EncodeOptions::default();
        o.add_special_tokens = false;
        o.encode_special_tokens = flag;
        let ids = tok.encode(s, &o).wait().expect("encode")[0].ids().to_vec();
        res.insert(format!("encode_special_tokens={flag}"),
                   json!({"ids": ids, "contains_special_id": ids.iter().any(|&i| i < 16)}));
    }
    let empty = tok.encode("", &EncodeOptions::default()).wait().expect("encode")[0].ids().len();
    res.insert("empty_input_tokens".into(), json!(empty));
    Value::Object(res)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = match a.get(1).map(|s| s.as_str()) {
        Some("hf-train") => hf_train(&a[2], a[3].parse().unwrap(), &a[4]),
        Some("hf-encode") => hf_encode(&a[2], &a[3]),
        Some("hf022-encode") => hf022_encode(&a[2], &a[3]),
        Some("custom-train") => custom_train(&a[2], a[3].parse().unwrap(), &a[4]),
        Some("custom-encode") => custom_encode(&a[2], &a[3]),
        Some("special-check") => special_check(&a[2]),
        _ => { eprintln!("see header comment for usage"); std::process::exit(2) }
    };
    println!("{out}");
}
