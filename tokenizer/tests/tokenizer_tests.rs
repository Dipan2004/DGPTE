//! Integration tests for dgpt-tokenizer (TESTING_STRATEGY.md tokenizer section, TK-M3).
//! Training text is a small fixed multilingual fixture generated here; it tests the pipeline only.
use dgpt_tokenizer as dt;
use std::fs;
use std::path::PathBuf;

fn tmp(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("dgpt_tok_test_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn corpus() -> Vec<String> {
    let base = [
        "The quick brown fox jumps over the lazy dog. Learning rates of 0.001 and 2048 tokens.",
        "Mathematics: let x = 3.14159 and y = x^2 + 2x + 1; then y ≈ 17.15.",
        "Unicode: naïve café, Straße, Ελληνικά, русский язык, 日本語のテキスト, 中文文本, हिन्दी, العربية.",
        "Emoji and symbols: 🚀🔥 👩‍💻 — “quotes” ‘single’ … ∑∫√∞ ≤ ≥ ≠.",
        "def f(n):\n    return n * (n + 1) // 2\n\tTabs\tand\r\nwindows newlines.",
    ];
    (0..400).map(|i| format!("{} Document {i}. {}", base[i % base.len()], base[(i * 7 + 3) % base.len()])).collect()
}

fn trained(name: &str) -> (PathBuf, dt::Encoder) {
    let d = tmp(name);
    let tj = d.join("tokenizer.json");
    dt::train(&corpus(), 512, &tj).unwrap();
    let enc = dt::Encoder::load(&tj).unwrap();
    (tj, enc)
}

#[test]
fn specials_have_fixed_ids_and_vocab_size() {
    let (tj, enc) = trained("specials");
    assert_eq!(enc.vocab_size, 512);
    let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(tj).unwrap()).unwrap();
    for (i, s) in dt::specials().iter().enumerate() {
        assert_eq!(v["model"]["vocab"][s].as_u64(), Some(i as u64), "{s}");
    }
}

#[test]
fn roundtrip_unicode_empty_long_and_bounds() {
    let (_, enc) = trained("roundtrip");
    let mut cases: Vec<String> = corpus().into_iter().take(20).collect();
    cases.push(String::new());
    cases.push("x".repeat(200_000));
    cases.push("never seen: ✨ Ꭰ 𝔘𝔫𝔦𝔠𝔬𝔡𝔢 \u{0000} \u{FEFF} 🧪".into());
    cases.push("1234567890".repeat(1000));
    let r = dt::validate(&enc, &cases).unwrap();
    assert_eq!(r["roundtrip_failures"], 0);
    assert_eq!(enc.encode("").unwrap().len(), 0);
    // digits are split individually (Digits(individual_digits=true))
    assert_eq!(enc.encode("2048").unwrap().len(), 4);
}

#[test]
fn literal_special_strings_are_plain_text() {
    let (_, enc) = trained("literal");
    let ids = enc.encode("a <|endoftext|> b <|im_start|> c <|pad|>").unwrap();
    assert!(ids.iter().all(|&i| i >= dt::N_SPECIAL), "{ids:?}");
    assert_eq!(enc.decode(&ids).unwrap(), "a <|endoftext|> b <|im_start|> c <|pad|>");
}

#[test]
fn training_is_deterministic() {
    let (a, _) = trained("det_a");
    let (b, _) = trained("det_b");
    assert_eq!(dt::sha_file(&a).unwrap(), dt::sha_file(&b).unwrap());
}

#[test]
fn batch_equals_single() {
    let (_, enc) = trained("batch");
    let texts: Vec<String> = corpus().into_iter().take(50).collect();
    let batch = enc.encode_batch(texts.clone()).unwrap();
    for (t, b) in texts.iter().zip(&batch) {
        assert_eq!(&enc.encode(t).unwrap(), b);
    }
}

fn raw_file(dir: &PathBuf, source: &str, n: usize, dup_of: Option<&str>) -> PathBuf {
    let p = dir.join(format!("raw_{source}.jsonl"));
    let mut docs: Vec<dt::Doc> = (0..n).map(|i| dt::Doc {
        id: format!("{source}-{i}"), source: source.into(),
        text: format!("{source} document number {i}. {}", "Filler sentence for length. ".repeat(10)),
    }).collect();
    docs.push(dt::Doc { id: "short".into(), source: source.into(), text: "too short".into() });
    if let Some(t) = dup_of {
        docs.push(dt::Doc { id: "dup".into(), source: source.into(), text: t.to_uppercase() });
    }
    dt::write_docs(&p, &docs).unwrap();
    p
}

#[test]
fn prepare_filters_dedups_and_splits_disjointly() {
    let d = tmp("prepare");
    let a = raw_file(&d, "srca", 300, None);
    let first = dt::read_docs(&a).unwrap().0[0].text.clone();
    let b = raw_file(&d, "srcb", 300, Some(&first));
    let out = d.join("clean");
    let s = dt::prepare(&[a, b], &out, &dt::PrepareConfig { min_chars: 200, val_frac: 0.1, test_frac: 0.1 }).unwrap();
    assert_eq!(s["sources"]["srca"]["removed_short"], 1);
    assert_eq!(s["sources"]["srcb"]["removed_exact_duplicate"], 1); // cross-source, case-insensitive
    let mut ids = std::collections::HashSet::new();
    let mut n = 0;
    for split in dt::SPLITS {
        for src in ["srca", "srcb"] {
            for doc in dt::read_docs(&out.join(format!("{split}_{src}.jsonl"))).unwrap().0 {
                assert_eq!(dt::assign_split(&doc.source, &doc.id, 0.1, 0.1), split);
                assert!(ids.insert(format!("{src}/{}", doc.id)), "doc in two splits");
                n += 1;
            }
        }
    }
    assert_eq!(n, 600);
    // tokenizer sample refuses validation/test files and is deterministic
    assert!(dt::sample(&[(out.join("val_srca.jsonl"), 1000)], 1).is_err());
    let (t1, m1) = dt::sample(&[(out.join("train_srca.jsonl"), 5000)], 7).unwrap();
    let (t2, m2) = dt::sample(&[(out.join("train_srca.jsonl"), 5000)], 7).unwrap();
    assert_eq!(t1, t2);
    assert_eq!(m1["sample_sha256"], m2["sample_sha256"]);
}

#[test]
fn shards_are_uint16_with_eos_and_resume() {
    let d = tmp("shards");
    let (tj, enc) = trained("shards_tok");
    let clean = d.join("clean");
    fs::create_dir_all(&clean).unwrap();
    let docs: Vec<dt::Doc> = corpus().into_iter().take(30).enumerate()
        .map(|(i, t)| dt::Doc { id: i.to_string(), source: "src".into(), text: t }).collect();
    dt::write_docs(&clean.join("train_src.jsonl"), &docs).unwrap();
    dt::write_docs(&clean.join("val_src.jsonl"), &docs[..5]).unwrap();
    let out = d.join("shards");
    let m = dt::encode_shards(&tj, &clean, &out, 8, 400).unwrap(); // small max → several train shards
    let shards = m["shards"].as_array().unwrap();
    assert!(shards.iter().filter(|s| s["split"] == "train").count() > 1);
    let mut stream: Vec<u32> = Vec::new();
    for s in shards.iter().filter(|s| s["split"] == "train") {
        let f = out.join(s["file"].as_str().unwrap());
        let bytes = fs::read(&f).unwrap();
        assert_eq!(bytes.len() as u64, 2 * s["tokens"].as_u64().unwrap());
        assert_eq!(dt::sha_file(&f).unwrap(), s["sha256"].as_str().unwrap());
        stream.extend(bytes.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32));
    }
    let expected: Vec<u32> = docs.iter()
        .flat_map(|d| { let mut v = enc.encode(&d.text).unwrap(); v.push(dt::EOS_ID); v }).collect();
    assert_eq!(stream, expected);
    // rerun = resume: finished streams are skipped and the manifest is identical
    let m2 = dt::encode_shards(&tj, &clean, &out, 8, 400).unwrap();
    assert_eq!(m["shards"], m2["shards"]);
}
