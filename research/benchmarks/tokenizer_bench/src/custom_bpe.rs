//! Option B proof of concept: a from-scratch byte-level BPE (trainer + encoder + decoder).
//! Scope: enough to measure speed and correctness against the HF engine. Not production code.
use fancy_regex::Regex;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// GPT-2 pattern with `\p{N}` as single digits (matches HF Digits(individual)+ByteLevel closely).
pub const PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
pub const N_SPECIAL: u32 = 16;
pub const BYTE_BASE: u32 = N_SPECIAL; // ids 16..=271 are the 256 raw bytes

pub struct Bpe {
    pub merges: Vec<(u32, u32)>,          // merge i creates id BYTE_BASE+256+i
    ranks: FxHashMap<(u32, u32), u32>,    // pair -> merge index
    pub tokens: Vec<Vec<u8>>,             // id -> bytes (specials empty)
    re: Regex,
}

fn regex() -> Regex {
    Regex::new(PATTERN).expect("pattern compiles")
}

pub fn pretokenize<'a>(re: &Regex, text: &'a str) -> Vec<&'a str> {
    re.find_iter(text).filter_map(|m| m.ok()).map(|m| m.as_str()).collect()
}

impl Bpe {
    pub fn from_merges(merges: Vec<(u32, u32)>) -> Self {
        let mut tokens: Vec<Vec<u8>> = vec![Vec::new(); N_SPECIAL as usize];
        tokens.extend((0u8..=255).map(|b| vec![b]));
        let mut ranks = FxHashMap::default();
        for (i, &(a, b)) in merges.iter().enumerate() {
            let mut t = tokens[a as usize].clone();
            t.extend_from_slice(&tokens[b as usize]);
            tokens.push(t);
            ranks.insert((a, b), i as u32);
        }
        Bpe { merges, ranks, tokens, re: regex() }
    }

    /// Deterministic training: ties broken by the smallest (left, right) id pair.
    pub fn train(texts: &[String], vocab_size: u32) -> Self {
        let re = regex();
        // 1. word counts, in parallel; merged into a sorted Vec so order never depends on threads
        let counts: FxHashMap<&str, u64> = texts
            .par_iter()
            .fold(FxHashMap::default, |mut m: FxHashMap<&str, u64>, t| {
                for w in pretokenize(&re, t) {
                    *m.entry(w).or_insert(0) += 1;
                }
                m
            })
            .reduce(FxHashMap::default, |mut a, b| {
                for (k, v) in b {
                    *a.entry(k).or_insert(0) += v;
                }
                a
            });
        let mut items: Vec<(&str, u64)> = counts.into_iter().collect();
        items.sort_unstable();
        let mut words: Vec<Vec<u32>> =
            items.iter().map(|(w, _)| w.bytes().map(|b| BYTE_BASE + b as u32).collect()).collect();
        let freq: Vec<i64> = items.iter().map(|&(_, c)| c as i64).collect();

        // 2. pair statistics
        let mut pair_count: FxHashMap<(u32, u32), i64> = FxHashMap::default();
        let mut where_: FxHashMap<(u32, u32), FxHashSet<usize>> = FxHashMap::default();
        for (i, w) in words.iter().enumerate() {
            for p in w.windows(2) {
                let k = (p[0], p[1]);
                *pair_count.entry(k).or_insert(0) += freq[i];
                where_.entry(k).or_default().insert(i);
            }
        }
        let mut heap: BinaryHeap<(i64, Reverse<(u32, u32)>)> =
            pair_count.iter().map(|(&k, &c)| (c, Reverse(k))).collect();

        let n_merges = vocab_size.saturating_sub(BYTE_BASE + 256) as usize;
        let mut merges = Vec::with_capacity(n_merges);
        while merges.len() < n_merges {
            let Some((c, Reverse(pair))) = heap.pop() else { break };
            if pair_count.get(&pair).copied().unwrap_or(0) != c || c <= 0 {
                continue; // stale heap entry
            }
            let new_id = BYTE_BASE + 256 + merges.len() as u32;
            merges.push(pair);
            let mut affected: Vec<usize> = where_.remove(&pair).unwrap_or_default().into_iter().collect();
            affected.sort_unstable();
            let mut touched: FxHashSet<(u32, u32)> = FxHashSet::default();
            for wi in affected {
                let w = &words[wi];
                let f = freq[wi];
                for p in w.windows(2) {
                    let k = (p[0], p[1]);
                    *pair_count.get_mut(&k).unwrap() -= f;
                    touched.insert(k);
                }
                let mut nw = Vec::with_capacity(w.len());
                let mut j = 0;
                while j < w.len() {
                    if j + 1 < w.len() && w[j] == pair.0 && w[j + 1] == pair.1 {
                        nw.push(new_id);
                        j += 2;
                    } else {
                        nw.push(w[j]);
                        j += 1;
                    }
                }
                for p in nw.windows(2) {
                    let k = (p[0], p[1]);
                    *pair_count.entry(k).or_insert(0) += f;
                    where_.entry(k).or_default().insert(wi);
                    touched.insert(k);
                }
                words[wi] = nw;
            }
            pair_count.remove(&pair);
            for k in touched {
                if let Some(&c) = pair_count.get(&k) {
                    if c > 0 {
                        heap.push((c, Reverse(k)));
                    }
                }
            }
        }
        Bpe::from_merges(merges)
    }

    fn encode_word(&self, w: &str, out: &mut Vec<u32>) {
        let mut s: Vec<u32> = w.bytes().map(|b| BYTE_BASE + b as u32).collect();
        loop {
            let best = s
                .windows(2)
                .enumerate()
                .filter_map(|(i, p)| self.ranks.get(&(p[0], p[1])).map(|&r| (r, i)))
                .min();
            let Some((r, _)) = best else { break };
            let (a, b) = self.merges[r as usize];
            let new_id = BYTE_BASE + 256 + r;
            let mut j = 0;
            let mut ns = Vec::with_capacity(s.len());
            while j < s.len() {
                if j + 1 < s.len() && s[j] == a && s[j + 1] == b {
                    ns.push(new_id);
                    j += 2;
                } else {
                    ns.push(s[j]);
                    j += 1;
                }
            }
            s = ns;
        }
        out.extend_from_slice(&s);
    }

    /// Plain-text encode: never emits special ids, so literal "<|endoftext|>" in data is safe.
    pub fn encode(&self, text: &str, cache: &mut FxHashMap<String, Vec<u32>>) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3);
        for w in pretokenize(&self.re, text) {
            if let Some(ids) = cache.get(w) {
                out.extend_from_slice(ids);
            } else {
                let mut ids = Vec::new();
                self.encode_word(w, &mut ids);
                out.extend_from_slice(&ids);
                cache.insert(w.to_string(), ids);
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter().flat_map(|&i| self.tokens[i as usize].iter().copied()).collect()
    }

    pub fn merges_text(&self) -> String {
        self.merges.iter().map(|(a, b)| format!("{a} {b}\n")).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_trip_and_determinism() {
        let texts: Vec<String> = ["hello world hello", "naïve café 123 ", "fn main() {}\n\t", "日本語のテキスト"]
            .iter().map(|s| s.to_string()).collect();
        let a = Bpe::train(&texts, 300);
        let b = Bpe::train(&texts, 300);
        assert_eq!(a.merges, b.merges);
        let mut c = FxHashMap::default();
        for t in &texts {
            assert_eq!(a.decode(&a.encode(t, &mut c)), t.as_bytes());
        }
        assert!(a.encode("<|endoftext|>", &mut c).iter().all(|&i| i >= N_SPECIAL));
        assert!(a.encode("", &mut c).is_empty());
    }
}
