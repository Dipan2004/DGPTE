"""Python-binding overhead and Python/Rust consistency for the same tokenizer.json.

Usage: python3 -I python_overhead.py <tokenizer.json> <heldout.jsonl>
The ids hash uses the exact scheme of the Rust `report()` (u32 LE per id, u32::MAX per document end),
so equal `ids_sha256` values prove the two bindings emit identical ids.
"""
import hashlib, json, resource, struct, sys, time

import tokenizers

tok_path, corpus = sys.argv[1], sys.argv[2]
docs = [json.loads(l) for l in open(corpus, encoding="utf-8") if l.strip()]
texts = [d["text"] for d in docs]
nbytes = sum(len(t.encode("utf-8")) for t in texts)

tok = tokenizers.Tokenizer.from_file(tok_path).compile()
t0 = time.perf_counter()
enc = tok.encode_batch(texts, add_special_tokens=False, encode_special_tokens=True)
ids = [list(e.ids) for e in enc]
enc_s = time.perf_counter() - t0

t1 = time.perf_counter()
dec = [tok.decode(v, skip_special_tokens=True) for v in ids]
dec_s = time.perf_counter() - t1

h = hashlib.sha256()
sep = struct.pack("<I", 0xFFFFFFFF)
for v in ids:
    h.update(struct.pack(f"<{len(v)}I", *v))
    h.update(sep)
ntok = sum(map(len, ids))
print(json.dumps({
    "engine": f"python-tokenizers-{tokenizers.__version__}", "docs": len(texts), "bytes": nbytes,
    "tokens": ntok, "encode_s": enc_s, "encode_MB_per_s": nbytes / 1e6 / enc_s,
    "decode_s": dec_s, "decode_MB_per_s": nbytes / 1e6 / dec_s,
    "roundtrip_failures": sum(a != b for a, b in zip(texts, dec)),
    "ids_sha256": h.hexdigest(),
    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
}))
