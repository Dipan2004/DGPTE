"""Vocabulary-size study on held-out text: compression and rare-word fragmentation.

Usage: python3 -I vocab_study.py <heldout.jsonl> <tokenizer.json>...
A "word" is a whitespace-separated span encoded with a leading space (as it appears mid-text);
fragmentation = share of words that need >= 3 tokens.
"""
import json, re, sys
from collections import defaultdict

import tokenizers

corpus, paths = sys.argv[1], sys.argv[2:]
docs = [json.loads(l) for l in open(corpus, encoding="utf-8") if l.strip()]
opts = dict(add_special_tokens=False, encode_special_tokens=True)
out = {}
for p in paths:
    tok = tokenizers.Tokenizer.from_file(p).compile()
    acc = defaultdict(lambda: [0, 0, 0, 0, 0])  # bytes, doc tokens, words, word tokens, words >= 3 tokens
    for d in docs:
        a = acc[d["domain"]]
        a[0] += len(d["text"].encode("utf-8"))
        a[1] += len(tok.encode(d["text"], **opts).ids)
        words = re.findall(r"\S+", d["text"])
        if words:
            lens = [len(e.ids) for e in tok.encode_batch([" " + w for w in words], **opts)]
            a[2] += len(lens)
            a[3] += sum(lens)
            a[4] += sum(n >= 3 for n in lens)
    out[tok.get_vocab_size(True)] = {
        dom: {"bytes_per_token": b / t, "bytes_per_1024_window": 1024 * b / t,
              "tokens_per_word": wt / max(w, 1), "pct_words_ge3_tokens": 100 * g / max(w, 1)}
        for dom, (b, t, w, wt, g) in sorted(acc.items())}
print(json.dumps(out, indent=1))
