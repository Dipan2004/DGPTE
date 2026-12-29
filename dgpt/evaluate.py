"""Evaluate a DGPT run: reload the latest verified checkpoint, validation loss and bits per byte (overall and per
source), loss vs. number of passes for Loop arms, text samples. The test split is read only with --test (logged).

  python -m dgpt.evaluate --run RUN_DIR --shards SHARD_DIR [--windows 256] [--test]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from dgpt import model as M
from dgpt.data import WindowLoader
from dgpt.train import eval_bytes, latest_checkpoint, load_checkpoint

PROMPTS = ["The water cycle is", "In mathematics, a prime number", "Once upon a time, a young girl named",
           "The most important reason to learn history is"]


@torch.no_grad()
def loss_on(model, x, y, dev, mb, passes=None):
    tot = 0.0
    for i in range(0, len(x), mb):
        xb, yb = x[i:i + mb].to(dev), y[i:i + mb].to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            tot += model(xb, yb, passes=passes).item() * yb.numel()
    return tot / y.numel()


def evaluate_run(run: str | Path, shards: str | Path, windows: int = 256, mb: int = 8, test: bool = False,
                 samples: int = 80, cpu: bool = False) -> dict:
    run, shards = Path(run), Path(shards)
    dev = "cuda" if torch.cuda.is_available() and not cpu else "cpu"
    cfg = json.loads((run / "run_config.json").read_text())
    ck = latest_checkpoint(run / "ckpt")
    assert ck is not None, f"no verified checkpoint in {run / 'ckpt'}"
    overrides = {"context_length": cfg["ctx"]}
    model = M.build(cfg["arm"], **overrides).to(dev).eval()
    tr = load_checkpoint(ck, model, map_location=dev)
    ctx = model.ctx
    split = "test" if test else "val"
    if test:
        (run / "test_access.log").open("a").write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} test split read\n")
    man = json.loads((shards / "data_manifest.json").read_text())
    sources = sorted({s["source"] for s in man["shards"] if s["split"] == split})
    rep = {"arm": cfg["arm"], "checkpoint": ck.name, "step": tr["step"], "tokens": tr["tokens"], "split": split,
           "commit_trained": tr.get("commit"), "params": model.num_params(), "val": {}}
    x_all, y_all = WindowLoader(shards, split, ctx, shuffle=False).batch(0, windows)
    for name, (x, y) in [("all", (x_all, y_all))] + [
            (s, WindowLoader(shards, split, ctx, shuffle=False, source=s).batch(0, max(1, windows // 4)))
            for s in sources]:
        n = min(len(x), len(WindowLoader(shards, split, ctx, shuffle=False, source=None if name == "all" else name)))
        x, y = x[:n], y[:n]
        l = loss_on(model, x, y, dev, mb)
        rep["val"][name] = {"loss": round(l, 4), "bpb": round(l * y.numel() / (eval_bytes(shards, y) * math.log(2)), 4),
                            "windows": n}
    if model.m["type"] == "loop":
        xs, ys = x_all[:min(64, len(x_all))], y_all[:min(64, len(y_all))]
        rep["loss_by_passes"] = {str(p): round(loss_on(model, xs, ys, dev, mb, passes=p), 4) for p in (1, 2, 3, 4)}
    # reload check: a second, fresh model from the same checkpoint gives identical logits
    m2 = M.build(cfg["arm"], **overrides).to(dev).eval()
    load_checkpoint(ck, m2, map_location=dev)
    with torch.no_grad():
        rep["checkpoint_reload_verified"] = bool(torch.equal(model(x_all[:1].to(dev)), m2(x_all[:1].to(dev))))
    del m2
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(shards / "tokenizer.json"))
    torch.manual_seed(0)
    rep["samples"] = []
    for p in PROMPTS:
        ids = torch.tensor([tok.encode(p, add_special_tokens=False).ids], device=dev)
        out = model.generate(ids, samples, temperature=0.8, top_k=50, eos=0)
        rep["samples"].append({"prompt": p, "text": tok.decode(out[0].tolist(), skip_special_tokens=False)})
    (run / "eval_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    md = [f"# Evaluation — {rep['arm']} ({ck.name}, {rep['tokens']:,} training tokens)", "",
          "| set | loss (nats) | bits/byte | windows |", "|---|---|---|---|"]
    md += [f"| {k} | {v['loss']} | {v['bpb']} | {v['windows']} |" for k, v in rep["val"].items()]
    if "loss_by_passes" in rep:
        md += ["", "Loss vs passes: " + ", ".join(f"{k}: {v}" for k, v in rep["loss_by_passes"].items())]
    md += ["", f"Checkpoint reload verified: {rep['checkpoint_reload_verified']}", "", "## Samples"]
    md += [f"- **{s['prompt']}** → {s['text']!r}" for s in rep["samples"]]
    (run / "eval_report.md").write_text("\n".join(md), encoding="utf-8")
    return rep


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--shards", required=True)
    p.add_argument("--windows", type=int, default=256)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--samples", type=int, default=80, help="new tokens per prompt")
    p.add_argument("--test", action="store_true", help="evaluate on the test split (touch once, final numbers only)")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    r = evaluate_run(a.run, a.shards, a.windows, a.micro_batch, a.test, a.samples, a.cpu)
    print(json.dumps({k: v for k, v in r.items() if k != "samples"}, indent=2))
    for s in r["samples"]:
        print(f"\n[{s['prompt']}] {s['text']}")
