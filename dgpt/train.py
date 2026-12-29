"""Shared DGPT trainer (both families), single GPU.

Recipe (docs/06_training/*): AdamW (0.9, 0.95, eps 1e-8, wd 0.01 on 2-D weights), WSD schedule (warmup, constant,
1-sqrt decay to 0 over the last 20%), fp16 autocast + dynamic GradScaler (T4 has no bf16), global clip 1.0,
gradient accumulation to the global batch (128 x 1,024 tokens), data position = consumed_windows.
Checkpoints (CHECKPOINT_AND_RESUME.md): step_N.tmp → files + SHA-256 MANIFEST → fsync → rename → LATEST.

  python -m dgpt.train --arm S0 --shards DIR --out RUN_DIR --tokens 50e6 [--resume auto]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dgpt import model as M
from dgpt.data import WindowLoader


def lr_at(step: int, total: int, peak: float, warmup: int, decay_frac: float) -> float:
    """WSD with 1-sqrt cooldown (OPTIMIZER_AND_SCHEDULER.md)."""
    if step < warmup:
        return peak * (step + 1) / warmup
    start = int(total * (1 - decay_frac))
    if step < start:
        return peak
    return peak * max(0.0, 1 - math.sqrt((step - start) / max(1, total - start)))


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _save(obj, p: Path):
    with open(p, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())


def save_checkpoint(ckdir: Path, step: int, model, opt, scaler, trainer: dict, keep: int = 2) -> Path:
    ckdir.mkdir(parents=True, exist_ok=True)
    final = ckdir / f"step_{step:06d}"
    tmp = ckdir / f"step_{step:06d}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    rng = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
           "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    _save(model.state_dict(), tmp / "model.pt")
    _save(opt.state_dict(), tmp / "optimizer.pt")
    _save({**trainer, "scaler": scaler.state_dict()}, tmp / "trainer.pt")
    _save(rng, tmp / "rng.pt")
    files = {f.name: {"sha256": _sha(f), "bytes": f.stat().st_size} for f in sorted(tmp.iterdir())}
    (tmp / "MANIFEST.json").write_text(json.dumps({"step": step, "files": files}, indent=2))
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    latest_tmp = ckdir / "LATEST.tmp"
    latest_tmp.write_text(final.name)
    os.replace(latest_tmp, ckdir / "LATEST")
    for old in sorted(p for p in ckdir.glob("step_*") if p.is_dir() and not p.name.endswith(".tmp"))[:-keep]:
        shutil.rmtree(old, ignore_errors=True)
    return final


def verify_checkpoint(path: Path) -> bool:
    try:
        man = json.loads((path / "MANIFEST.json").read_text())
        return all(_sha(path / n) == v["sha256"] for n, v in man["files"].items())
    except (OSError, ValueError, KeyError):
        return False


def latest_checkpoint(ckdir: Path) -> Path | None:
    """LATEST if it verifies, else the newest verified step directory (a crash can leave a bad last write)."""
    ckdir = Path(ckdir)
    cands = []
    if (ckdir / "LATEST").exists():
        cands.append(ckdir / (ckdir / "LATEST").read_text().strip())
    cands += sorted((p for p in ckdir.glob("step_*") if p.is_dir() and not p.name.endswith(".tmp")), reverse=True)
    return next((p for p in cands if p.exists() and verify_checkpoint(p)), None)


def load_checkpoint(path: Path, model, opt=None, scaler=None, map_location="cpu") -> dict:
    model.load_state_dict(torch.load(path / "model.pt", map_location=map_location, weights_only=True))
    tr = torch.load(path / "trainer.pt", map_location="cpu", weights_only=False)
    if opt is not None:
        opt.load_state_dict(torch.load(path / "optimizer.pt", map_location=map_location, weights_only=True))
    if scaler is not None:
        scaler.load_state_dict(tr["scaler"])
    return tr


def restore_rng(path: Path):
    r = torch.load(path / "rng.pt", map_location="cpu", weights_only=False)
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])
    torch.set_rng_state(r["torch"])
    if torch.cuda.is_available() and r["cuda"]:
        torch.cuda.set_rng_state_all(r["cuda"])


def _lock_run(out: Path):
    """Exclusive, non-blocking lock on <run>/train.lock, released automatically when the process exits or dies.
    ponytail: POSIX only (fcntl); on Windows (local CPU tests) there is no lock."""
    try:
        import fcntl
    except ImportError:
        return None
    f = open(out / "train.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another trainer is already running on {out} (still training in the background?). "
                 "Wait for it to finish, or stop it with: pkill -f dgpt.train")
    f.write(str(os.getpid()))
    f.flush()
    return f


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=M.ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def eval_bytes(shard_dir: Path, y: torch.Tensor) -> int:
    """UTF-8 bytes of the target tokens (for bits per byte). Specials (EOS) count as 0 bytes."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(shard_dir) / "tokenizer.json"))
    return sum(len(tok.decode(row.tolist(), skip_special_tokens=True).encode("utf-8")) for row in y)


@torch.no_grad()
def evaluate(model, xv, yv, dev, mb: int, amp: bool) -> float:
    model.eval()
    tot = 0.0
    for i in range(0, len(xv), mb):
        x, y = xv[i:i + mb].to(dev), yv[i:i + mb].to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            tot += model(x, y).item() * y.numel()
    model.train()
    return tot / yv.numel()


def train(a) -> dict:
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    amp = dev == "cuda"
    out = Path(a.out)
    ckdir = out / "ckpt"
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    lock = _lock_run(out)   # one trainer per run directory (an orphaned trainer must not be joined by a second)

    overrides = {"context_length": a.ctx} if a.ctx else {}
    model = M.build(a.arm, grad_ckpt=a.grad_ckpt, **overrides).to(dev)
    ctx = model.ctx
    train_data = WindowLoader(a.shards, "train", ctx, seed=a.seed)
    val_data = WindowLoader(a.shards, "val", ctx, shuffle=False)
    accum = a.global_batch // a.micro_batch
    assert accum * a.micro_batch == a.global_batch, "global batch must be a multiple of the micro-batch"
    tokens_per_step = a.global_batch * ctx
    total_steps = max(1, int(a.tokens // tokens_per_step))
    opt = torch.optim.AdamW(model.param_groups(a.weight_decay), lr=a.lr, betas=(0.9, 0.95), eps=1e-8,
                            fused=dev == "cuda")
    scaler = torch.amp.GradScaler(dev, enabled=amp)
    n_eval = min(a.eval_windows, len(val_data))
    xv, yv = val_data.batch(0, n_eval)
    val_bytes = eval_bytes(a.shards, yv)

    cfg = {"arm": a.arm, "args": vars(a), "commit": git_commit(), "params": model.num_params(),
           "expected_params": M.expected_params(a.arm), "ctx": ctx, "accum": accum,
           "tokens_per_step": tokens_per_step, "total_steps": total_steps, "device": dev,
           "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "torch": torch.__version__,
           "train_windows": len(train_data), "train_tokens_available": len(train_data) * ctx,
           "eval_windows": n_eval, "eval_bytes": val_bytes, "tokenizer_sha256": train_data.manifest["tokenizer_sha256"]}
    step, consumed, best_val, elapsed_prev = 0, 0, float("inf"), 0.0
    ck = latest_checkpoint(ckdir) if a.resume == "auto" else None
    if ck is not None:
        tr = load_checkpoint(ck, model, opt, scaler, map_location=dev)
        if tr["arm"] != a.arm or tr["tokens_per_step"] != tokens_per_step or tr["total_steps"] != total_steps:
            sys.exit(f"refusing to resume {ck}: arm/batch/schedule differ from the checkpoint")
        restore_rng(ck)
        step, consumed, best_val, elapsed_prev = tr["step"], tr["consumed_windows"], tr["best_val"], tr["elapsed_s"]
        print(f"resumed from {ck.name}: step {step}, tokens {step * tokens_per_step:,}", flush=True)
    else:
        (out / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    if step >= total_steps:
        print("run already complete", flush=True)
    log = open(out / "metrics.jsonl", "a")

    def state():
        return {"arm": a.arm, "step": step, "consumed_windows": consumed, "tokens": step * tokens_per_step,
                "best_val": best_val, "elapsed_s": elapsed_prev + time.time() - t_start, "commit": cfg["commit"],
                "tokens_per_step": tokens_per_step, "total_steps": total_steps, "args": vars(a)}

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()

    t_start = time.time()
    t_ck = time.time()
    model.train()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start_step = step
    while step < total_steps:
        if a.stop_after and step - start_step >= a.stop_after:
            print(f"--stop-after {a.stop_after} reached; checkpointing", flush=True)
            break
        if a.max_minutes and time.time() - t_start > a.max_minutes * 60:
            print(f"time budget of {a.max_minutes} min reached; checkpointing", flush=True)
            break
        lr = lr_at(step, total_steps, a.lr, a.warmup, a.decay_frac)
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.time()
        loss_sum = 0.0
        for _ in range(accum):
            x, y = train_data.batch(consumed, a.micro_batch)
            consumed += a.micro_batch
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = model(x, y) / accum
            scaler.scale(loss).backward()
            loss_sum += loss.item()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip).item()
        scale_before = scaler.get_scale() if amp else 1.0
        scaler.step(opt)
        scaler.update()
        skipped = amp and scaler.get_scale() < scale_before
        opt.zero_grad(set_to_none=True)
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        step += 1
        rec = {"step": step, "tokens": step * tokens_per_step, "loss": round(loss_sum, 4), "lr": lr,
               "grad_norm": round(gn, 4), "scale": scale_before, "skipped": bool(skipped),
               "step_s": round(dt, 3), "tok_per_s": round(tokens_per_step / dt),
               "epoch": round(consumed / len(train_data), 3)}
        if dev == "cuda":
            rec["mem_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)
            rec["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        write(rec)
        if step % a.log_every == 0 or step == 1:
            print(" ".join(f"{k}={v}" for k, v in rec.items()), flush=True)
        if step % a.eval_every == 0 or step == total_steps:
            vl = evaluate(model, xv, yv, dev, a.micro_batch, amp)
            bpb = vl * yv.numel() / (val_bytes * math.log(2))
            best_val = min(best_val, vl)
            write({"step": step, "tokens": step * tokens_per_step, "val_loss": round(vl, 4), "val_bpb": round(bpb, 4)})
            print(f"EVAL step={step} val_loss={vl:.4f} val_bpb={bpb:.4f}", flush=True)
        if time.time() - t_ck > a.ckpt_minutes * 60:
            p = save_checkpoint(ckdir, step, model, opt, scaler, state(), a.keep)
            print(f"checkpoint {p.name} saved", flush=True)
            t_ck = time.time()
    p = save_checkpoint(ckdir, step, model, opt, scaler, state(), a.keep)
    log.close()
    summary = {**state(), "checkpoint": str(p), "done": step >= total_steps,
               "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"checkpoint {p.name} saved | step {step}/{total_steps} | tokens {step * tokens_per_step:,}", flush=True)
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", default="S0")
    p.add_argument("--shards", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokens", type=float, required=True, help="training tokens (sets the WSD schedule length)")
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--global-batch", type=int, default=128, help="sequences per optimizer step")
    p.add_argument("--lr", type=float, default=2e-3, help="Phase 0 sweep: 1e-3, 2e-3, 4e-3")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--decay-frac", type=float, default=0.2)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--ctx", type=int, default=0, help="override context length (tests only; 0 = config)")
    p.add_argument("--grad-ckpt", action="store_true", help="activation checkpointing per layer application")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-windows", type=int, default=64)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ckpt-minutes", type=float, default=12)
    p.add_argument("--keep", type=int, default=2)
    p.add_argument("--max-minutes", type=float, default=0, help="stop and checkpoint after this wall time")
    p.add_argument("--stop-after", type=int, default=0, help="stop and checkpoint after N steps of this invocation")
    p.add_argument("--resume", default="auto", choices=["auto", "never"])
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
