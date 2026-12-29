"""Profile one training micro-step of DGPT arms at real training shapes (measure before optimising).

  python -m dgpt.profiling --arms S0 L6 --shards SHARD_DIR --out REPORT_DIR [--micro-batch-from REPORT_DIR]

Per arm, on real val windows, ctx 1,024, fp16 autocast + GradScaler + fused AdamW (as dgpt/train.py):
  1. warmup steps (cuBLAS heuristics, allocator growth);
  2. standalone timing with CUDA events + synchronize, median of N repeats: forward split into model regions
     (embed, prelude, pass0..2, coda / layers, head+loss), backward, optimizer step (unscale, clip, step, update,
     zero_grad), wall-clock step; CUDA memory held after each forward region;
  3. torch.profiler (CPU + CUDA activities) over 2 active steps: top-10 operators by CUDA self time, CUDA time inside
     the labelled AttnRes-mix / message-read / message-gate ranges (forward only: backward kernels are not attributed
     to forward labels), kernel time by category, kernel launch count, GPU busy fraction.
Model numerics are untouched: the region marks and labels in dgpt/model.py are inert outside this script.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from dgpt import model as M
from dgpt.data import WindowLoader

LABELS = ("attnres_mix", "msg_read", "msg_gate")


def _dev_time(e, self_time=True) -> float:
    """CUDA time (us) of a profiler event average; attribute names changed across torch versions."""
    names = ("self_device_time_total", "self_cuda_time_total") if self_time else ("device_time_total", "cuda_time_total")
    for a in names:
        if hasattr(e, a):
            return float(getattr(e, a))
    return 0.0


def category(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("fmha", "attention", "flash", "mem_eff", "efficient")):   # before gemm: fmha_cutlass*
        return "attention"
    if any(k in n for k in ("gemm", "cutlass", "h884", "h1688", "s1688", "s884", "xmma", "matmul", "cublas")):
        return "gemm"
    if any(k in n for k in ("adam", "multi_tensor", "foreach")):
        return "optimizer"
    if any(k in n for k in ("reduce", "softmax", "norm", "sum", "mean")):
        return "reduction/softmax/norm"
    if any(k in n for k in ("copy", "memcpy", "memset", "cat", "fill")):
        return "copy/cat/fill"
    return "elementwise/other"


def profile_arm(arm: str, shards, micro_batch: int, repeats: int = 5, warmup: int = 3, trace: str | None = None) -> dict:
    dev = "cuda"
    torch.manual_seed(0)
    model = M.build(arm).to(dev).train()
    x, y = WindowLoader(shards, "val", model.ctx, shuffle=False).batch(0, micro_batch)
    x, y = x.to(dev), y.to(dev)
    opt = torch.optim.AdamW(model.param_groups(0.01), lr=1e-4, betas=(0.9, 0.95), fused=True)
    scaler = torch.amp.GradScaler("cuda")

    def fwd():
        with torch.autocast("cuda", dtype=torch.float16):
            return model(x, y)

    def optim_step():
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    for _ in range(warmup):
        scaler.scale(fwd()).backward()
        optim_step()
    torch.cuda.synchronize()

    # ---- standalone timing: CUDA events at region boundaries (no synchronisation inside the forward)
    marks: list = []

    def probe(name):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        marks.append((name, e, torch.cuda.memory_allocated()))

    runs = []
    for _ in range(repeats):
        marks.clear()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        t_wall = time.perf_counter()
        M.PROBE = probe
        try:
            loss = fwd()
        finally:
            M.PROBE = None
        e_fwd, e_bwd, e_opt = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        e_fwd.record()
        scaler.scale(loss).backward()
        e_bwd.record()
        optim_step()
        e_opt.record()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t_wall) * 1e3
        runs.append({"regions": {n: marks[i - 1][1].elapsed_time(e) for i, (n, e, _) in enumerate(marks) if i > 0},
                     "mem": {n: (m - base_mem) / 2**30 for n, _, m in marks[1:]},
                     "forward": marks[0][1].elapsed_time(e_fwd), "backward": e_fwd.elapsed_time(e_bwd),
                     "optimizer": e_bwd.elapsed_time(e_opt), "wall": wall,
                     "peak": torch.cuda.max_memory_allocated() / 2**30})
        del loss
    med = lambda k: statistics.median(r[k] for r in runs)
    names = list(runs[0]["regions"])
    regions_ms = {n: round(statistics.median(r["regions"][n] for r in runs), 2) for n in names}
    fwd_ms, bwd_ms, opt_ms, wall_ms = med("forward"), med("backward"), med("optimizer"), med("wall")
    gpu_ms = fwd_ms + bwd_ms + opt_ms

    # ---- torch.profiler with CUDA activities
    from torch.profiler import ProfilerActivity, profile, schedule

    active = 2
    M.PROFILE_LABELS = True
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     schedule=schedule(wait=0, warmup=1, active=active)) as prof:
            for _ in range(1 + active):
                scaler.scale(fwd()).backward()
                optim_step()
                torch.cuda.synchronize()
                prof.step()
    finally:
        M.PROFILE_LABELS = False
    if trace:
        prof.export_chrome_trace(trace)
    ka = prof.key_averages()
    labels = {e.key: {"cuda_ms_per_step": round(_dev_time(e, self_time=False) / 1e3 / active, 2),
                      "calls_per_step": e.count // active} for e in ka if e.key in LABELS}
    cats: dict[str, float] = {}
    for e in ka:                       # kernels are the events with CUDA self time
        t = _dev_time(e)
        if t > 0 and e.key not in LABELS:
            cats[category(e.key)] = cats.get(category(e.key), 0.0) + t
    kernel_ms = sum(cats.values()) / 1e3 / active
    launches = sum(e.count for e in ka if e.key in ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel",
                                                     "cuLaunchKernelEx")) // active
    top = sorted((e for e in ka if _dev_time(e) > 0 and e.key not in LABELS), key=_dev_time, reverse=True)[:10]
    top10 = [{"op": e.key, "cuda_ms_per_step": round(_dev_time(e) / 1e3 / active, 2),
              "share_of_kernel_time": round(_dev_time(e) / 1e3 / active / kernel_ms, 4),
              "calls_per_step": e.count // active} for e in top]
    tokens = micro_batch * model.ctx
    r = {"arm": arm, "micro_batch": micro_batch, "ctx": model.ctx, "tokens_per_micro_step": tokens,
         "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "repeats": repeats, "warmup": warmup,
         "regions_ms": regions_ms,
         "regions_share_of_forward": {n: round(v / fwd_ms, 4) for n, v in regions_ms.items()},
         "regions_mem_after_gib": {n: round(statistics.median(r["mem"][n] for r in runs), 3) for n in names},
         "forward_ms": round(fwd_ms, 2), "backward_ms": round(bwd_ms, 2), "optimizer_ms": round(opt_ms, 2),
         "gpu_step_ms": round(gpu_ms, 2), "wall_step_ms": round(wall_ms, 2),
         "share": {"forward": round(fwd_ms / gpu_ms, 4), "backward": round(bwd_ms / gpu_ms, 4),
                   "optimizer": round(opt_ms / gpu_ms, 4)},
         "tokens_per_s_micro_step": round(tokens / (wall_ms / 1e3)),
         "peak_mem_gib": round(med("peak"), 2),
         "labels_forward": labels,
         "kernel_ms_per_step": round(kernel_ms, 2),
         "kernel_categories_ms": {k: round(v / 1e3 / active, 2) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])},
         "kernel_launches_per_step": launches,
         "gpu_busy_fraction": round(min(1.0, kernel_ms / wall_ms), 4),
         "top10": top10}
    del model, opt
    torch.cuda.empty_cache()
    return r


def report_md(results: list[dict]) -> str:
    L = ["# DGPT profiling report (one micro-step, real training shapes)", ""]
    for r in results:
        L += [f"## {r['arm']} — micro-batch {r['micro_batch']} x {r['ctx']} ({r['tokens_per_micro_step']:,} tokens), {r['gpu']}",
              "", "| phase | ms | share of GPU step |", "|---|---|---|"]
        L += [f"| {k} | {r[k + '_ms']} | {r['share'][k]:.1%} |" for k in ("forward", "backward", "optimizer")]
        L += [f"| **GPU step** | {r['gpu_step_ms']} | |", f"| wall step (synchronised) | {r['wall_step_ms']} | |", "",
              "| forward region | ms | share of forward | CUDA memory held after (GiB) |", "|---|---|---|---|"]
        L += [f"| {n} | {v} | {r['regions_share_of_forward'][n]:.1%} | {r['regions_mem_after_gib'][n]} |"
              for n, v in r["regions_ms"].items()]
        if r["labels_forward"]:
            L += ["", "| labelled op (forward only) | CUDA ms / step | calls / step |", "|---|---|---|"]
            L += [f"| {k} | {v['cuda_ms_per_step']} | {v['calls_per_step']} |" for k, v in r["labels_forward"].items()]
        L += ["", f"Kernel time {r['kernel_ms_per_step']} ms/step; kernel launches {r['kernel_launches_per_step']:,}/step; "
                  f"GPU busy {r['gpu_busy_fraction']:.1%} of wall time; peak memory {r['peak_mem_gib']} GiB.", "",
              "| kernel category | ms / step |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in r["kernel_categories_ms"].items()]
        L += ["", "| top-10 operator (CUDA self time) | ms / step | share of kernel time | calls / step |", "|---|---|---|---|"]
        L += [f"| `{t['op'][:70]}` | {t['cuda_ms_per_step']} | {t['share_of_kernel_time']:.1%} | {t['calls_per_step']} |"
              for t in r["top10"]]
        L.append("")
    if len(results) == 2:
        a, b = results
        per_tok = lambda r, v: v / r["tokens_per_micro_step"]
        L += [f"## {b['arm']} vs {a['arm']} (per token)", "",
              f"- wall time per token: {per_tok(b, b['wall_step_ms']) / per_tok(a, a['wall_step_ms']):.2f}x",
              f"- kernel launches per token: {per_tok(b, b['kernel_launches_per_step']) / max(1e-9, per_tok(a, a['kernel_launches_per_step'])):.2f}x"]
        for c in sorted(set(a["kernel_categories_ms"]) | set(b["kernel_categories_ms"])):
            pa = per_tok(a, a["kernel_categories_ms"].get(c, 0.0))
            pb = per_tok(b, b["kernel_categories_ms"].get(c, 0.0))
            L.append(f"- {c}: {pb * 1e3:.3f} vs {pa * 1e3:.3f} us/token" + (f" ({pb / pa:.2f}x)" if pa else ""))
    return "\n".join(L)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", nargs="+", default=["S0", "L6"])
    p.add_argument("--shards", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--micro-batch-from", default=None, help="directory with gpu_check_<arm>.json (measured micro-batch)")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--trace", action="store_true", help="also write a Chrome trace per arm (large)")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for arm in a.arms:
        mb = {"S0": 16}.get(arm, 8)
        f = Path(a.micro_batch_from or "") / f"gpu_check_{arm}.json"
        if a.micro_batch_from and f.exists():
            mb = json.loads(f.read_text())["micro_batch"]
        r = profile_arm(arm, a.shards, mb, a.repeats, trace=str(out / f"profile_{arm}_trace.json") if a.trace else None)
        (out / f"profile_{arm}.json").write_text(json.dumps(r, indent=2))
        results.append(r)
        print(f"{arm}: forward {r['forward_ms']} ms | backward {r['backward_ms']} ms | optimizer {r['optimizer_ms']} ms | "
              f"wall {r['wall_step_ms']} ms | GPU busy {r['gpu_busy_fraction']:.1%}", flush=True)
    md = report_md(results)
    (out / "profile_report.md").write_text(md, encoding="utf-8")
    print(md)
