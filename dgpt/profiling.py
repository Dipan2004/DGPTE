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


def _is_cuda(e) -> bool:
    return str(getattr(e, "device_type", "")).endswith("CUDA")


def summarize(ka, active: int) -> dict:
    """Per-step kernel statistics from profiler key_averages. Kernels = events on the CUDA timeline, excluding the
    profiler's own GPU-timeline annotations (ProfilerStep#N and our record_function labels). Raises if nothing was
    captured, so an empty capture can never be reported as 0% busy again."""
    def annotation(key):
        return key in LABELS or key.startswith("ProfilerStep")
    kernels = [e for e in ka if _is_cuda(e) and not annotation(e.key) and _dev_time(e) > 0]
    kernel_us = sum(_dev_time(e) for e in kernels)
    launches = sum(e.count for e in ka if not _is_cuda(e) and e.key in (
        "cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx")) // active
    if not kernels or kernel_us <= 0 or launches <= 0:
        raise RuntimeError(f"profiler captured no CUDA kernels ({len(kernels)} kernel rows, {launches} launches): "
                           "the trace is empty, refusing to report")
    cats: dict[str, float] = {}
    for e in kernels:
        cats[category(e.key)] = cats.get(category(e.key), 0.0) + _dev_time(e)
    per = lambda us: round(us / 1e3 / active, 3)
    ops = [e for e in ka if not _is_cuda(e) and e.key.startswith("aten::") and _dev_time(e, self_time=False) > 0]
    labels = {e.key: {"cuda_ms_per_step": per(_dev_time(e, self_time=False)), "calls_per_step": e.count // active}
              for e in ka if not _is_cuda(e) and e.key in LABELS}
    return {
        "kernel_ms_per_step": per(kernel_us),
        "kernel_launches_per_step": launches,
        "kernel_categories_ms": {c: per(v) for c, v in sorted(cats.items(), key=lambda kv: -kv[1])},
        "top10_kernels": [{"kernel": e.key, "cuda_ms_per_step": per(_dev_time(e)),
                           "share_of_kernel_time": round(_dev_time(e) / kernel_us, 4), "calls_per_step": e.count // active,
                           "category": category(e.key)}
                          for e in sorted(kernels, key=_dev_time, reverse=True)[:10]],
        "top10_operators": [{"op": e.key, "cuda_ms_per_step_inclusive": per(_dev_time(e, self_time=False)),
                             "calls_per_step": e.count // active}
                            for e in sorted(ops, key=lambda e: _dev_time(e, self_time=False), reverse=True)[:10]],
        "labels_forward": labels,
    }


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
                     schedule=schedule(wait=0, warmup=1, active=active, repeat=1)) as prof:   # repeat=1: exactly one
                                                                                      # recorded cycle (repeat=0 cleared it)
            for _ in range(1 + active):
                scaler.scale(fwd()).backward()
                optim_step()
                torch.cuda.synchronize()
                prof.step()
    finally:
        M.PROFILE_LABELS = False
    if trace:
        prof.export_chrome_trace(trace)
    k = summarize(prof.key_averages(), active)
    kernel_ms = k["kernel_ms_per_step"]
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
         **k,
         "gpu_busy_fraction": round(kernel_ms / wall_ms, 4),
         "kernel_launches_per_token": round(k["kernel_launches_per_step"] / tokens, 4)}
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
        L += ["", f"Kernel time {r['kernel_ms_per_step']} ms/step vs wall {r['wall_step_ms']} ms -> GPU busy "
                  f"{r['gpu_busy_fraction']:.1%}; kernel launches {r['kernel_launches_per_step']:,}/step "
                  f"({r['kernel_launches_per_token']:.3f}/token); peak memory {r['peak_mem_gib']} GiB.", "",
              "| kernel category | ms / step | share of kernel time |", "|---|---|---|"]
        L += [f"| {c} | {v} | {v / r['kernel_ms_per_step']:.1%} |" for c, v in r["kernel_categories_ms"].items()]
        L += ["", "| top-10 CUDA kernel (self time) | category | ms / step | share | calls / step |", "|---|---|---|---|---|"]
        L += [f"| `{t['kernel'][:80]}` | {t['category']} | {t['cuda_ms_per_step']} | {t['share_of_kernel_time']:.1%} | "
              f"{t['calls_per_step']} |" for t in r["top10_kernels"]]
        L += ["", "| top-10 operator (inclusive CUDA time; nested ops overlap) | ms / step | calls / step |", "|---|---|---|"]
        L += [f"| `{t['op']}` | {t['cuda_ms_per_step_inclusive']} | {t['calls_per_step']} |" for t in r["top10_operators"]]
        L.append("")
    base = next((r for r in results if r["arm"] == "S0"), None)
    for b in results:
        if base is None or b is base:
            continue
        per = lambda r, v: v / r["tokens_per_micro_step"]
        L += [f"## {b['arm']} (mb {b['micro_batch']}) vs {base['arm']} (mb {base['micro_batch']}), per token", "",
              f"- wall time per token: {per(b, b['wall_step_ms']) / per(base, base['wall_step_ms']):.2f}x",
              f"- kernel time per token: {per(b, b['kernel_ms_per_step']) / per(base, base['kernel_ms_per_step']):.2f}x",
              f"- kernel launches per token: {b['kernel_launches_per_token'] / base['kernel_launches_per_token']:.2f}x"]
        for c in sorted(set(base["kernel_categories_ms"]) | set(b["kernel_categories_ms"])):
            pa, pb = per(base, base["kernel_categories_ms"].get(c, 0.0)), per(b, b["kernel_categories_ms"].get(c, 0.0))
            L.append(f"- {c}: {pb * 1e3:.3f} vs {pa * 1e3:.3f} us/token" + (f" ({pb / pa:.2f}x)" if pa else ""))
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", nargs="+", default=["S0", "L6"], help="arms at their measured micro-batch")
    p.add_argument("--runs", nargs="+", default=None, help="explicit ARM:MICRO_BATCH list, e.g. S0:16 S0:8 L6:8")
    p.add_argument("--shards", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--micro-batch-from", default=None, help="directory with gpu_check_<arm>.json (measured micro-batch)")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--trace", action="store_true", help="also write a Chrome trace per arm (large)")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    runs = []
    for spec in a.runs or a.arms:
        arm, _, mb = spec.partition(":")
        if not mb:
            mb = {"S0": 16}.get(arm, 8)
            f = Path(a.micro_batch_from or "") / f"gpu_check_{arm}.json"
            if a.micro_batch_from and f.exists():
                mb = json.loads(f.read_text())["micro_batch"]
        runs.append((arm, int(mb)))
    for arm, mb in runs:
        tag = f"{arm}_mb{mb}"
        r = profile_arm(arm, a.shards, mb, a.repeats, trace=str(out / f"profile_{tag}_trace.json") if a.trace else None)
        (out / f"profile_{tag}.json").write_text(json.dumps(r, indent=2))
        results.append(r)
        print(f"{arm}: forward {r['forward_ms']} ms | backward {r['backward_ms']} ms | optimizer {r['optimizer_ms']} ms | "
              f"wall {r['wall_step_ms']} ms | kernels {r['kernel_ms_per_step']} ms ({r['gpu_busy_fraction']:.1%} busy) | "
              f"launches {r['kernel_launches_per_step']:,}", flush=True)
    md = report_md(results)
    (out / "profile_report.md").write_text(md, encoding="utf-8")
    print(md)
