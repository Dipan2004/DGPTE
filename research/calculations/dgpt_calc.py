#!/usr/bin/env python3
"""DGPT Phase 0 calculator: parameters, FLOPs, memory and compute budget.

Reads the YAML configs in ../../configs so documents and configs cannot drift.
Pure Python + PyYAML. No torch needed. Every formula is written out so it can be
checked by hand; every non-derivable number is an ASSUMPTION constant below.

Usage (from the repo root):
    python research/calculations/dgpt_calc.py            # full report + JSON
    python research/calculations/dgpt_calc.py --selftest # assertions only

Outputs: research/calculations/outputs/calc_report.txt and calc_results.json
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs"
OUT = Path(__file__).resolve().parent / "outputs"

# ---------------------------------------------------------------- assumptions
# Every constant here is an assumption or a cited spec, not a measurement.
T4_FP16_PEAK = 65e12          # NVIDIA T4 datasheet, FP16 mixed precision
T4_USABLE_GIB = 15.0          # 16 GB card; ~15 GiB usable after driver/context (assumption)
CUDA_CONTEXT_GIB = 0.6        # CUDA context + cuBLAS workspaces (assumption, measure in Phase 2)
FRAGMENTATION = 1.10          # allocator overhead factor (assumption)
MFU_LOW, MFU_HIGH = 0.10, 0.25  # model FLOPs utilisation band for small matrices on T4 (assumption)
DDP_SCALING = 0.90            # 2-GPU efficiency (assumption)
KAGGLE_GPU_HOURS_PER_WEEK = 30  # widely reported; verify on your account (not an official primary source)
LOSS_CHUNK_TOKENS = 2048      # chunked LM-head + cross-entropy (proposal)
# Chinchilla Approach-3 fit (Hoffmann et al. 2022): L = E + A/N^a + B/D^b.
# Used ONLY as a rough sensitivity estimate: our scale/tokenizer are outside its fit.
CHIN = dict(E=1.69, A=406.4, B=410.7, a=0.34, b=0.28)


# ---------------------------------------------------------------- config loading
def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    train = cfg.get("train") or {}
    if "inherit" in train:
        parent = yaml.safe_load((path.parent / train.pop("inherit")).read_text())
        cfg["train"] = deep_merge(parent["train"], train)
    return cfg


def arms() -> dict[str, dict]:
    matrix = yaml.safe_load((CFG / "experiment_matrix.yaml").read_text())["arms"]
    out = {}
    for aid, arm in matrix.items():
        base = load(CFG / arm["base"])
        base["model"] = deep_merge(base["model"], arm["overrides"])
        base["arm"], base["title"], base["tier"] = aid, arm["title"], arm["tier"]
        out[aid] = base
    return out


# ---------------------------------------------------------------- parameters
def layer_params(m: dict) -> dict:
    d, hq, hk, hd, f = m["d_model"], m["n_heads"], m["n_kv_heads"], m["head_dim"], m["ffn_dim"]
    p = {
        "wq": d * hq * hd,
        "wk": d * hk * hd,
        "wv": d * hk * hd,
        "wo": hq * hd * d,
        "ffn_gate": d * f,
        "ffn_up": d * f,
        "ffn_down": f * d,
        "rmsnorm_gains": 2 * d,
    }
    if m["qk_norm"]:
        p["qk_norm_gains"] = 2 * hd            # one gain vector for q, one for k, shared across heads
    if m.get("attnres", {}).get("enabled"):
        p["attnres_query_and_keynorm"] = 2 * (d + d)  # per sublayer: pseudo-query w (d) + key RMSNorm gain (d)
    return p


def message_params(m: dict) -> dict:
    msg = m.get("messages", {})
    if not msg.get("enabled"):
        return {}
    d, core, sites = m["d_model"], m["core_layers"], msg["sites"]
    reads = core * sites
    p = {"message_queries": reads * d, "message_keynorm_gains": reads * d}
    if msg["gate"] == "lowrank":
        r = msg["gate_rank"]
        # per read site: down [r, 2d] over [norm(dest); norm(msg)], gain [d, r], forget [d, r], biases b_g, b_f (2d)
        p["message_controllers"] = reads * (r * 2 * d + 2 * d * r + 2 * d)
    else:  # "vector": ungated control, a zero-initialised per-channel gain per site
        p["message_vector_gains"] = reads * d
    return p


def count(cfg: dict) -> dict:
    m = cfg["model"]
    d, V = m["d_model"], m["vocab_size"]
    lp = layer_params(m)
    per_layer = sum(lp.values())
    emb = V * d
    head = 0 if m["tie_embeddings"] else V * d
    final_norm = d
    extras: dict[str, int] = {}
    if m["type"] == "standard":
        unique_layers = m["n_layers"]
        apps = m["n_layers"]
        core_layers = 0
        passes = 1
    else:
        unique_layers = m["prelude_layers"] + m["core_layers"] + m["coda_layers"]
        core_layers, passes = m["core_layers"], m["passes"]
        apps = m["prelude_layers"] + core_layers * passes + m["coda_layers"]
        if m["prelude_norm"]:
            extras["prelude_norm"] = d
        if m["pass_embedding"]:
            extras["pass_embedding"] = passes * d
        if m["pass_state"] == "parcae":
            extras["parcae_logA_logdt_B"] = 3 * d   # log_A (d), log_dt (d, Parcae's Delta in R^d), B (d)
        extras.update(message_params(m))
    extra_total = sum(extras.values())
    unique = emb + head + unique_layers * per_layer + extra_total + final_norm
    # executed parameter-applications: core layers counted once per pass; message params used passes-1 times
    msg_total = sum(v for k, v in extras.items() if k.startswith("message"))
    executed = emb + head + final_norm + (unique_layers - core_layers) * per_layer \
        + passes * core_layers * per_layer + (extra_total - msg_total) + max(passes - 1, 0) * msg_total
    return dict(per_layer=lp, per_layer_total=per_layer, embedding=emb, head=head, final_norm=final_norm,
                unique_layers=unique_layers, layer_applications=apps, extras=extras,
                unique=unique, total=unique, active=unique, non_embedding=unique - emb,
                executed=executed)


def smollm2_135m() -> int:
    m = dict(d_model=576, n_heads=9, n_kv_heads=3, head_dim=64, ffn_dim=1536, qk_norm=False)
    return 49152 * 576 + 30 * sum(layer_params(m).values()) + 576


# ---------------------------------------------------------------- FLOPs
def flops_per_token(cfg: dict, ctx: int | None = None) -> dict:
    """Forward FLOPs/token = 2 x matmul params per layer application
    + causal attention 2*2*(ctx/2)*(heads*head_dim) per application (QK^T and AV, average over positions)
    + LM head 2*d*V + small message/AttnRes mixing terms. Training = 3 x forward."""
    m = cfg["model"]
    c = count(cfg)
    ctx = ctx or m["context_length"]
    matmul = sum(v for k, v in c["per_layer"].items() if k in ("wq", "wk", "wv", "wo", "ffn_gate", "ffn_up", "ffn_down"))
    apps = c["layer_applications"]
    d = m["d_model"]
    linear = 2 * matmul * apps
    attn = 2 * 2 * (ctx / 2) * m["n_heads"] * m["head_dim"] * apps
    head = 2 * d * m["vocab_size"]
    mix = 0.0
    if m.get("attnres", {}).get("enabled"):
        n_src = 1 + math.ceil(apps / m["attnres"]["layers_per_block"])   # upper bound on block sources
        mix += apps * 2 * (2 * n_src * d * 2)    # per sublayer: scores + weighted sum, ~2*n_src*d MACs
    msg = m.get("messages", {})
    if m["type"] == "loop" and msg.get("enabled"):
        bank = 1 + m["core_layers"] // msg["bank_every_layers"]
        reads = (m["passes"] - 1) * m["core_layers"] * msg["sites"]
        per_read = 2 * (2 * bank * d)
        if msg["gate"] == "lowrank":
            per_read += 2 * (msg["gate_rank"] * 2 * d + 2 * d * msg["gate_rank"])
        mix += reads * per_read
    fwd = linear + attn + head + mix
    return dict(fwd=fwd, train=3 * fwd, linear=linear, attn=attn, head=head, mix=mix)


# ---------------------------------------------------------------- memory
def act_bytes_per_token_per_app(m: dict) -> dict:
    """Bytes saved for backward per token per layer application under fp16 autocast with
    an fp32 residual stream and SDPA memory-efficient attention (no T x T matrix stored).
    Conservative: K/V expanded to all query heads (repeat_interleave) before SDPA."""
    d, hq, hk, hd, f = m["d_model"], m["n_heads"], m["n_kv_heads"], m["head_dim"], m["ffn_dim"]
    q, kv = hq * hd, hk * hd
    attn = {
        "residual_in_fp32": 4 * d,
        "norm_out_fp16": 2 * d,
        "q_linear_qknorm_rope_out": 3 * 2 * q,
        "k_linear_qknorm_rope_out": 3 * 2 * kv,
        "v_linear_out": 2 * kv,
        "kv_expanded_for_sdpa": 2 * 2 * q,
        "sdpa_out": 2 * q,
        "sdpa_logsumexp_fp32": 4 * hq,
    }
    ffn = {"residual_in_fp32": 4 * d, "norm_out_fp16": 2 * d, "gate_up_silu_product": 4 * 2 * f}
    extra = {}
    if m.get("attnres", {}).get("enabled"):
        extra["attnres_mix_out_and_keys"] = 2 * (4 * d + 2 * d)
    return dict(attn=attn, ffn=ffn, extra=extra,
                total=sum(attn.values()) + sum(ffn.values()) + sum(extra.values()))


def memory(cfg: dict, micro_batch: int, ctx: int | None = None, chunked_loss: bool = True,
           math_attention: bool = False) -> dict:
    m = cfg["model"]
    c = count(cfg)
    ctx = ctx or m["context_length"]
    tokens = micro_batch * ctx
    N = c["unique"]
    gib = 2 ** 30
    static = dict(weights_fp32=4 * N, grads_fp32=4 * N, adamw_m_v_fp32=8 * N, autocast_fp16_weight_cache=2 * N)
    per_app = act_bytes_per_token_per_app(m)["total"]
    acts = tokens * per_app * c["layer_applications"]
    if m["type"] == "loop" and m.get("messages", {}).get("enabled"):
        d = m["d_model"]
        reads = (m["passes"] - 1) * m["core_layers"] * m["messages"]["sites"]
        acts += tokens * reads * 18 * d          # read-out, controller and mixed output (~18d bytes per read)
    V = m["vocab_size"]
    # logits: fp16 logits (2V) + softcap tanh output (2V) + fp32 upcast (4V) + fp32 grad (4V)
    logit_tokens = min(tokens, LOSS_CHUNK_TOKENS) if chunked_loss else tokens
    logits = logit_tokens * 12 * V
    attn_tmp = 0
    if math_attention:  # fallback path materialises B*H*T*T scores (fp16) per application, saved for backward
        attn_tmp = micro_batch * m["n_heads"] * ctx * ctx * 2 * c["layer_applications"]
    subtotal = sum(static.values()) + acts + logits + attn_tmp + CUDA_CONTEXT_GIB * gib
    peak = subtotal * FRAGMENTATION
    return dict(micro_batch=micro_batch, ctx=ctx, chunked_loss=chunked_loss, math_attention=math_attention,
                static_gib={k: v / gib for k, v in static.items()}, activations_gib=acts / gib,
                logits_gib=logits / gib, attention_temp_gib=attn_tmp / gib, cuda_context_gib=CUDA_CONTEXT_GIB,
                peak_gib=peak / gib, fits_t4=peak / gib <= T4_USABLE_GIB)


# ---------------------------------------------------------------- compute budget
def throughput(cfg: dict) -> dict:
    tf = flops_per_token(cfg)["train"]
    lo = 2 * T4_FP16_PEAK * MFU_LOW * DDP_SCALING / tf
    hi = 2 * T4_FP16_PEAK * MFU_HIGH * DDP_SCALING / tf
    return dict(train_flops_per_token=tf, tokens_per_s_low=lo, tokens_per_s_high=hi)


def hours(cfg: dict, tokens: float) -> tuple[float, float]:
    t = throughput(cfg)
    return tokens / t["tokens_per_s_high"] / 3600, tokens / t["tokens_per_s_low"] / 3600


def chinchilla_loss(N: float, D: float) -> float:
    return CHIN["E"] + CHIN["A"] / N ** CHIN["a"] + CHIN["B"] / D ** CHIN["b"]


# ---------------------------------------------------------------- report
def fmt(n: float) -> str:
    return f"{int(n):,} ({n / 1e6:.3f}M)"


def main(selftest_only: bool = False) -> int:
    assert smollm2_135m() == 134_515_008, "calculator does not reproduce SmolLM2-135M"
    A = arms()
    S, L = A["S0"], A["L6"]
    cs, cl = count(S), count(L)
    # hand-derived values (see DGPT_*_PARAMETER_BUDGET.md); asserting guards against silent drift
    assert cs["per_layer_total"] == 1_500_032 and cs["unique"] == 30_292_352
    assert cl["per_layer_total"] == 1_501_568 and cl["unique"] == 30_736_256
    assert A["L1"]["model"]["messages"]["enabled"] is False and count(A["L1"])["unique"] == 30_292_352
    # the micro-batch each config proposes must fit the assumed T4 budget
    for cfg in (S, L):
        mb = cfg["train"]["micro_batch_sequences"]
        assert memory(cfg, mb)["fits_t4"], f"{cfg['name']} micro-batch {mb} exceeds T4 estimate"
        assert cfg["train"]["global_batch_sequences"] % (2 * mb) == 0, "global batch must split over 2 GPUs x micro-batch"
    if selftest_only:
        print("selftest OK")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    P = lines.append
    results: dict = {"assumptions": dict(T4_FP16_PEAK=T4_FP16_PEAK, T4_USABLE_GIB=T4_USABLE_GIB,
                     CUDA_CONTEXT_GIB=CUDA_CONTEXT_GIB, FRAGMENTATION=FRAGMENTATION, MFU_LOW=MFU_LOW,
                     MFU_HIGH=MFU_HIGH, DDP_SCALING=DDP_SCALING, LOSS_CHUNK_TOKENS=LOSS_CHUNK_TOKENS,
                     KAGGLE_GPU_HOURS_PER_WEEK=KAGGLE_GPU_HOURS_PER_WEEK), "arms": {}}
    P(f"Validation: SmolLM2-135M = {smollm2_135m():,} (published 134,515,008) OK")

    for name, cfg, c in (("DGPT Standard (S0)", S, cs), ("DGPT Loop candidate (L6)", L, cl)):
        P(f"\n=== {name} ===")
        for k, v in c["per_layer"].items():
            P(f"  per-layer {k:28s} {v:>12,}")
        P(f"  per-layer TOTAL                      {c['per_layer_total']:>12,}")
        P(f"  embedding (tied with LM head)        {fmt(c['embedding'])}")
        for k, v in c["extras"].items():
            P(f"  extra {k:32s} {v:>12,}")
        P(f"  unique stored = total = active       {fmt(c['unique'])}")
        P(f"  non-embedding                        {fmt(c['non_embedding'])}")
        P(f"  executed param-applications / token  {fmt(c['executed'])}")
        P(f"  unique layers / layer applications   {c['unique_layers']} / {c['layer_applications']}")
        f = flops_per_token(cfg)
        P(f"  forward GFLOP/token  {f['fwd'] / 1e9:.4f} (linear {f['linear'] / 1e9:.4f}, attn {f['attn'] / 1e9:.4f}, "
          f"head {f['head'] / 1e9:.4f}, mixing {f['mix'] / 1e9:.5f})")
        P(f"  training GFLOP/token {f['train'] / 1e9:.4f}")
    ratio = flops_per_token(L)["train"] / flops_per_token(S)["train"]
    P(f"\nLoop/Standard training-FLOP ratio: {ratio:.3f}")

    P("\n=== Experiment matrix: parameters and FLOPs ===")
    P(f"  {'arm':4s} {'tier':4s} {'unique params':>15s} {'vs S0':>8s} {'apps':>4s} {'train GF/tok':>12s}  title")
    for aid, cfg in A.items():
        c, f = count(cfg), flops_per_token(cfg)
        diff = 100 * (c["unique"] / cs["unique"] - 1)
        results["arms"][aid] = dict(title=cfg["title"], tier=cfg["tier"], unique=c["unique"], executed=c["executed"],
                                    layer_applications=c["layer_applications"], train_flops_per_token=f["train"],
                                    param_diff_pct_vs_S0=diff)
        P(f"  {aid:4s} {cfg['tier']:<4d} {c['unique']:>15,} {diff:>+7.2f}% {c['layer_applications']:>4d} "
          f"{f['train'] / 1e9:>12.4f}  {cfg['title']}")

    P("\n=== Parameter matching ===")
    gap = cl["unique"] - cs["unique"]
    P(f"  L6 - S0 = {gap:,} parameters ({100 * gap / cs['unique']:.2f}%)")
    D = 1.2e9
    dl = chinchilla_loss(cs["unique"], D) - chinchilla_loss(cl["unique"], D)
    P(f"  Chinchilla-fit sensitivity at D=1.2B: extra params alone worth ~{dl:.4f} nats (indicative only)")
    results["param_gap_nats_chinchilla"] = dl
    options = []
    for r in (16, 8, 4):
        cfg = copy.deepcopy(L)
        cfg["model"]["messages"]["gate_rank"] = r
        options.append((f"L6 with gate_rank {r}", count(cfg)["unique"]))
    cfg = copy.deepcopy(L)
    cfg["model"]["messages"]["gate"] = "vector"
    options.append(("L6 with vector (ungated) messages", count(cfg)["unique"]))
    cfg = copy.deepcopy(L)
    cfg["model"]["ffn_dim"] = 944
    options.append(("L6 with ffn 944 (changes the shared layer: NOT recommended)", count(cfg)["unique"]))
    for name, n in options:
        P(f"  {name:62s} {n:>12,} ({100 * (n / cs['unique'] - 1):+.2f}%)")
    results["matching_options"] = {k: v for k, v in options}

    P("\n=== Memory per GPU (estimates; measure in Phase 2) ===")
    results["memory"] = {}
    for aid in ("S0", "L6", "R32"):
        for mb in (8, 16, 32):
            for chunk in (False, True):
                r = memory(A[aid], mb, chunked_loss=chunk)
                key = f"{aid}_mb{mb}_{'chunked' if chunk else 'full'}"
                results["memory"][key] = r
                P(f"  {aid:4s} mb={mb:2d} ctx=1024 loss={'chunked' if chunk else 'full   '} | static "
                  f"{sum(r['static_gib'].values()):.2f} | acts {r['activations_gib']:.2f} | logits {r['logits_gib']:.2f}"
                  f" | ctx {r['cuda_context_gib']:.2f} | PEAK {r['peak_gib']:.2f} GiB {'fits' if r['fits_t4'] else 'DOES NOT FIT'}")
    r = memory(S, 16, math_attention=True)
    P(f"  S0 mb=16 if SDPA falls back to the math kernel: attention scores {r['attention_temp_gib']:.2f} GiB, "
      f"PEAK {r['peak_gib']:.2f} GiB")
    results["memory"]["S0_mb16_math_attention"] = r

    P("\n=== Context-length sweep (micro-batch tokens fixed at 16,384, chunked loss) ===")
    results["context_sweep"] = {}
    for ctx in (512, 1024, 2048):
        for aid in ("S0", "L6"):
            mb = 16384 // ctx
            r, f = memory(A[aid], mb, ctx=ctx), flops_per_token(A[aid], ctx)
            results["context_sweep"][f"{aid}_ctx{ctx}"] = dict(peak_gib=r["peak_gib"], train_flops=f["train"])
            P(f"  {aid} ctx={ctx:4d} mb={mb:2d}: PEAK {r['peak_gib']:.2f} GiB, train GFLOP/token {f['train'] / 1e9:.4f} "
              f"(attention share {f['attn'] / f['fwd']:.0%})")

    P("\n=== Throughput and time on 2xT4 (assumed MFU band) ===")
    results["throughput"] = {}
    for aid in ("S0", "L6", "R32"):
        t = throughput(A[aid])
        results["throughput"][aid] = t
        P(f"  {aid:4s}: {t['tokens_per_s_low']:,.0f} - {t['tokens_per_s_high']:,.0f} tokens/s")
    stages = {"debug": 20e6, "lr_sweep_each": 100e6, "pilot": 300e6, "meaningful": 1.2e9, "extended": 6e9}
    results["stage_hours"] = {}
    for st, tok in stages.items():
        hs, hl = hours(S, tok), hours(L, tok)
        results["stage_hours"][st] = dict(tokens=tok, S0=hs, L6=hl)
        P(f"  {st:14s} {tok / 1e6:>7,.0f}M tokens: S0 {hs[0]:.2f}-{hs[1]:.2f} h, L6 {hl[0]:.2f}-{hl[1]:.2f} h")

    P("\n=== Study budget (GPU-hours, 2xT4 session hours) ===")
    plan = [("debug + smoke + resume tests (~10 x 20M tokens, mixed)", 5 * hours(S, 20e6)[0] + 5 * hours(L, 20e6)[0],
             5 * hours(S, 20e6)[1] + 5 * hours(L, 20e6)[1])]
    plan.append(("LR sweeps: 3 LRs x (S0, L6) x 100M", 3 * (hours(S, 100e6)[0] + hours(L, 100e6)[0]),
                 3 * (hours(S, 100e6)[1] + hours(L, 100e6)[1])))
    t1 = [a for a, cfg in A.items() if cfg["tier"] == 1]
    t2 = [a for a, cfg in A.items() if cfg["tier"] == 2]
    for tier, ids in (("Tier 1 pilots", t1), ("Tier 2 pilots", t2)):
        lo = sum(hours(A[a], 300e6)[0] for a in ids)
        hi = sum(hours(A[a], 300e6)[1] for a in ids)
        plan.append((f"{tier} at 300M: {', '.join(ids)}", lo, hi))
    plan.append(("Meaningful: S0 and best Loop, 1.2B, 2 seeds", 2 * (hours(S, 1.2e9)[0] + hours(L, 1.2e9)[0]),
                 2 * (hours(S, 1.2e9)[1] + hours(L, 1.2e9)[1])))
    plan.append((f"Equal compute: S0 at {1.2 * ratio:.2f}B tokens, 1 seed", hours(S, 1.2e9 * ratio)[0],
                 hours(S, 1.2e9 * ratio)[1]))
    plan.append(("SFT both finalists (~2 x 150M tokens incl. 2 epochs)", hours(S, 150e6)[0] + hours(L, 150e6)[0],
                 hours(S, 150e6)[1] + hours(L, 150e6)[1]))
    tot_lo = sum(p[1] for p in plan)
    tot_hi = sum(p[2] for p in plan)
    min_lo = tot_lo - plan[3][1]
    min_hi = tot_hi - plan[3][2]
    for name, lo, hi in plan:
        P(f"  {name:62s} {lo:6.1f} - {hi:6.1f} h")
    P(f"  TOTAL (all tiers)                                              {tot_lo:6.1f} - {tot_hi:6.1f} h")
    P(f"  TOTAL (Tier 1 only)                                            {min_lo:6.1f} - {min_hi:6.1f} h")
    P(f"  Weeks at {KAGGLE_GPU_HOURS_PER_WEEK} h/week: all tiers {tot_lo / KAGGLE_GPU_HOURS_PER_WEEK:.1f}-"
      f"{tot_hi / KAGGLE_GPU_HOURS_PER_WEEK:.1f}; Tier 1 only {min_lo / KAGGLE_GPU_HOURS_PER_WEEK:.1f}-"
      f"{min_hi / KAGGLE_GPU_HOURS_PER_WEEK:.1f}")
    results["study_budget_hours"] = dict(plan=[dict(item=p[0], low=p[1], high=p[2]) for p in plan],
                                         total_low=tot_lo, total_high=tot_hi, tier1_low=min_lo, tier1_high=min_hi)

    P("\n=== Data storage ===")
    for tok in (20e6, 350e6, 1.3e9, 2.5e9):
        P(f"  {tok / 1e9:.3f}B tokens x 2 bytes (uint16) = {tok * 2 / 2 ** 30:.2f} GiB")

    text = "\n".join(lines)
    print(text)
    (OUT / "calc_report.txt").write_text(text + "\n")
    (OUT / "calc_results.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(selftest_only="--selftest" in sys.argv))
