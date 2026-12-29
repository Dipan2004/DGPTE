"""DGPT Standard (S0, S1, R32) and DGPT Loop (L1-L9) in one module.

Specs: docs/03_standard_architecture/DGPT_STANDARD_FORWARD_PASS.md, DGPT_STANDARD_INITIALIZATION.md,
docs/04_loop_architecture/DGPT_LOOP_FORWARD_PASS.md, DGPT_CROSS_PASS_COMMUNICATION.md, DGPT_ATTENTION_RESIDUALS.md,
DGPT_LOOP_STABILITY.md. Configs come from configs/ through research/calculations/dgpt_calc.py (the Phase 0 calculator),
so the model and the calculator read the same numbers and the tests compare parameter counts against it.

Loop mechanisms (messages, gates, AttnRes wiring, Parcae) are DGPT PROPOSALS, not reproductions of Inkling 2 /
NeMo (their read-out and gate formulas are unpublished, G-01..G-04). Choices not fixed by the docs are marked
`engineering default`.
"""
from __future__ import annotations

import contextlib
import importlib.util
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]

# Profiling hooks (dgpt/profile.py). Both are inert unless set: no effect on numerics or on normal training.
PROBE = None          # callable(region_name) at region boundaries of the forward pass
PROFILE_LABELS = False  # wrap AttnRes mixing / message read / gate in torch.profiler.record_function


def _mark(name: str):
    if PROBE is not None:
        PROBE(name)


def _label(name: str):
    return torch.profiler.record_function(name) if PROFILE_LABELS else contextlib.nullcontext()


def _calc():
    spec = importlib.util.spec_from_file_location("dgpt_calc", ROOT / "research/calculations/dgpt_calc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def arm_config(arm: str) -> dict:
    """Merged config of an experiment arm (configs/experiment_matrix.yaml)."""
    return _calc().arms()[arm]


def expected_params(arm: str) -> int:
    calc = _calc()
    return calc.count(calc.arms()[arm])["unique"]


def rms(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Gain-free RMS normalisation in fp32 (keys/values of AttnRes and message reads)."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return rms(x, self.eps) * self.weight


def rope_cache(T: int, hd: int, theta: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / theta ** (torch.arange(0, hd, 2, device=device).float() / hd)
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):  # x: B,H,T,D; rotate-half convention, computed in fp32
    x1, x2 = x.float().chunk(2, -1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).type_as(x)


class Attention(nn.Module):
    """GQA (6 query / 2 KV heads), QK-norm (gains shared across heads), RoPE, causal SDPA."""

    def __init__(self, m: dict):
        super().__init__()
        d, self.hq, self.hk, self.hd = m["d_model"], m["n_heads"], m["n_kv_heads"], m["head_dim"]
        self.wq = nn.Linear(d, self.hq * self.hd, bias=False)
        self.wk = nn.Linear(d, self.hk * self.hd, bias=False)
        self.wv = nn.Linear(d, self.hk * self.hd, bias=False)
        self.wo = nn.Linear(self.hq * self.hd, d, bias=False)
        self.qk_norm = m["qk_norm"]
        if self.qk_norm:
            self.q_norm, self.k_norm = RMSNorm(self.hd, m["norm_eps"]), RMSNorm(self.hd, m["norm_eps"])

    def forward(self, hq, hk, hv, cos, sin):
        B, T, _ = hq.shape
        q = self.wq(hq).view(B, T, self.hq, self.hd).transpose(1, 2)
        k = self.wk(hk).view(B, T, self.hk, self.hd).transpose(1, 2)
        v = self.wv(hv).view(B, T, self.hk, self.hd).transpose(1, 2)
        if self.qk_norm:
            q, k = self.q_norm(q).type_as(v), self.k_norm(k).type_as(v)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = self.hq // self.hk  # expand KV heads (T4_COMPATIBILITY.md: enable_gqa only after the smoke test)
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(a.transpose(1, 2).reshape(B, T, self.hq * self.hd))


class SwiGLU(nn.Module):
    def __init__(self, d: int, f: int):
        super().__init__()
        self.gate, self.up, self.down = nn.Linear(d, f, bias=False), nn.Linear(d, f, bias=False), nn.Linear(f, d, bias=False)

    def forward(self, h):
        return self.down(F.silu(self.gate(h)) * self.up(h))


def _mix(normed: list[torch.Tensor], q: torch.Tensor) -> torch.Tensor:
    """softmax_s(v_s · q) weighted sum of already RMS-normalised sources (same position only, fp32).
    Memory: q is pre-multiplied (γ⊙w) and the sum is a running sum, so autograd keeps only the shared v_s and small
    weights. Elementwise (v * q).sum(-1), not v @ q: autocast would run a matmul in fp16; mixing stays fp32."""
    w = torch.softmax(torch.stack([(v * q).sum(-1) for v in normed]), 0)   # S,B,T
    out = w[0].unsqueeze(-1) * normed[0]
    for i in range(1, len(normed)):
        out = out + w[i].unsqueeze(-1) * normed[i]
    return out


class AttnResMix(nn.Module):
    """Block Attention Residual input mix for one sublayer: softmax over sources of w·(γ⊙rms(v)), values rms(v).
    Takes sources already normalised with `rms` (each block is normalised once and reused)."""

    def __init__(self, d: int, eps: float):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(d))  # zero init → uniform mix at step 0 (G-05)
        self.key_norm = RMSNorm(d, eps)
        self.eps = eps

    def forward(self, normed: list[torch.Tensor]) -> torch.Tensor:
        with _label("attnres_mix"):
            return _mix(normed, self.key_norm.weight * self.query)


class Layer(nn.Module):
    """The shared decoder layer. Optional AttnRes input mixing; optional message hook on the normed inputs."""

    def __init__(self, m: dict):
        super().__init__()
        d, eps = m["d_model"], m["norm_eps"]
        self.attn_norm, self.ffn_norm = RMSNorm(d, eps), RMSNorm(d, eps)
        self.attn, self.ffn = Attention(m), SwiGLU(d, m["ffn_dim"])
        if m.get("attnres", {}).get("enabled", False):
            self.mix_attn, self.mix_ffn = AttnResMix(d, eps), AttnResMix(d, eps)

    def _attn(self, h, cos, sin, msg):
        hq = hk = hv = h
        if msg is not None:
            hq, hk, hv = msg.attn_inputs(h)
        return self.attn(hq, hk, hv, cos, sin)

    def forward(self, x, cos, sin, msg=None):
        """Plain pre-norm residual. `msg` (if given) rewrites the normed sublayer inputs."""
        x = x + self._attn(self.attn_norm(x), cos, sin, msg)
        h = self.ffn_norm(x)
        return x + self.ffn(msg.ffn_input(h) if msg is not None else h)

    def forward_attnres(self, sources_n, partial, stream, cos, sin, msg=None):
        """AttnRes mode: each sublayer input mixes the normalised `sources_n` plus rms(partial); outputs accumulate
        in partial (current block) and stream (residual-equivalent state)."""
        src = sources_n + ([rms(partial)] if partial is not None else [])
        o = self._attn(self.attn_norm(self.mix_attn(src)), cos, sin, msg).float()
        partial = o if partial is None else partial + o
        stream = stream + o
        h = self.ffn_norm(self.mix_ffn(sources_n + [rms(partial)]))
        o = self.ffn(msg.ffn_input(h) if msg is not None else h).float()
        return partial + o, stream + o


class Controller(nn.Module):
    """Low-rank forget/gain gate: u = W_down[rms(h); m], f = 2σ(W_f u + b_f), g = W_g u + b_g, h' = f⊙h + g⊙m.
    m is already RMS-normalised. W_f, W_g, b zero-init → f = 1, g = 0 exactly at step 0 (gate closed)."""

    def __init__(self, d: int, r: int, eps: float):
        super().__init__()
        self.down = nn.Linear(2 * d, r, bias=False)
        self.f, self.g = nn.Linear(r, d), nn.Linear(r, d)
        self.eps = eps

    def forward(self, h, m):
        with _label("msg_gate"):
            u = self.down(torch.cat([rms(h, self.eps), m], -1))
            return (2 * torch.sigmoid(self.f(u).float()) * h.float() + self.g(u).float() * m).type_as(h)


class VectorGate(nn.Module):
    """Ungated control (L8): h' = h + g⊙m, g zero-init."""

    def __init__(self, d: int):
        super().__init__()
        self.g = nn.Parameter(torch.zeros(d))

    def forward(self, h, m):
        with _label("msg_gate"):
            return (h.float() + self.g * m).type_as(h)


class MessageSites(nn.Module):
    """Learned-query read-out over the previous pass's bank plus the injection gates of one core layer."""

    def __init__(self, d: int, sites: int, gate: str, rank: int, eps: float):
        super().__init__()
        self.sites = sites
        self.queries = nn.Parameter(torch.zeros(sites, d))   # zero init → uniform read of the bank
        self.key_gains = nn.Parameter(torch.ones(sites, d))
        self.gates = nn.ModuleList(Controller(d, rank, eps) if gate == "lowrank" else VectorGate(d) for _ in range(sites))

    def read(self, j, bank_n):  # bank_n: list of RMS-normalised fp32 states of the previous pass
        with _label("msg_read"):
            return _mix(bank_n, self.key_gains[j] * self.queries[j])


class BoundMessages:
    """One core layer's message hook for one pass (a fresh object per pass, so recomputation under activation
    checkpointing sees the bank of the right pass)."""

    def __init__(self, sites: MessageSites, bank_n: list[torch.Tensor]):
        self.s, self.bank_v = sites, bank_n

    def _inject(self, j, h):
        return self.s.gates[j](h, self.s.read(j, self.bank_v))

    def attn_inputs(self, h):
        if self.s.sites == 2:
            h = self._inject(0, h)
            return h, h, h
        return self._inject(0, h), self._inject(1, h), self._inject(2, h)  # 4 sites: Q, K, V separately

    def ffn_input(self, h):
        return self._inject(self.s.sites - 1, h)


class DGPT(nn.Module):
    """One class for both families: `type: standard` runs a plain stack, `type: loop` the prelude/core/coda schedule."""

    def __init__(self, cfg: dict, grad_ckpt: bool = False):
        super().__init__()
        m = self.m = cfg["model"]
        self.arm = cfg.get("arm", m["type"])
        d, eps, self.ctx = m["d_model"], m["norm_eps"], m["context_length"]
        self.grad_ckpt = grad_ckpt
        self.embed = nn.Embedding(m["vocab_size"], d)    # tied: also the LM head
        self.final_norm = RMSNorm(d, eps)
        self.attnres = m.get("attnres", {}).get("enabled", False)
        self.block = m.get("attnres", {}).get("layers_per_block", 4)
        self.msgs = None
        if m["type"] == "standard":
            self.layers = nn.ModuleList(Layer(m) for _ in range(m["n_layers"]))
            apps = m["n_layers"]
        else:
            self.prelude = nn.ModuleList(Layer(m) for _ in range(m["prelude_layers"]))
            self.core = nn.ModuleList(Layer(m) for _ in range(m["core_layers"]))   # built once, reused every pass
            self.coda = nn.ModuleList(Layer(m) for _ in range(m["coda_layers"]))
            self.passes, self.state = m["passes"], m["pass_state"]
            apps = m["prelude_layers"] + m["core_layers"] * m["passes"] + m["coda_layers"]
            if m["prelude_norm"]:
                self.prelude_norm = RMSNorm(d, eps)
            if m["pass_embedding"]:
                self.pass_emb = nn.Parameter(torch.randn(m["passes"], d) * 0.02)
            if self.state == "parcae":
                # engineering default: Δ = ln 2 (Ā = 0.5), B̄ = 1 − Ā; Parcae's init is not stated in the docs
                self.log_A = nn.Parameter(torch.zeros(d))
                self.log_dt = nn.Parameter(torch.full((d,), math.log(math.log(2.0))))
                self.B = nn.Parameter(torch.full((d,), 0.5 / math.log(2.0)))
            msg = m.get("messages", {})
            if msg.get("enabled"):
                self.msgs = nn.ModuleList(MessageSites(d, msg["sites"], msg["gate"], msg.get("gate_rank", 16), eps)
                                          for _ in range(m["core_layers"]))
                self.bank_every = msg["bank_every_layers"]
        self.apps = apps
        self._init(apps)
        cos, sin = rope_cache(self.ctx, m["head_dim"], m["rope_theta"], "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _init(self, apps):
        std_res = 0.02 / math.sqrt(2 * apps)  # depth = layer applications (16 Standard, 32 Loop and R32)
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, 0.0, 0.02)
                if getattr(mod, "bias", None) is not None:
                    nn.init.zeros_(mod.bias)
        for name, p in self.named_parameters():
            if name.endswith(("attn.wo.weight", "ffn.down.weight")):
                nn.init.normal_(p, 0.0, std_res)
            elif ".gates." in name and name.endswith((".f.weight", ".g.weight")):
                nn.init.zeros_(p)

    # ------------------------------------------------------------------ stacks
    def _call(self, fn, *args):
        if self.grad_ckpt and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _segment(self, layers, x, cos, sin, fixed_n=None, partial=None, msgs=None, snapshot=None):
        """Plain mode → (x, snapshots every `snapshot` layers, None).
        AttnRes mode → (stream, blocks of this segment, the same blocks RMS-normalised once)."""
        if not self.attnres:
            snaps = []
            for i, layer in enumerate(layers):
                x = self._call(layer, x, cos, sin, msgs[i] if msgs else None)
                if snapshot and (i + 1) % snapshot == 0:
                    snaps.append(x)
            return x, snaps, None
        stream, blocks, blocks_n = x.float(), [], []
        for i, layer in enumerate(layers):
            partial, stream = self._call(layer.forward_attnres, fixed_n + blocks_n, partial, stream, cos, sin,
                                         msgs[i] if msgs else None)
            if (i + 1) % self.block == 0:
                blocks.append(partial)
                blocks_n.append(rms(partial))
                partial = None
        if partial is not None:
            blocks.append(partial)
            blocks_n.append(rms(partial))
        return stream, blocks, blocks_n

    def hidden(self, ids: torch.Tensor, passes: int | None = None) -> torch.Tensor:
        T = ids.shape[1]
        cos, sin = self.cos[:T], self.sin[:T]
        _mark("start")
        x = self.embed(ids)
        emb_n = [rms(x)] if self.attnres else None
        _mark("embed")
        if self.m["type"] == "standard":
            x, _, _ = self._segment(self.layers, x, cos, sin, fixed_n=emb_n)
            _mark("layers")
            return self.final_norm(x)
        x, _, pre_n = self._segment(self.prelude, x, cos, sin, fixed_n=emb_n)
        _mark("prelude")
        e = self.prelude_norm(x) if hasattr(self, "prelude_norm") else x.float()
        fixed_n = emb_n + pre_n if self.attnres else None
        pass_n, prev_bank, h = [], None, e
        for p in range(passes or self.passes):
            z = e if self.state == "restart" else h          # carry / parcae continue from the previous state
            if hasattr(self, "pass_emb"):
                z = z + self.pass_emb[min(p, self.passes - 1)]
            msgs = None
            if self.msgs is not None and prev_bank is not None:
                msgs = [BoundMessages(s, prev_bank) for s in self.msgs]
            if self.attnres:   # restart: partial reset to z; carry: partial reset to the previous final state (= z)
                out, _, blocks_n = self._segment(self.core, z, cos, sin, fixed_n=fixed_n, partial=z.float(), msgs=msgs)
                bank = [rms(z)] + blocks_n            # bank stored normalised: pass input + every 4 core layers
                pass_n += blocks_n
            else:
                out, snaps, _ = self._segment(self.core, z, cos, sin, msgs=msgs,
                                              snapshot=self.bank_every if self.msgs is not None else None)
                bank = [rms(z)] + [rms(s) for s in snaps] if self.msgs is not None else None
            if self.state == "parcae":   # h <- Ā⊙h + B̄⊙e + R(h), R = core output − core input (no double count)
                dt = self.log_dt.exp()
                h = torch.exp(-dt * self.log_A.exp()) * h + dt * self.B * e + (out - z)
            else:
                h = out
            prev_bank = bank
            _mark(f"pass{p}")
        x, _, _ = self._segment(self.coda, h, cos, sin, fixed_n=fixed_n + pass_n if self.attnres else None)
        _mark("coda")
        return self.final_norm(x)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        z = F.linear(x, self.embed.weight).float()
        cap = self.m.get("logit_softcap")
        return cap * torch.tanh(z / cap) if cap else z

    def forward(self, ids, targets=None, chunk: int = 2048, passes: int | None = None):
        x = self.hidden(ids, passes)
        if targets is None:
            return self.logits(x)
        x, t = x.reshape(-1, x.shape[-1]), targets.reshape(-1)
        n = (t != -100).sum().clamp(min=1)

        def chunk_loss(xc, tc):
            return F.cross_entropy(self.logits(xc), tc, ignore_index=-100, reduction="sum")

        total = x.new_zeros((), dtype=torch.float32)
        for i in range(0, x.shape[0], chunk):   # chunked softcap CE; chunk logits recomputed in backward
            args = (x[i:i + chunk], t[i:i + chunk])
            total = total + (checkpoint(chunk_loss, *args, use_reentrant=False) if torch.is_grad_enabled()
                             else chunk_loss(*args))
        _mark("head_loss")
        return total / n

    # ------------------------------------------------------------------ utilities
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())   # parameters() de-duplicates shared/tied tensors

    def param_groups(self, weight_decay: float):
        """OPTIMIZER_AND_SCHEDULER.md: decay 2-D weights (embedding, projections, controller matrices); no decay on
        gains, queries, pass embeddings, biases, Parcae vectors."""
        decay, no = [], []
        for n, p in self.named_parameters():
            is_matrix = p.ndim == 2 and not any(k in n for k in ("pass_emb", "queries", "key_gains"))
            (decay if is_matrix else no).append(p)
        assert sum(p.numel() for p in decay + no) == self.num_params()
        return [{"params": decay, "weight_decay": weight_decay}, {"params": no, "weight_decay": 0.0}]

    @torch.no_grad()
    def generate(self, ids, max_new: int, temperature: float = 0.8, top_k: int = 50, eos: int | None = 0):
        """Sampling without a KV cache. ponytail: recomputes the window each token (O(T^2) per token); add the
        KV cache of DGPT_STANDARD_INFERENCE_DESIGN.md when generation speed matters."""
        was = self.training
        self.eval()
        for _ in range(max_new):
            z = self(ids[:, -self.ctx:])[:, -1].float()
            if temperature <= 0:
                nxt = z.argmax(-1, keepdim=True)
            else:
                z = z / temperature
                if top_k:
                    z[z < torch.topk(z, min(top_k, z.shape[-1])).values[:, -1:]] = -float("inf")
                nxt = torch.multinomial(torch.softmax(z, -1), 1)
            ids = torch.cat([ids, nxt], 1)
            if eos is not None and (nxt == eos).all():
                break
        self.train(was)
        return ids


def build(arm: str = "S0", grad_ckpt: bool = False, **model_overrides) -> DGPT:
    cfg = arm_config(arm)
    cfg["model"].update(model_overrides)
    return DGPT(cfg, grad_ckpt=grad_ckpt)


def gpu_check(arm: str, shard_dir, micro_batch: int | None = None, grad_ckpt: bool = False) -> dict:
    """Notebook Stages 5/6: build on CUDA, fp16 forward/backward/step on a real val batch, measure memory and time."""
    import time

    from dgpt.data import WindowLoader

    dev = "cuda"
    torch.manual_seed(0)
    model = build(arm, grad_ckpt=grad_ckpt).to(dev)
    mb = micro_batch or (16 if model.m["type"] == "standard" else 8)
    x, y = WindowLoader(shard_dir, "val", model.ctx, shuffle=False).batch(0, mb)
    x, y = x.to(dev), y.to(dev)
    opt = torch.optim.AdamW(model.param_groups(0.01), lr=1e-3, betas=(0.9, 0.95), fused=True)
    scaler = torch.amp.GradScaler("cuda")
    before = [p.detach().clone() for p in model.parameters()]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(x, y)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    torch.cuda.synchronize()
    dt = time.time() - t0
    n_changed = sum(not torch.equal(a, b.detach()) for a, b in zip(before, model.parameters()))
    r = {"arm": arm, "params": model.num_params(), "expected_params": expected_params(arm),
         "micro_batch": mb, "grad_ckpt": grad_ckpt, "ctx": model.ctx, "initial_loss": round(loss.item(), 4),
         "ln_vocab": round(math.log(model.m["vocab_size"]), 4), "grad_norm": round(gn.item(), 4),
         "param_tensors_updated": f"{n_changed}/{len(before)}", "step_seconds_incl_warmup": round(dt, 3),
         "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    assert r["params"] == r["expected_params"], r
    assert math.isfinite(r["initial_loss"]) and n_changed > 0, r
    return r


def fit_check(arm: str, shard_dir, options=((8, False), (8, True), (4, True), (2, True))) -> dict:
    """Run gpu_check with (micro_batch, activation checkpointing) options in order until one fits on the GPU.
    The architecture and the global batch never change; a smaller micro-batch only means more accumulation."""
    import gc

    attempts = []
    for mb, ck in options:
        err = None
        try:
            r = gpu_check(arm, shard_dir, micro_batch=mb, grad_ckpt=ck)
        except torch.OutOfMemoryError as e:
            err = str(e).split(".")[0]
        gc.collect()
        torch.cuda.empty_cache()
        if err is None:
            return {**r, "attempts": attempts + [{"micro_batch": mb, "grad_ckpt": ck, "result": "ok"}]}
        attempts.append({"micro_batch": mb, "grad_ckpt": ck, "result": "OOM: " + err})
        print(f"{arm}: micro_batch={mb} grad_ckpt={ck} -> OOM, trying the next option", flush=True)
    raise RuntimeError(f"{arm}: no option fits: {attempts}")
