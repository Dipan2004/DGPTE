"""Model tests (TESTING_STRATEGY.md). Random token ids are used only to test mechanics, never as training data.
Run subsets with `-k standard` (S0/S1/R32) or `-k loop` (L-arms)."""
import io
import math

import pytest
import torch

from dgpt import model as M

CTX = 32
STANDARD = ["S0", "S1", "R32"]
LOOP = ["L1", "L1b", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9"]


def ids(b=2, t=CTX, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(16, 16384, (b, t), generator=g)


def small(arm, **kw):
    torch.manual_seed(0)
    return M.build(arm, context_length=CTX, **kw)


def params_match(arm):
    assert small(arm).num_params() == M.expected_params(arm)


@pytest.mark.parametrize("arm", STANDARD)
def test_standard_params_match_calculator(arm):
    params_match(arm)


@pytest.mark.parametrize("arm", LOOP)
def test_loop_params_match_calculator(arm):
    params_match(arm)


def initial_loss_and_grads(arm):
    m = small(arm)
    x = ids()
    loss = m(x, x.roll(-1, 1))
    assert abs(loss.item() - math.log(16384)) < 0.3, loss.item()
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing, missing


@pytest.mark.parametrize("arm", ["S0", "S1"])
def test_standard_initial_loss_and_backward(arm):
    initial_loss_and_grads(arm)


@pytest.mark.parametrize("arm", ["L1", "L1b", "L6", "L9"])
def test_loop_initial_loss_and_backward(arm):
    initial_loss_and_grads(arm)


def causal(arm):
    m = small(arm).eval()
    x = ids(1)
    t = 10
    y = x.clone()
    y[0, t + 1:] = (y[0, t + 1:] + 7) % 16000 + 16
    with torch.no_grad():
        a, b = m(x), m(y)
    assert torch.allclose(a[0, :t + 1], b[0, :t + 1], atol=1e-5)
    assert not torch.allclose(a[0, t + 1:], b[0, t + 1:])


@pytest.mark.parametrize("arm", ["S0", "S1"])
def test_standard_causality(arm):
    causal(arm)


@pytest.mark.parametrize("arm", ["L1", "L1b", "L6", "L7", "L9"])
def test_loop_causality(arm):
    causal(arm)


def test_loop_shared_core_is_one_module_list():
    m = small("L6")
    layers = list(m.prelude) + list(m.core) + list(m.coda)
    assert len({id(l) for l in layers}) == 16 and len(m.core) == 8
    assert m.apps == 32


def test_loop_gate_closed_at_init_messages_change_nothing():
    m = small("L6").eval()
    x = ids(1)
    with torch.no_grad():
        with_msgs = m(x)
        saved, m.msgs = m.msgs, None
        without = m(x)
        m.msgs = saved
    assert torch.allclose(with_msgs, without, atol=1e-5)


def test_loop_attnres_uniform_mix_at_init():
    mix = M.AttnResMix(16, 1e-5)
    a, b = torch.randn(2, 3, 16), torch.randn(2, 3, 16)
    assert torch.allclose(mix([M.rms(a)]), M.rms(a), atol=1e-6)
    assert torch.allclose(mix([M.rms(a), M.rms(b)]), (M.rms(a) + M.rms(b)) / 2, atol=1e-6)


def grad_ckpt_equivalent(arm):
    x = ids()
    out = []
    for ck in (False, True):
        m = small(arm, )
        m.grad_ckpt = ck
        loss = m(x, x.roll(-1, 1))
        loss.backward()
        out.append((loss.item(), torch.cat([p.grad.flatten() for p in m.parameters()])))
    assert abs(out[0][0] - out[1][0]) < 1e-5
    assert torch.allclose(out[0][1], out[1][1], atol=1e-6)


def test_standard_activation_checkpointing_equivalent():
    grad_ckpt_equivalent("S0")


def test_loop_activation_checkpointing_equivalent():
    grad_ckpt_equivalent("L6")


def update_reload_generate(arm):
    m = small(arm)
    opt = torch.optim.AdamW(m.param_groups(0.01), lr=1e-3)
    x = ids()
    before = [p.detach().clone() for p in m.parameters()]
    losses = []
    for _ in range(3):  # three steps on one batch: loss must fall
        loss = m(x, x.roll(-1, 1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    assert sum(not torch.equal(a, b) for a, b in zip(before, m.parameters())) > 0.9 * len(before) - 60
    buf = io.BytesIO()
    torch.save({"model": m.state_dict(), "opt": opt.state_dict()}, buf)
    buf.seek(0)
    m2 = small(arm)
    sd = torch.load(buf, weights_only=True)
    m2.load_state_dict(sd["model"])
    m.eval(), m2.eval()
    with torch.no_grad():
        assert torch.equal(m(x), m2(x))
    out = m2.generate(x[:1, :5], max_new=8, temperature=0.8, top_k=20, eos=None)
    assert out.shape == (1, 13) and int(out.max()) < 16384
    greedy = m2.generate(x[:1, :5], max_new=4, temperature=0, eos=None)
    assert torch.equal(greedy, m2.generate(x[:1, :5], max_new=4, temperature=0, eos=None))


def test_standard_update_reload_generate():
    update_reload_generate("S0")


def test_loop_update_reload_generate():
    update_reload_generate("L6")


def test_loop_fewer_passes_runs():
    m = small("L6").eval()
    with torch.no_grad():
        assert m(ids(1), passes=2).shape == (1, CTX, 16384)


# ---------------------------------------------------------------- mixing equivalence (regression)
def reference_mix(normed, q):
    """The original (pre-optimisation) formula: stack the sources, logits (v·q), softmax over sources, weighted sum."""
    v = torch.stack(normed)
    w = torch.softmax((v * q).sum(-1), 0)
    return (w.unsqueeze(-1) * v).sum(0)


def logits_and_grads(arm, mix, monkeypatch):
    """float64 forward+backward with non-zero AttnRes queries, message queries and gates (zero-init would hide errors)."""
    monkeypatch.setattr(M, "_mix", mix)
    torch.manual_seed(0)
    m = M.build(arm, context_length=CTX)
    with torch.no_grad():
        g = torch.Generator().manual_seed(2)
        for n, p in m.named_parameters():
            if "query" in n or "queries" in n or ".gates." in n:
                p.add_(torch.randn(p.shape, generator=g) * 0.5)
    m = m.double()
    m.cos, m.sin = m.cos.double(), m.sin.double()
    x = ids()
    loss = m(x, x.roll(-1, 1))
    loss.backward()
    with torch.no_grad():
        out = m.eval()(x)
    return out, torch.cat([p.grad.flatten() for p in m.parameters()])


def mix_equivalent(arm, monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "float", lambda self, *a, **k: self.to(torch.float64))  # keep fp32 casts in float64
        ref = logits_and_grads(arm, reference_mix, mp)
        new = logits_and_grads(arm, M._mix, mp)
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    assert rel(new[0], ref[0]) < 1e-10, rel(new[0], ref[0])
    assert rel(new[1], ref[1]) < 1e-8, rel(new[1], ref[1])


def test_mix_function_matches_reference_and_stays_fp32_under_autocast():
    g = torch.Generator().manual_seed(0)
    src = [M.rms(torch.randn(2, 5, 16, generator=g)) for _ in range(4)]
    q = torch.randn(16, generator=g)
    ref = reference_mix([s.double() for s in src], q.double())
    assert torch.allclose(M._mix([s.double() for s in src], q.double()), ref, rtol=0, atol=1e-12)
    with torch.autocast("cpu", dtype=torch.bfloat16):   # stands in for CUDA fp16 autocast
        out = M._mix(src, q)
    assert out.dtype == torch.float32
    assert torch.allclose(out.double(), ref, atol=1e-5)


@pytest.mark.parametrize("arm", ["S0", "S1"])
def test_standard_mixing_equivalent_to_reference(arm, monkeypatch):
    mix_equivalent(arm, monkeypatch)


@pytest.mark.parametrize("arm", ["L1", "L3", "L4", "L5", "L6", "L7", "L8", "L9"])
def test_loop_mixing_equivalent_to_reference(arm, monkeypatch):
    mix_equivalent(arm, monkeypatch)


def test_standard_and_loop_profiling_marks_and_labels_are_inert_and_ordered():
    x = ids(1)
    for arm, regions in [("S0", ["start", "embed", "layers", "head_loss"]),
                         ("L6", ["start", "embed", "prelude", "pass0", "pass1", "pass2", "coda", "head_loss"])]:
        m = small(arm)
        base = m(x, x.roll(-1, 1)).item()
        seen = []
        M.PROBE, M.PROFILE_LABELS = seen.append, True
        try:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                probed = m(x, x.roll(-1, 1)).item()
        finally:
            M.PROBE, M.PROFILE_LABELS = None, False
        assert seen == regions and probed == base
        counts = {e.key: e.count for e in prof.key_averages() if e.key in ("attnres_mix", "msg_read", "msg_gate")}
        if arm == "L6":   # 16 layers x 2 sublayers + 8 core x 2 extra passes x 2 = 64 mixes; 2 passes x 8 x 2 sites reads
            assert counts == {"attnres_mix": 64, "msg_read": 32, "msg_gate": 32}, counts
        else:
            assert counts == {}
