"""dgpt/profiling.py: the recording-cycle bug, kernel accounting and refusal of empty captures (CPU-only checks)."""
from types import SimpleNamespace

import pytest
import torch
from torch.profiler import ProfilerActivity, profile, schedule

from dgpt import profiling as P


def _profiled_rows(repeat: int):
    x = torch.randn(64, 64)
    with profile(activities=[ProfilerActivity.CPU], schedule=schedule(wait=0, warmup=1, active=2, repeat=repeat)) as prof:
        for _ in range(3):   # the exact loop of profile_arm: warmup 1 + active 2, prof.step() each
            (x @ x).sum()
            prof.step()
    return [e for e in prof.key_averages() if e.key == "aten::mm"]


def test_repeat0_loses_the_recorded_cycle_and_repeat1_keeps_it():
    assert _profiled_rows(repeat=0) == []                                               # the Stage 7p bug
    rows = _profiled_rows(repeat=1)
    assert rows and rows[0].count == 2                                                  # 2 active steps recorded


def ev(key, cuda, self_us=0.0, total_us=None, count=2):
    return SimpleNamespace(key=key, device_type="DeviceType.CUDA" if cuda else "DeviceType.CPU", count=count,
                           self_device_time_total=self_us,
                           device_time_total=self_us if total_us is None else total_us)


def test_summarize_counts_only_kernels_and_excludes_annotations():
    ka = [
        ev("turing_fp16_s1688gemm_fp16_128x128", True, 6000),
        ev("fmha_cutlassF_f16_aligned_64x64_rf_sm75", True, 2000),
        ev("void at::native::vectorized_elementwise_kernel<mul>", True, 1500),
        ev("void at::native::reduce_kernel<sum>", True, 500),
        ev("ProfilerStep#1", True, 99999),                 # GPU-timeline annotation, not a kernel
        ev("attnres_mix", True, 88888),                    # our label on the GPU timeline, not a kernel
        ev("attnres_mix", False, 0, total_us=1200, count=128),
        ev("aten::mm", False, 0, total_us=6000, count=40),
        ev("aten::mul", False, 0, total_us=1500, count=300),
        ev("cudaLaunchKernel", False, 0, count=1000),
    ]
    k = P.summarize(ka, active=2)
    assert k["kernel_ms_per_step"] == pytest.approx(5.0)                       # (6000+2000+1500+500) us / 2 steps
    assert k["kernel_launches_per_step"] == 500
    assert k["kernel_categories_ms"] == {"gemm": 3.0, "attention": 1.0, "elementwise/other": 0.75,
                                         "reduction/softmax/norm": 0.25}
    assert [t["kernel"][:6] for t in k["top10_kernels"]] == ["turing", "fmha_c", "void a", "void a"]
    assert k["top10_operators"][0] == {"op": "aten::mm", "cuda_ms_per_step_inclusive": 3.0, "calls_per_step": 20}
    assert k["labels_forward"] == {"attnres_mix": {"cuda_ms_per_step": 0.6, "calls_per_step": 64}}


def test_summarize_refuses_an_empty_capture():
    with pytest.raises(RuntimeError, match="no CUDA kernels"):
        P.summarize([ev("ProfilerStep#1", True, 100), ev("aten::mm", False, 0, total_us=10)], active=2)


def test_category():
    assert P.category("fmha_cutlassF_f16_aligned_64x64_rf_sm75") == "attention"
    assert P.category("turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_tn") == "gemm"
    assert P.category("void multi_tensor_apply_kernel<FusedAdamMathFunctor>") == "optimizer"
    assert P.category("void at::native::vectorized_elementwise_kernel<4, sigmoid>") == "elementwise/other"
