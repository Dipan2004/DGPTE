# AttnRes / message mixing memory optimisation — equivalence evidence (2026-12-29)

Change: each completed block is RMS-normalised once and reused; mixing logits use a pre-multiplied query
(`(v * (γ⊙w)).sum(-1)`, elementwise, so fp32 under autocast) and a running weighted sum instead of a stacked copy.
Saved activations (CPU fp32, 1 x 1024): L6 2.525 → 1.743 GiB per sequence; L4 2.044 → 1.407; S0 unchanged 0.650.

`attnres_mix_old_vs_new.txt`: commit aff2c5c model (old) vs this commit (new), same fp32-initialised weights, AttnRes
queries, message queries and gates perturbed by 0.5·N(0,1).
- Columns 1-2: new vs old in float64 → logits identical, gradients ≤ 3.4e-15 relative (mathematically equivalent).
- Columns 3-4: fp32 gradient error of old and of new against the float64 reference → identical for every arm.
  Large values (L7 0.33) occur only in the perturbed, ill-conditioned state (grad norm ~1e4) and are a property of
  the original code's fp32 arithmetic, not of the change. At the real initialisation both are ~9e-7.
Regression tests: `tests/test_model.py::test_*mixing_equivalent_to_reference` and
`test_mix_function_matches_reference_and_stays_fp32_under_autocast`.
