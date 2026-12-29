# Parcae Research

## Purpose
Record Parcae's stability method and results, and define DGPT's Parcae-style arm (L1b).

## Research basis
[PARCAE] paper (HTML read through a summarising fetch; tables **not** re-checked against the PDF), [PARCAE-BLOG] (snippet).

## 1. Update rule [Finding]
With prelude P, recurrent block R and coda C:

```latex
e = \mathrm{LN}(P(s)), \qquad h_{t+1} = \bar{A}\, h_t + \bar{B}\, e + \bar{R}(h_t, e), \qquad p = C(h_T)
```

- A is continuous and diagonal, A = Diag(−exp(log_A)), so its eigenvalues are negative.
- Zero-order-hold discretisation: Ā = exp(ΔA), so every entry lies in (0, 1); B̄ = ΔB (Euler). Δ is learned (in R^d); B is unconstrained.
- LayerNorm on the prelude output ("prelude norm") prevents late-training loss spikes.
- Recurrence depth is sampled per sequence from a distribution with mean μ_rec; gradients flow through only ⌈μ_rec/2⌉ loops (truncated backprop). h₀ ~ N(0, σI) (σ not given in the retrieved text).

## 2. Instability findings [Finding]
- Divergent runs learn spectral radius ρ(Ā) ≥ 1; convergent runs keep it below 1.
- Unconstrained recurrent-depth models diverged at T = 4 and T = 8 in their tests.
- Baselines diverged at LR ≥ 4e-4 (and a residual-norm variant at ≥ 6e-4); Parcae converged across the tested range.

## 3. Results at matched parameters and data [Finding; values to re-check against PDF Table 5]
| Size | Transformer val PPL | Parcae (T=8) val PPL |
|---|---|---|
| 140M | 21.48 | 19.06 |
| 370M | 15.79 | 14.49 |
| 770M | 13.08 | 12.49 |
| 1.3B | 11.95 | 11.42 |

The 770M Parcae model matches the 1.3B Transformer on the Core benchmark. The paper frames gains as the fraction of the gap to the next larger Transformer closed (23-88% on Core). **These comparisons are parameter-matched; looping uses more FLOPs.**

## 4. What DGPT takes [Proposal]
| Parcae element | DGPT use |
|---|---|
| Prelude norm | All Loop arms except the bare L1 (RMSNorm instead of LayerNorm, consistent with the rest of the model) |
| Constrained diagonal injection | Arm L1b: h ← Ā⊙h + B̄⊙e + R(h), with R returning only the core stack's update (not its input), avoiding the double-counting found in OpenMythos |
| Parameters for L1b | log_A, log_Δ, B: 3 x 384 = 1,152 |
| Random depth, truncated backprop | Not used (fixed 3 passes, full backprop) |
| "Gap closed" metric | Used with R32 (untied 32-layer Standard) as the ceiling |

## 5. Expectation at 30M [Hypothesis]
Parcae's relative gain grows as size shrinks (11% lower PPL at 140M vs 4% at 1.3B). If that trend continues, a parameter-matched gain at 30M is plausible. Parcae gives no evidence on compute-matched comparisons.

## Open questions
- Re-check Table 5 values and Appendix P layer counts against the PDF before citing them in any publication.
- Whether stable injection is needed at only 3 passes (L1 vs L1b answers this).
