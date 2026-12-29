# DGPT research-gap and optimisation study

Date: 2026-12-29. Scope: the problems measured in the 20M-token T4 pilot (L6 3.5x slower per token than S0;
validation-set construction; training plan), checked first against the Phase 0 documentation, then against new
external research. No code, architecture, configuration, tokenizer or checkpoint was changed for this study.

Evidence labels: **[Doc]** stated in a Phase 0 document (file and section given) · **[Published]** stated in an
external primary source (URL given) · **[Measured]** our T4 measurement (commit `2f54142`,
`results/profiling/profile_report_T4_commit2f54142.md`) · **[Inferred]** reasoning from the above ·
**[Unavailable]** looked for, not found.

---

## Answer first

**Did Phase 0 already contain the solutions? Partly. It predicted the problem but not the fix.**

What Phase 0 had:
- It **predicted** the bottleneck type. `docs/02_research/ATTENTION_RESIDUALS_RESEARCH.md` §3 says: "Parameter
  and FLOP costs are negligible. The real cost is memory traffic and extra kernels; measure tokens/s in the smoke
  test." `docs/07_infrastructure/FLOPS_AND_THROUGHPUT_ESTIMATES.md` (Throughput) says that at d = 384 "kernel-launch
  overhead and memory bandwidth dominate".
- It documented, but never executed, several measures:
  - A `torch.compile` measurement (`T4_COMPATIBILITY.md`, smoke-test check 4).
  - The LR-sweep protocol (`TRAINING_HYPERPARAMETERS.md`).
  - A mixture-proportional 10M-token validation set (`TRAIN_VALIDATION_SPLIT.md`, `DATA_MIXTURE_STRATEGY.md`).
  - Window-level interleaving to exact 80/15/5 token shares (`DATA_MIXTURE_STRATEGY.md`, Sampling).
  - Seed and compute-matched decision rules (`STATISTICAL_RELIABILITY.md`, `PARAMETER_MATCHED_COMPARISON.md`).

What Phase 0 did not have:
- A **concrete technique** that removes the AttnRes and message overhead.
- The **actual Inkling 2 mechanism**. `INKLING2_TECHNICAL_AUDIT.md` (Open questions) says the gaps close only by
  reading NeMo's `inkling2` source code. That was never done.

New research supplies four things:
1. The AttnRes paper's **two-phase computation** (Algorithm 1): an exact reformulation that batches every query of
   a block against the fixed block sources, reading them once instead of once per sublayer.
2. **Training-side evidence on Inkling 2 itself.** OpenPipe ART PR #1273 identifies `attn_res_mix` and the message
   gates as top hotspots. Its fused kernels measure 6.13x (AttnRes) and 2.84x (message gate) per kernel, and 1.58x
   end-to-end on 4xH200.
3. NVIDIA's single-kernel residual mix (TensorRT-LLM PR #24224), as an inference-only template.
4. **NeMo's Inkling 2 source code.** It resolves Phase 0 gaps G-01 to G-04 and shows several places where our L6
   (a DGPT proposal) differs from Inkling.

---

## Part 1 — What the Phase 0 documents already say

| # | Topic | Document → section | What it recommends | Implemented? | Addresses measured bottleneck? | Testable without changing L6? |
|---|---|---|---|---|---|---|
| 1 | AttnRes cost | `docs/02_research/ATTENTION_RESIDUALS_RESEARCH.md` → §3 "Cost at DGPT scale" | Expects the real cost to be memory traffic and extra kernels, not FLOPs; measure tokens/s | Prediction only; no mitigation proposed | Correct diagnosis, no solution | — |
| 2 | AttnRes overhead claim | same → §2 "Unknowns" | README says "marginal"; secondary source ~4% train / ~2% inference, not verified | — | Our measured AttnRes cost is far higher (99.1 ms of a 440.7 ms forward) | — |
| 3 | AttnRes / message fp32 | `docs/06_training/MIXED_PRECISION_STRATEGY.md` → table "Kept in fp32"; `DGPT_ATTENTION_RESIDUALS.md` → Cost; `DGPT_CROSS_PASS_COMMUNICATION.md` §2 | Mixing in fp32; messages "3 sources, trivial cost" | Yes (fp32 mixing) | The "trivial cost" estimate was wrong: message read + gate = 91.6 ms forward [Measured] | Constraint any fix must keep |
| 4 | `torch.compile` | `docs/07_infrastructure/T4_COMPATIBILITY.md` → feature table + smoke-test check 4; `FLOPS_AND_THROUGHPUT_ESTIMATES.md` → "How to measure" | "Expected to work on sm_75; not verified"; measure tokens/s with and without compile | **No** (never measured) | Potentially (fuses elementwise chains) | Yes |
| 5 | `torch.compile` with the loop | `docs/02_research/NANOGPT_TECHNICAL_AUDIT.md` → recommendation 10 | A fixed 3-pass Python loop unrolls cleanly; save from the uncompiled module | No | Same as 4 | Yes |
| 6 | Activation checkpointing | `NANOGPT_TECHNICAL_AUDIT.md` rec. 11; `docs/07_infrastructure/GPU_MEMORY_ESTIMATES.md` → conclusions 3 | Fallback only, ~30% throughput cost; works with shared modules | Implemented (`grad_ckpt`), unused | No: memory, not speed (L6 fits at 11.2 GiB) | Yes |
| 7 | Small-matrix inefficiency | `FLOPS_AND_THROUGHPUT_ESTIMATES.md` → Throughput | 10-25% MFU assumed because d = 384 is launch/bandwidth bound | Assumption | Consistent: GEMM is 18% of S0 and 10% of L6 kernel time [Measured] | — |
| 8 | Inkling mechanism | `docs/02_research/INKLING2_TECHNICAL_AUDIT.md` → §3, Open questions; `research/source_notes/inkling2_nemo_message_notes.md` → Action | Read NeMo `inkling2` source to close G-01..G-04; add arms if it differs, never silently change L6 | **No** (done in this study, Part 2) | Indirectly (NeMo shows how a production implementation is written) | — |
| 9 | Truncated backprop through loops | `docs/02_research/PARCAE_RESEARCH.md`, `RECURRENT_TRANSFORMER_RESEARCH.md` | Parcae backprops through ⌈μ/2⌉ loops; Phase 0 rejected it at 3 passes | Rejected by design | Would cut backward cost but **changes training semantics** | No |
| 10 | Validation set | `docs/05_data_engineering/TRAIN_VALIDATION_SPLIT.md` → Splits, Rules 4-5; `DATA_MIXTURE_STRATEGY.md` → "Validation and test mixtures" | 10M val tokens at 80/15/5; fixed 2M frequent-eval subset; the same non-overlapping windows for every arm | **No**: our val split is 1.08M tokens, and eval windows were taken in file order (Cosmopedia-first) | Fixes the methodology error found in the analysis | Yes (eval-only) |
| 11 | Training mixture | `DATA_MIXTURE_STRATEGY.md` → Mixture (shares **of training tokens**), Sampling (window-level interleave hitting the shares in every 1,000 windows) | 80/15/5 in tokens, constant through training | **No**: `dgpt/data.py` fetches by bytes and globally shuffles, giving 79.8/13.1/7.1 in tokens [Measured, Stage 4] | Training-data correctness, not speed | Loader change: needs separate approval |
| 12 | LR sweep | `docs/06_training/TRAINING_HYPERPARAMETERS.md` → "LR sweep protocol" | 3 LRs x 100M per family, pick lowest val bpb, ties → lower LR | **No** (2e-3 used untested) | Training strategy | Yes (new runs) |
| 13 | Token stages | `docs/06_training/TOKEN_BUDGET_AND_TRAINING_STAGES.md` → Stages (D6) | Debug 20M, sweep 100M, pilot 300M, meaningful 1.2B x 2 seeds, equal-compute S0 2.24B | Debug only | Training strategy | Yes |
| 14 | Seeds / decision rules | `docs/08_evaluation/STATISTICAL_RELIABILITY.md` → Seeds; `PARAMETER_MATCHED_COMPARISON.md` → Decision rules | 1 seed for pilots, 2 for finalists, 3rd if inconclusive; win needs Δ > 2σ + a | Not yet applicable | Training strategy | Yes |
| 15 | Fused kernels / Triton / weighted-sum fusion | (searched all 103 docs) | **Nothing**: no document proposes a fused RMSNorm, fused mixing kernel, batched-query AttnRes or custom Triton kernel | — | **Gap** | — |

---

## Part 2 — Inkling 2 Mini: what is actually published

Identity [Published]: *Inkling 2 Mini*, Thinking Machines Lab (announced 2026-11-20).
- Announcement: https://thinkingmachines.ai/news/inkling-2-mini/
- Weights and config: https://huggingface.co/thinkingmachines/Inkling-2-Mini (no modeling code shipped).
- The only full implementation found is NVIDIA's NeMo AutoModel `inkling2`, PR #4861
  (https://github.com/NVIDIA-NeMo/Automodel/pull/4861; source read at head commit `bdf1fff`:
  `nemo_automodel/components/models/inkling2/model.py` and `layers.py`).
- NeMo is a third-party implementation that the PR reports matches the released checkpoint. It is not Thinking
  Machines' own code.

### A. Architecture
| Item | Inkling 2 Mini | Source / status | Our L6 |
|---|---|---|---|
| Layers, loop | 24 layers; layers 6-17 run 3 times; 48 layer visits | Published (model card, NeMo docs mdx) | 4 + 8x3 + 4 = 32 visits |
| Restart rule | "A later loop pass restarts from the state that entered the core and reads the previous pass only through its messages." | Published (NeMo `_run_layers` docstring) | Same principle; L6 adds a Parcae prelude RMSNorm and pass embedding (DGPT proposals) |
| AttnRes | Block AttnRes; at block boundaries `blocks += partial`; keys always RMS-normalised; scores scaled by 1/sqrt(hidden); values normalised (`attn_res_normalize_values` required for loops); fp32; separate attn and MLP queries; **final `output_query` mix** before the head | Published (NeMo code; TRT-LLM PR #24224 kernel docstring) | Same block idea. **Differences:** no 1/sqrt(d) scale (follows the AttnRes paper, Eq. 2); stack output = residual stream, no output query (engineering default) |
| AttnRes across passes | Blocks do not carry across passes through the state; the previous pass enters only through the bank | Published (NeMo code) | Same: core sees only the current pass's blocks; the coda sees all passes (DGPT choice) |
| Bank | Previous pass's completed blocks (after the prelude entries) plus its final partial | Published (NeMo code) | Pass input + every 4 core layers (3 sources) |
| Message queries | 4 per core layer: attention Q, K, V and MoE input; fp32; **zero-initialised** | Published (NeMo code) | L6: 2 sites (attention input, FFN input); L9: 4 sites (Q, K, V, FFN) |
| Message read | `residual_mix`: softmax over bank sources of (q · rms(b))/sqrt(hidden), values normalised | Published (NeMo code) | Same form **without** the 1/sqrt(d) scale |
| Gate | `MessageController`: u = W_down[rms(dest); rms(msg)] (rank 64); gain = tanh(W_g u), forget = tanh(W_f u); out = (1 − forget)·dest + gain·msg; no biases; all three matrices N(0, 0.02) | Published (NeMo code; released init values not stated) | **Different:** L6 uses f = 2σ(·), g linear, biases, W_f = W_g = 0 → exactly closed at step 0 |
| Gate placement | After the query mix, before the attention RMSNorm | Published (NeMo code) | L6 gates the normed sublayer input (after RMSNorm) |
| Attention | 24 Q / 8 KV heads, head dim 128, 20 of 24 layers sliding-window 1,024, sigmoid output gate, relative-position bias, no RoPE field | Published (config; Phase 0 audit) | GQA 6/2, RoPE, full causal |
| Parameters | 26.4B total, 3.4B active with one pass, ~5.4B weight activations with 3 passes; MoE 128 routed experts, top-8 | Published (model card) | 30.7M dense |

Phase 0 open items G-01 to G-04 (read-out formula, query count, gate activations and init, injection point) are
answered by the NeMo source as above. Per `INKLING2_TECHNICAL_AUDIT.md`, differences become **new arms**; L6 is not
silently changed.

### B. Training methodology
| Item | Status |
|---|---|
| Expert pruning | Published: started with 384 experts per layer, pruned to 128 (the most used) at mid-training, then healed by a 1T-token distillation from a larger internal Inkling (announcement and secondary coverage) |
| RL | Published: 2.2T tokens over 2,000 steps |
| SFT | Published (secondary): data mix similar to Inkling 2 Small, then on-policy distillation |
| Base pretraining tokens, data mixture, tokenizer training, batch size, sequence length, optimiser, LR schedule, warmup, weight decay, precision, hardware, compute | **Unavailable** in the sources read (vocab 201,024 and 1M context are in the config) |
| Looped vs unlooped | Published: the unlooped baseline cost 7.5% less training compute and needed 140% more inference compute to match the looped model's loss on 512k-token agentic traces. Developer-reported, not independent |

### C. Efficiency
- NeMo (training) [Published]:
  - Activation checkpointing of whole decoder layers.
  - Mixing and gates in fp32, with only the down projection cast.
  - Message query tables read once per forward.
  - No fused AttnRes or message kernel in the PR. Compile is mentioned only for FlexAttention. `reuse_attention_on_recompute` is undocumented.
- TensorRT-LLM PR #24224 (inference, GB300) [Published], https://github.com/NVIDIA/TensorRT-LLM/pull/24224:
  - Replaces "two einsums, a softmax, a mix and a norm for each query" with one Triton kernel, one program per token.
  - Each token's sources are read from memory once; fp32 accumulation; up to 4 queries per call.
  - Prefill +42.2%; decode −0.5% to −16.9% step time.
  - Forward only, no backward.
- OpenPipe ART issue #1271 / PR #1273 (LoRA training of Inkling 2 Mini, 4xH200) [Published],
  https://github.com/OpenPipe/ART/issues/1271, https://github.com/OpenPipe/ART/pull/1273:
  - Diagnosis: "kernel-launch & redundant-recompute bound".
  - Hotspots: `attn_res_mix` (`torch.stack(sources).float()` copies of up to 9 blocks, 121 calls per forward) and
    `message_gate` (288 tiny fp32 GEMMs, 192 RMSNorms, 96 `torch.cat` per forward).
  - Fixes: a fused Triton `attn_res_mix` with forward and backward kernels, "zero-stack", reading blocks directly;
    and a batched 3-stream message gate with fused pair-RMSNorm.
  - Measured per kernel (fwd + bwd): `attn_res_mix` 6.13x, batched message gate 2.84x.
  - Fused ops alone: 7.29 s → 4.92 s per step; all levers combined 1.58x.
  - Numerical parity was **not exact**: combined rel-L2 gradient error 9.65e-3, above the issue's own 1e-3 target.
  - Hardware is H200/B300 with bf16. T4 behaviour is not reported.

### D. Evaluation
Published (developer): the middle loop beat looping the last 12 layers on 27/28 evaluations (Phase 0 audit §4). A
variable-loop model improved from 1 to 3 passes, then flattened. Independent benchmarks, equal-parameter and
equal-compute comparisons against a conventional Transformer of the same size: **Unavailable**.

---

## Part 3 — The measured L6 bottleneck and candidate solutions

Measured [Measured, `2f54142`], per token, L6 (mb 8) vs S0 (mb 16):

| Category | Ratio |
|---|---|
| GEMM | 2.01x |
| Attention | 1.97x |
| Elementwise | 4.95x |
| Reduction / softmax / norm | 4.00x |
| Copy / cast | 2.53x |
| Launches | 4.54x vs S0 at mb 8 |

- GPU busy ≈ 100%; average L6 kernel ≈ 91 µs, so the GPU is not launch-idle.
- Forward labels: `attnres_mix` 99.1 ms (64 calls), `msg_gate` 54.8 ms (32), `msg_read` 36.8 ms (32) = 43% of forward.
- Micro-batch effect: S0 mb 8 vs mb 16 = 1.04x.
- [Inferred] The dominant kernels each take about the time of one read+write of a 12.6 MB fp32 B×T×d tensor at the
  T4's ~320 GB/s: **bandwidth-bound**.
- Same diagnosis on Inkling 2 at H200 scale (ART #1271 above).
- S0 is also bandwidth-bound: GEMM is only 18% of its kernel time. Elementwise fusion would speed up both models.

Why our code reads so much [Inferred from `dgpt/model.py`]:
- AttnRes: each of the 8 sublayers in a block calls `_mix` independently over the **same** fixed completed sources,
  plus its own partial: a logit pass and a weighted-sum pass per source per sublayer.
- Messages: all 16 reads of a pass (8 layers x 2 sites) read the **same** 3-source bank separately.
- Gates: `torch.cat`, rms, a rank-16 GEMM pair, sigmoid and blend, each a separate kernel.

### Candidate optimisations (none implemented)

| ID | Optimisation | Architecture preserved? | Source of the idea | Numerical-equivalence risk | Memory | T4 compatibility | Expected benefit |
|---|---|---|---|---|---|---|---|
| O1 | **Batched message read:** compute all 16 read logits and outputs of a pass in one fp32 einsum over the bank, computed once per pass (the bank and queries are fixed during a pass) | Yes: identical formula | AttnRes paper Algorithm 1 Phase 1 applied to the bank [Published idea]; NeMo forms 4 queries per layer as one stacked call [Published] | Low: fp32; only summation order changes (fp32 rounding). Must run with autocast disabled, or einsum would run in fp16 (the trap found earlier) | ≈ neutral (outputs are already kept per read) | Plain PyTorch | Part of `msg_read` 36.8 ms forward + backward [Estimate: 16 bank passes → 1] |
| O2 | **Message gate without `cat`:** u = W1·rms(h) + W2·m with W_down = [W1 W2] (same parameters, same state_dict), then fuse the elementwise blend | Yes: identical math | ART batched gate [Published]; algebra | Low (W1·a + W2·b = W[a;b] exactly in real arithmetic) | Removes a 2d-wide concatenated copy | Plain PyTorch | Part of `msg_gate` 54.8 ms; the ART fused gate gave 2.84x per kernel on H200 (not T4) |
| O3 | **Two-phase AttnRes:** per block, Phase 1 batches the 8 sublayer queries (w⊙γ) against the fixed normalised sources and keeps max and log-sum-exp; Phase 2 merges each sublayer's rms(partial) term by online softmax | Yes: an exact reformulation of the same softmax | AttnRes paper §4, Algorithm 1 [Published, primary] | Medium: online-softmax merge is exact in real arithmetic, but rounding differs; needs the float64 equivalence suite | Phase 1 outputs (8 per block) replace 8 per-sublayer mix outputs: ≈ neutral [Inferred] | Plain PyTorch (batched einsum, fp32) | Main part of `attnres_mix` 99.1 ms + backward; paper: reads per block S → 1 |
| O4 | **`torch.compile`** of `rms`, `_mix`, controllers, RMSNorm/RoPE/SwiGLU elementwise chains (both models) | Yes | Documented (`T4_COMPATIBILITY.md` check 4) [Doc]; ART used hand Triton [Published] | Low-medium: fusion reorders fp32 ops; tolerance-level only | Usually lower (fewer intermediates) | **Unverified on our T4 stack**: support for sm_75 in current PyTorch/Triton builds is not confirmed; must test `torch.cuda.get_arch_list()` and a compile smoke test | Unknown until measured; can also speed S0 |
| O5 | Hand-written Triton kernels (fused AttnRes fwd + bwd, fused gate) as in ART #1273 | Yes | Published (ART) | High: hand-written backward; ART itself missed its gradient-parity target | Lower | Depends on Triton sm_75 support (same unknown as O4) | Highest ceiling (6.13x / 2.84x per kernel on H200); most work |
| O6 | Fewer dtype casts around mixing (`aten::to` 2,959 calls/step) | Yes, if mixing stays fp32 | Measured | Low | Small | Yes | Small; cast/copy is 12% of L6 kernel time |
| — | Activation checkpointing | Yes | Doc | None | Lower | Yes | **Slower** (~30% cost); only if memory is needed |
| — | Truncated backprop over passes (Parcae) | **No**: changes gradients | Published (Parcae) | — | — | — | Excluded: changes training semantics |
| — | Mixing in fp16/bf16 | **No**: violates the fp32 decision; T4 has no bf16 | — | — | — | — | Excluded |

Ordering rationale:
- O1 and O2 are exact algebra in plain PyTorch, so they are lowest risk. They target the 91.6 ms message share, and
  the user asked for messages first.
- O3 is the largest single target. It is exact in real arithmetic, but needs the strongest tests.
- O4 is a one-line experiment with uncertain T4 support. Measure it in parallel; adopt it only if it compiles and
  speeds up both models.
- O5 only if O1-O4 leave a large gap.

Combined benefit, **not a guarantee** [Estimate]:
- The labelled ops are 190.7 ms of 440.7 ms forward. If their backward scales like the rest of the step (backward
  ≈ 2.15x forward), they account for ≈ 41% of the L6 step.
- Removing half of that would make L6 about 1.25x faster; removing three quarters, about 1.45x (≈ 7.5-8.7k tok/s vs
  5,986).
- Fusion that also speeds up S0 (O4) changes S0's speed too, so wall-clock comparisons must always use the same
  implementation level for both models.

---

## Part 4 — Training strategy: evidence

| Question | Documented position | Evidence and status |
|---|---|---|
| Token budget | D6 stages: 20M debug, 3 x 100M LR sweep, 300M pilot, 1.2B x 2 seeds, S0 equal-compute 2.24B (`TOKEN_BUDGET_AND_TRAINING_STAGES.md`) | 1.2B = 40 tokens/parameter, above Chinchilla's ~20 [Doc, SCALING_LAWS_RESEARCH]. The 20M pilot is 0.66 tokens/parameter and **152 optimiser steps**: far too early for any architecture conclusion [Inferred]. No new evidence argues for changing D6 |
| LR | Sweep 1e-3, 2e-3, 4e-3 per family at 100M (`TRAINING_HYPERPARAMETERS.md`) | Not run; 2e-3 untested. Parcae reports looped-model LR sensitivity, with divergence at higher LRs [Doc, PARCAE_RESEARCH]. A recent looped-LM study selects LR on a multi-seed grid with confirmation seeds (arXiv 2610.38422; abstract-level read only) [Published, partially read]. Supports running the documented sweep **before** the 300M pilot |
| Warmup | 200 steps (D-recipe) | The pilot used 15 (scaled, documented deviation). At 100M tokens = 763 steps, 200-step warmup is feasible as documented |
| Compute-matched evaluation | Experiment B: S0 at 2.24B vs Loop at 1.2B (`PARAMETER_MATCHED_COMPARISON.md`) | Unchanged. Wall-clock is not the compute measure; implementation speed-ups must not bias it |
| Seeds | 1 for pilots, 2 for finalists, 3rd if inconclusive (`STATISTICAL_RELIABILITY.md`) | Unchanged |
| Validation set | 10M tokens at 80/15/5, fixed windows, 2M frequent subset (`TRAIN_VALIDATION_SPLIT.md`) | **Not met**: 1.08M val tokens; eval windows were Cosmopedia-first. Priority 2 (approved) builds a stratified set from the existing val shards. Reaching 10M val tokens needs more data (a pipeline change, separate approval) |
| 80/15/5 mixture | Token shares, window-level interleave (`DATA_MIXTURE_STRATEGY.md`) | Rationale in Phase 0 (SmolLM2-style quality-first mix; FineMath decontaminated). No new evidence against it. **Implementation gap:** realised training mix is 79.8/13.1/7.1 (fetch by bytes, global shuffle). Fixing it needs loader/fetch changes and separate approval |

Leads not read in full (titles from search results; verify before citing): "Closing the loop: Practical training
recipes for looped language models" (arXiv 2610.00673); "Smelt: scaling laws for compute-matched MoE looped
transformers" (arXiv 2609.01343); "How much is one recurrence worth? Iso-depth scaling laws for looped language
models" (arXiv 2604.21106).

---

## Part 5 — Roadmap

| Problem | Existing DGPT documentation solution | External research solution | Recommended approach |
|---|---|---|---|
| L6 AttnRes mixing is bandwidth-bound (99.1 ms forward) | Predicted (ATTNRES_RESEARCH §3); no fix | AttnRes Algorithm 1 two-phase batching [Published]; ART fused `attn_res_mix` 6.13x [Published] | O3 in PyTorch, behind a flag, with float64 + fp32 equivalence tests; T4 measurement |
| Message reads (36.8 ms) | "Trivial cost" assumed (wrong) | Batched queries over a fixed bank (same Phase-1 idea); NeMo stacks queries per layer | O1, first |
| Message gates (54.8 ms) | None | ART batched gate + fused RMSNorm 2.84x | O2, then O4 for the elementwise blend |
| Elementwise fusion in both models | `torch.compile` measurement planned, never run (T4_COMPATIBILITY check 4) | Inductor/Triton; T4 support unconfirmed | O4 experiment: does it compile on our T4 stack, is it faster for S0 and L6, does it pass equivalence tests |
| Profiler blind spot | — | — | Fixed (P1, `2f54142`) |
| Eval set not the mixture | 10M stratified val (TRAIN_VALIDATION_SPLIT) | — | Priority 2 (approved): stratified windows from existing val shards; re-evaluate both checkpoints |
| Training mix 80/13/7 instead of 80/15/5 | Window-level interleave (DATA_MIXTURE_STRATEGY) | — | Needs approval: token-based fetch quotas + interleaving loader |
| L6 vs Inkling mechanism differences | "Add arms, don't change L6" (INKLING2 audit) | NeMo source: tanh gates, (1−f)·dest + g·msg, 4 sites, 1/sqrt(d) scale, output query | Record as candidate arms after the speed work; no change to L6 now |
| Untuned LR, few steps | Sweep protocol (TRAINING_HYPERPARAMETERS) | Looped models LR-sensitive (Parcae; 2610.38422) | Run the documented sweep at 100M after the speed-ups |

### Ranking (higher is better: impact, evidence, ease, equivalence safety, T4 compatibility)
| Rank | Item | Impact | Evidence | Ease | Equivalence risk | T4 |
|---|---|---|---|---|---|---|
| 1 | O1 batched message read | Medium | Strong (exact algebra; published pattern) | Easy | Low | Yes |
| 2 | O2 gate without cat | Low-medium | Strong (algebra) | Easy | Low | Yes |
| 3 | O3 two-phase AttnRes | High | Strong (primary paper algorithm) | Medium | Medium | Yes |
| 4 | O4 `torch.compile` | Unknown-high | Weak on T4 (unverified) | Easy to try | Low-medium | Unknown |
| 5 | O6 fewer casts | Low | Measured counts | Easy | Low | Yes |
| 6 | O5 custom Triton fwd + bwd | Highest ceiling | Published (H200), parity issues | Hard | High | Unknown |

Groups:
- **Already documented, needs execution:** `torch.compile` measurement; stratified validation set; window-level
  mixture interleaving; LR sweep; seeds; compute-matched rules.
- **Needed new research (done here):** two-phase AttnRes; batched message reads and gates; the real Inkling
  mechanism (NeMo code).
- **Needs experiments:** O1-O4 speed and equivalence on T4; Triton on sm_75; L6-vs-Inkling-style gate arms; LR sweep.
- **Avoid for now:** truncated backprop; fewer passes or no messages or no AttnRes; fp16/bf16 mixing; switching L6
  to Inkling's gate form; S0 architecture changes.

## Unresolved questions
1. Does `torch.compile` / Triton work for our model on the Colab T4 stack (torch 2.14.1+cu130)?
2. How much of L6's **backward** time belongs to the labelled ops? The profiler attributes labels to forward only;
   a backward-range trace would answer it.
3. The AttnRes paper's own stack-output rule and per-layer query split: only §3-§4 were read.
4. Inkling's released `initializer_range`, `n_layers_per_attnres_block` and bank-index rationale: not in the sources read.
5. Inkling 2 base-pretraining recipe: unavailable.

## Sources
- Kimi Team, *Attention Residuals*, arXiv:2603.15031, §3, §4.1, §4.2, Algorithm 1, §5 (zero-init statement) —
  https://arxiv.org/abs/2603.15031 (PDF text extracted locally)
- NVIDIA NeMo AutoModel PR #4861 (Inkling 2 Mini training) and `inkling2/model.py`, `layers.py` at `bdf1fff` —
  https://github.com/NVIDIA-NeMo/Automodel/pull/4861
- NeMo Inkling 2 Mini model coverage doc —
  https://github.com/NVIDIA-NeMo/Automodel/blob/main/docs/model-coverage/vlm/thinkingmachines/inkling-2-mini.mdx
- NVIDIA TensorRT-LLM PR #24224, "Inkling 2: the residual mix in one Triton kernel" —
  https://github.com/NVIDIA/TensorRT-LLM/pull/24224
- OpenPipe ART issue #1271 and PR #1273 (Inkling 2 trainer MFU sprint) — https://github.com/OpenPipe/ART/issues/1271,
  https://github.com/OpenPipe/ART/pull/1273
- Thinking Machines, *Introducing Inkling 2 Mini* — https://thinkingmachines.ai/news/inkling-2-mini/
- Secondary coverage used only for training-stage figures: https://www.marktechpost.com/2026/11/21/thinking-machines-inkling-2-mini-looped-transformer/,
  https://venturebeat.com/technology/thinking-machines-wows-with-inkling-2-mini-looped-transformer-model-that-runs-locally-on-laptops
- *Deeper Backpropagation or More Updates? Training Looped Language Models Across Budgets* — https://arxiv.org/pdf/2610.38422 (search-level read)
- PyTorch forum / PR threads on sm_75 support (inconclusive): https://discuss.pytorch.org/t/pytorch-install-doesnt-support-cuda-12-6-sm-75/216986,
  https://github.com/pytorch/pytorch/pull/146265
- Phase 0 documents as cited per row (paths relative to the repository root).
