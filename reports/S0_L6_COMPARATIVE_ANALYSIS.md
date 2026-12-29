# DGPT S0 vs L6 — comparative analysis of the 20M-token T4 pilot

Date: 2026-12-29. Sources: `DGPT1.ipynb` saved outputs of Stage 7 (training, commit `0987f42`), Stage 7p (profiling) and
Stage 8 (evaluation, commit `00d350e`); Stage 3/4 data statistics. Hardware: one Tesla T4 (sm 7.5, 14.56 GiB),
torch 2.14.1+cu130. Nothing was retrained or re-run for this report; no code or checkpoint was changed.

Labels: **[Measured]** read from an executed output · **[Derived]** arithmetic on measured values · **[Estimate]**
derived with a stated assumption · **[Hypothesis]** not yet measured · **[Error]** an instrumentation or methodology
defect found while writing this report.

---

## 0. Two defects found first (they change how the numbers must be read)

### 0.1 Profiler kernel statistics are empty — instrumentation error, not a measurement [Error]
Stage 7p printed `Kernel time 0.0 ms/step; kernel launches 0/step; GPU busy 0.0%`, empty kernel-category and top-10
tables, no AttnRes/message label table, and `kernel launches per token: 0.00x`.

Cause (verified from the log): `torch.profiler.schedule(wait=0, warmup=1, active=2)` repeats cycles by default
(`repeat=0`). The loop called `prof.step()` three times, which completed one cycle; the profiler then cleared it and
began a second, empty cycle. The log shows **two** `profiler_start/stop` pairs per arm and the PyTorch warning
"Profiler clears events at the end of each cycle. Only events from the current cycle will be reported."
`key_averages()` therefore read the empty second cycle. Every value derived from it (kernel time, launches,
GPU-busy fraction, categories, top-10, label times, the 0.00x ratio) is **invalid**.

The CUDA-event timings (forward regions, backward, optimizer, wall) are recorded independently of the profiler and
**are valid** measurements.

Fix (not applied — needs approval): `schedule(..., repeat=1)` or `profile(..., acc_events=True)`.

Consequences: the requested items 3 (AttnRes time and call counts from the profiler), 4 (message read/gate time from
the profiler), 6 (top-10 operators), 7 (GEMM/attention/elementwise split), 8 (kernel vs wall time) and 9 (launches per
token) **were not measured**. Section 1 gives what the valid region timings do establish about 3 and 4. Call counts
are known from the code and are asserted by `tests/test_model.py`: per L6 forward, 64 AttnRes mixes, 32 message reads,
32 message gate applications.

### 0.2 The evaluation "overall" set is not the data mixture; training-time val curves were Cosmopedia only [Error]
`WindowLoader(split="val", shuffle=False)` orders val shards by file name: cosmopedia (138 windows), finemath (69),
fineweb_edu (842).
- Stage 8 "all" = the first 256 windows ≈ 138 Cosmopedia + 69 FineMath + 49 FineWeb-Edu (54/27/19%), not the
  80/13/7 mixture.
- Stage 7 training-time evals used the first 64 windows = **Cosmopedia only**. Proof: S0's training "final val loss
  6.4793 / bpb 1.9649" equals its Stage 8 Cosmopedia result exactly; same for L6 (5.1816 / 1.5713).
- Per-source Stage 8 results use the first 64 windows of each source's shard (`windows // 4`).

S0 and L6 were evaluated on **identical** windows with identical code, tokenizer, shards and checkpoint step, so the
S0-vs-L6 comparison is valid. What is invalid is calling "all" or the training curve a mixture validation loss.
`PROGRESS.md` has been corrected accordingly. Fix (not applied — needs approval): a fixed, mixture-stratified
evaluation window set (TRAIN_VALIDATION_SPLIT.md rule 5).

---

## Part 1 — Stage 7p performance profiling

Setup [Measured]: one micro-step on real val windows, ctx 1,024, fp16 autocast + GradScaler + fused AdamW, 3 warmup
steps, CUDA events with synchronisation, median of 5. S0 micro-batch 16 (16,384 tokens), L6 micro-batch 8 (8,192
tokens): the micro-batches measured in Stages 5/6 and used in training.

### 1.1 Phase timing [Measured]

| | S0 (mb 16) | L6 (mb 8) |
|---|---|---|
| forward | 246.33 ms (30.2%) | 444.01 ms (31.6%) |
| backward | 561.79 ms (69.0%) | 954.24 ms (67.9%) |
| optimizer (unscale, clip, fused AdamW, update, zero_grad) | 6.42 ms (0.8%) | 6.47 ms (0.5%) |
| GPU step (events) | 814.54 ms | 1404.73 ms |
| wall step (synchronised) | 814.63 ms | 1404.90 ms |
| peak CUDA memory | 7.11 GiB | 11.04 GiB |

[Derived] Time per token: S0 49.7 µs, L6 171.5 µs → **3.45x**. Forward 3.61x per token, backward 3.40x.
Backward/forward ratio: S0 2.28, L6 2.15. The profile agrees with training throughput within 3%: S0 47.7 µs/token
(20,971 tok/s), L6 167.1 µs/token (5,986 tok/s).

### 1.2 Forward time per region [Measured, CUDA events]

| region | S0 ms (share of fwd) | L6 ms (share of fwd) | CUDA memory held after (GiB) S0 / L6 |
|---|---|---|---|
| embed | 0.46 (0.2%) | 0.74 (0.2%) | 0.023 / 0.023 |
| 16 layers | 184.88 (75.0%) | — | 6.147 / — |
| prelude (4 layers) | — | 32.46 (7.3%) | — / 1.010 |
| core pass 0 (8 layers, no messages) | — | 77.39 (17.4%) | — / 3.031 |
| core pass 1 (8 layers, messages) | — | 123.18 (27.7%) | — / 6.126 |
| core pass 2 (8 layers, messages) | — | 122.88 (27.7%) | — / 9.200 |
| coda (4 layers) | — | 56.96 (12.8%) | — / 10.174 |
| final norm + chunked head + loss | 60.71 (24.6%) | 29.83 (6.7%) | 6.205 / 10.150 |

### 1.3 Cost per layer application, normalised to 8 sequences [Derived]
S0 layer = 184.88 / 16 / 2 = **5.78 ms** per layer application per 8 sequences.

| L6 segment | ms per layer app | vs S0 layer | AttnRes sources | messages | excess over S0-layer cost |
|---|---|---|---|---|---|
| prelude | 8.12 | 1.40x | ≤ 2 | no | 9.4 ms |
| core pass 0 | 9.67 | 1.67x | ≤ 4 | no | 31.2 ms |
| core pass 1 | 15.40 | 2.67x | ≤ 4 | 2 reads + 2 gates / layer | 77.0 ms |
| core pass 2 | 15.36 | 2.66x | ≤ 4 | 2 reads + 2 gates / layer | 76.7 ms |
| coda | 14.24 | 2.46x | ≤ 9 | no | 33.9 ms |

- The head + loss costs the same per token in both (S0 30.36 ms per 8 sequences, L6 29.83 ms) [Derived], so the
  per-token comparison of the shared head is consistent.
- If every L6 layer application cost what an S0 layer costs, L6's forward would be 215 ms; it is 444 ms. The
  228.6 ms excess is the overhead of L6's extra mechanisms plus any micro-batch-8 effect [Derived].

### 1.4 What the valid measurements establish about AttnRes and messages

- **Cross-pass messages [Derived from Measured].** Passes 1 and 2 run the same layers, with the same AttnRes sources,
  as pass 0. The only difference is the 2 message reads and 2 gates per layer (plus one pass-embedding add). Messages
  therefore cost **(123.18 + 122.88) − 2 × 77.39 = 91.3 ms of forward per micro-step**: +59% per pass, **20.6% of L6's
  forward**. Activation memory per pass grows by 3.10 GiB with messages vs 2.02 GiB without (+53%).
- **Attention Residuals [Derived, partly confounded].** The cost per layer application rises with the number of
  AttnRes sources: 1.40x (≤ 2 sources, prelude), 1.67x (≤ 4, pass 0), 2.46x (≤ 9, coda). This monotone growth is
  consistent with AttnRes mixing scaling with the source count. It cannot yet be separated from the micro-batch
  confound (L6 runs at mb 8, S0 at mb 16) without the profiler's labelled kernel time.
- **Writes (bank formation)** are reused normalised block states (memory fix, commit `0987f42`); they are not timed
  separately.

### 1.5 Memory [Measured]
L6 activations held: prelude 0.25 GiB per layer, pass 0 0.25, passes 1-2 0.39 (messages), coda 0.24. S0: 0.19 GiB per
layer per 8 sequences. Peak: S0 7.11 GiB (profile) / 7.22 (training); L6 11.04 / 11.17. Phase 0 estimates were 6.45 and
9.55 GiB.

### 1.6 Why L6 is 3.45x slower per token while its estimated FLOPs are 1.86x

Measured facts:
1. 32 vs 16 layer applications, and the same head, would give about 1.75x forward if each L6 layer application cost an
   S0 layer (215 vs 123 ms per 8 sequences). The measured forward ratio is 3.61x.
2. Messages add 91 ms (20.6% of forward). Layers with AttnRes cost 1.40-2.46x an S0 layer, rising with source count.
3. Backward scales with forward (ratio 2.15-2.28), so the forward overheads carry into backward. The optimizer is
   negligible (0.5%).
4. Training-time nvidia-smi utilisation was 95-97% for both. A kernel was resident almost all the time; this does not
   say how efficient those kernels are.

Hypotheses (not measured, because the profiler data was lost):
- H1 (main): the Phase 0 calculator counts AttnRes and message mixing as 0.0026 GFLOP/token (2% of forward FLOPs).
  But these are **fp32, memory-bandwidth-bound elementwise and reduction operations** on B×T×384 tensors, executed
  source by source as many small unfused kernels: rms, multiply, sum, stack, softmax, a weighted multiply-add per
  source, concatenation and sigmoid in the gates. FLOPs do not predict their cost; bytes moved do. Rough bound: one
  coda sublayer with 9 sources reads about 9 × 8 × 1024 × 384 × 4 B ≈ 113 MB for the logits and again for the weighted
  sum, ≈ 0.7 ms at the T4's 320 GB/s. The measured excess is ~4 ms per coda sublayer, which suggests several full
  read/write passes per source (unfused) rather than one [Estimate].
- H2: micro-batch 8 (L6) vs 16 (S0) lowers GEMM efficiency somewhat. The identical per-token head cost argues the
  effect is small for large GEMMs; it has not been measured for the layer GEMMs.
- H3: CPU launch overhead. Not excluded: nvidia-smi utilisation counts a GPU as busy while any kernel runs, and
  thousands of tiny kernels can still be launch-latency-bound. The fixed profiler (kernel time vs wall, launches per
  token) is needed to decide.

---

## Part 2 — Stage 8 evaluation

Both runs [Measured]: checkpoint `step_000152`, 19,922,944 training tokens, same val shards, tokenizer `5d12018e`,
evaluation code at `00d350e`, the same 256 + 3 × 64 windows, checkpoint reload verified (identical logits after a
second reload). The L6 evaluation was run with exactly the requested settings, so it was reused, not repeated.

### 2.1 Loss and bits per byte

| set (windows) | S0 loss | L6 loss | Δ (L6 − S0) | S0 bpb | L6 bpb | L6/S0 bpb |
|---|---|---|---|---|---|---|
| Cosmopedia (64) | 6.4793 | 5.1816 | −1.298 | 1.9649 | 1.5713 | 0.800 |
| FineMath (64) | 6.0902 | 5.0998 | −0.990 | 3.0946 | 2.5914 | 0.837 |
| FineWeb-Edu (64) | 6.1167 | 5.1054 | −1.011 | 2.1798 | 1.8194 | 0.835 |
| "all" (256; skewed 54/27/19%, see 0.2) | 6.3015 | 5.1481 | −1.153 | 2.2130 | 1.8080 | 0.817 |
| mixture-weighted (val token shares 80.2/13.2/6.6%) [Estimate] | 6.163 | 5.115 | −1.048 | 2.157 | 1.790 | 0.830 |

FineMath bpb is higher for both because math text has 2.89 bytes/token vs 4.12-4.74 for prose; per-token losses are
similar across sources.

### 2.2 L6 loss vs number of passes (first 64 val windows = Cosmopedia) [Measured]
1 pass 5.4497 · 2 passes 5.2047 · **3 passes (trained) 5.1816** · 4 passes 5.1874.
Pass 2 contributes −0.245 nats; pass 3 only −0.023 nats, while costing 123 ms (27.7%) of forward; an untrained 4th
pass slightly hurts (+0.006). With 1 pass the coda sees an input distribution it was never trained on, so this curve
measures dependence on the passes, not what a 1-pass model would achieve.

### 2.3 Generation samples (4 prompts, temperature 0.8, top-k 50, seed 0, 80 tokens) [Measured, judgement is qualitative]
- **S0**: word salad ("is in the is to be a two and theyed of and and and"). Frequent function-word repetition
  ("and and and", "the the the"). Two of four samples collapse into digit strings. No grammatical sentences.
- **L6**: locally grammatical fragments and sentence-like structure ("In conclusion, we will get…", "The book is a
  simple question about…"), Markdown list formatting, first-person narrative after the story prompt. Less word-level
  repetition. Still incoherent beyond a clause; numbers are meaningless; no factual content.
- Neither model is factually consistent. Four samples are anecdotal: they agree in direction with the loss gap but are
  not an evaluation.

### 2.4 Methodology differences between the two evaluations
None found: same windows, code version, tokenizer, shards, checkpoint step (the last, after the WSD cooldown), sampling
settings and seed. Both evaluated the final checkpoint, not a best-val checkpoint. The skew of "all" (0.2) affects both
equally.

---

## Part 3 — Consolidated comparison

| Category | S0 | L6 | Status |
|---|---|---|---|
| Parameters (unique) | 30,292,352 | 30,736,256 (+1.47%) | Measured = calculator |
| Layer applications per token | 16 | 32 | Spec |
| Training FLOPs / token (calculator) | 0.219 GFLOP | 0.409 GFLOP (1.86x) | Estimate |
| Training tokens | 19,922,944 (152 steps × 131,072) | 19,922,944 | Measured |
| Training throughput | 20,971 tok/s | 5,986 tok/s (3.50x slower) | Measured |
| Training wall time | ≈ 15.8 min | ≈ 55.5 min | Derived |
| GPU memory, peak | 7.22 GiB (mb 16) | 11.17 GiB (mb 8) | Measured |
| Val loss, mixture-weighted | 6.163 | 5.115 | Estimate (per-source 64-window results) |
| Val bpb, mixture-weighted | 2.157 | 1.790 | Estimate |
| Val loss / bpb, "all" 256 windows (skewed) | 6.3015 / 2.213 | 5.1481 / 1.808 | Measured |
| Cosmopedia bpb | 1.9649 | 1.5713 | Measured |
| FineMath bpb | 3.0946 | 2.5914 | Measured |
| FineWeb-Edu bpb | 2.1798 | 1.8194 | Measured |
| Forward time per micro-step | 246.3 ms / 16,384 tok (15.0 µs/tok) | 444.0 ms / 8,192 tok (54.2 µs/tok) | Measured |
| Backward time per micro-step | 561.8 ms (34.3 µs/tok) | 954.2 ms (116.5 µs/tok) | Measured |
| Total time per token (profile / training) | 49.7 / 47.7 µs | 171.5 / 167.1 µs | Measured |
| Skipped fp16 steps | 0 | 0 | Measured |
| Generation quality | word salad, heavy repetition | locally grammatical fragments, incoherent overall | Qualitative, 4 samples |

### Answers

1. **Is L6 producing better language-modelling results?** At equal training tokens (19.9M), yes, on this
   evaluation. Its loss is lower by 0.99-1.30 nats per source on identical windows, a gap far larger than any
   plausible sampling error of 64 × 1,024-token windows. This is a measured result for this run only: one seed, LR 2e-3
   untuned for either model, 152 optimizer steps.
2. **Consistent across sources?** Yes. L6/S0 bpb is 0.80 (Cosmopedia), 0.84 (FineMath), 0.84 (FineWeb-Edu). The
   largest gain is on Cosmopedia (−1.30 nats), the smallest on FineMath (−0.99).
3. **Worth its compute?**
   - Per FLOP, probably yes at this stage [Derived, approximate]. On the Cosmopedia-only training curve, L6 reached
     S0's final value (6.48) at step 50: 6.55M tokens ≈ 12.2M S0-FLOP-equivalent tokens, vs S0's 19.9M.
   - Per wall-clock on the current implementation, roughly break-even: L6 needed ≈ 1,095 s to reach that loss vs
     S0's 950 s for its whole run.
   - Caveats: S0's final value includes its WSD cooldown while L6 at step 50 was in the constant phase; both use an
     untuned LR; one seed. Not a decision-grade equal-compute comparison.
4. **Architecture or implementation?** Both, in proportions not yet measured.
   - Architectural: 32 layer applications (≈ 1.75x forward), plus mixing work that really grows with the number of
     sources and passes.
   - Implementation [Hypothesis H1]: that mixing is executed as unfused fp32 elementwise kernels, costing much more
     than the bandwidth bound.
   - The clean measured fact: messages cost 91 ms per forward (20.6%) for 2% of the FLOPs, which looks like
     implementation inefficiency.
5. **Optimise first (by measured share).**
   1. Message read and gate path in passes 1-2: 20.6% of forward, with backward expected to scale similarly.
   2. AttnRes mixing, especially the 9-source coda and core passes: up to ~150 ms of forward excess combined across
      segments, not yet separated from the micro-batch effect.
   3. Before either, fix the profiler, so the kernel split, launch count and top operators are measured.
6. **Evidence L6 will scale better at 300M or 1.2B tokens?** None. 152 optimizer steps capture only the earliest
   optimisation phase, where a deeper effective network can descend faster. The gap grew from 0.60 nats (step 25) to
   1.30 (step 152) on the Cosmopedia curve, but early-training gaps often narrow or reverse. No scaling claim is
   possible from these data.
7. **Needed before committing to 1.2B tokens per model:**
   1. Fix the profiler (repeat=1) and re-profile; also profile S0 at micro-batch 8 to remove the micro-batch confound.
   2. A fixed, mixture-stratified validation set; re-evaluate both checkpoints on it.
   3. LR sweeps for both families as planned in Phase 0 (1e-3, 2e-3, 4e-3), with the documented 200-step warmup on runs
      long enough for it (≥ 100M tokens).
   4. A numerically verified, faster L6 implementation (same architecture). At 5,986 tok/s a 300M-token L6 run takes
      ≈ 13.9 T4-hours and 1.2B ≈ 55.7 h; S0 takes 4.0 h and 15.9 h. This is the dominant cost of the whole study.
   5. Tier 1 ablations (L1, L3, L5, L7 vs L6) at the pilot budget, to attribute the gain to recurrence, messages,
      AttnRes or the pass embedding.
   6. The equal-compute S0 arm (S0 at ≈ 1.86x the tokens) and a second seed for the finalists.
   7. More data: only 95.2M training tokens are tokenized; 300M+ requires a larger fetch (deterministic, same pipeline).

---

## Part 4 — Recommendation (ranked by evidence)

1. **Optimise the current implementation without changing its architecture — recommended.**
   - Evidence: messages cost 20.6% of forward for 2% of the FLOPs, and AttnRes cost grows with source count. Both
     point to a memory-bound, unfused implementation, so speed can be recovered without touching the model.
   - The existing float64 equivalence tests (logits identical, gradients ≤ 1e-14) give a strict safety net for any
     rewrite.
   - First step: fix the profiler to measure the kernel split, then optimise the top operators. Candidates:
     `torch.compile` / fused kernels for `_mix`, `rms` and the gates; computing all source logits in one pass. Each
     candidate must be shown numerically equivalent and measured faster.
2. **Continue with the current L6 implementation — acceptable only for small pilots.**
   - It works: 0 skipped steps, resume verified, 11.2 GiB fits.
   - But at 3.5x S0's cost per token, the Phase 0 matrix (6 Tier 1 pilots at 300M, then 1.2B × 2 seeds) costs tens
     of T4-hours per L-arm on Colab.
3. **Reconsider specific architectural components — not justified yet.** The only component-level evidence:
   - Pass 3 adds −0.023 nats for 27.7% of forward time.
   - Messages cost 20.6% of forward.
   - Neither is a quality measurement of the component. Pass-count and message value must come from the planned
     ablations (L3/L5 vs L6, evaluating with 2 vs 3 passes after longer training), not from a 20M-token pilot. No
     component should be removed on current evidence.

Not done, awaiting approval: profiler fix, stratified validation set, any optimisation, any new training run.
