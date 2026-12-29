# DGPT Implementation Progress

Main notebook: `DGPT1.ipynb` (Colab T4 via VS Code). Status values: DONE (executed and verified), PARTIAL, TODO, BLOCKED.

## Milestone log

### M0 — Repository audit and knowledge graph — DONE (2026-12-29)
- Git initialised; Phase 0 baseline committed unchanged (`21ac489`).
- Graphify (Python 3.11 install) indexed 103 docs + 5 code files → 395 nodes, 627 edges, 16 communities (`graphify-out/`).

### M1 — Rust tokenizer (`tokenizer/`, crate `dgpt-tokenizer`, CLI `dgpt-tok`) — DONE locally (Windows, rustc 1.101.0) (`9b4b4c9`)
- `cargo check --all-targets`: pass, 0 warnings after fix. `cargo build --release`: pass.
- `cargo test --release`: **7/7 integration tests pass** (specials ids 0-15; Unicode/multilingual/empty/200 kB/digit round trip and id bounds; literal special strings are text; deterministic training; batch == single; prepare filter/dedup/disjoint splits + train-only sampler; uint16 shards with EOS, hashes and resume).
- Not yet verified on Colab Linux (DGPT1.ipynb stages 4-5 do this).

### M2 — Real-data pipeline (small subset) — DONE locally (`9b4b4c9`)
Real documents downloaded with `python -m dgpt.data fetch artifacts/local/raw 20e6` (pinned revisions, ODC-By):

| Source | Revision | Docs | Bytes |
|---|---|---|---|
| fineweb-edu-dedup (smollm-corpus) | 3ba9d605 | 3,584 | 16.6 MB |
| cosmopedia-v2 (smollm-corpus) | 3ba9d605 | 1,024 | 3.9 MB |
| finemath-4plus | e92b25a6 | 256 | 1.3 MB |

- `dgpt-tok prepare` (min 200 chars, exact dedup, 5%/5% val/test by doc-id hash): 2 short docs removed, 0 duplicates.
- `dgpt-tok train` 16,384 vocab on the train split only: 5.0 s, 12 threads; retrain → identical SHA-256 `834ae7ab…`.
- Held-out validation (val split): 0 round-trip failures, 0 out-of-range ids; bytes/token web 4.19, Cosmopedia 4.76, FineMath 2.56.
- Shards: train 4.72M tokens, val 228k, test 266k; rerun is a no-op (resume verified); Python `tokenizers` wheel ids equal the Rust shard.
- Encode benchmark (in-sample train docs, 12 threads): 125.9 MB/s, 30.2 Mtok/s; decode 105 MB/s single-thread.
- `tests/test_data.py` (WindowLoader): 3/3 pass.
- Results: `results/local_pipeline/`.

### M3 — Models (`dgpt/model.py`) — DONE on CPU, GPU check pending (Stage 5/6)
- One `DGPT` class: Standard (S0, S1, R32) and Loop (L1, L1b, L2-L9). Unique parameters equal the Phase 0 calculator for
  all 13 arms (S0 30,292,352; L6 30,736,256 = +1.47%).
- `tests/test_model.py` 34/34 (CPU): params, initial loss ≈ ln 16,384, backward reaches every parameter, causality
  perturbation, closed message gate at init (L6 output identical without messages), AttnRes uniform init, single shared
  core, activation checkpointing gives identical loss/grads, optimizer update, save/reload identical logits, generation.
- Engineering defaults (not fixed by the docs): AttnRes stack output = residual stream; Parcae init Ā = 0.5, B̄ = 0.5;
  no KV cache in generation (recompute).

### M4 — Trainer and evaluation (`dgpt/train.py`, `dgpt/evaluate.py`, `dgpt/mirror.py`) — DONE on CPU
- `tests/test_train.py` 4/4: WSD schedule; interrupted (`--stop-after 2`) + auto-resumed run is bitwise identical to an
  uninterrupted run for S0 and L6; corrupt newest checkpoint → falls back to previous verified one; schedule change refused.
- CPU real-data mechanics check (6 steps S0, 3 steps L6, ctx 128): loss falls, val bpb logged, evaluation reloads and
  generates. Not a training result.

### M5 — Colab notebook `DGPT1.ipynb` — Stages 0-4 PASS on Colab T4 (2026-12-29, commit a754152)
- Stage 0: Tesla T4 14.56 GiB, torch 2.14.1+cu130, CUDA 13.0, 2 CPU cores, 12.7 GiB RAM, rustc 1.101.0.
- Stage 1: **Drive mount failed** over the VS Code Colab connection ("credentials propagation unsuccessful") →
  non-persistent /content. Fix: Stage 2b mirrors artifacts to a private HF Hub repo (D7). Not yet run.
- Stage 2: cargo build --release 2m53s on Linux; cargo test 7/7 pass.
- Stage 3: 401 MB real text (fineweb-edu-dedup 67,328 docs / cosmopedia-v2 16,128 / finemath-4plus 4,096);
  removed 31 short + 2 exact duplicates; tokenizer 16,384 trained in 78 s on 2 threads on a 200 MB train-only sample,
  retrain identical (sha 5d12018e…); val round-trip failures 0; bytes/token web 4.12, Cosmopedia 4.74, FineMath 2.89;
  encode 57.8 MB/s (2 threads), decode 128 MB/s.
- Stage 4: train 95,229,338 tokens (79.8/13.1/7.1%), val 1,076,057, test 968,936; 92,996 train windows; loader tests 3/3.
- Stages 2b, 5-8 rewritten with real code (this commit); not yet executed on Colab.

### M6 — GPU smoke tests on T4 — S0 PASS, L6 OOM → fixed, re-run pending
- Stage 5 (S0, commit aff2c5c): params 30,292,352 = calculator; fp16 initial loss 9.746 (ln V 9.704); grad norm 9.35;
  178/178 tensors updated; micro-batch 16 peak **6.99 GiB** (Phase 0 estimate 6.45). SDPA on sm 7.5: EFFICIENT and MATH
  run, FLASH and cuDNN unavailable (resolves Phase 0 open item 3).
- Stage 6 (L6, micro-batch 8): **CUDA OOM at 14.2 GiB** (estimate 9.55). Cause: AttnRes re-normalised and stacked every
  source per sublayer and autograd kept extra copies. Fix (exact same math): normalise each block once, pre-multiplied
  query, running sum. Saved activations L6 2.525 → 1.743 GiB/sequence (CPU fp32). Equivalence: float64 old-vs-new
  logits identical, grads ≤ 3.4e-15; regression tests added (`results/equivalence/`). Found and fixed during review:
  a matmul form of the logits would have run in fp16 under autocast; the elementwise form stays fp32 (tested).
- Stage 6 now falls back mb 8 → 8 + activation checkpointing → 4 + ckpt → 2 + ckpt; Stage 7 uses the measured choice.
- Tests: 52/52 Python + 7/7 Rust (CPU).

### M7 — Colab T4 pilot training (Phase 0 debug budget, 20M tokens per arm, commit 0987f42) — DONE
- Stage 6 L6: micro-batch 8, no activation checkpointing, peak 10.96 GiB, params 30,736,256 = calculator.
- Same data order, recipe, LR 2e-3, warmup 15, 152 optimizer steps of 131,072 tokens (19,922,944 tokens) each:

| | S0 | L6 |
|---|---|---|
| final training-time val loss (nats) — **Cosmopedia only**, first 64 val windows | 6.479 | 5.182 |
| same, bits/byte | 1.965 | 1.571 |
| final train loss | 6.196 | 5.171 |
| median tokens/s | 20,971 | 5,986 |
| peak memory GiB | 7.22 | 11.17 |
| mean GPU utilisation | 96.7% | 95.1% |
| skipped fp16 steps | 0 | 0 |

- L6 training-time val curve (Cosmopedia-only windows, see M8): 7.208 (25), 6.499 (50), 6.093 (75), 5.716 (100), 5.360 (125), 5.184 (150), 5.182 (152).
  S0: 7.804, 7.396, 7.092, 6.854, 6.602, 6.480, 6.479.
- L6 run survived a chunk boundary (resume at step 55) and a lost notebook connection (trainer kept running).
- **Interpretation limits:** equal tokens, not equal compute (L6 ≈1.86x FLOPs, 3.5x wall time); one seed; LR untuned;
  debug budget. This validates the pipeline; it is not evidence for or against the Loop hypothesis.
- L6 is 3.5x slower per token than S0 against a 1.86x FLOP ratio while the GPU stays ~95% busy → kernels, not launch
  idle time; Stage 7p profiling (`dgpt/profiling.py`) pending.

### M8 — Profiling (Stage 7p) and evaluation (Stage 8) analysis — DONE; two defects found
Full analysis: `reports/S0_L6_COMPARATIVE_ANALYSIS.md`.
- Valid (CUDA events): per micro-step S0 (mb 16) forward 246.3 / backward 561.8 / optimizer 6.4 ms; L6 (mb 8)
  444.0 / 954.2 / 6.5 ms → 49.7 vs 171.5 µs per token (3.45x). L6 forward: prelude 32.5, passes 77.4 / 123.2 / 122.9,
  coda 57.0, head+loss 29.8 ms. Cross-pass messages cost 91.3 ms = 20.6% of L6 forward.
- **Defect 1:** profiler kernel statistics (GPU busy 0.0%, 0 launches, empty top-10) are an instrumentation error:
  the repeating profiler schedule cleared the recorded cycle. Fix pending approval (`repeat=1`).
- **Defect 2:** the eval "all" set (first 256 val windows) is 54/27/19% Cosmopedia/FineMath/FineWeb, not the mixture;
  training-time val curves were Cosmopedia only. S0-vs-L6 comparisons are still valid (identical windows). Fix pending
  approval (stratified val windows).
- Stage 8 per source (64 windows each), S0 → L6 loss: Cosmopedia 6.479 → 5.182, FineMath 6.090 → 5.100,
  FineWeb-Edu 6.117 → 5.105; mixture-weighted estimate 6.163 → 5.115 (bpb 2.157 → 1.790).
- L6 loss vs passes (Cosmopedia): 1: 5.450, 2: 5.205, 3: 5.182, 4: 5.187.

### M9 — Priority 1: corrected profiler on T4 (commit 2f54142) — DONE
Report copied to `results/profiling/profile_report_T4_commit2f54142.md` (also persisted to the HF mirror).
Measured (one micro-step, ctx 1024, fp16 autocast, fused AdamW):

| | S0 mb16 | S0 mb8 | L6 mb8 |
|---|---|---|---|
| forward / backward / optimizer ms | 236.7 / 540.3 / 6.4 | 122.2 / 279.6 / 6.3 | 440.7 / 948.3 / 6.5 |
| kernel time vs wall ms | 796.2 / 783.4 | 412.6 / 408.2 | 1392.9 / 1395.6 |
| kernel launches / step (per token) | 3,486 (0.213) | 3,362 (0.410) | 15,247 (1.861) |
| elementwise / copy / reduction / gemm / attention, µs per token | 20.2 / 8.1 / 4.5 / 8.7 / 6.4 | 20.3 / 8.4 / 4.8 / 9.1 / 6.6 | 100.0 / 20.6 / 18.1 / 17.5 / 12.6 |

- Micro-batch confound is negligible: S0 mb8 vs mb16 = 1.04x per token.
- GPU busy ≈ 100% for all three → not launch-bound (L6 average kernel ≈ 91 µs).
- L6 GEMM and attention time per token = 2.0x S0 (matches 32 vs 16 layer applications); elementwise 4.95x,
  reductions 4.0x, copies 2.5x. Elementwise+copy+reduction = 81.6% of L6 kernel time (S0: 67.6%).
- Labelled forward ops: attnres_mix 99.1 ms (64 calls), msg_read 36.8 ms (32), msg_gate 54.8 ms (32) = 190.7 ms,
  43% of L6 forward. msg_read+msg_gate 91.6 ms agrees with the region-derived 91.3 ms.
- [Hypothesis, supported by kernel durations] the dominant kernels are bandwidth-bound: ~90-100 µs each ≈ one read+write
  pass over a 12.6 MB fp32 B×T×d tensor at the T4's ~320 GB/s.

### M10 — Research-gap and optimisation study — DONE (no code changes)
`reports/DGPT_RESEARCH_GAP_AND_OPTIMISATION_STUDY.md`. Finding: Phase 0 predicted the bottleneck (memory traffic and
kernels, ATTENTION_RESIDUALS_RESEARCH §3) and documented unexecuted measures (torch.compile test, stratified 10M val,
window-level 80/15/5 interleave, LR sweep), but had no fix. New research: AttnRes paper Algorithm 1 (two-phase, exact),
NeMo Inkling 2 source (resolves G-01..G-04; L6 differs in gate form, sites, 1/sqrt(d) scale, output query), ART #1273
fused AttnRes / message gates on Inkling 2 training (6.13x / 2.84x per kernel, H200). Ranked plan: O1 batched message
reads → O2 cat-free gate → O3 two-phase AttnRes → O4 torch.compile test.

## Blockers
- None for code. Persistence across Colab runtimes needs an HF write token (Stage 2b) because Drive cannot mount.
