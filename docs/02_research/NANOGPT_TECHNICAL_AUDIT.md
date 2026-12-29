# nanoGPT Technical Audit for DGPT

| | |
|---|---|
| Audited source | `nanoGPT-master.zip` you supplied (mirror of https://github.com/karpathy/nanoGPT) |
| Audit date | 2026-12-25 |
| Licence | MIT, Copyright (c) 2022 Andrej Karpathy (`LICENSE`) |
| Status of the repo | Its README (Nov 2025 update) says nanoGPT is "very old and deprecated" and points to nanochat. |
| Scope | Research only. Neither nanoGPT nor any DGPT code was modified. No source code is reproduced here; file paths and line numbers point to the original. |

How to read this document. Every finding carries one tag:

- **[Code]**: what the supplied source actually does, with `file:line`.
- **[Rec]**: my recommendation for DGPT.
- **[Published]**: a fact from an external source (SmolLM2 paper, configs, model cards), linked in `RESEARCH_REFERENCES.md`.

Headline: **nanoGPT is the right model for DGPT's code style and training-loop skeleton, but not for its architecture, its data sampling or its checkpointing.** The model file and the training loop are each about 330 lines and can be read in an afternoon, which is the property we want. Its GPT-2 architecture is replaced by SmolLM2-style components. Its random-window data loader and single overwritten `ckpt.pt` do not meet the DGPT reproducibility requirements.

---

## 1. Repository overview

| File | Lines | Role |
|---|---|---|
| `model.py` | 330 | Whole GPT model: LayerNorm, attention, MLP, block, GPT class, init, optimizer groups, MFU estimate, generation, GPT-2 weight import |
| `train.py` | 336 | Whole training loop: config, DDP, AMP, data batches, eval, LR schedule, checkpointing, logging |
| `configurator.py` | 47 | Overrides `train.py` globals from a config file and `--key=value` arguments via `exec` |
| `sample.py` | 89 | Loads a checkpoint and samples text |
| `bench.py` | 117 | Throughput and profiling harness |
| `config/*.py` | 8-37 each | Presets: GPT-2 124M on OpenWebText, char-level Shakespeare, GPT-2 eval, finetune |
| `data/openwebtext/prepare.py` | 81 | Tokenise OpenWebText with tiktoken GPT-2 BPE into `train.bin` / `val.bin` |
| `data/shakespeare_char/prepare.py` | 68 | Character-level tokeniser, writes `meta.pkl` with the vocabulary |
| `transformer_sizing.ipynb`, `scaling_laws.ipynb` | notebooks | Parameter / FLOP accounting and Chinchilla reproductions |

**[Code]** The "baby GPT" preset in `config/train_shakespeare_char.py` uses `n_layer=6, n_head=6, n_embd=384`: the same width as DGPT (384). It trains at LR 1e-3, `beta2=0.99`, dropout 0.2, 5,000 iterations on about 1 MB of text.

There are no unit tests, no type-checked config and no resume test.

---

## 2. Architecture analysis (`model.py`)

| Item | What the code does | Where |
|---|---|---|
| 1. GPT architecture | Token embedding + learned absolute position embedding → dropout → `n_layer` blocks → final LayerNorm → LM head | `model.py:118-193` |
| 2. Transformer block | Pre-norm: `x + attn(ln_1(x))`, then `x + mlp(ln_2(x))` | `model.py:94-106` |
| 3. Causal self-attention | One fused `c_attn` projection to Q, K, V (3·d), split, reshape to heads; `F.scaled_dot_product_attention(..., is_causal=True)` when available; otherwise manual masked softmax with a registered lower-triangular buffer | `model.py:29-76` |
| 4. Multi-head attention | Full MHA: equal numbers of Q, K and V heads, head dim = d / n_head. No GQA, no RoPE | `model.py:56-59` |
| 5. Feed-forward | `Linear(d, 4d)` → GELU → `Linear(4d, d)` → dropout | `model.py:78-92` |
| 6. LayerNorm and residuals | Custom `LayerNorm` with optional bias (eps 1e-5); plain additive residuals | `model.py:18-27`, `103-106` |
| 7. Weight initialisation | All Linear and Embedding weights N(0, 0.02), biases zero; then every `c_proj.weight` (attention output and MLP output) re-initialised with std 0.02/sqrt(2·n_layer) | `model.py:140-145`, `162-168` |
| 8. Embeddings | `wte` (vocab × d) and `wpe` (block_size × d); `get_num_params` subtracts only `wpe` from the "non-embedding" count, because `wte` doubles as the head | `model.py:127-128`, `150-160` |
| 9. LM head | `Linear(d, vocab, bias=False)`, weight tied to `wte` by assignment | `model.py:133-138` |
| 10. Next-token prediction | The model receives already-shifted targets from the data loader (`y = x` shifted by one, `train.py:124-125`) | |
| 11. Cross-entropy | `F.cross_entropy` over all positions, `ignore_index=-1`; at inference only the last position's logits are computed | `model.py:184-191` |

Other observations:

- **[Code]** Default `vocab_size` 50,304: GPT-2's 50,257 padded to a multiple of 64 for speed (`model.py:111`).
- **[Code]** `train.py` defaults to `bias=False` even though `GPTConfig` defaults to `True`; the comment says bias-free is "a bit better and faster" (`model.py:116`, `train.py:56`).
- **[Code]** `configure_optimizers` builds two AdamW groups: every parameter with `dim >= 2` (matmul weights and embeddings) is decayed; biases and LayerNorm gains are not. Fused AdamW is used when available (`model.py:263-287`).
- **[Code]** `named_parameters()` is used to build the groups. PyTorch de-duplicates shared tensors there, so the tied `wte`/`lm_head` weight is registered once. This is the mechanism DGPT-Loop relies on (section 10).
- **[Code]** `estimate_mfu` uses the PaLM formula 6N + 12·L·H·Q·T per token and divides by a hard-coded A100 bf16 peak of 312 TFLOPS (`model.py:289-303`).
- **[Code]** `generate` has no KV cache: each new token re-runs the whole cropped context (`model.py:305-330`).

---

## 3. Training implementation analysis (`train.py`)

| Item | What the code does | Where |
|---|---|---|
| 12. Training loop | `while True`: set LR → (every `eval_interval`) evaluate and checkpoint → `gradient_accumulation_steps` micro-steps → clip → step → log → stop after `max_iters` | `train.py:255-333` |
| 13. AdamW | From `configure_optimizers`; defaults LR 6e-4, betas (0.9, 0.95), weight decay 0.1 | `train.py:58-62`, `199` |
| 14. LR schedule | Linear warmup (2,000 iters) → cosine decay to `min_lr` (6e-5) at `lr_decay_iters` → constant `min_lr` after | `train.py:231-242` |
| 15. Gradient accumulation | Loss divided by the number of accumulation steps; under DDP, gradient sync is switched on only for the last micro-step by setting `model.require_backward_grad_sync` instead of using `no_sync()` | `train.py:292-305` |
| 16. Mixed precision | `torch.amp.autocast` with bf16 if supported, else fp16; `GradScaler` enabled only for fp16. On a T4 this picks fp16 + GradScaler, which is correct | `train.py:73`, `111-112`, `196` |
| 17. Gradient clipping | `scaler.unscale_` then `clip_grad_norm_(..., 1.0)` before `scaler.step` (the correct order for AMP) | `train.py:306-312` |
| 18. Evaluation | `estimate_loss`: mean loss over 200 randomly sampled batches from each split, on the master process only | `train.py:215-228` |
| DDP | `torchrun`; each rank gets seed `1337 + rank`; accumulation steps divided by world size | `train.py:82-100` |
| Logging | Loss printed is the last micro-step's loss × accumulation steps, an approximation the comment admits | `train.py:321-327` |
| Config | Module-level globals overridden by `exec(open('configurator.py').read())` | `train.py:76-78`, `configurator.py` |

Limitations found:

1. **[Code]** The `GradScaler` is created with the deprecated `torch.cuda.amp.GradScaler` spelling (`train.py:196`); current PyTorch uses `torch.amp.GradScaler("cuda")`.
2. **[Code]** TF32 flags are set (`train.py:107-108`); they have no effect on a T4.
3. **[Code]** MFU is reported against A100 peak, so on a T4 it would read about 5x too low.
4. **[Code]** Evaluation draws fresh random batches every time, so validation loss at different steps (and in different runs) is measured on different data. That noise is acceptable for nanoGPT's purpose. For a Standard-vs-Loop comparison it is not.
5. **[Code]** Under DDP, only rank 0 runs `estimate_loss` through the DDP-wrapped model while other ranks continue. It works because the model has no buffers to broadcast when SDPA is used, but it is fragile.
6. **[Code]** The `exec`-based configurator gives no schema, no validation of unknown keys inside config files and no frozen record of the resolved config beyond the `config` dict saved in the checkpoint.

---

## 4. Checkpoint implementation analysis

| Item | What the code does | Where |
|---|---|---|
| 19. Saving | At each eval, if val loss improved or `always_save_checkpoint`, rank 0 calls `torch.save` on one dict: model state, optimizer state, `model_args`, `iter_num`, `best_val_loss`, `config`, to `out_dir/ckpt.pt` | `train.py:274-286` |
| 20. Loading / resume | `init_from='resume'` loads `ckpt.pt`, forces architecture fields from the checkpoint, strips any `_orig_mod.` prefix from keys, loads model and optimizer, restores `iter_num` and `best_val_loss` | `train.py:158-180`, `200-201` |
| 21. Generation from checkpoint | `sample.py` repeats the same load and prefix stripping, then samples with temperature and top-k | `sample.py` |

Problems, in order of severity for DGPT:

1. **[Code] Non-atomic overwrite of the only checkpoint.** `torch.save` writes straight to `ckpt.pt`. A Kaggle session killed mid-write leaves a corrupt file and no fallback.
2. **[Code] Resume replays the data.** Batches come from `torch.randint` (`train.py:123`), seeded with the same `1337 + rank` on every start (`train.py:106`). RNG state is not saved. A resumed run therefore draws the same batch sequence it drew at iteration 0, so early data is seen twice and the run is not reproducible.
3. **[Code] GradScaler state is not saved.** After resume the fp16 loss scale restarts from its default and must re-calibrate.
4. **[Code] The `_orig_mod.` mystery has a clear cause.** The code comment says the author does not know why checkpoints sometimes get this prefix (`train.py:172-177`). The cause is visible in the source: the model is compiled at `train.py:208` before being wrapped in DDP, and `raw_model` is taken as `model.module` or `model` (`train.py:253`). That is the compiled wrapper, whose `state_dict` keys carry `_orig_mod.`. The uncompiled module saved at `train.py:207` (`unoptimized_model`) is never used for saving.
5. **[Code] The final steps can be lost.** Checkpoints happen only at `iter_num % eval_interval == 0`, so any iterations after the last eval multiple are not saved when the loop exits.
6. **[Code] No integrity check.** No hash, no shape verification, no metadata about the tokenizer, data or code version.

**[Rec]** DGPT keeps nanoGPT's idea of one self-describing checkpoint (weights + optimizer + architecture args + step + config). It replaces the storage protocol with the one in the research report (section 12): temporary directory, `fsync`, sha256 manifest, reload check, atomic rename, `LATEST` pointer, keep-last-3 + milestones, RNG and GradScaler and data position saved, off-machine mirror. SmolLM2's released nanotron checkpoints show the same separation: their folders hold `model`, `optimizer`, `lr_scheduler` and `random` (RNG) parts plus `checkpoint_metadata.json` **[Published]**.

---

## 5. Data pipeline analysis

| Item | What the code does | Where |
|---|---|---|
| 22. Preprocessing (OpenWebText) | Hugging Face `load_dataset("openwebtext")`, 0.05% held out as val (seed 2357), tiktoken GPT-2 `encode_ordinary`, EOT token appended after every document, all ids concatenated into a `np.memmap` uint16 file | `data/openwebtext/prepare.py` |
| Preprocessing (char) | Sorted character set as vocabulary, 90/10 split, uint16 arrays, `meta.pkl` holding `stoi`/`itos` | `data/shakespeare_char/prepare.py` |
| Loading | Each call re-opens the memmap (to avoid a memory leak), samples `batch_size` random start offsets with `torch.randint`, slices `block_size` tokens for x and the next-shifted slice for y, pins memory and copies non-blocking | `train.py:116-131` |
| Prefetch | The next batch is fetched right after the forward pass so the copy overlaps with backward | `train.py:303` |

Assessment:

- **[Code] Good:** uint16 memmap of pre-tokenised ids is simple, fast and needs no worker processes. EOT between documents is correct (OpenMythos omitted it). Pinned, non-blocking transfer and prefetch are cheap wins.
- **[Code] Limited:** random offsets mean sampling with replacement. There is no notion of an epoch or of how many tokens have been seen exactly, windows can straddle document edges at arbitrary points, and the position in the data cannot be saved. Only a single train file and a single val file are supported; there is no mixture of sources.
- **[Code]** `meta.pkl` is loaded with `pickle`; fine for your own files, unsafe for downloaded ones.

**[Rec]** Keep the memmap + uint16 + EOT design. Replace random offsets with a seeded permutation over fixed, non-overlapping 1,025-token windows, so the data position is one integer (`consumed_samples`). Write one shard set per source plus a manifest with token counts and hashes. Keep a fixed validation set and always evaluate on the same windows.

---

## 6. Comparison with SmolLM2

nanoGPT and SmolLM2 differ both in architecture and in training strategy; they should not be treated as the same recipe.

| Dimension | nanoGPT (source) | SmolLM2 [Published] | DGPT choice |
|---|---|---|---|
| Lineage | GPT-2 | Llama | Llama-style (SmolLM2) |
| Positions | Learned absolute `wpe`, hard limit = `block_size` | RoPE: theta 10,000 in the 135M pretraining config (context 2,048); the released HF configs show 100,000 with 8,192 positions, consistent with a later context extension | RoPE, theta 10,000 |
| Norm | LayerNorm, optional bias | RMSNorm, eps 1e-5 | RMSNorm |
| FFN | GELU, 4x | SwiGLU, about 2.67x | SwiGLU, 2.5x (960) |
| Attention | MHA, fused QKV | GQA (135M: 9 Q / 3 KV) | GQA 6 / 2, separate Q and KV projections |
| Biases | Optional (off in `train.py`) | None | None |
| Tied embeddings | Yes | Yes | Yes |
| Tokenizer | tiktoken GPT-2, 50,257 (padded 50,304) | Trained BPE, 49,152 | Trained byte-level BPE, 16,384 (decision D1) |
| Init | N(0, 0.02), output projections / sqrt(2·n_layer) | Released 135M nanotron config: std about 0.0417 | nanoGPT scheme, with depth = layer applications for Loop |
| LR schedule | Warmup + cosine to LR/10 | WSD (warmup, constant, short decay) | WSD |
| Peak LR / batch | 6e-4, about 0.5M tokens per step (GPT-2 124M preset) | 135M: 3e-3, 2,000 warmup, linear decay over the last 20%, 512 x 2,048 = 1,048,576 tokens per step (official nanotron config); 1.7B: 5e-4, about 2M tokens per step | Swept {1e-3, 2e-3, 4e-3}; 131k tokens per step |
| Weight decay | 0.1 | 0.01 (135M official config) | 0.01 (decision D9) |
| Data | One source (OpenWebText, about 9B tokens) | 2T (135M) to 11T (1.7B) tokens, multi-source, multi-stage rebalanced | 2B-token fixed mix, three sources |
| Sampling | Random windows with replacement | Deterministic sharded loaders (nanotron) | Seeded permutation over fixed windows |
| Precision | bf16 or fp16 + GradScaler | bf16 | fp16 + GradScaler (T4) |
| Parallelism | DDP | nanotron (data / tensor / pipeline) | DDP over 2 GPUs |
| Checkpoint | One `ckpt.pt`, overwritten | Sharded; model, optimizer, LR scheduler, RNG saved separately; pre-decay checkpoints released | Atomic, verified, versioned directories |
| Evaluation | Random-batch train/val loss | lighteval benchmark suite | Fixed val set in bits per byte + lm-eval benchmarks |
| Post-training | None (finetune preset only) | SFT (smol-smoltalk) + DPO (UltraFeedback) | SFT; DPO postponed |
| Inference | No KV cache | Hugging Face `generate` with KV cache | KV cache in our wrapper |

### What remains useful from nanoGPT

- Readability: one model file and one training file a researcher can read top to bottom.
- Pre-norm block structure and plain additive residual (Standard).
- The GPT-2 scaled init of output projections.
- Two-group AdamW: decay matrices, not gains and biases; fused AdamW.
- fp16 autocast + GradScaler with unscale-before-clip, exactly what a T4 needs.
- Accumulation with DDP sync only on the last micro-step.
- SDPA with `is_causal=True` (on T4 this selects the memory-efficient kernel).
- uint16 memmap data, EOT between documents, pinned prefetch.
- Vocabulary padded to a multiple of 64 (16,384 already is).
- `estimate_mfu` as a pattern, re-pointed at the T4 peak.
- `bench.py` as a pattern for the Phase 2 throughput test.

### What is outdated or limited

- GPT-2 architecture choices: learned absolute positions, LayerNorm, GELU-4x MLP, full MHA.
- Cosine-to-LR/10 schedule: cannot be extended without retraining; WSD can.
- Random-offset sampling, unsaved RNG, non-atomic single checkpoint.
- `exec`-based configuration.
- No KV cache in generation.
- No tests, no chat formatting, no post-training.

### What SmolLM2's practice improves

Data curation and mixing; tokenizer trained for the corpus; RoPE + RMSNorm + SwiGLU + GQA; WSD schedule with reusable pre-decay checkpoints; full-state checkpoints including RNG; benchmark-based evaluation; a documented SFT + DPO path with a chat template.

### What DGPT must implement itself

GQA with RoPE and QK-norm; SwiGLU; RMSNorm; the Loop scheduler (passes, messages, gates, Block AttnRes); deterministic data loader; checkpoint protocol; bits-per-byte evaluation; chat template and SFT masking; KV cache for both models (per pass for Loop).

---

## 7. Reusable components

These are patterns to re-implement in DGPT's own code, not files to copy.

| nanoGPT pattern | Source | DGPT use |
|---|---|---|
| Pre-norm residual block | `model.py:94-106` | `dgpt/model/layers.py` (Standard path) |
| SDPA causal attention call | `model.py:62-64` | GQA attention, both models |
| Scaled output-projection init | `model.py:143-145` | Both models; depth constant = layer applications |
| Optimizer groups by tensor rank, fused AdamW | `model.py:263-287` | `trainer.py`, plus explicit exclusions (queries, pass embeddings, gate biases) |
| AMP + GradScaler + unscale-then-clip | `train.py:111-112`, `196`, `305-314` | `trainer.py` |
| DDP sync on last micro-step | `train.py:298` | `trainer.py` (or `no_sync()`; either is fine) |
| Warmup arithmetic | `train.py:231-242` | WSD schedule function (different decay shape) |
| memmap uint16 + EOT + pinned prefetch | `data/openwebtext/prepare.py`, `train.py:116-131` | `prepare_shards.py`, `loader.py` |
| Self-describing checkpoint contents | `train.py:277-284` | Field list for `trainer.pt` / `meta.json` |
| Throughput benchmark | `bench.py` | Phase 2 smoke test |
| Parameter/FLOP accounting | `transformer_sizing.ipynb` | Cross-check for `param_count.py` |

## 8. Components requiring modernisation

| Component | Problem | Replacement |
|---|---|---|
| Learned `wpe` | Hard context limit, extra parameters | RoPE |
| LayerNorm | Mean subtraction unnecessary | RMSNorm |
| GELU 4x MLP | Weaker than gated variants at equal parameters | SwiGLU |
| Full MHA, fused `c_attn` | Larger KV cache; fused QKV awkward with GQA | Separate Q and KV projections, GQA |
| Cosine schedule | Not extendable | WSD |
| `torch.randint` batches | Not resumable, not exact | Seeded permutation, `consumed_samples` |
| `ckpt.pt` overwrite | Corruptible, single copy | Atomic versioned directories with manifest |
| Unsaved RNG and GradScaler | Non-reproducible resume | Save both, per rank |
| `raw_model` from compiled model | `_orig_mod.` keys | Save from the uncompiled module |
| `torch.cuda.amp.GradScaler` | Deprecated spelling | `torch.amp.GradScaler("cuda")` |
| Random-batch eval | Noisy, not comparable across runs | Fixed val windows; bits per byte |
| MFU vs A100 | Misleading on T4 | Peak from a config value (T4 fp16: 65 TFLOPS) |
| `exec` configurator | No schema or validation | YAML + dataclass with unknown-key errors |
| No KV cache | Slow generation | KV cache (per layer; per layer-and-pass for Loop) |
| `pickle` meta | Unsafe for foreign files | JSON |

---

## 9. DGPT Standard recommendations

**[Rec]** Build DGPT-Standard as "nanoGPT's structure with SmolLM2's components": the same file layout and reading order as `model.py`, with each GPT-2 part swapped for its modern counterpart.

1. **One model file per architecture, readable top to bottom.** `layers.py` holds RMSNorm, RoPE, GQA attention and SwiGLU. `standard.py` holds the model class: embedding → 16 blocks → final norm → tied head, in the same order as nanoGPT's `GPT.forward`.
2. **Config:** `vocab 16384, d 384, layers 16, heads 6, kv_heads 2, head_dim 64, ffn 960, ctx 1024, rope_theta 10000, qk_norm, logit_softcap 30, tied`. Total 30,292,352 parameters (from `param_count.py`, validated on SmolLM2-135M).
3. **Attention:** separate `wq`, `wk`, `wv` (no fused QKV, because K/V are narrower under GQA), RoPE on Q and K, RMSNorm on Q and K per head, then SDPA with `is_causal=True`, using `enable_gqa=True` where the installed PyTorch supports it (otherwise repeat K/V heads). Keep nanoGPT's fallback idea only as a test oracle: a manual masked-softmax path used in unit tests to check SDPA output.
4. **Init:** nanoGPT's scheme: N(0, 0.02) everywhere, output projections (`wo`, FFN `down`) at 0.02/sqrt(2·16). Norm gains at 1.
5. **Loss:** keep nanoGPT's pattern of shifted targets from the loader and `ignore_index`. Use -100 (PyTorch and TRL default) instead of -1 so SFT masks share one convention. Compute in fp32. Return logits for all positions in training and only the last position in generation, as nanoGPT does.
6. **Optimizer:** nanoGPT's two groups by tensor rank, plus an explicit no-decay list for any future 2-D parameters that should not decay. Assert that the parameter count across groups equals the model's unique parameter count.
7. **Training loop:** nanoGPT's loop shape (set LR → maybe eval/save → accumulate → unscale → clip → step → update scaler → zero grads → log), with fixes: WSD schedule, exact loss averaging over micro-steps, fixed val set, save from the uncompiled module, wall-clock watchdog, SIGTERM save.
8. **Generation:** add a KV cache; keep top-k and temperature, add top-p and the `<|im_end|>` stop token.

## 10. DGPT Loop recommendations

**[Rec]** The Loop model reuses every Standard component and changes only the schedule. Each point below names a failure mode and the check that rules it out.

1. **Causal masking across passes.** Every pass runs full-sequence causal attention over the same positions with the same RoPE offsets. Messages and Attention Residuals mix states *across depth at the same token*, never across positions, so causality holds. Any operation that pools over the sequence axis (a mean over T, a learned query attending over positions) would leak the future. **Check:** a unit test that perturbs token t+1 and asserts logits at positions 0..t are bitwise unchanged, run on Standard, every Loop arm and the SFT path.
2. **Residual stream handling.** Within a layer, keep nanoGPT's pre-norm additive residual. Between passes, the stream is defined explicitly by the arm: restart from `e` (A3/A6), carry `h` (A2), or the Parcae update (A2b). The core layer must return only its own update when a carry rule adds its own identity term. This avoids OpenMythos's double-counting (audit defect 5 in the research report).
3. **Repeated parameter reuse.** Build `self.core = nn.ModuleList([Block(cfg) for _ in range(8)])` exactly once and loop `for p in range(3): for blk in self.core:` in `forward`. Never `copy.deepcopy` the core per pass, and never build `nn.ModuleList([blk] * 3)`: it works only because PyTorch de-duplicates, and it writes duplicate keys into `state_dict`.
4. **Optimizer parameter registration.** nanoGPT builds its groups from `named_parameters()`, which de-duplicates shared tensors; the tied embedding is the existing example. **Check:** assert `len({id(p) for p in model.parameters()})` and the summed `numel` equal the calculator's unique count (30,736,256), and that every optimizer group parameter is unique.
5. **Gradient propagation through passes.** Autograd sums the gradient of a shared weight over its 3 uses, so core gradients are roughly 3x larger than in an unshared layer. Global clipping at 1.0 handles the total. Per-pass gradient norms cannot be read from parameters (they hold only the sum), so log them from activation hooks on each pass output. **Check:** a finite-difference gradient test on a tiny Loop config in fp32.
6. **Shared parameter initialisation.** `model.apply(init)` visits each module once, so the shared core is initialised once. Use 32 layer applications, not 16 unique layers, in the output-projection scale: 0.02/sqrt(2·32). Message gates and AttnRes queries are zero-initialised after `apply`, so the general init does not overwrite them.
7. **Checkpoint restoration.** Shared weights appear once in `state_dict` (`core.0.*` … `core.7.*`). The tied head shares storage with the embedding. `safetensors.torch.save_file` rejects tensors that share memory, so use `safetensors.torch.save_model` / `load_model` (which handle tied tensors) or drop the head key and re-tie on load. **Check:** save → load into a fresh model → identical logits on a fixed batch, for both models.
8. **Next-token loss.** Only the coda output feeds the head; the loss is the same shifted cross-entropy as Standard. No auxiliary per-pass losses in v1, so loss values are directly comparable between models.
9. **DDP with shared and conditional parameters.** Every parameter must receive a gradient each step unless `find_unused_parameters=True`. With 3 fixed passes, message parameters are always used. A future variable-pass run that sometimes uses 1 pass would leave them unused and DDP would error, which is a reason to keep passes fixed in this study.
10. **`torch.compile`.** A fixed Python loop of 3 passes unrolls cleanly; variable pass counts would trigger recompilation. Save from the uncompiled module so keys never carry `_orig_mod.` (the nanoGPT bug in section 4).
11. **Activation checkpointing**, if Loop needs it, wraps each layer application. Re-running the same shared module in recomputation is supported, and gradients still accumulate into the single parameter.

---

## 11. Training infrastructure comparison

No previous DGPT repository exists, so the comparison is against the DGPT plan (research report sections 10 and 12) and the OpenMythos training script you supplied earlier.

| Area | nanoGPT | OpenMythos script | DGPT plan |
|---|---|---|---|
| Training loop | Clear, about 80 lines | Similar, FSDP | nanoGPT's shape + WSD + watchdog |
| Gradient accumulation | Sync toggled on last micro-step | `no_sync()` context | Either; nanoGPT's toggle is fine |
| fp16 on T4 | GradScaler, correct | No GradScaler (broken) | GradScaler, state saved |
| Evaluation | Random 200 batches | None in loop | Fixed val windows, bits per byte |
| Checkpointing | Single `ckpt.pt`, non-atomic | Atomic tmp + `os.replace`, keep-last-N | Atomic + manifest + verify + `LATEST` + mirror |
| Resume | Weights, optimizer, step | Weights, optimizer, step | Plus scheduler, scaler, RNG per rank, data position |
| Dataset loading | memmap, random windows | Streaming, restarts on resume | memmap shards, seeded permutation |
| Memory management | Grads freed with `set_to_none`; inference computes only last logits | None special | Same, plus chunked loss if needed and optional activation checkpointing |
| Distribution | DDP | FSDP | DDP |

**Conclusion:** take nanoGPT's loop and AMP handling, OpenMythos's atomic write and pruning idea, and add the missing state (RNG, scaler, data position), a fixed evaluation set and verification.

---

## 12. Note on nanochat

nanoGPT's README directs users to nanochat (Nov 2025) as its successor. nanochat was not supplied and was not audited here. It is worth a short follow-up review before Phase 2, because it covers tokenizer training, chat SFT and evaluation in the same minimal style.

---

## 13. Phase 0 verification notes (added 2026-12-25)

This audit was re-read during Phase 0 consolidation. Findings:

| Item | Result |
|---|---|
| Source observations (sections 1-5) | Re-checked against the supplied source: line references hold. No change. |
| SmolLM2 column (section 6) | Previously relied partly on a third-party copy of the 135M config. Now checked against the official `HuggingFaceTB/SmolLM2-nanotron-ckpt` 135M config: LR 3e-3, warmup 2,000, linear decay over the last 400k of 2M steps, min LR 0, weight decay **0.01**, betas (0.9, 0.95), eps 1e-8, clip 1.0, init std 0.0417, sequence 2,048, 512 sequences per step, RoPE theta 10,000. Table updated. |
| RoPE theta | The official pretraining config says 10,000; the released HF `config.json` says 100,000. Recorded as a disagreement explained by context extension (not confirmed by a primary statement). |
| Weight decay | DGPT changes from 0.1 to 0.01 (decision D9). |
| Recommendation 10.6 (init with 32 applications) | Kept as a proposal; to be checked by the smoke test (loss at step 0 and gradient norms per pass). |
| nanochat | Still not audited. |
