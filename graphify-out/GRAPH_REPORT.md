# Graph Report - .  (2026-12-29)

## Corpus Check
- 108 files · ~59,665 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 395 nodes · 627 edges · 16 communities detected
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 71 edges (avg confidence: 0.77)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Loop research sources|Loop research sources]]
- [[_COMMUNITY_Standard architecture & precision|Standard architecture & precision]]
- [[_COMMUNITY_Tokenizer & post-training|Tokenizer & post-training]]
- [[_COMMUNITY_Checkpointing & artifacts|Checkpointing & artifacts]]
- [[_COMMUNITY_Optimizer, schedule & compute|Optimizer, schedule & compute]]
- [[_COMMUNITY_Data pipeline & licensing|Data pipeline & licensing]]
- [[_COMMUNITY_Evaluation metrics & ceilings|Evaluation metrics & ceilings]]
- [[_COMMUNITY_Phase 0 governance|Phase 0 governance]]
- [[_COMMUNITY_Reference audits & hardware|Reference audits & hardware]]
- [[_COMMUNITY_Calculator code|Calculator code]]
- [[_COMMUNITY_Loss, generation & KV cache|Loss, generation & KV cache]]
- [[_COMMUNITY_Ablation study plan|Ablation study plan]]
- [[_COMMUNITY_Implementation milestones|Implementation milestones]]
- [[_COMMUNITY_Doc validation scripts|Doc validation scripts]]
- [[_COMMUNITY_Index builder script|Index builder script]]
- [[_COMMUNITY_Mermaid parser|Mermaid parser]]

## God Nodes (most connected - your core abstractions)
1. `DGPT Loop candidate L6 (4/8x3/4, 30.74M)` - 32 edges
2. `DGPT Standard (S0, 16 layers, 30.29M)` - 27 edges
3. `Experiment matrix (13 arms, Tier 1 / Tier 2)` - 18 edges
4. `Attention Residuals (Block AttnRes)` - 18 edges
5. `Gated cross-pass messages (learned queries over bank)` - 14 edges
6. `dgpt_calc.py parameter/FLOP/memory calculator` - 13 edges
7. `SmolLM2-135M reference model` - 13 edges
8. `Rust tokenizer crate dgpt-tokenizer (dgpt-tok CLI)` - 11 edges
9. `main()` - 10 edges
10. `Grouped-query attention (6 Q / 2 KV)` - 10 edges

## Surprising Connections (you probably didn't know these)
- `check_mermaid()` --calls--> `count()`  [INFERRED]
  scripts\validation\run_all_checks.py → research\calculations\dgpt_calc.py
- `Pre-registered experiments and decision rules` --references--> `dgpt_calc.py parameter/FLOP/memory calculator`  [INFERRED]
  CONTRIBUTING.md → CHANGELOG.md
- `Pre-registered experiments and decision rules` --references--> `Experiment matrix (13 arms, Tier 1 / Tier 2)`  [INFERRED]
  CONTRIBUTING.md → CHANGELOG.md
- `Experiment matrix (13 arms, Tier 1 / Tier 2)` --references--> `Arm S1 Standard with AttnRes`  [EXTRACTED]
  CHANGELOG.md → docs/04_loop_architecture/DGPT_LOOP_ABLATIONS.md
- `Experiment matrix (13 arms, Tier 1 / Tier 2)` --references--> `Arms L2/L3 restart without and with messages`  [EXTRACTED]
  CHANGELOG.md → docs/04_loop_architecture/DGPT_LOOP_ABLATIONS.md

## Hyperedges (group relationships)
- **Shared layer definition** — concept_gqa, concept_rope, concept_qk_norm, concept_rmsnorm, concept_swiglu [EXTRACTED 1.00]
- **Loop L6 mechanisms** — concept_prelude_core_coda, concept_restart, concept_cross_pass_messages, concept_attention_residuals, concept_pass_embedding [EXTRACTED 1.00]
- **Tokenizer pipeline** — concept_rust_tokenizer, concept_tokenizer_16k, concept_uint16_shards, nanogpt_deterministic_loader [INFERRED 0.85]
- **Cross-pass message machinery** — concept_message_bank, concept_learned_queries, concept_message_gate [EXTRACTED 1.00]
- **Llama-style decoder components** — concept_rope, concept_gqa, concept_rmsnorm, concept_swiglu, concept_qk_norm [EXTRACTED 1.00]
- **Pretraining data mix** — dataset_fineweb_edu_dedup, dataset_cosmopedia_v2, dataset_finemath_4plus [EXTRACTED 1.00]
- **Resumable training across sessions** — concept_checkpoint_system, concept_consumed_windows, decision_d7, concept_watchdog, concept_resume_auto [INFERRED 0.80]
- **Controls for a fair Standard vs Loop comparison** — concept_interleave_schedule, concept_seed_management, concept_global_batch, train_validation_split_splits, pretraining_methodology_no_early_stopping_rationale [INFERRED 0.80]
- **Data preparation chain** — concept_tokenizer, data_preprocessing_pipeline, concept_uint16_shards, concept_data_manifest [INFERRED 0.80]
- **Rust Tokenizer Track TK-M0 to TK-M6** — implementation_milestones_tk_m0, implementation_milestones_tk_m1, implementation_milestones_tk_m2, implementation_milestones_tk_m3, implementation_milestones_tk_m4, implementation_milestones_tk_m5, implementation_milestones_tokenizer_ready [EXTRACTED 1.00]
- **Fair Standard vs Loop Comparison Protocol** — concept_experiment_a, concept_experiment_b, parameter_matched_comparison_decision_rules, statistical_reliability_seed_policy, concept_preregistration [INFERRED 0.85]
- **SFT Chat Pipeline** — concept_sft, dataset_smol_smoltalk, concept_chat_template, concept_assistant_loss_mask, chat_evaluation_evaluation [EXTRACTED 1.00]
- **DGPT Loop added mechanisms** — concept_cross_pass_messages, concept_attention_residuals, concept_pass_embedding, concept_prelude_core_coda [EXTRACTED 1.00]
- **Tokenizer to shards to trainer pipeline** — concept_rust_tokenizer, concept_window_loader, concept_trainer, concept_checkpointing [EXTRACTED 1.00]
- **Shared decoder layer components** — concept_gqa, concept_rope, concept_qk_norm, concept_swiglu, concept_rmsnorm [EXTRACTED 1.00]

## Communities

### Community 0 - "Loop research sources"
Cohesion: 0.05
Nodes (55): Rationale: Block AttnRes with 4-layer blocks recovers most gains, Zero-init pseudo-queries with fp32 depth softmax, Attention Residuals (Kimi Team, arXiv:2603.15031), Huginn recurrent-depth (arXiv:2502.05171), Inkling 2 Mini (announcement, card, config), MobileLLM (arXiv:2402.14905), NVIDIA NeMo AutoModel inkling2 docs, Parcae: Stable Looped Language Models (arXiv:2604.12946) (+47 more)

### Community 1 - "Standard architecture & precision"
Cohesion: 0.08
Nodes (43): Activation checkpointing fallback, Standard attention block (GQA+QK-norm+RoPE+SDPA), Init std 0.02/sqrt(2*32) for repeated layers, DGPT Standard (S0, 16 layers, 30.29M), fp16 autocast with GradScaler, fp16 autocast + GradScaler on 2 x T4, Global batch 128 x 1,024, Grouped-query attention (6 Q / 2 KV) (+35 more)

### Community 2 - "Tokenizer & post-training"
Cohesion: 0.06
Nodes (37): Changelog 2026-12-28: Rust tokenizer integration, Why smol-smoltalk over full SmolTalk (fits 30M), Chat Evaluation, Format Compliance Gate (>= 90%), 13-gram Decontamination, Byte-level BPE, 16,384 vocabulary, Kaggle GPU smoke tests (Phase 2), Model unit tests (param counts, causality, closed gate, checkpoint) (+29 more)

### Community 3 - "Checkpointing & artifacts"
Cohesion: 0.07
Nodes (35): Checkpoint acceptance tests, Atomic write protocol (tmp, fsync, os.replace, LATEST), Atomic verified checkpoint system, Crash-safe Checkpointing, Data manifest with SHA-256, Experiment record (record.json), Private HF Hub Checkpoint Mirror, Deterministic window interleave schedule (+27 more)

### Community 4 - "Optimizer, schedule & compute"
Cohesion: 0.09
Nodes (33): SmolLM2 paper and official 135M config, WSD scaling laws (arXiv:2405.18392), Compute budget 36-91 GPU-hours (all tiers), Priority order if budget is tight, AdamW parameter groups, consumed_windows data position, DDP over 2 T4s, Loop config YAML (dgpt_loop_30m, micro-batch 8) (+25 more)

### Community 5 - "Data pipeline & licensing"
Cohesion: 0.11
Nodes (30): Data licence audit (ODC-By, CommonCrawl ToU), Data loader (shifted targets), Pretraining data mix 80/15/5, 13-gram benchmark decontamination, Exact SHA-256 cross-source dedup before split, Zero-shot benchmarks (BLiMP, HellaSwag, ARC-Easy, PIQA, LAMBADA), Exact dedup (SHA-256 of normalised text), Apache-2.0 release with data attribution; private shards (+22 more)

### Community 6 - "Evaluation metrics & ceilings"
Cohesion: 0.09
Nodes (24): Gap-closed Metric (Parcae), R32 Untied 32-layer Standard (sharing ceiling), S0 at 2.24B tokens (equal-compute), Why MMLU/GSM8K excluded and benchmarks are secondary (near chance at 30M), Zero-shot Suite (BLiMP, HellaSwag, ARC-Easy, PIQA, LAMBADA, WinoGrande), Arm S0 Standard baseline, Validation Bits per Byte (primary metric), Parameter-matched (A) and compute-matched (B) comparisons (+16 more)

### Community 7 - "Phase 0 governance"
Cohesion: 0.1
Nodes (23): Changelog 2026-12-25: Phase 0 release and corrections, Phase 0 approval checklist (gates Phase 1), Arm L1 plain carry (L1b Parcae variant), Arm R32 untied 32-layer ceiling, Validation bits per byte on frozen 10M-token set, Calculator report (params, FLOPs, memory, budget), Cross-document consistency audit, Decision record template (+15 more)

### Community 8 - "Reference audits & hardware"
Cohesion: 0.09
Nodes (22): Reference model comparison matrix, Compute feasibility: GPU-hours, not memory, bind, OpenMythos defects (double-counted residual, missing GradScaler), 2 x NVIDIA T4 (fp16, no bf16 or FlashAttention-2), Warmup-Stable-Decay LR schedule (1-sqrt, last 20%), Claim labels (Verified/Finding/Proposal/Estimate/Hypothesis/Open), D4: defer MoE, MLA, ACT, depth-LoRA, sliding window, MTP, variable passes, D6: staged token budgets (20M to 6B) (+14 more)

### Community 9 - "Calculator code"
Cohesion: 0.21
Nodes (19): act_bytes_per_token_per_app(), arms(), chinchilla_loss(), count(), deep_merge(), flops_per_token(), fmt(), hours() (+11 more)

### Community 10 - "Loss, generation & KV cache"
Cohesion: 0.14
Nodes (20): Assistant-only Loss Mask, Cached vs uncached equality tests, Causality perturbation test, ChatML Chat Template, Chunked softcap cross-entropy loss (bits per byte), Generation (KV cache, sampling), KV cache, Logit softcap 30 (+12 more)

### Community 11 - "Ablation study plan"
Cohesion: 0.11
Nodes (19): Limitation: one seed per pilot, one LR per family, Ablation Study Plan, Tier 1 Loop Pilots (L1,L3,L5,L6,L7), L2 Restart Loop without Communication, Chinchilla (arXiv:2203.15556), Arm L6 current Loop candidate, Bits per byte evaluation metric, Chinchilla compute-optimal scaling law (+11 more)

### Community 12 - "Implementation milestones"
Cohesion: 0.11
Nodes (19): Acceptance Criteria (FR/NFR tests), test_shared_registration / param counts, M1 Shared Layer and Configs, M2 Standard Model, M3 Loop Model, all arms, M4 Data Pipeline (Python), M5 Trainer and Checkpointing, M6 Evaluation (+11 more)

### Community 13 - "Doc validation scripts"
Cohesion: 0.43
Nodes (6): check_content(), check_links(), check_mermaid(), main(), md_files(), run()

### Community 14 - "Index builder script"
Cohesion: 0.7
Nodes (4): build_index(), build_manifest(), files(), summary()

### Community 15 - "Mermaid parser"
Cohesion: 1.0
Nodes (0): 

## Ambiguous Edges - Review These
- `D8: DPO deferred until SFT passes` → `UltraFeedback DPO data (deferred)`  [AMBIGUOUS]
  references/bibliography.md · relation: conceptually_related_to

## Knowledge Gaps
- **123 isolated node(s):** `Forward FLOPs/token = 2 x matmul params per layer application     + causal atten`, `Bytes saved for backward per token per layer application under fp16 autocast wit`, `Claim labels (Verified/Finding/Proposal/Estimate/Hypothesis/Open)`, `Phase gates`, `DL-04: Loop micro-batch 8, Standard 16` (+118 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `Mermaid parser`** (1 nodes): `parse_mermaid.mjs`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `D8: DPO deferred until SFT passes` and `UltraFeedback DPO data (deferred)`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **Why does `DGPT Loop candidate L6 (4/8x3/4, 30.74M)` connect `Loop research sources` to `Standard architecture & precision`, `Optimizer, schedule & compute`, `Phase 0 governance`, `Reference audits & hardware`, `Loss, generation & KV cache`, `Ablation study plan`?**
  _High betweenness centrality (0.191) - this node is a cross-community bridge._
- **Why does `DGPT Standard (S0, 16 layers, 30.29M)` connect `Standard architecture & precision` to `Loop research sources`, `Checkpointing & artifacts`, `Optimizer, schedule & compute`, `Evaluation metrics & ceilings`, `Phase 0 governance`, `Reference audits & hardware`, `Loss, generation & KV cache`?**
  _High betweenness centrality (0.179) - this node is a cross-community bridge._
- **Why does `SmolLM2-135M reference model` connect `Standard architecture & precision` to `Tokenizer & post-training`, `Optimizer, schedule & compute`, `Data pipeline & licensing`, `Phase 0 governance`?**
  _High betweenness centrality (0.085) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `Attention Residuals (Block AttnRes)` (e.g. with `RMSNorm` and `Learned-query read-out`) actually correct?**
  _`Attention Residuals (Block AttnRes)` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Forward FLOPs/token = 2 x matmul params per layer application     + causal atten`, `Bytes saved for backward per token per layer application under fp16 autocast wit`, `Claim labels (Verified/Finding/Proposal/Estimate/Hypothesis/Open)` to the rest of the system?**
  _123 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Loop research sources` be split into smaller, more focused modules?**
  _Cohesion score 0.05 - nodes in this community are weakly interconnected._