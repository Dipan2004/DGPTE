# DGPT Phase 0 Documentation Index

102 Markdown documents. Regenerate with `python scripts/build_index_and_manifest.py`.

## Root

| Document | Summary |
|---|---|
| [Changelog](CHANGELOG.md) | All dates are 2026 (Asia/Calcutta). |
| [Contributing to DGPT](CONTRIBUTING.md) | 1. |
| [Phase 0 Status](PHASE_0_STATUS.md) | Status: COMPLETE WITH UNRESOLVED ITEMS. |
| [DGPT (Dipan GPT) — Phase 0 Research Repository](README.md) | DGPT studies one question: can a shared-weight looping Transformer (DGPT Loop) beat a conventional decoder-only Transformer (DGPT Standard) at a comparable parameter count and training budget? |

## Reports

| Document | Summary |
|---|---|
| [Architecture Comparison: DGPT Standard vs DGPT Loop](reports/ARCHITECTURE_COMPARISON.md) | All numbers from `research/calculations/dgpt_calc.py` (estimates where marked). |
| [Compute Feasibility Report](reports/COMPUTE_FEASIBILITY_REPORT.md) | Conclusion: the 30M study is feasible on 2 x T4 within about 1-3 weeks of an assumed 30 GPU-hour weekly Kaggle quota. |
| [Cross-Document Consistency Audit](reports/CONSISTENCY_AUDIT_REPORT.md) | Date: 2026-12-25 · Method: automated checks (`scripts/validation/run_all_checks.py`) plus a manual read of every number against `research/calculations/outputs/calc_report.txt` and the YAML configs. |
| [DGPT Phase 0 Final Research Report](reports/DGPT_PHASE0_FINAL_RESEARCH_REPORT.md) | Date: 2026-12-25 · Status: COMPLETE WITH UNRESOLVED ITEMS · Nothing has been implemented or trained. |
| [Phase 0 Approval Checklist](reports/PHASE_0_APPROVAL_CHECKLIST.md) | Phase 0 status: COMPLETE WITH UNRESOLVED ITEMS. |
| [S0 vs L6 Comparative Analysis](reports/S0_L6_COMPARATIVE_ANALYSIS.md) | Phase 1 (2026-12-29): measured 20M-token T4 pilot, profiling and evaluation of S0 and L6; two methodology defects found. |
| [Research Gap and Optimisation Study](reports/DGPT_RESEARCH_GAP_AND_OPTIMISATION_STUDY.md) | Phase 1 (2026-12-29): which current problems Phase 0 already solved; Inkling 2 Mini from NeMo source; AttnRes two-phase computation; ranked L6 optimisation roadmap. |

## 01 Project foundation

| Document | Summary |
|---|---|
| [DGPT Decision Log](docs/01_project_foundation/DGPT_DECISION_LOG.md) | Each entry: ID · decision · status · reason · alternative · evidence · validating experiment. |
| [DGPT Glossary](docs/01_project_foundation/DGPT_GLOSSARY.md) |  |
| [DGPT Project Overview](docs/01_project_foundation/DGPT_PROJECT_OVERVIEW.md) | State what DGPT is, the research question, the two models and how the project is organised. |
| [DGPT Requirements](docs/01_project_foundation/DGPT_REQUIREMENTS.md) | Testable requirements for Phases 1-6. |
| [DGPT Roadmap](docs/01_project_foundation/DGPT_ROADMAP.md) | Phases, their gates and estimated cost. |
| [Phase 0 Scope](docs/01_project_foundation/PHASE_0_SCOPE.md) |  |

## 02 Research

| Document | Summary |
|---|---|
| [Attention Residuals Research](docs/02_research/ATTENTION_RESIDUALS_RESEARCH.md) | Explain Attention Residuals (AttnRes), assess them at 30M scale, and fix how DGPT tests them. |
| [Huginn and Universal Transformers](docs/02_research/HUGGIN_AND_UNIVERSAL_TRANSFORMERS.md) | Summarise the two earliest and largest demonstrations of shared-weight depth recurrence and extract what applies to DGPT Loop. |
| [Inkling 2 Mini Technical Audit](docs/02_research/INKLING2_TECHNICAL_AUDIT.md) | Establish exactly what is known, and what is not, about Inkling 2 Mini's looping architecture, so DGPT Loop never presents a guess as a reproduction. |
| [nanoGPT Technical Audit for DGPT](docs/02_research/NANOGPT_TECHNICAL_AUDIT.md) | How to read this document. |
| [Parcae Research](docs/02_research/PARCAE_RESEARCH.md) | Record Parcae's stability method and results, and define DGPT's Parcae-style arm (L1b). |
| [Recurrent and Shared-Weight Transformer Research](docs/02_research/RECURRENT_TRANSFORMER_RESEARCH.md) | Summarise the evidence on shared-weight depth recurrence relevant to a 30M model, and record which mechanisms DGPT Loop tests. |
| [Research Comparison Matrix](docs/02_research/RESEARCH_COMPARISON_MATRIX.md) | Side-by-side comparison of the reference models and DGPT's two proposals. |
| [Research Gaps and Unverified Claims](docs/02_research/RESEARCH_GAPS_AND_UNVERIFIED_CLAIMS.md) | One place for everything DGPT does not know, cannot verify, or found wrong. |
| [DGPT Research References](docs/02_research/RESEARCH_REFERENCES.md) | The research map: what each source establishes, how far it was verified and where DGPT uses it. |
| [Scaling Laws Research](docs/02_research/SCALING_LAWS_RESEARCH.md) | Use scaling-law evidence to set realistic token budgets, to interpret a 1.5% parameter gap, and to frame what a 30M result can and cannot say. |
| [SmolLM2 Technical Audit](docs/02_research/SMOLLM2_TECHNICAL_AUDIT.md) | Extract what DGPT Standard should adopt from SmolLM2, with each value traced to a source and its verification level. |

## 03 Standard architecture

| Document | Summary |
|---|---|
| [DGPT Standard Architecture](docs/03_standard_architecture/DGPT_STANDARD_ARCHITECTURE.md) | Specify the proposed DGPT Standard (arm S0): a 16-layer, 384-wide Llama-style decoder with 30,292,352 parameters. |
| [DGPT Standard Attention Design](docs/03_standard_architecture/DGPT_STANDARD_ATTENTION_DESIGN.md) | Specify the attention block and justify GQA + QK-norm + RoPE + SDPA on T4. |
| [DGPT Standard Configuration](docs/03_standard_architecture/DGPT_STANDARD_CONFIG.md) | Human-readable mirror of `configs/standard/dgpt_standard_30m.yaml`. |
| [DGPT Standard Forward Pass](docs/03_standard_architecture/DGPT_STANDARD_FORWARD_PASS.md) | Tensor-level specification of the forward pass, so the implementation can be checked line by line. |
| [DGPT Standard Inference Design](docs/03_standard_architecture/DGPT_STANDARD_INFERENCE_DESIGN.md) | Specify generation with a KV cache, the sampling options and the equality tests that guard it. |
| [DGPT Standard Initialization](docs/03_standard_architecture/DGPT_STANDARD_INITIALIZATION.md) | Specify weight initialisation and the checks that confirm it. |
| [DGPT Standard Parameter Budget](docs/03_standard_architecture/DGPT_STANDARD_PARAMETER_BUDGET.md) | Exact, hand-checkable parameter count for S0, computed independently by `research/calculations/dgpt_calc.py` (which first reproduces SmolLM2-135M's published 134,515,008). |

## 04 Loop architecture

| Document | Summary |
|---|---|
| [DGPT Attention Residuals (Loop and Standard)](docs/04_loop_architecture/DGPT_ATTENTION_RESIDUALS.md) | Specify exactly how Block Attention Residuals are wired in DGPT, including across passes. |
| [DGPT Cross-Pass Communication](docs/04_loop_architecture/DGPT_CROSS_PASS_COMMUNICATION.md) | Specify how information moves between passes in DGPT Loop: the bank, the learned-query read-out, the gated injection and the alternatives they are tested against. |
| [DGPT Loop Ablations (Experiment Matrix)](docs/04_loop_architecture/DGPT_LOOP_ABLATIONS.md) | Define every Loop experiment with its hypothesis, what changes, what stays fixed, parameter count, compute, metrics, success criterion and how to read a failure. |
| [DGPT Loop Architecture](docs/04_loop_architecture/DGPT_LOOP_ARCHITECTURE.md) | Specify the DGPT Loop family and its current candidate L6: the same 16 layer definitions as DGPT Standard, scheduled as 4 prelude + 8 shared core layers x 3 passes + 4 coda (32 layer applications), with restart-from-prelude passes, gated cross-pass messages, Block Attention Residuals and a pass embedding. |
| [DGPT Loop Configuration](docs/04_loop_architecture/DGPT_LOOP_CONFIG.md) | Human-readable mirror of `configs/loop/dgpt_loop_30m.yaml` (arm L6) and of the Loop arms in `configs/experiment_matrix.yaml`. |
| [DGPT Loop Forward Pass](docs/04_loop_architecture/DGPT_LOOP_FORWARD_PASS.md) | Tensor-level forward pass for L6 and the per-arm differences. |
| [DGPT Loop Inference Design](docs/04_loop_architecture/DGPT_LOOP_INFERENCE_DESIGN.md) | Specify cached generation for the Loop, its cost relative to Standard, and how pass counts behave at inference. |
| [DGPT Loop Parameter Budget](docs/04_loop_architecture/DGPT_LOOP_PARAMETER_BUDGET.md) | Exact parameter accounting for L6 and every Loop arm, separating the four counts that are easy to confuse, and stating what would be needed for an exact parameter match. |
| [DGPT Loop Stability](docs/04_loop_architecture/DGPT_LOOP_STABILITY.md) | List how a 3-pass shared-weight model can fail in training, the design measures against each failure, and the monitoring that detects it. |

## 05 Data engineering

| Document | Summary |
|---|---|
| [Dataset Selection](docs/05_data_engineering/DATASET_SELECTION.md) | Choose pretraining datasets for a 30M model trained from scratch on Kaggle, with each claim traced to the dataset card. |
| [Data Deduplication](docs/05_data_engineering/DATA_DEDUPLICATION.md) | State what deduplication is inherited from upstream and what DGPT adds. |
| [Data Licence Audit](docs/05_data_engineering/DATA_LICENSE_AUDIT.md) | Record the licence of every dataset DGPT may use and the obligations that follow. |
| [Data Mixture Strategy](docs/05_data_engineering/DATA_MIXTURE_STRATEGY.md) | Fix the token mixture and how it is sampled, so every arm sees identical data. |
| [Data Preprocessing](docs/05_data_engineering/DATA_PREPROCESSING.md) | The pipeline from Hugging Face datasets to verified uint16 shards, designed to run in Kaggle CPU sessions so it does not consume GPU quota. |
| [Data Quality and Filtering](docs/05_data_engineering/DATA_QUALITY_AND_FILTERING.md) | Record the quality filters applied upstream and the light filters DGPT adds. |
| [Data Storage Format](docs/05_data_engineering/DATA_STORAGE_FORMAT.md) | Specify on-disk format, sample indexing and storage locations so data position is resumable and identical for every arm. |
| [Rust Tokenizer Evaluation](docs/05_data_engineering/RUST_TOKENIZER_EVALUATION.md) | Choose the Rust architecture for the DGPT tokenizer from measurements, not assumptions. |
| [Tokenizer Design](docs/05_data_engineering/TOKENIZER_DESIGN.md) | Specify the shared DGPT tokenizer, justify its vocabulary size, and fix its Rust-first implementation and data pipeline. |
| [Train / Validation / Test Split](docs/05_data_engineering/TRAIN_VALIDATION_SPLIT.md) | Define the held-out sets every comparison uses, and how they are protected. |

## 06 Training

| Document | Summary |
|---|---|
| [Checkpoint and Resume](docs/06_training/CHECKPOINT_AND_RESUME.md) | A checkpoint system that survives a Kaggle session dying at any moment and resumes bit-exactly in data order. |
| [Loss and Evaluation During Training](docs/06_training/LOSS_AND_EVALUATION.md) | Define the training loss and the in-training evaluation metrics. |
| [Mixed Precision Strategy](docs/06_training/MIXED_PRECISION_STRATEGY.md) | Specify fp16 training on T4 safely. |
| [Optimizer and Scheduler](docs/06_training/OPTIMIZER_AND_SCHEDULER.md) | Specify AdamW parameter groups and compare WSD with cosine. |
| [Pretraining Methodology](docs/06_training/PRETRAINING_METHODOLOGY.md) | How both models are pretrained: one trainer, one recipe, only the `model` block differs. |
| [Reproducibility](docs/06_training/REPRODUCIBILITY.md) | Make every run reproducible from its record: same config + commit + data + seed → same data order and, within floating-point nondeterminism, the same curve. |
| [Token Budget and Training Stages](docs/06_training/TOKEN_BUDGET_AND_TRAINING_STAGES.md) | Stage the token budget against real compute, rather than assuming a large budget is feasible. |
| [Training Failure Recovery](docs/06_training/TRAINING_FAILURE_RECOVERY.md) | What the trainer and the operator do for each kind of failure. |
| [Training Hyperparameters](docs/06_training/TRAINING_HYPERPARAMETERS.md) | Every training hyperparameter with its value, source and reason. |

## 07 Infrastructure

| Document | Summary |
|---|---|
| [Compute Budget](docs/07_infrastructure/COMPUTE_BUDGET.md) | Total GPU-hours for the Phase 2-6 study, by item, from `dgpt_calc.py` (estimates; assumptions in `FLOPS_AND_THROUGHPUT_ESTIMATES.md`). |
| [Distributed Training](docs/07_infrastructure/DISTRIBUTED_TRAINING.md) | Decide how to use two T4s. |
| [FLOPs and Throughput Estimates](docs/07_infrastructure/FLOPS_AND_THROUGHPUT_ESTIMATES.md) | Per-token FLOPs (exact under stated conventions) and throughput (estimated from an assumed utilisation band). |
| [GPU Memory Estimates](docs/07_infrastructure/GPU_MEMORY_ESTIMATES.md) | Estimate peak training memory per T4, component by component, so micro-batch sizes are chosen before the first run. |
| [Kaggle Hardware Audit](docs/07_infrastructure/KAGGLE_HARDWARE_AUDIT.md) | Record what is known about the Kaggle environment and how firmly, so plans do not rest on unverified limits. |
| [Session Interruption Strategy](docs/07_infrastructure/SESSION_INTERRUPTION_STRATEGY.md) | Lose at most ~10 minutes of work when a Kaggle session ends, whether planned (12 h limit) or not. |
| [Storage and Artifact Management](docs/07_infrastructure/STORAGE_AND_ARTIFACT_MANAGEMENT.md) | Where each artifact lives, what must be backed up outside Kaggle, and retention. |
| [T4 Compatibility](docs/07_infrastructure/T4_COMPATIBILITY.md) | Feature-by-feature compatibility of the DGPT design with the NVIDIA T4 (Turing, compute capability 7.5). |
| [VS Code and Kaggle Workflow](docs/07_infrastructure/VS_CODE_KAGGLE_WORKFLOW.md) | A practical workflow for developing locally in VS Code and running on Kaggle, using only mechanisms that are standard: git, the Kaggle web UI and (optionally) the official Kaggle CLI. |

## 08 Evaluation

| Document | Summary |
|---|---|
| [Ablation Study Plan](docs/08_evaluation/ABLATION_STUDY_PLAN.md) | The order in which arms run, how pilot results select finalists, and what each comparison isolates. |
| [Baseline Models](docs/08_evaluation/BASELINE_MODELS.md) | Define the baselines that bracket any Loop result. |
| [Benchmark Selection](docs/08_evaluation/BENCHMARK_SELECTION.md) | Choose zero-shot benchmarks that can show any signal at 30M parameters, with chance levels and the precision each can deliver. |
| [Evaluation Framework](docs/08_evaluation/EVALUATION_FRAMEWORK.md) | How DGPT measures model quality and decides whether DGPT Loop beats DGPT Standard. |
| [Experiment Tracking](docs/08_evaluation/EXPERIMENT_TRACKING.md) | Every run, including failed ones, is recorded in a form that can be audited and reproduced. |
| [Parameter-Matched and Compute-Matched Comparison](docs/08_evaluation/PARAMETER_MATCHED_COMPARISON.md) | Define "comparable" precisely and fix the decision rules before any run. |
| [Statistical Reliability](docs/08_evaluation/STATISTICAL_RELIABILITY.md) | How DGPT separates real differences from noise with only a few runs. |
| [Training Curves and Metrics](docs/08_evaluation/TRAINING_CURVES_AND_METRICS.md) | What is logged during training and which plots are produced, so arms can be compared on more than final numbers. |

## 09 Post-training

| Document | Summary |
|---|---|
| [Chat Dataset Selection](docs/09_post_training/CHAT_DATASET_SELECTION.md) | Select SFT (and later preference) data appropriate for a 30M model. |
| [Chat Evaluation](docs/09_post_training/CHAT_EVALUATION.md) | Evaluate chat models in ways that give signal at 30M, without paid APIs. |
| [Chat Template Specification](docs/09_post_training/CHAT_TEMPLATE_SPECIFICATION.md) | The exact conversation format, its special tokens and loss masking. |
| [DPO and Alignment Roadmap](docs/09_post_training/DPO_AND_ALIGNMENT_ROADMAP.md) | Explain why preference optimisation is deferred and when it would be worth one experiment. |
| [Instruction Tuning](docs/09_post_training/INSTRUCTION_TUNING.md) | Practical details of turning each base model into an instruction-following model, and what to expect at 30M. |
| [SFT Strategy](docs/09_post_training/SFT_STRATEGY.md) | How the pretrained base models become chat models, and how the four stages differ. |

## 10 Implementation blueprint

| Document | Summary |
|---|---|
| [Acceptance Criteria](docs/10_implementation_blueprint/ACCEPTANCE_CRITERIA.md) | Objective pass/fail criteria for the implementation, mapped to `../01_project_foundation/DGPT_REQUIREMENTS.md`. |
| [Implementation Milestones](docs/10_implementation_blueprint/IMPLEMENTATION_MILESTONES.md) | Ordered milestones after Phase 0 approval, each with a deliverable and an exit check. |
| [Implementation Risks](docs/10_implementation_blueprint/IMPLEMENTATION_RISKS.md) |  |
| [Inference and Generation](docs/10_implementation_blueprint/INFERENCE_AND_GENERATION.md) | Specify the generation API and CLI for both models (base and chat). |
| [Model Serialization](docs/10_implementation_blueprint/MODEL_SERIALIZATION.md) | How weights and training state are stored, for checkpoints and for releases. |
| [Module Specifications](docs/10_implementation_blueprint/MODULE_SPECIFICATIONS.md) | Responsibilities, interfaces and tensor shapes for every module to be implemented. |
| [Repository Structure (Phase 1 onward)](docs/10_implementation_blueprint/REPOSITORY_STRUCTURE.md) | Where implementation code will live, extending this Phase 0 repository without moving its documents. |
| [System Design](docs/10_implementation_blueprint/SYSTEM_DESIGN.md) | The components to be implemented in Phases 1-2 and how they connect. |
| [Testing Strategy](docs/10_implementation_blueprint/TESTING_STRATEGY.md) | Tests that must exist and pass before any GPU time is spent, plus the Kaggle smoke tests. |

## Research notes and calculations

| Document | Summary |
|---|---|
| [Calculations](research/calculations/README.md) | `dgpt_calc.py` produces every planned number in the documentation from the YAML configs. |
| [Source note: historical material (OpenMythos, nanoGPT, earlier 28M experiment)](research/source_notes/historical_material_notes.md) |  |
| [Source note: Inkling 2 Mini message mechanism (NeMo AutoModel docs)](research/source_notes/inkling2_nemo_message_notes.md) |  |
| [Source note: Kaggle environment](research/source_notes/kaggle_environment.md) |  |
| [Source note: SmolLM2-135M official training configuration](research/source_notes/smollm2_official_config_notes.md) |  |

## Templates

| Document | Summary |
|---|---|
| [Decision record: <ID> <short title>](templates/decision_record_template.md) |  |
| [Experiment: <arm> <stage> seed <k>](templates/experiment_template.md) |  |
| [Source note: <topic>](templates/research_note_template.md) |  |

## References

| Document | Summary |
|---|---|
| [DGPT Bibliography](references/bibliography.md) | Access dates are the dates the source was opened during Phase 0 research (2026-12-24 to 2026-12-25). |

