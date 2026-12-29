# DGPT Research References

## Purpose
The research map: what each source establishes, how far it was verified and where DGPT uses it. The citable list with URLs and dates is `../../references/bibliography.md`; this document adds the interpretation.

## Verification levels
- **Primary-opened**: the original page or code was read.
- **Primary-summarised**: the original was read through a fetch tool that returns a summary. Values are trustworthy for design, but must be re-checked against the original before any publication.
- **Secondary**: third-party analysis; never sole evidence for a decision.
- **Not opened**: cited for background only.

## Source map

| Key | What it establishes for DGPT | Verification | Used in |
|---|---|---|---|
| NANOGPT | Minimal GPT training loop, AMP handling, checkpoint pitfalls | Code inspected | `NANOGPT_TECHNICAL_AUDIT.md`, `06_training` |
| OPENMYTHOS | Speculative loop model; reusable ideas; 15 defects | Code inspected | `RECURRENT_TRANSFORMER_RESEARCH.md` |
| SMOLLM2 (+ configs, nanotron ckpt) | Small-model architecture, WSD, data-centric training, SFT/DPO recipe | Primary-summarised; official 135M config checked | `SMOLLM2_TECHNICAL_AUDIT.md`, `03_standard_architecture` |
| SMOLVLM, SMOLVLM-500M | 93M SigLIP encoder + SmolLM2-360M; Phase 7 only | Primary-summarised | `DGPT_ROADMAP.md` |
| INK-ANN, INK-CARD, INK-CONFIG, INK-REPO | Inkling 2 Mini layout, passes, gate behaviour, AttnRes use, config values; no modeling code shipped | Primary-summarised (config values); file list opened | `INKLING2_TECHNICAL_AUDIT.md` |
| NEMO-INK-LAYERS, NEMO-INK-MODEL | Third-party (NVIDIA) implementation API: MessageController, MessageQueries, bank of residual blocks, 4 queries for Q/K/V/MoE inputs | Primary-summarised docs; source code not read | `INKLING2_TECHNICAL_AUDIT.md`, `DGPT_CROSS_PASS_COMMUNICATION.md` |
| ATTNRES, ATTNRES-REPO | Depth-wise softmax residuals; Block variant; ~8 blocks recover most gains; keys RMS-normalised | Abstract + repo README summarised | `ATTENTION_RESIDUALS_RESEARCH.md` |
| PARCAE | Stable looped training via constrained diagonal injection; prelude norm; parameter-matched gains that shrink with scale | Primary-summarised (tables not re-checked against PDF) | `PARCAE_RESEARCH.md` |
| UT | Weight-shared depth recurrence with per-position halting; Turing-completeness claim | Abstract opened | `HUGGIN_AND_UNIVERSAL_TRANSFORMERS.md` |
| HUGINN | Recurrent-depth LM at 3.5B / 800B tokens; test-time iteration gains on reasoning | Abstract opened | `HUGGIN_AND_UNIVERSAL_TRANSFORMERS.md` |
| MOBILELLM | Depth over width below 1B; block-wise sharing +0.7/0.8 points at 125M/350M | Abstract opened | `RECURRENT_TRANSFORMER_RESEARCH.md` |
| RRT | Layer-wise LoRA relaxes weight sharing; strongest when converting pretrained models | Abstract opened | `RECURRENT_TRANSFORMER_RESEARCH.md` |
| ISODEPTH | Iso-parameter vs iso-depth looped scaling laws answer different questions | Search snippet only | `SCALING_LAWS_RESEARCH.md` |
| CHINCHILLA | Parameters and tokens should scale together for compute-optimal training | Abstract opened | `SCALING_LAWS_RESEARCH.md` |
| WSD | Constant LR + cooldown matches cosine; 1-sqrt cooldown beats linear | Abstract + captions opened | `OPTIMIZER_AND_SCHEDULER.md` |
| FA-REPO, TORCH-SDPA, T4-SPEC | No FlashAttention-2 or bf16 on Turing; SDPA GQA support; T4 = 65 TFLOPS fp16, 16 GB | Primary-summarised | `T4_COMPATIBILITY.md` |
| FINEWEB-EDU, SMOLLM-CORPUS, FINEMATH, SMOL-SMOLTALK | Licences, sizes, construction | Primary-summarised cards | `05_data_engineering`, `09_post_training` |
| TRL-SFT | `assistant_only_loss` requires `{% generation %}` chat templates | Docs | `SFT_STRATEGY.md` |
| KAGGLE-LIMITS | ~30 GPU h/week, 12 h sessions, 20 GB saved output | Secondary only | `KAGGLE_HARDWARE_AUDIT.md` |

## Corrections to the two input documents
| Input claim | Status after Phase 0 |
|---|---|
| (RESEARCH_REFERENCES v1) Inkling "2 learned queries per core layer" | Conflicting: NeMo `layers` docs say 2 per core layer; NeMo `model` docs say this layer's queries are `[4, hidden]` for attention Q, K, V and MoE inputs. Unresolved. |
| (v1) Universal Transformers "cited as background, not reopened" | Abstract now opened; claims confirmed. |
| (v1) Raschka lists AttnRes only as a related concept | Still true; the announcement and config confirm AttnRes is used. No conflict in substance. |
| (NANOGPT audit) SmolLM2 135M training values | Now confirmed from the official nanotron config; weight decay is 0.01, not stated before. |
| (Both) FlashAttention on Turing via a blog | Superseded by the official flash-attention README. |

## Disagreements between sources
| Topic | Source A | Source B | Resolution |
|---|---|---|---|
| Inkling message queries per layer | 2 (NEMO-INK-LAYERS `MessageQueries`) | 4: Q, K, V, MoE inputs (NEMO-INK-MODEL `forward` docstring) | Open. DGPT tests 2 sites (L6) and 4 sites (L9). |
| Where Inkling messages merge | "Merged with the prelude output through a learned gate" (INK-ANN, via summary) | Per-layer controller on "one layer input" (NEMO-INK-LAYERS) | Open. Both can be true (per-layer merge into states that started from the prelude output). |
| SmolLM2-135M RoPE theta | 10,000 (nanotron pretraining config) | 100,000 (HF config.json) | Likely context extension; DGPT uses 10,000 at 1,024 context. |
| AttnRes overhead | ~4% train / 2% inference (RASCHKA-ATTNRES) | "marginal overhead", no numbers (ATTNRES-REPO) | Treat the numbers as secondary; DGPT measures its own. |
