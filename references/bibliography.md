# DGPT Bibliography

Access dates are the dates the source was opened during Phase 0 research (2026-12-24 to 2026-12-25). "Status" says how the source was used: **opened** (read directly), **summary** (read through a fetch tool that returns a model-written summary; numbers should be re-checked against the original before publication), **code** (source inspected locally), **not opened**.

Keys are used across documents as `[KEY]`.

## Papers

| Key | Reference | Published | Status |
|---|---|---|---|
| CHINCHILLA | Hoffmann et al., *Training Compute-Optimal Large Language Models*, arXiv:2203.15556 — https://arxiv.org/abs/2203.15556 | 2022-03-29 | opened (abstract) |
| SMOLLM2 | Ben Allal et al., *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model*, arXiv:2502.02737 — https://arxiv.org/abs/2502.02737 | 2025-02-04 | summary |
| SMOLVLM | Marafioti et al., *SmolVLM*, arXiv:2504.05299 — https://arxiv.org/abs/2504.05299 | 2025-04 | summary |
| MOBILELLM | Liu et al., *MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases*, ICML 2024, arXiv:2402.14905 — https://arxiv.org/abs/2402.14905 | 2024-02-22 | opened (abstract) |
| UT | Dehghani et al., *Universal Transformers*, arXiv:1807.03819 — https://arxiv.org/abs/1807.03819 | 2018-07-10 (v3 2019-03-05) | opened (abstract) |
| HUGINN | Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*, arXiv:2502.05171, NeurIPS 2025 — https://arxiv.org/abs/2502.05171 | 2025-02-07 | opened (abstract) |
| PARCAE | Prairie et al., *Parcae: Scaling Laws For Stable Looped Language Models*, arXiv:2604.12946 — https://arxiv.org/abs/2604.12946 | 2026-04-14 | summary (tables not re-checked against PDF) |
| ISODEPTH | *How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models*, arXiv:2604.21106 — https://arxiv.org/pdf/2604.21106 | 2026-04 | search snippet only |
| RRT | Bae et al., *Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA*, ICLR 2025, arXiv:2410.20672 — https://arxiv.org/abs/2410.20672 | 2024-10-28 | opened (abstract) |
| ATTNRES | Kimi Team, *Attention Residuals*, arXiv:2603.15031 — https://arxiv.org/abs/2603.15031 | 2026-03-16 | opened (abstract) |
| WSD | Hägele et al., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*, NeurIPS 2024, arXiv:2405.18392 — https://arxiv.org/abs/2405.18392 | 2024-05-28 | opened (abstract + figure captions) |
| FA | Dao et al., *FlashAttention*, arXiv:2205.14135 — https://arxiv.org/abs/2205.14135 | 2022-05 | opened (T4 section snippet) |

## Model cards, configs, official repositories

| Key | Reference | Date | Status |
|---|---|---|---|
| NANOGPT | karpathy/nanoGPT (supplied zip, MIT) — https://github.com/karpathy/nanoGPT | 2022-2025 (README marks it deprecated, Nov 2025) | code |
| HF-TOKENIZERS-RS | Hugging Face `tokenizers` Rust crate 1.0.1 (inference only; crate docs point training to `tk-train`) and 0.22.2 (last release with the stable trainer), Apache-2.0 — https://crates.io/crates/tokenizers · https://github.com/huggingface/tokenizers | 1.0.1 / 0.22.2; opened 2026-12-28 | code (crate source and `lib.rs` docs read from the crates.io registry; benchmarked) |
| TK-TRAIN | `tk-train` crate 0.1.1, training half of 🤗 Tokenizers, Apache-2.0 — https://crates.io/crates/tk-train | 0.1.1; opened 2026-12-28 | code (API read; not benchmarked) |
| PYO3 | PyO3 0.30.1 (Rust bindings for Python, MIT OR Apache-2.0) — https://github.com/pyo3/pyo3 · maturin 1.17.1 (build tool) — https://github.com/PyO3/maturin | opened 2026-12-28 (registry metadata) | metadata only |
| FANCY-REGEX / RAYON | fancy-regex 0.22.0 (MIT), rayon 1.12.0 (MIT OR Apache-2.0), used by the option B proof of concept | opened 2026-12-28 | code |
| NANOCHAT | karpathy/nanochat — https://github.com/karpathy/nanochat | 2025-11 | not opened |
| OPENMYTHOS | kyegomez/OpenMythos (supplied zip, MIT) — https://github.com/kyegomez/OpenMythos | 2026 | code |
| SMOLLM2-135M | Model card — https://huggingface.co/HuggingFaceTB/SmolLM2-135M ; config — https://huggingface.co/HuggingFaceTB/SmolLM2-135M/raw/main/config.json | 2024-11 | summary |
| SMOLLM2-360M | Config — https://huggingface.co/HuggingFaceTB/SmolLM2-360M/raw/main/config.json | 2024-11 | summary |
| SMOLLM2-NANOTRON | Official training checkpoints and config — https://huggingface.co/HuggingFaceTB/SmolLM2-nanotron-ckpt ; 135M config — https://huggingface.co/HuggingFaceTB/SmolLM2-nanotron-ckpt/raw/main/135M/final/config.yaml | 2024-11 | summary |
| SMOLLM-BLOG | *SmolLM — blazingly fast and remarkably powerful* — https://huggingface.co/blog/smollm | 2024-07 | summary |
| SMOLVLM-500M | Model card — https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct ; blog — https://huggingface.co/blog/smolervlm | 2025-01-23 | summary |
| ALIGN-HANDBOOK | huggingface/alignment-handbook SmolLM2 recipes — https://github.com/huggingface/alignment-handbook/tree/main/recipes/smollm2 | 2024-11 | secondary summary (DeepWiki) |
| INK-ANN | Thinking Machines, *Introducing Inkling 2 Mini* — https://thinkingmachines.ai/news/inkling-2-mini/ | 2026-11-20 | summary |
| INK-CARD | Inkling 2 Mini model card — https://thinkingmachines.ai/model-card/inkling-2-mini/ | 2026-11 | summary |
| INK-CONFIG | Inkling 2 Mini config.json — https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/main/config.json | 2026-11 | summary |
| INK-REPO | Inkling 2 Mini file list (no modeling code shipped) — https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/main | 2026-11 | opened |
| NEMO-INK-LAYERS | NVIDIA NeMo AutoModel, `inkling2.layers` API docs — https://docs.nvidia.com/nemo/automodel/latest/nemo-automodel/nemo_automodel/components/models/inkling2/layers.md | 2026 | summary |
| NEMO-INK-MODEL | NVIDIA NeMo AutoModel, `inkling2.model` API docs — https://docs.nvidia.com/nemo/automodel/latest/nemo-automodel/nemo_automodel/components/models/inkling2/model.md | 2026 | summary |
| ATTNRES-REPO | MoonshotAI/Attention-Residuals — https://github.com/MoonshotAI/Attention-Residuals | 2026 | summary |
| PARCAE-BLOG | Together AI, *Parcae* — https://www.together.ai/blog/parcae | 2026-04-15 | search snippet |
| HUGINN-CARD | tomg-group-umd/huginn-0125 — https://huggingface.co/tomg-group-umd/huginn-0125 | 2025-01 | search snippet |
| MOBILELLM-REPO | facebookresearch/MobileLLM — https://github.com/facebookresearch/MobileLLM | 2024 | search snippet |
| FA-REPO | Dao-AILab/flash-attention README — https://github.com/Dao-AILab/flash-attention | accessed 2026-12-25 | summary |
| TORCH-SDPA | PyTorch 2.16 `scaled_dot_product_attention` docs — https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html | accessed 2026-12-25 | summary |
| TRL-SFT | TRL SFT Trainer docs — https://huggingface.co/docs/trl/sft_trainer | accessed 2026-12-24 | search snippet + docs |
| T4-SPEC | NVIDIA T4 product page — https://www.nvidia.com/en-us/data-center/tesla-t4/ | accessed 2026-12-25 | summary |

## Datasets

| Key | Reference | Licence (as stated on card) | Status |
|---|---|---|---|
| FINEWEB-EDU | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu | ODC-By 1.0 + CommonCrawl ToU | summary |
| SMOLLM-CORPUS | https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus | ODC-By (Python-Edu: refers to The Stack v2 terms) | summary |
| FINEMATH | https://huggingface.co/datasets/HuggingFaceTB/finemath | ODC-By 1.0 + CommonCrawl ToU | summary |
| SMOL-SMOLTALK | https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk | Apache-2.0 | summary |
| ULTRAFEEDBACK | https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized | see card (not re-checked) | not opened |

## Secondary sources (used only for cross-checks; never as sole evidence for a design decision)

| Key | Reference | Status |
|---|---|---|
| RASCHKA-INK | https://sebastianraschka.com/llm-architecture-gallery/models/inkling-2-mini/ | summary |
| RASCHKA-ATTNRES | https://sebastianraschka.com/llm-architecture-gallery/attention-residuals/ | search snippet |
| FA-TURING-BLOG | https://runaihome.com/blog/flashattention-only-supports-ampere-gpus-fix-2026/ | search snippet (superseded by FA-REPO) |
| KAGGLE-LIMITS | Multiple third-party pages reporting ~30 GPU h/week and 12 h sessions (e.g. https://www.spheron.network/blog/google-colab-alternatives-8-gpu-clouds-compared-2026/ , https://www3.nd.edu/~dchiang/teaching/nlp/2023/kaggle.html ) | search snippets; official page https://www.kaggle.com/docs/notebooks did not render |
| VSCODE-JUPYTER | VS Code remote Jupyter server docs — https://code.visualstudio.com/docs/datascience/jupyter-kernel-management | search snippet |
