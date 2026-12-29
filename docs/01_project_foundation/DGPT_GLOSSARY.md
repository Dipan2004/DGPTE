# DGPT Glossary

| Term | Meaning in DGPT |
|---|---|
| **DGPT Standard (S0)** | The conventional 16-layer decoder baseline. |
| **DGPT Loop** | The looping model family; **L6** is the current candidate. Arms L1-L9 are ablations. |
| **Arm** | One configuration in `configs/experiment_matrix.yaml`. |
| **Layer** | One pre-norm decoder block: attention sublayer + SwiGLU FFN sublayer. |
| **Prelude** | Loop layers that run once before the core. |
| **Core** | Loop layers whose weights are reused on every pass. |
| **Coda** | Loop layers that run once after the core. |
| **Pass** | One run through all core layers. L6 has 3. |
| **Layer application** | One execution of one layer for one token. Standard: 16 per token; L6: 32. |
| **Unique (stored) parameters** | Distinct trainable scalars saved in a checkpoint. Shared weights count once. |
| **Total parameters** | For dense models, equal to unique. Would differ with MoE (not used). |
| **Active parameters** | Parameters used at least once per token. Dense: equal to unique. |
| **Executed parameter-applications** | Sum over the forward pass of parameters used, counting shared weights each time they run. Proxy for compute, not storage. |
| **e (prelude output)** | RMS-normalised output of the prelude; the starting state of every pass in restart mode. |
| **Restart** | Each pass begins from e (Inkling-style). |
| **Carry** | Each pass begins from the previous pass's output. |
| **Parcae update** | h ← A⊙h + B⊙e + R(h) with diagonal A constrained to (0, 1) [PARCAE]. |
| **Pass embedding** | A learned vector per pass added to the pass input, letting shared weights distinguish passes. |
| **Message** | Information read from the previous pass and injected into a core layer input. |
| **Bank** | The previous pass's states that messages read from: pass input plus the state after every 4 core layers (3 sources). |
| **Message query** | A learned d-vector that scores bank sources (depth-wise softmax) to form one message. |
| **Site** | An injection point for a message: 2 sites (attention input, FFN input) or 4 sites (Q, K, V, FFN inputs). |
| **Message controller / gate** | Low-rank network that decides per channel how much destination to keep (forget f) and how much message to add (gain g). |
| **Closed gate** | Initialisation with g = 0 and f = 1 exactly, so messages contribute nothing at step 0. |
| **Attention Residuals (AttnRes)** | Replacing the fixed residual sum with a softmax over earlier (block) outputs using a learned pseudo-query [ATTNRES]. |
| **Block AttnRes** | AttnRes over block summaries; standard residuals inside a block. DGPT block = 4 layers. |
| **QK-norm** | RMSNorm applied to queries and keys per head before RoPE. |
| **Logit softcap** | logits ← c·tanh(logits / c), c = 30. |
| **GQA** | Grouped-query attention: 6 query heads share 2 K/V heads. |
| **SDPA** | `torch.nn.functional.scaled_dot_product_attention`. |
| **WSD** | Warmup-Stable-Decay learning-rate schedule [WSD]. |
| **bpb** | Bits per byte: tokenizer-independent loss = (total nats / ln 2) / total UTF-8 bytes. |
| **MFU** | Model FLOPs utilisation: achieved training FLOP/s ÷ hardware peak. |
| **Micro-batch / global batch** | Sequences per GPU per forward pass / sequences per optimizer step across GPUs and accumulation. |
| **Tier 1 / Tier 2** | Mandatory / budget-permitting experiment arms. |
| **R32** | Reference ceiling: an untied 32-layer Standard with the same per-token FLOPs as the Loop. |
