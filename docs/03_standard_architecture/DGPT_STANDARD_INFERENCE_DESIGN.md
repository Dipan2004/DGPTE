# DGPT Standard Inference Design

## Purpose
Specify generation with a KV cache, the sampling options and the equality tests that guard it.

## Design [Proposal]
| Element | Specification |
|---|---|
| Prefill | Run the prompt (length P) with `is_causal=True`; store post-RoPE K and V per layer: tensor B x 2 x P x 64 each |
| Decode step | One token; RoPE at position `start_pos = current length`; append K, V; SDPA with `is_causal=False` over all cached keys |
| Cache layout | Pre-allocated per layer: B x Hk x T_max x Dh for K and V (T_max = 1,024), filled in place; avoids repeated `torch.cat` |
| Context overflow | Stop at 1,024 total tokens (no sliding window in v1) |
| Logits | Last position only; softcap applied |
| Sampling | Greedy, temperature, top-k, top-p; repetition penalty optional; stop on `<|endoftext|>` (base) or `<|im_end|>` (chat) |
| Precision | fp16 weights on GPU; CPU inference in fp32 |

## Memory
KV cache: 16 layers x 2 (K, V) x 2 heads x 64 x 2 bytes = 8 KiB per token → 8 MiB per 1,024-token sequence. Weights fp16: 60.6 MB.

## Tests
- Greedy generation with cache equals greedy generation recomputing the full context, for 64 tokens, bitwise in fp32 on CPU.
- Prefill of P tokens then decoding equals a single forward over P + n tokens (last-position logits within 1e-4 in fp32).
- Batched prompts of different lengths: left-padding with an attention mask is **not** supported in v1; batch only equal-length prompts or loop over prompts.

## Packaging
Weights as `model.safetensors` saved with `safetensors.torch.save_model` (handles the tied embedding/head), plus `config.json`, `tokenizer.json`, `chat_template.jinja`, `generation_config.json`. See `docs/10_implementation_blueprint/MODEL_SERIALIZATION.md`.
