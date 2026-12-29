# Inference and Generation

## Purpose
Specify the generation API and CLI for both models (base and chat).

## API
`generate(model, ids, max_new_tokens=256, temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0, stop_ids=(0,)) -> ids`

| Step | Detail |
|---|---|
| Prefill | Full prompt, causal, fills the KV cache (16 slots Standard, 32 Loop) |
| Decode | One token per step at `start_pos = len`; SDPA without causal flag over cached keys |
| Logits | Last position, softcap 30, then temperature / top-k / top-p filtering |
| Stop | Any id in `stop_ids`: base `<|endoftext|>` (0); chat `<|im_end|>` (2) |
| Limit | Total length ≤ 1,024 |

## CLI (Phase 2)
`python generate.py --checkpoint <run_dir|release_dir> --prompt "..." [--chat] [--max-new-tokens 256] [--temperature 0.7 --top-p 0.9]`; `--chat` applies the chat template.

## Cost per generated token [Estimate]
| | Standard | Loop L6 |
|---|---|---|
| Layer applications | 16 | 32 |
| KV cache per token | 8 KiB | 16 KiB |
| Weights (fp16) | 60.6 MB | 61.5 MB |

## Correctness
Cached and uncached greedy outputs must match (test in `TESTING_STRATEGY.md`). Batched generation supports equal-length prompts only in v1.

Architecture-specific details: `../03_standard_architecture/DGPT_STANDARD_INFERENCE_DESIGN.md`, `../04_loop_architecture/DGPT_LOOP_INFERENCE_DESIGN.md`.
