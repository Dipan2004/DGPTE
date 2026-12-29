# Model Serialization

## Purpose
How weights and training state are stored, for checkpoints and for releases.

## Two formats
| Purpose | Contents | Format |
|---|---|---|
| Training checkpoint | Weights + optimizer + trainer state + RNG + manifest | `model.safetensors` + `optimizer.pt` + `trainer.pt` + `rng_rank*.pt` + `MANIFEST.json` (`../06_training/CHECKPOINT_AND_RESUME.md`) |
| Release | Weights + config + tokenizer + chat template + generation config | `model.safetensors`, `config.json`, `tokenizer.json`, `chat_template.jinja`, `generation_config.json`, `MODEL_CARD.md` |

## Weights
- Saved with `safetensors.torch.save_model(model, path)` and loaded with `load_model`. `save_file` refuses tensors that share memory, and the embedding and LM head share storage.
- Shared core weights appear once (`core.0.*` … `core.7.*`); there are no per-pass copies to save.
- Saved from the **uncompiled, unwrapped** module (never the DDP wrapper or `torch.compile` output), avoiding nanoGPT's `_orig_mod.` key prefix [NANOGPT].
- Training checkpoints keep fp32; releases may convert to fp16 (60.6 MB for S0).
- `torch.load` for optimizer and trainer files uses `weights_only=True` with plain dicts and tensors only (no pickled config objects).

## config.json (release)
All `model` fields from the YAML, plus `dgpt_version`, `arm`, `tokenizer_sha256`, `unique_params`, `layer_applications`.

## Compatibility checks on load
1. Config fields match the model class.
2. Parameter names and shapes match exactly (strict load).
3. `num_params()` equals `unique_params` in config.
4. Tokenizer hash matches.

## Hugging Face integration (Phase 6)
A `PreTrainedModel` wrapper for each architecture so `from_pretrained` works; Loop requires `trust_remote_code`. GGUF/llama.cpp export is out of scope (custom architecture).
