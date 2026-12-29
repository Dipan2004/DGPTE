# Chat Template Specification

## Purpose
The exact conversation format, its special tokens and loss masking.

## Format (ChatML)
```
<|im_start|>system
You are DGPT, a small helpful assistant.<|im_end|>
<|im_start|>user
What is gravity?<|im_end|>
<|im_start|>assistant
Gravity is the force that pulls objects with mass toward each other.<|im_end|>
```

| Element | Token(s) | Id |
|---|---|---|
| Turn start | `<|im_start|>` | 1 |
| Role name | `system`, `user`, `assistant` (ordinary text tokens) + newline | — |
| Turn end | `<|im_end|>` | 2 |
| Document end (between packed conversations) | `<|endoftext|>` | 0 |
| Padding | `<|pad|>` | 3 |

## Rules
- A default system message is inserted if none is given.
- Generation prompt: the template ends with `<|im_start|>assistant\n`; generation stops at `<|im_end|>`.
- Multi-turn: every assistant turn is trained; user and system turns are masked.

## Loss mask
| Span | Label |
|---|---|
| System turn (all tokens) | -100 |
| User turn (all tokens) | -100 |
| `<|im_start|>assistant\n` header | -100 |
| Assistant content | token id |
| Assistant `<|im_end|>` | token id (learn to stop) |
| Padding | -100 |

## Jinja template
The released `chat_template.jinja` wraps assistant content in `{% generation %}` … `{% endgeneration %}`, which TRL needs to return assistant masks for `assistant_only_loss` [TRL-SFT]. DGPT's own SFT code builds the same mask directly; a unit test checks both agree.

## Tests
- Template round trip: render → tokenize → decode equals the rendered string.
- Mask test: the number of labelled tokens equals the assistant content tokens plus one `<|im_end|>` per assistant turn.
- Special tokens never appear inside ordinary text after tokenisation.
