# DGPT Attention Residuals (Loop and Standard)

## Purpose
Specify exactly how Block Attention Residuals are wired in DGPT, including across passes. Background: `../02_research/ATTENTION_RESIDUALS_RESEARCH.md`.

## Mechanism [Proposal based on ATTNRES-REPO]
- A **block** = 4 consecutive layer applications (8 sublayers). Inside a block, sublayer outputs are added to a running `partial` sum (ordinary residual).
- At each sublayer, the input is a softmax mix over the visible completed blocks and the current partial:

```latex
x_{in} = \sum_{s \in \mathcal{S}} \mathrm{softmax}_s\big(w^\top \gamma \odot \mathrm{rms}(v_s)\big)\, \mathrm{rms}(v_s)
```

with one pseudo-query w and key-norm gain γ per sublayer (zero-init w → uniform mixing at step 0; values normalised as in Inkling's config).
- When a block's 4 layers finish, `partial` is closed into a new block summary.

## Which sources each sublayer sees

| Location | Visible sources | Max sources |
|---|---|---|
| Standard (S1), block k | embedding block, blocks 1..k-1, partial | 5 |
| Loop prelude | embedding block, partial | 2 |
| Loop core, pass p | embedding block, prelude block, blocks of pass p completed so far, partial | 4 |
| Loop coda | embedding, prelude, all 6 pass blocks, partial | 9 |

**Design choice:** core layers do **not** see earlier passes' blocks. Otherwise AttnRes would become a second cross-pass channel, and L4/L5 could not separate it from messages. The coda sees all passes, so it can choose which pass's result to use. The alternative (core sees all earlier blocks) is a deferred arm.

## Restart and carry
- Restart (L5, L6): at the start of each pass, `partial` is reset to the pass input z = e + pass_emb[p].
- Carry (L4, L7): `partial` is reset to the previous pass's final state.

## Cost
Parameters: 1,536 per layer (24,576 total). FLOPs: ≈ +0.6% (L4 vs L1). Activations: ≈ 4.6 KB per token per layer application. Mixing computed in fp32.

## Tests
- With all queries zero and a single visible source, the mix equals that source's normalised value (unit test).
- Equal-weight check at init: mixing weights are exactly 1/|S|.
- Causality unaffected (same-position mixing).

## Open question
G-05: zero init is not stated by the reference repository; if early training is slow in S1 vs S0, test a "residual-like" init (bias toward the partial source) as a new arm.
