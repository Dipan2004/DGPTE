# Source note: historical material (OpenMythos, nanoGPT, earlier 28M experiment)

## OpenMythos (supplied zip; MIT; Kye Gomez, 2026)
- **What it is:** a speculative reconstruction of a closed model as a recurrent-depth Transformer (prelude, one looped block, coda) with MLA/GQA, MoE, LTI injection, ACT and an output-side "LoRA".
- **Inspected:** `open_mythos/main.py`, training script, README, docs, tests (2026-12-25).
- **Defects recorded (15)** in the earlier research report; the most consequential: fp16 without GradScaler; MoE router bias never updated and no balance loss; Python loop expert dispatch; ACT halting effectively at 2 loops with unassigned remainder; the injection update double-counts `norm(h+e)`, so its stability guarantee does not describe the real update; no EOS between packed documents; resume restarts the data stream and saves no RNG; FineWeb-Edu licence misstated.
- **Use in DGPT:** ideas only (pass signal, stable-injection arm). Not modified.

## nanoGPT (supplied zip; MIT; Andrej Karpathy)
- Full audit: `docs/02_research/NANOGPT_TECHNICAL_AUDIT.md`. Not modified.

## Earlier ~28M recurrent vs ~32M standard experiment
- **Not supplied:** no code, logs, data description, token counts or evaluation set.
- **Status:** the reported advantage is an unverified hypothesis (gap G-12). It is re-tested as L1/L6 vs S0 under the protocol in `docs/08_evaluation/`.
- **Preservation:** if the files are found, store them read-only under `historical/` with a README describing provenance; do not modify.
