# Loss and Evaluation During Training

## Purpose
Define the training loss and the in-training evaluation metrics.

## Training loss
Token-mean cross-entropy over non-ignored targets (ignore index -100):

```latex
\mathcal{L} = -\frac{1}{|\mathcal{T}|}\sum_{t\in\mathcal{T}} \log p_\theta(y_t \mid x_{\le t}), \qquad \text{logits} = 30\tanh(z/30)
```

- Computed in fp32 on chunks of 2,048 tokens (LM head + softcap + loss per chunk) to avoid materialising all logits at once.
- The logged training loss is the exact mean over all micro-batches of the step (all-reduced across ranks), not the last micro-batch scaled up (a nanoGPT approximation).

## Validation metrics
| Metric | Definition | When |
|---|---|---|
| Val loss (nats/token) | Mean CE over fixed windows | Every 250 steps (2M subset); full 10M at checkpoints |
| Val bits per byte | (Σ nats / ln 2) / Σ UTF-8 bytes of the target text | Same |
| Per-source bpb | bpb on web, Cosmopedia, FineMath parts | Full evals |
| Perplexity | exp(val loss) | Reported for readability only |

Bits per byte is the primary comparison metric because it does not depend on the tokenizer.

Bytes per window are precomputed once from the detokenised targets and stored in the eval manifest, so bpb costs nothing extra per eval.

## Benchmarks (end of run only)
Zero-shot log-likelihood scoring with lm-evaluation-harness or lighteval: BLiMP, HellaSwag, ARC-Easy, PIQA, LAMBADA (details and chance levels in `../08_evaluation/BENCHMARK_SELECTION.md`).

## Do not compare on training loss
Training loss mixes LR phases and data; comparisons use validation bpb at the end of the WSD decay.
