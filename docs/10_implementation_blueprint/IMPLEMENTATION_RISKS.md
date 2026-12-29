# Implementation Risks

| Risk | Likelihood | Impact | Mitigation | Owner check |
|---|---|---|---|---|
| Shared core accidentally duplicated (deepcopy, per-pass modules) | Medium | Invalidates parameter comparison | `test_shared_registration`, param-count test | M3 |
| Hidden causality leak in messages/AttnRes (pooling over T) | Low | Invalid results | Perturbation test on every arm | M3 |
| SDPA falls back to the math kernel on T4 | Medium | +3 GiB memory, slower | Backend check in smoke test; K/V expansion path | M7 |
| fp16 instability in Loop arms | Medium | Diverged runs | GradScaler, QK-norm, softcap, closed gates; divergence protocol | M7, Phase 4 |
| Throughput far below estimate | Medium | Fewer arms | Measure in M7; drop Tier 2 | M7 |
| Memory estimate wrong by > 30% | Medium | OOM or wasted capacity | Measure per arm; adjust micro-batch (global batch fixed) | M7 |
| Kaggle limits differ from assumptions | Medium | Calendar slip | Verify on account (G-06) | M7 |
| Resume not bit-exact in data order | Low | Non-reproducible runs | Loader and kill-and-resume tests | M5 |
| `torch.compile` changes state-dict keys | Medium | Broken loads | Save from uncompiled module | M5 |
| Evaluation harness version drift | Low | Incomparable benchmarks | Pin one version; record in run meta | M6 |
| Inkling internals later shown to differ from our proposal | High | "Inkling-inspired" claim narrows | Labelled as proposal; add new arm if NeMo source differs | Phase 1 |
| Scope creep (MoE, MLA, ACT) | Medium | Budget overrun | Deferred list; owner approval required | All |
