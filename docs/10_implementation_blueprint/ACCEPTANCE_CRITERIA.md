# Acceptance Criteria

## Purpose
Objective pass/fail criteria for the implementation, mapped to `../01_project_foundation/DGPT_REQUIREMENTS.md`.

| Requirement | Acceptance criterion | Test |
|---|---|---|
| FR-01 | Standard and Loop layers have identical parameter names/shapes for the shared layer class | `test_shared_registration` |
| FR-02 | For all 13 arms, built unique params == `dgpt_calc.count()` exactly | `test_param_counts` |
| FR-03 | Max abs logit change at positions ≤ t after perturbing t+1 is 0 (fp32) | `test_causality` |
| FR-04 | Unique tensor count == expected; optimizer groups disjoint and cover all trainable params | `test_shared_registration` |
| FR-05 | `--resume auto` continues the newest verified run; config mismatch refuses | Integration test |
| FR-06 | Crash at any write step leaves `LATEST` valid; corruption detected | `test_checkpoint_crash` |
| FR-07 | Resumed run consumes identical windows; fp32 CPU loss bitwise equal | Kill-and-resume test |
| FR-08 | bpb matches hand computation to 1e-6 | `test_bpb` |
| FR-09 | Mask counts exact; template round trip exact | `test_chat_mask` |
| FR-10 | Cached == uncached greedy for 64 tokens | `test_kv_cache` |
| FR-11 | Every run record validates | `test_record_schema` |
| NFR-01 | Smoke test completes 100 steps per arm on T4 x2 in fp16 with < 1% skipped steps | Kaggle smoke |
| NFR-02 | Measured peak ≤ 15 GiB at configured micro-batch | Kaggle smoke |
| NFR-03 | Checkpoint interval ≤ 10 min measured; resume loses ≤ one interval | Kaggle smoke |
| NFR-04 | Same config/seed/commit reproduces window order exactly | Loader test |
| NFR-05 | `check_secrets.py` clean; no files > 5 MB in git | Validation script |
| NFR-06 | `standard.py` and `loop.py` each readable as one file; no layer code duplicated | Review |
| NFR-07 | Consistency audit passes after any config change | `run_all_checks.py` + calculator self-test |

Phase 3 may start only when every row passes.
