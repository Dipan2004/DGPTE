# Kaggle Hardware Audit

## Purpose
Record what is known about the Kaggle environment and how firmly, so plans do not rest on unverified limits.

## Research basis
NVIDIA T4 datasheet [T4-SPEC]. Kaggle's official notebook documentation page returned only metadata when fetched, so **every Kaggle limit below comes from secondary sources** [KAGGLE-LIMITS] and must be confirmed on the account.

| Item | Value used in planning | Verification |
|---|---|---|
| Accelerator | "GPU T4 x2": two NVIDIA T4, 16 GB GDDR6 each | T4 spec verified [T4-SPEC]; Kaggle offering: secondary |
| Usable memory per GPU | ~15 GiB (one source reports 2 x 15 GB) | Secondary; measure with `torch.cuda.mem_get_info()` |
| Weekly GPU quota | ~30 hours, resets weekly; interactive sessions count while open even when idle | Secondary (multiple consistent reports) |
| Session limit | 12 hours per GPU session | Secondary (multiple consistent reports) |
| Batch ("Save Version / commit") runs | Non-interactive, not subject to the interactive idle timeout | Secondary (course notes) |
| Saved output | ~20 GB from `/kaggle/working` when a version is saved | Secondary |
| Disk during session | ~73 GB reported by one source | Secondary, single source |
| Input data | Kaggle Datasets mounted read-only under `/kaggle/input/` | Common knowledge; verify path in session |
| Internet | Toggle per notebook; needed for pip, Hub mirror and HF streaming | Secondary |
| Secrets | Kaggle Secrets (e.g. `kaggle_secrets.UserSecretsClient`) for tokens | Seen in community code; verify in UI |
| CPU-only sessions | Reported as not counting against the GPU quota | Secondary, single source |

## Verification steps (Phase 2, first session)
1. Read the quota and session limit shown on the account.
2. In a T4 x2 session: `nvidia-smi`, `torch.cuda.get_device_properties`, `torch.cuda.mem_get_info()`, `df -h`, `nproc`, `free -g`, PyTorch and CUDA versions.
3. Record the results in `research/source_notes/kaggle_environment.md` and update `COMPUTE_BUDGET.md`.

## Planning consequences
- Every run must be resumable across sessions (≤ 12 h each).
- Data preparation runs in CPU sessions if they indeed do not consume GPU quota.
- Nothing important may live only in `/kaggle/working` during a session: mirror checkpoints off Kaggle (D7).
