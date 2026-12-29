# Source note: Kaggle environment

- **Status:** secondary sources only. The official page https://www.kaggle.com/docs/notebooks returned metadata without body text when fetched on 2026-12-25.
- **Planning values in use:** ~30 GPU-hours per week; 12-hour GPU sessions; ~20 GB saved output from `/kaggle/working`; GPU T4 x2 (16 GB each, ~15 GiB usable reported); datasets under `/kaggle/input/`.

## Evidence collected
| Claim | Sources (secondary) | Agreement |
|---|---|---|
| ~30 GPU-hours/week | Several 2023-2026 third-party guides and course notes | Consistent |
| 12 h per GPU session | Several guides; one source says 9 h (likely TPU confusion) | Mostly consistent |
| Interactive sessions count while open, even idle | University course notes | Single source |
| 20 GB saved working directory | Several guides | Consistent |
| ~73 GB disk in session | One setup guide | Single source |
| CPU notebooks not counted against GPU quota | One credits-comparison site | Single source |

## Verification to perform (first Phase 2 session)
Record here: the quota and limit shown on the account; `nvidia-smi`; `torch.__version__`, `torch.version.cuda`; `torch.cuda.mem_get_info()` per GPU; `df -h /kaggle/working /kaggle/tmp`; `nproc`; `free -g`.
