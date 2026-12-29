# VS Code and Kaggle Workflow

## Purpose
A practical workflow for developing locally in VS Code and running on Kaggle, using only mechanisms that are standard: git, the Kaggle web UI and (optionally) the official Kaggle CLI.

## Principle
**Code lives in git; data and checkpoints never do.** VS Code is where code and docs are written and tested on CPU. Kaggle is where training runs. Nothing is edited directly on Kaggle except the thin launcher notebook.

```mermaid
flowchart LR
  subgraph Local[Local machine]
    V["VS Code: edit code, docs, configs"] --> T["CPU tests + validation scripts"]
    T --> G["git commit + push"]
  end
  G --> GH[(Private GitHub repo)]
  subgraph Kaggle[Kaggle session T4 x2]
    N[Launcher notebook] --> CL[git clone at pinned commit]
    CL --> TR["torchrun train.py --resume auto"]
    D[("Kaggle Dataset: shards + tokenizer")] --> TR
    TR --> W["/kaggle/working/experiments"]
  end
  GH --> CL
  W --> HUB[("Private HF Hub: checkpoints, logs")]
  HUB --> R["Local: download logs and checkpoints"]
  W --> O[Saved version output]
  O --> R
```

## Responsibilities
| Where | Does |
|---|---|
| VS Code (local) | Write code and docs; run CPU unit tests, `dgpt_calc.py`, `run_all_checks.py`; analyse downloaded logs |
| GitHub | Source of truth for code; every training run references a commit |
| Kaggle launcher notebook | Clone the repo at a commit, install pinned dependencies, read secrets, run the training command, nothing else |
| Kaggle Dataset | Read-only data shards and tokenizer, versioned |
| HF Hub (private) | Checkpoint mirror and run artifacts |

## Launcher notebook specification (implemented in Phase 2)
1. Read `GITHUB_TOKEN` (only if the repo is private) and `HF_TOKEN` from Kaggle Secrets.
2. `git clone` the repo and `git checkout <commit>`; print the commit.
3. `pip install -r requirements-train.txt` (pinned versions).
4. Confirm GPUs and versions (`nvidia-smi`, torch version) and write them to the run's `meta.json`.
5. Run `torchrun --standalone --nproc_per_node 2 train.py --config <path> --resume auto` (or two single-GPU processes for parallel pilots).
6. On exit, ensure the last verified checkpoint is mirrored.

The launcher contains no model code; changing an experiment means committing a config and updating the commit hash in the launcher.

## How code reaches Kaggle
Commit and push from VS Code → update the commit hash (or branch) in the launcher → run the notebook (interactive for debugging; "Save Version" batch mode for long runs). Optionally, the official Kaggle CLI can push the launcher non-interactively (`kaggle kernels push -p <dir>` with a `kernel-metadata.json` listing `dataset_sources` and GPU/internet flags); confirm the available fields with `kaggle kernels push --help` before relying on them, in particular whether the accelerator type can be set from metadata.

## How outputs come back
- Checkpoints, logs, records: from the Hub mirror (`huggingface_hub` download) to the local machine.
- Saved-version outputs: Kaggle UI download, or `kaggle kernels output <owner>/<notebook> -p <dir>` with the CLI.
- Experiment records are then committed to git (small JSON), so analysis is versioned.

## Recovering from a disconnected session
See `SESSION_INTERRUPTION_STRATEGY.md`: re-run the same launcher; `--resume auto` continues from the newest verified checkpoint, pulling it from the Hub if the local disk is gone.

## What is deliberately not assumed
- **No direct VS Code ↔ Kaggle kernel integration is assumed.** VS Code can connect to any Jupyter server by URL [VSCODE-JUPYTER], and community guides connect it to Kaggle through third-party tunnels (ngrok, SSH). Those are unofficial, expose a tunnel from the session, and may conflict with Kaggle's terms; they are not part of this workflow.
- No hard-coded paths: data root, run root and mirror repo are config values (`/kaggle/input/...` and `/kaggle/working/...` appear only in the Kaggle-specific config overlay).

## VS Code setup (local)
Python extension; the repository's `.venv`; Markdown preview with Mermaid support (built in, or the "Markdown Preview Mermaid Support" extension) to render the diagrams in `docs/`.
