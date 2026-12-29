"""Artifact persistence fallback: mirror DGPT_ARTIFACTS to a private Hugging Face Hub repo (decision D7).

Used when Google Drive cannot be mounted (the VS Code Colab connection fails with "credentials propagation
unsuccessful"). The token comes from the HF_TOKEN environment variable only; it is never written to disk.
Raw and cleaned JSONL text is not mirrored: it is rebuilt deterministically from pinned dataset revisions.
"""
from __future__ import annotations

import os
from pathlib import Path

IGNORE = ["**/.cache/**", "data/raw/*", "data/clean/*.jsonl", "**/*.tmp", "**/*.tmp/*", "status/rw_probe.txt"]


def _api():
    from huggingface_hub import HfApi

    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise RuntimeError("HF_TOKEN is not set")
    return HfApi(token=tok)


def repo_id(name: str = "dgpt-artifacts") -> str:
    return f"{_api().whoami()['name']}/{name}"


def restore(art: str | Path, repo: str) -> int:
    """Download the mirror into `art` (creating the private repo on first use). Returns files restored."""
    from huggingface_hub import snapshot_download

    api = _api()
    api.create_repo(repo, private=True, exist_ok=True)
    if not api.list_repo_files(repo):
        return 0
    path = snapshot_download(repo, local_dir=str(art), token=os.environ["HF_TOKEN"])
    return sum(1 for p in Path(path).rglob("*") if p.is_file() and ".cache" not in p.parts)


def push(art: str | Path, repo: str, message: str = "sync") -> None:
    """Upload changed files; checkpoints pruned locally are deleted remotely too."""
    _api().upload_folder(repo_id=repo, folder_path=str(art), commit_message=message, ignore_patterns=IGNORE,
                         delete_patterns=["runs/*/ckpt/**"])
