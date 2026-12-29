#!/usr/bin/env python3
"""Regenerate DOCUMENTATION_INDEX.md and FILE_MANIFEST.md from the repository.

The index lists every Markdown document with its title and the first sentence of its
Purpose section (or first paragraph). The manifest lists every file with size and SHA-256.
Run from the repo root: python scripts/build_index_and_manifest.py
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"node_modules", ".git", ".venv", "__pycache__"}
GROUPS = [
    ("Root", ""), ("Reports", "reports/"),
    ("01 Project foundation", "docs/01_project_foundation/"), ("02 Research", "docs/02_research/"),
    ("03 Standard architecture", "docs/03_standard_architecture/"), ("04 Loop architecture", "docs/04_loop_architecture/"),
    ("05 Data engineering", "docs/05_data_engineering/"), ("06 Training", "docs/06_training/"),
    ("07 Infrastructure", "docs/07_infrastructure/"), ("08 Evaluation", "docs/08_evaluation/"),
    ("09 Post-training", "docs/09_post_training/"), ("10 Implementation blueprint", "docs/10_implementation_blueprint/"),
    ("Research notes and calculations", "research/"), ("Templates", "templates/"), ("References", "references/"),
]


def files() -> list[Path]:
    return sorted(p for p in ROOT.rglob("*") if p.is_file() and not set(p.relative_to(ROOT).parts) & SKIP)


def summary(text: str) -> tuple[str, str]:
    title = text.splitlines()[0].lstrip("# ").strip()
    m = re.search(r"^## Purpose\s*\n+(.+?)(?:\n\n|\Z)", text, re.M | re.S)
    para = m.group(1) if m else next((b for b in text.split("\n\n")[1:] if b.strip() and not b.lstrip().startswith(("#", "|", ">", "```", "-"))), "")
    para = re.sub(r"\s+", " ", para.replace("**", "")).strip()
    first = re.split(r"(?<=[.!?])\s", para, maxsplit=1)[0]
    return title, first.replace("|", "/")


def build_index() -> int:
    docs = [p for p in files() if p.suffix == ".md" and p.name not in ("DOCUMENTATION_INDEX.md", "FILE_MANIFEST.md")]
    lines = ["# DGPT Phase 0 Documentation Index", "",
             f"{len(docs)} Markdown documents. Regenerate with `python scripts/build_index_and_manifest.py`.", ""]
    used = set()
    for name, prefix in GROUPS:
        group = [p for p in docs if p not in used and (p.parent == ROOT if prefix == "" else p.relative_to(ROOT).as_posix().startswith(prefix))]
        if not group:
            continue
        lines += [f"## {name}", "", "| Document | Summary |", "|---|---|"]
        for p in group:
            used.add(p)
            rel = p.relative_to(ROOT).as_posix()
            title, first = summary(p.read_text(encoding="utf-8"))
            lines.append(f"| [{title}]({rel}) | {first} |")
        lines.append("")
    rest = [p for p in docs if p not in used]
    if rest:
        lines += ["## Other", "", "| Document | Summary |", "|---|---|"]
        lines += [f"| [{summary(p.read_text())[0]}]({p.relative_to(ROOT).as_posix()}) | {summary(p.read_text())[1]} |" for p in rest]
    (ROOT / "DOCUMENTATION_INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(docs)


def build_manifest() -> int:
    rows = []
    for p in files():
        if p.name == "FILE_MANIFEST.md":
            continue
        data = p.read_bytes()
        rows.append(f"| `{p.relative_to(ROOT).as_posix()}` | {len(data):,} | `{hashlib.sha256(data).hexdigest()}` |")
    text = ["# File Manifest", "", f"{len(rows)} files (excluding this manifest). SHA-256 per file.", "",
            "| File | Bytes | SHA-256 |", "|---|---|---|", *rows, ""]
    (ROOT / "FILE_MANIFEST.md").write_text("\n".join(text), encoding="utf-8")
    return len(rows)


if __name__ == "__main__":
    n_docs = build_index()
    n_files = build_manifest()
    print(f"index: {n_docs} documents; manifest: {n_files} files")
