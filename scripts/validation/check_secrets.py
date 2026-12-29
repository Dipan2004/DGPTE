#!/usr/bin/env python3
"""Scan the repository for credentials and oversized files.

Run from the repo root: python scripts/validation/check_secrets.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 5 * 2 ** 20
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__"}
PATTERNS = {
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "GitHub token": re.compile(r"\b(ghp|gho|ghu|ghs|github_pat)_[A-Za-z0-9_]{20,}\b"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "Private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "Kaggle API key JSON": re.compile(r'"key"\s*:\s*"[0-9a-f]{32}"'),
    "OpenAI-style key": re.compile(r"\bsk-[A-Za-z0-9]{32,}\b"),
}
FORBIDDEN_NAMES = {"kaggle.json", ".env"}


def main() -> int:
    problems = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or set(p.relative_to(ROOT).parts) & SKIP_DIRS:
            continue
        rel = p.relative_to(ROOT).as_posix()
        if p.name in FORBIDDEN_NAMES:
            problems.append(f"{rel}: forbidden file name")
        if p.stat().st_size > MAX_BYTES:
            problems.append(f"{rel}: larger than 5 MiB")
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for label, rx in PATTERNS.items():
            if rx.search(text):
                problems.append(f"{rel}: possible {label}")
    for msg in problems:
        print("FAIL", msg)
    print(f"secret/size scan: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
