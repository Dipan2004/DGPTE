#!/usr/bin/env python3
"""Build the deterministic PROXY corpus used by the Phase 0 tokenizer benchmarks.

Why a proxy: the Phase 0 workspace cannot reach huggingface.co, so FineWeb-Edu,
Cosmopedia and FineMath samples could not be downloaded. This corpus uses text that
is available offline plus one GitHub file. It is NOT representative of the DGPT
pretraining mix; benchmark numbers from it are relative comparisons only.
Milestone M4 repeats every benchmark on a real FineWeb-Edu/Cosmopedia/FineMath sample.

Domains (documents = whole files or whole docstrings):
  prose   : Python stdlib docstrings, Tiny Shakespeare, Newton's Opticks
  code    : Python stdlib source files
  multi   : translated UI strings from texlive gettext .po files (17 languages)

Output: corpus/{train,heldout}.jsonl with {"domain", "text"} per line;
corpus/manifest.json with sources, counts, bytes and SHA-256.
Usage: python build_proxy_corpus.py [--shakespeare PATH]
"""
from __future__ import annotations

import ast
import warnings
import hashlib
import json
import random
import sys
import sysconfig
from pathlib import Path

OUT = Path(__file__).resolve().parent / "corpus"
SEED = 20261228
HELDOUT_FRACTION = 0.05
CODE_BYTES_CAP = 20_000_000
PROSE_BYTES_CAP = 40_000_000


def stdlib_files() -> list[Path]:
    root = Path(sysconfig.get_paths()["stdlib"])
    return sorted(p for p in root.rglob("*.py") if "site-packages" not in p.parts and "dist-packages" not in p.parts)


def docstrings(path: Path) -> list[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return []
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node)
            if doc and len(doc) >= 200:
                out.append(doc)
    return out


def translations() -> list[str]:
    """Translated UI strings (msgstr) from gettext .po files: one document per language file."""
    docs = []
    for po in sorted(Path("/usr/share/texlive/tlpkg/translations").glob("*.po")):
        if po.stem == "en":
            continue
        msgs, cur = [], None
        for line in po.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("msgstr "):
                cur = [line[7:].strip().strip('"')]
            elif cur is not None and line.startswith('"'):
                cur.append(line.strip().strip('"'))
            else:
                if cur:
                    msgs.append("".join(cur).replace("\\n", "\n").replace('\\"', '"'))
                cur = None
        text = "\n".join(m for m in msgs if m)
        if len(text) >= 200:
            docs.append(text)
    return docs


def main() -> int:
    warnings.simplefilter("ignore", SyntaxWarning)  # third-party sources with old escapes
    shakespeare = Path(sys.argv[sys.argv.index("--shakespeare") + 1]) if "--shakespeare" in sys.argv else None
    files = stdlib_files()
    prose, total = [], 0
    pkg_root = Path(sysconfig.get_paths()["stdlib"]) / "dist-packages"
    for f in files + sorted(pkg_root.rglob("*.py")):  # stdlib first, then installed-package docstrings
        if total > PROSE_BYTES_CAP:
            break
        for d in docstrings(f):
            prose.append(d)
            total += len(d)
    if shakespeare and shakespeare.exists():
        prose += [p for p in shakespeare.read_text(encoding="utf-8").split("\n\n") if len(p) >= 200]
    opticks = Path("/usr/local/go1.27.5/src/testdata/Isaac.Newton-Opticks.txt")
    if opticks.exists():
        prose += [p for p in opticks.read_text(encoding="utf-8", errors="replace").split("\n\n") if len(p) >= 200]
    code, total = [], 0
    for f in files:
        try:
            t = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if total + len(t) > CODE_BYTES_CAP:
            continue  # skip one oversized file, keep filling up to the cap
        code.append(t)
        total += len(t)
    multi = translations()

    rng = random.Random(SEED)
    OUT.mkdir(exist_ok=True)
    manifest = {"seed": SEED, "heldout_fraction": HELDOUT_FRACTION, "python": sys.version.split()[0],
                "note": "PROXY corpus; not the DGPT pretraining mix", "domains": {}}
    with (OUT / "train.jsonl").open("w", encoding="utf-8") as tr, (OUT / "heldout.jsonl").open("w", encoding="utf-8") as ho:
        for name, docs in (("prose", prose), ("code", code), ("multi", multi)):
            order = list(range(len(docs)))
            rng.shuffle(order)
            n_ho = max(1, int(len(docs) * HELDOUT_FRACTION)) if docs else 0
            stats = {"docs": len(docs), "heldout_docs": n_ho, "train_bytes": 0, "heldout_bytes": 0}
            for rank, i in enumerate(order):
                line = json.dumps({"domain": name, "text": docs[i]}, ensure_ascii=False) + "\n"
                split = "heldout" if rank < n_ho else "train"
                (ho if split == "heldout" else tr).write(line)
                stats[f"{split}_bytes"] += len(docs[i].encode("utf-8"))
            manifest["domains"][name] = stats
    for split in ("train", "heldout"):
        manifest[f"{split}_sha256"] = hashlib.sha256((OUT / f"{split}.jsonl").read_bytes()).hexdigest()
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
