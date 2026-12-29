"""DGPT data: dataset acquisition (download only) and the uint16 window loader.

Filtering, exact dedup, splitting, tokenization and sharding are done in Rust by `dgpt-tok`
(tokenizer/). Python only downloads raw documents with provenance and memory-maps the shards.

Sources (docs/05_data_engineering/DATASET_SELECTION.md, D5 mixture 80/15/5, all ODC-By):
    fineweb_edu  HuggingFaceTB/smollm-corpus  fineweb-edu-dedup/
    cosmopedia   HuggingFaceTB/smollm-corpus  cosmopedia-v2/
    finemath     HuggingFaceTB/finemath       finemath-4plus/

CLI:  python -m dgpt.data fetch <raw_dir> <total_bytes>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SOURCES = {
    # name: (repo, folder, mixture share, license)
    "fineweb_edu": ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", 0.80, "odc-by"),
    "cosmopedia": ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.15, "odc-by"),
    "finemath": ("HuggingFaceTB/finemath", "finemath-4plus", 0.05, "odc-by"),
}
# Dedup priority for `dgpt-tok prepare` (DATA_DEDUPLICATION.md): FineMath > fineweb-edu-dedup > Cosmopedia.
DEDUP_ORDER = ["finemath", "fineweb_edu", "cosmopedia"]


def fetch_source(name: str, raw_dir: Path, target_bytes: int) -> dict:
    """Stream parquet row groups (HTTP range reads) from a pinned revision until target_bytes of text."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    repo, folder, _, license_ = SOURCES[name]
    out, prov_path = raw_dir / f"raw_{name}.jsonl", raw_dir / f"provenance_{name}.json"
    if prov_path.exists():
        prov = json.loads(prov_path.read_text())
        if prov.get("target_bytes") == target_bytes and out.exists():
            return prov  # resume: already fetched
    revision = HfApi().dataset_info(repo).sha
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
                   if f.startswith(folder + "/") and f.endswith(".parquet"))
    fs = HfFileSystem()
    tmp = out.with_suffix(".jsonl.tmp")
    n_bytes = n_rows = 0
    used = []
    with open(tmp, "w", encoding="utf-8") as w:
        for f in files:
            if n_bytes >= target_bytes:
                break
            used.append(f)
            with fs.open(f"datasets/{repo}@{revision}/{f}", "rb") as fh:
                row = 0
                for batch in pq.ParquetFile(fh).iter_batches(batch_size=256, columns=["text"]):
                    for text in batch.column("text").to_pylist():
                        if text is not None:
                            w.write(json.dumps({"id": f"{f}:{row}", "source": name, "text": text},
                                               ensure_ascii=False) + "\n")
                            n_bytes += len(text.encode("utf-8"))
                            n_rows += 1
                        row += 1
                    if n_bytes >= target_bytes:
                        break
    tmp.replace(out)
    prov = {"source": name, "repo": repo, "revision": revision, "folder": folder, "files": used,
            "rows": n_rows, "bytes": n_bytes, "target_bytes": target_bytes, "license": license_,
            "row_id_format": "<parquet file>:<row index>"}
    prov_path.write_text(json.dumps(prov, indent=2))
    return prov


def fetch(raw_dir: str | Path, total_bytes: int) -> dict:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    return {n: fetch_source(n, raw_dir, int(total_bytes * SOURCES[n][2])) for n in SOURCES}


class WindowLoader:
    """Non-overlapping windows of ctx+1 tokens from uint16 shards (DATA_STORAGE_FORMAT.md).

    Window k of a shard covers tokens [ctx*k, ctx*k + ctx + 1). The global order is a seeded
    permutation of all (shard, window) pairs, so data position is one integer `consumed_windows`.
    ponytail: one global shuffle instead of per-block 80/15/5 interleaving; the realised mixture is the
    byte mixture fetched (≈80/15/5). Add block interleaving if sources are fetched unevenly.
    """

    def __init__(self, shard_dir: str | Path, split: str, ctx: int, seed: int = 1337, shuffle: bool = True,
                 source: str | None = None):
        shard_dir = Path(shard_dir)
        manifest = json.loads((shard_dir / "data_manifest.json").read_text())
        self.manifest, self.ctx = manifest, ctx
        shards = [s for s in manifest["shards"] if s["split"] == split and source in (None, s["source"])]
        if not shards:
            raise FileNotFoundError(f"no {split} shards in {shard_dir}")
        self.maps, pairs = [], []
        for i, s in enumerate(shards):
            m = np.memmap(shard_dir / s["file"], dtype="<u2", mode="r")
            if len(m) != s["tokens"]:
                raise ValueError(f"{s['file']}: {len(m)} tokens, manifest says {s['tokens']}")
            self.maps.append(m)
            n = (len(m) - 1) // ctx
            pairs.append(np.stack([np.full(n, i), np.arange(n)], 1))
        self.order = np.concatenate(pairs).astype(np.int64)
        if shuffle:
            self.order = self.order[np.random.default_rng(seed).permutation(len(self.order))]
        self.tokens_by_source = {s["source"]: 0 for s in shards}
        for s in shards:
            self.tokens_by_source[s["source"]] += s["tokens"]

    def __len__(self) -> int:
        return len(self.order)

    def batch(self, start: int, n: int):
        """Windows start..start+n-1 of the global order (wrapping = a new epoch). Returns int64 x, y."""
        import torch

        idx = self.order[np.arange(start, start + n) % len(self.order)]
        w = np.stack([self.maps[s][k * self.ctx: k * self.ctx + self.ctx + 1] for s, k in idx]).astype(np.int64)
        w = torch.from_numpy(w)
        return w[:, :-1], w[:, 1:]


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "fetch":
        print(json.dumps(fetch(sys.argv[2], int(float(sys.argv[3]))), indent=2))
    else:
        sys.exit(__doc__)
