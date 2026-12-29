"""WindowLoader tests on tiny synthetic uint16 shards (pipeline mechanics only, not training data)."""
import json

import numpy as np
import pytest

from dgpt.data import WindowLoader


def make_shards(tmp_path, n_train=5000, n_val=700):
    shards = []
    for split, n in [("train", n_train), ("val", n_val)]:
        a = (np.arange(n) % 60000).astype("<u2")
        name = f"{split}_src_000.bin"
        a.tofile(tmp_path / name)
        shards.append({"file": name, "split": split, "source": "src", "tokens": n})
    (tmp_path / "data_manifest.json").write_text(json.dumps({"shards": shards}))
    return tmp_path


def test_windows_are_shifted_and_non_overlapping(tmp_path):
    d = make_shards(tmp_path)
    L = WindowLoader(d, "train", ctx=64, shuffle=False)
    assert len(L) == (5000 - 1) // 64
    x, y = L.batch(0, len(L))
    assert x.shape == (len(L), 64)
    assert (x[:, 1:] == y[:, :-1]).all()
    assert (x[:, 0].numpy() == np.arange(len(L)) * 64).all()  # window k starts at token 64k


def test_seeded_order_is_deterministic_and_resumable(tmp_path):
    d = make_shards(tmp_path)
    a = WindowLoader(d, "train", ctx=32, seed=1)
    b = WindowLoader(d, "train", ctx=32, seed=1)
    assert (a.order == b.order).all()
    full_x, _ = a.batch(0, 10)
    resumed_x, _ = b.batch(5, 5)  # consumed_windows = 5
    assert (full_x[5:] == resumed_x).all()
    plain = WindowLoader(d, "train", ctx=32, shuffle=False).order
    assert sorted(map(tuple, a.order.tolist())) == sorted(map(tuple, plain.tolist()))


def test_split_isolation_wrap_and_manifest_check(tmp_path):
    d = make_shards(tmp_path)
    v = WindowLoader(d, "val", ctx=64, shuffle=False)
    assert int(v.batch(0, 1)[0].max()) < 700  # only val tokens
    x, _ = v.batch(len(v), 1)  # wraps to the first window
    assert (x == v.batch(0, 1)[0]).all()
    m = json.loads((d / "data_manifest.json").read_text())
    m["shards"][0]["tokens"] += 1
    (d / "data_manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        WindowLoader(d, "train", ctx=64)
