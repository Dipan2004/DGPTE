"""Trainer tests on CPU with tiny synthetic shards (mechanics only; not training data)."""
import json

import numpy as np
import pytest
import torch

from dgpt import train as T


def test_wsd_schedule():
    peak, total = 1.0, 100
    assert T.lr_at(0, total, peak, 10, 0.2) == pytest.approx(0.1)
    assert T.lr_at(9, total, peak, 10, 0.2) == pytest.approx(1.0)
    assert T.lr_at(50, total, peak, 10, 0.2) == 1.0
    assert T.lr_at(80, total, peak, 10, 0.2) == 1.0
    assert T.lr_at(95, total, peak, 10, 0.2) == pytest.approx(1 - (15 / 20) ** 0.5)
    assert T.lr_at(100, total, peak, 10, 0.2) == 0.0


@pytest.fixture()
def shards(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    entries = []
    for split, n in [("train", 20000), ("val", 3000)]:
        name = f"{split}_src_000.bin"
        rng.integers(16, 16384, n).astype("<u2").tofile(tmp_path / name)
        entries.append({"file": name, "split": split, "source": "src", "tokens": n})
    (tmp_path / "data_manifest.json").write_text(json.dumps({"shards": entries, "tokenizer_sha256": "test"}))
    monkeypatch.setattr(T, "eval_bytes", lambda d, y: y.numel() * 4)  # no tokenizer.json in the fixture
    return tmp_path


def args(shards, out, arm, **kw):
    base = ["--arm", arm, "--cpu", "--shards", str(shards), "--out", str(out), "--tokens", str(6 * 2 * 32),
            "--ctx", "32", "--micro-batch", "1", "--global-batch", "2", "--warmup", "2", "--eval-every", "3",
            "--eval-windows", "4", "--log-every", "100"]
    for k, v in kw.items():
        base += [f"--{k.replace('_', '-')}", str(v)]
    return T.parser().parse_args(base)


@pytest.mark.parametrize("arm", ["S0", "L6"])
def test_interrupted_resume_matches_uninterrupted(shards, tmp_path, arm):
    full = T.train(args(shards, tmp_path / "full", arm, resume="never"))
    T.train(args(shards, tmp_path / "split", arm, resume="never", stop_after=2))
    part = T.train(args(shards, tmp_path / "split", arm, resume="auto"))
    assert full["step"] == part["step"] == 6
    assert full["consumed_windows"] == part["consumed_windows"] == 12
    a = torch.load(tmp_path / "full/ckpt/step_000006/model.pt", weights_only=True)
    b = torch.load(tmp_path / "split/ckpt/step_000006/model.pt", weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)
    metrics = [json.loads(l) for l in (tmp_path / "split/metrics.jsonl").read_text().splitlines()]
    assert [m["step"] for m in metrics if "loss" in m] == [1, 2, 3, 4, 5, 6]
    assert any("val_bpb" in m for m in metrics)


def test_corrupt_latest_falls_back_and_schedule_change_refused(shards, tmp_path):
    out = tmp_path / "run"
    T.train(args(shards, out, "S0", resume="never", stop_after=2, keep=3))
    T.train(args(shards, out, "S0", resume="auto", stop_after=2, keep=3))
    ck = out / "ckpt"
    assert (ck / "LATEST").read_text() == "step_000004"
    with open(ck / "step_000004/model.pt", "r+b") as f:
        f.seek(100)
        f.write(b"corrupt!")
    assert not T.verify_checkpoint(ck / "step_000004")
    assert T.latest_checkpoint(ck).name == "step_000002"
    with pytest.raises(SystemExit):
        T.train(args(shards, out, "S0", resume="auto", tokens=999 * 64))
