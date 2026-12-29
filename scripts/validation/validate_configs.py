#!/usr/bin/env python3
"""Validate every DGPT config and experiment arm.

Checks: JSON Schema, structural rules the schema cannot express, and the memory
budget at the configured micro-batch (via research/calculations/dgpt_calc.py).
Run from the repo root: python scripts/validation/validate_configs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "calculations"))
import dgpt_calc  # noqa: E402

SCHEMA = json.loads((ROOT / "schemas" / "model_config.schema.json").read_text())


def rules(name: str, cfg: dict) -> list[str]:
    m, errs = cfg["model"], []
    if m["n_heads"] % m["n_kv_heads"]:
        errs.append("n_heads must be divisible by n_kv_heads")
    if m["n_heads"] * m["head_dim"] != m["d_model"]:
        errs.append("n_heads * head_dim must equal d_model")
    if m["head_dim"] % 2:
        errs.append("head_dim must be even for RoPE")
    if m["type"] == "loop":
        msg, ar = m["messages"], m["attnres"]
        if msg["enabled"]:
            if m["passes"] < 2:
                errs.append("messages need passes >= 2")
            if m["core_layers"] % msg["bank_every_layers"]:
                errs.append("core_layers must be a multiple of bank_every_layers")
            if msg["gate"] == "lowrank" and "gate_rank" not in msg:
                errs.append("lowrank gate needs gate_rank")
        if ar["enabled"]:
            n = m["prelude_layers"] + m["core_layers"] + m["coda_layers"]
            for part in ("prelude_layers", "core_layers", "coda_layers"):
                if m[part] % ar["layers_per_block"]:
                    errs.append(f"{part} must be a multiple of attnres.layers_per_block")
            if n % ar["layers_per_block"]:
                errs.append("total layers must be a multiple of layers_per_block")
    elif m.get("attnres", {}).get("enabled") and m["n_layers"] % m["attnres"]["layers_per_block"]:
        errs.append("n_layers must be a multiple of attnres.layers_per_block")
    t = cfg["train"]
    mb, gb = t["micro_batch_sequences"], t["global_batch_sequences"]
    if gb % (2 * mb):
        errs.append("global_batch_sequences must split over 2 GPUs x micro-batch")
    mem = dgpt_calc.memory(cfg, mb)
    if not mem["fits_t4"]:
        errs.append(f"estimated peak {mem['peak_gib']:.2f} GiB exceeds T4 budget at micro-batch {mb}")
    return errs


def main() -> int:
    failures = 0
    configs = {p.relative_to(ROOT).as_posix(): dgpt_calc.load(p) for p in sorted((ROOT / "configs").rglob("dgpt_*.yaml"))}
    arms = {f"arm {k}": v for k, v in dgpt_calc.arms().items()}
    for name, cfg in {**configs, **arms}.items():
        errs = []
        try:
            jsonschema.validate({k: v for k, v in cfg.items() if k not in ("arm", "title", "tier")}, SCHEMA)
        except jsonschema.ValidationError as e:
            errs.append(f"schema: {e.message} at {list(e.absolute_path)}")
        errs += rules(name, cfg)
        status = "OK  " if not errs else "FAIL"
        n = dgpt_calc.count(cfg)["unique"]
        mb = cfg["train"]["micro_batch_sequences"]
        print(f"{status} {name:42s} params {n:>11,}  mb {mb:>2}  peak {dgpt_calc.memory(cfg, mb)['peak_gib']:5.2f} GiB")
        for e in errs:
            print(f"      - {e}")
        failures += bool(errs)
    print(f"\n{len(configs) + len(arms)} configurations checked, {failures} failing")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
