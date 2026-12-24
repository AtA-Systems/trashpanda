"""No GPU or model download is required."""

import hashlib
from pathlib import Path

import pytest
import torch

from scripts import bench_ms7 as bench

pytestmark = pytest.mark.unit


def test_scratch_shape_and_update():
    with torch.random.fork_rng(devices=[]):
        model = bench.Scratch()
        assert sum(p.numel() for p in model.parameters()) == bench.PARAMS
        opt = torch.optim.AdamW(model.parameters())
        before = model.action.detach().clone()
        for k in [1, 5]:
            loss = model(torch.randint(0, 30522, (2, k, 20)), torch.randn(2, k, 16))
            assert loss.shape == (2, k + 1)
            loss.sum().backward()
        opt.step()
        assert (
            torch.isfinite(model.action).all()
            and (before != model.action).any(dim=1).all()
        )


def test_workload():
    for profile, (length, stress) in bench.PROFILES.items():
        for micro in bench.MICROS:
            batches = bench.batches(profile, micro, 99, "cpu")
            assert sum(len(y) for _, _, y in batches) == 64
            assert (
                sum(x.numel() for x, _, _ in batches)
                == (320 if stress else 192) * length
            )
            assert all(
                x.shape[:2] == f.shape[:2] and (y <= x.shape[1]).all()
                for x, f, y in batches
            )


def test_receipt_and_reserve():
    records = [
        {
            "tag": "hardware",
            "name": "Tesla T4",
            "memory": 15 * 1024**3,
            "params": bench.PARAMS,
            "script": hashlib.sha256(Path(bench.__file__).read_bytes()).hexdigest(),
        }
    ]

    def case(profile, micro, lanes):
        row = {
            "tag": "case",
            "profile": profile,
            "micro": micro,
            "lanes": lanes,
            "checks": lanes,
            "seconds": [6] * 3,
            "updates": [micro] * 3,
            "overlap": [0.8] * 3,
            "util": [90] * 3,
            "loss_sum": 2,
            "allocated": lanes * 1024**3,
            "reserved": lanes * 1024**3,
            "remaining": (15 - lanes) * 1024**3,
            "free_start": 15 * 1024**3,
        }
        records.append(row)
        return row

    for profile in bench.PROFILES:
        rows = bench.schedule(profile, case)
        assert max(r["lanes"] for r in rows) == 12
        assert rows[-1]["micro"] == (4 if profile == "mixed256" else 32)
    records.append({"tag": "complete"})
    bench.verify(records)
    records[1]["checks"] = 0
    with pytest.raises(ValueError, match="invalid case"):
        bench.verify(records)
