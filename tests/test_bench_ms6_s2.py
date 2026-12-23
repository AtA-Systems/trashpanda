"""Offline S2 calibration checks. No accelerator allocation or training."""

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch

from scripts import bench_ms6_s2 as bench

pytestmark = pytest.mark.unit


def test_reuse_recorded_rates_without_gpu():
    receipt = (
        Path(__file__).resolve().parents[1] / "reports/cognition/COG-EXP-020S2-t4.json"
    )
    raw = receipt.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (
        "d44cc8480a267e9051aba619cb057dc4f7377400e90238635c5b596559760b9c"
    )
    data = json.loads(raw)
    bench.verify(data)
    hours_per_step = (
        6 * 16384 * sum(1 / r["bytes_per_s"] for r in data["results"]) / 3600
    )
    steps = (610, 6100 + 5490, 61000 + 5490)
    assert [math.ceil(4 * hours_per_step * s) / 2 for s in steps] == [1.5, 22, 123.5]


def test_synthetic_pair():
    x, y = bench.fixture("reader", 10)
    shifted, src = bench.fixture("writer", 10)
    assert src.shape == (32, 512)
    assert torch.equal(torch.where(y == -100, x, y), src)
    assert ((x == 257).sum(1) == 77).all()
    assert (shifted[:, ::256] == 256).all()
    assert torch.equal(shifted[:, 257:], src[:, 256:-1])
    assert not torch.equal(src, bench.fixture("writer", 11)[1])
    assert torch.equal(x, bench.fixture("reader", 10)[0])


@pytest.mark.parametrize("role", bench.ROLES)
def test_architecture_and_boundary(role):
    model = bench.Model(role)
    assert sum(p.numel() for p in model.parameters()) == 10_720_896
    assert not model.mask[:256, 256:].any() and not model.mask[256:, :256].any()
    assert model.mask[1, 0] and model.mask[0, 1].item() == (role == "reader")
    inputs, targets = bench.fixture(role, 0)
    with torch.no_grad():
        assert torch.isfinite(model(inputs[:1], targets[:1]))


def test_bad_receipt():
    data = {
        "script_sha256": hashlib.sha256(Path(bench.__file__).read_bytes()).hexdigest(),
        "parameters": bench.PARAMS,
        "gpu": "Tesla T4",
        "device_bytes": 1000,
        "config": [32, 512, 8, 5, 125, 25],
        "results": [],
    }
    for role in bench.ROLES:
        data["results"].append(
            {
                "role": role,
                "window_seconds": [2] * 5,
                "bytes_per_s": 204800,
                "peak_allocated": 100,
                "peak_reserved": 200,
                "reference": "a" * 64,
                "replayed": "a" * 64,
                "fp16_loss": 5,
                "fp32_loss": 5,
                "skips": 0,
            }
        )
    bench.verify(data)
    data["results"][0]["bytes_per_s"] += 1
    with pytest.raises(ValueError, match="throughput"):
        bench.verify(data)
    data["results"][0]["bytes_per_s"] -= 1
    data["results"][1]["replayed"] = "b" * 64
    with pytest.raises(ValueError, match="replay"):
        bench.verify(data)
