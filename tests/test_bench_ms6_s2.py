"""Offline S2 calibration checks. No accelerator allocation or training."""

import hashlib
from pathlib import Path

import pytest
import torch

from scripts import bench_ms6_s2 as bench

pytestmark = pytest.mark.unit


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
