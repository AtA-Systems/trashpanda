import hashlib
import io
import re
from pathlib import Path

import pytest

from scripts import ms8_fit as fit

pytestmark = pytest.mark.unit


def test_examples_replay_and_arithmetic():
    pairs = [fit.example(42, i) for i in range(64)]
    assert len(set(pairs)) == len(pairs)
    assert pairs[8:] == [fit.example(42, i) for i in range(8, 64)]
    for prompt, answer in pairs:
        x, m, *operations = map(int, re.findall(r"\d+", prompt))
        assert len(operations) == 6
        lines = answer.splitlines()
        for i in range(3):
            a, b = operations[2 * i : 2 * i + 2]
            y = (x * a + b) % m
            assert lines[i] == f"({x} * {a} + {b}) mod {m} = {y}"
            x = y
        assert lines[3:] == [f"Final: {x}"]


def test_scope_and_plan():
    spec = fit.plan("III")
    assert len(spec["targets"]) == 36
    assert set(spec["targets"]) == {f"{i}.{p}_proj" for i in range(9, 27) for p in "qv"}
    assert fit.plan("TTT")["data_sha256"] == spec["data_sha256"]
    assert fit.plan("III", seed=0)["data_sha256"] != spec["data_sha256"]
    with pytest.raises(ValueError):
        fit.plan("ITI")


def test_size_and_digest_before_deserialization(tmp_path):
    with pytest.raises(ValueError, match="size"):
        fit.publish(tmp_path, bytes(10 * 1024**2), 1)
    receipt = fit.publish(tmp_path, b"bad", 1)
    path = Path(receipt["path"])
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        fit.restore(path, receipt["sha256"], fit.plan("III"), "III")


def test_recovery_envelope(tmp_path):
    # Serialization only: two FP32 moments per adapter, no model or accelerator.
    torch = pytest.importorskip("torch")
    weights = {}
    for i, name in fit.TARGETS:
        width = 4096 if name == "q_proj" else 1024
        weights[f"{i}.{name}.down"] = torch.empty(fit.RANK, 2560)
        weights[f"{i}.{name}.up"] = torch.empty(width, fit.RANK)
    spec = fit.plan("III")
    state = {
        "plan": spec,
        "step": 8,
        "weights": weights,
        "optimizer": [
            [torch.empty_like(w), torch.empty_like(w)] for w in weights.values()
        ],
        "scaler": {"scale": 256.0},
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": bytes(8192),
    }
    buf = io.BytesIO()
    torch.save(state, buf)
    data = buf.getvalue()
    receipt = fit.publish(tmp_path, data, 8)
    assert receipt["bytes"] == len(data) < 10 * 1024**2
    sha = hashlib.sha256(data).hexdigest()
    assert receipt["sha256"] == sha
    path = receipt["path"]
    loaded = fit.restore(path, sha, spec, "TIT")
    assert loaded["step"] == 8
    assert list(loaded["weights"]) == list(weights)
    assert torch.equal(loaded["cpu_rng"], state["cpu_rng"])
    with pytest.raises(ValueError, match="core"):
        fit.restore(path, sha, spec, "ITI")
    with pytest.raises(ValueError, match="plan"):
        fit.restore(path, sha, fit.plan("III", steps=32), "III")
    with pytest.raises(ValueError, match="step"):
        fit.check(dict(state, step=65), spec, "III")
    with pytest.raises(ValueError, match="incomplete"):
        fit.check({"plan": spec, "step": 8}, spec, "III")


@pytest.mark.parametrize("stop", [0, 1, 7, 9, 16, 24, -8])
def test_invalid_interruption_before_device(tmp_path, stop):
    with pytest.raises(ValueError, match="intermediate checkpoint"):
        fit.fit(tmp_path, fit.plan("III", 16), stop_after=stop)
