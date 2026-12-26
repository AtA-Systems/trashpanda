import pytest

torch = pytest.importorskip("torch")
from scripts import ms8_salient as s


def test_contrast():
    code = torch.ones(3, 2, 8)
    other = code.clone()
    other[:, 0, 2] = 99
    other[:, 1, 5] = 100
    result = s.select(code, other, 2)
    assert result["target"] == [[0, 2], [0, 5]]
    assert result == s.select(code, other, 2)
    for a, b in zip(*result.values(), strict=True):
        assert not set(a) & set(b) and len(b) == 2
    with pytest.raises(ValueError):
        s.select(code, other, 5)
    with pytest.raises(ValueError):
        s.select(code * 0, other, 2)


def test_sensitivity_and_rollback():
    m = torch.nn.Module()
    m.model = torch.nn.Module()
    m.model.layers = torch.nn.ModuleList()
    for _ in range(2):
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.down_proj = torch.nn.Linear(3, 3, bias=False)
        layer.mlp.down_proj.weight.data.copy_(torch.eye(3))
        m.model.layers.append(layer)
    m.requires_grad_(False)
    x = torch.tensor([[[1.0, -2.0, 3.0], [2.0, -3.0, 4.0]]], requires_grad=True)

    def forward():
        y = x
        for layer in m.model.layers:
            y = layer.mlp.down_proj(y)
        return y

    v = s.sensitivity(m, lambda: forward().sum().backward())
    assert v.tolist() == [[3, 5, 7], [3, 5, 7]]
    with pytest.raises(ValueError, match="missing gradient"):
        s.sensitivity(m, forward)
    with pytest.raises(RuntimeError, match="abort"), s.remove_channels(m, [[0], [1]]):
        assert forward().tolist() == [[[0, 0, 3], [0, 0, 4]]]
        raise RuntimeError("abort")
    with pytest.raises(ValueError), s.remove_channels(m, [[0], [5]]):
        pass
    assert torch.equal(x, forward())
    assert not any(l.mlp.down_proj._forward_pre_hooks for l in m.model.layers)


def test_receipt():
    import json

    h = {
        "plan": s.plan(),
        "gpu": "Tesla T4",
        "torch": "test",
        "cuda": "test",
        "transformers": "4.57.6",
        "load_s": 2,
    }
    fit, probes = s.panels()
    scores = {k: torch.ones(len(v), 24, 4864) for k, v in fit.items()}
    scores["other"][:, :, 100] = 3
    raw = {
        "selected": s.select(**scores),
        "scores": {k: s.encode(x) for k, x in scores.items()},
    }
    stock = {k: [1.0] * len(v) for k, v in probes.items()}
    target = {**stock, "other": [2.0] * 9}
    rows = [
        h,
        raw,
        {"stock": stock},
        {"target": target, "restored": stock},
        {"random": stock, "restored": stock},
        {"seconds": 3, "peak": 2000},
    ]

    def data():
        return "\n".join(map(json.dumps, rows)).encode()

    out = s.receipt(data())
    assert (
        out["target_minus_random"]["other"] == 1
        and out["means"]["target"]["facts"] == 2
    )
    assert all(len(v) == 45 and 100 in v for v in out["selection"]["target"])
    rows[3]["restored"] = target
    with pytest.raises(ValueError, match="restore"):
        s.receipt(data())
    raw["selected"]["target"][0][0] = 111
    with pytest.raises(ValueError, match="selection"):
        s.receipt(data())
    with pytest.raises(ValueError, match="incomplete"):
        s.receipt(b"")
    with pytest.raises(ValueError, match="measurement"):
        s.summary({**stock, "code": [float("nan")] * 24})
