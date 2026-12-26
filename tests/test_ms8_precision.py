import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from scripts import ms8_precision as p


def test_views(monkeypatch):
    layer = SimpleNamespace(
        mlp=SimpleNamespace(down_proj=torch.nn.Linear(3, 1, bias=False))
    )
    layer.mlp.down_proj.weight.detach().fill_(1)
    model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))

    def loss(*a, **kw):
        x = torch.tensor(
            [[[6.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], requires_grad=True
        )
        layer.mlp.down_proj(x).sum().backward()

    monkeypatch.setattr(p.s, "assistant_loss", loss)
    out = p.views(model, lambda *a, **kw: {"input_ids": [1]}, ("q", "a"))
    torch.testing.assert_close(
        out,
        torch.tensor([[[0.75, 0.125, 0.125]], [[0.0, 0.5, 0.5]]], dtype=torch.float64),
    )
    assert not layer.mlp.down_proj._forward_pre_hooks
    with p.mask(model, [[]]):
        assert not layer.mlp.down_proj._forward_pre_hooks
    with p.mask(model, [[0]]):
        assert layer.mlp.down_proj(torch.ones(3)).item() == 2
    assert not layer.mlp.down_proj._forward_pre_hooks


def test_protected_and_matched():
    a = {g: torch.ones(2, 3, 10) for g in p.GROUPS}
    a["code"][0, 0, 0] = 100
    a["english"][1, 0, 1] = 100
    a["reasoning"][0, 0, 2] = 100
    a["facts"][:, 0, :3] = 1000
    a["facts"][:, 1, 1:4] = 100
    a["facts"][0, 2, 0] = 500
    a = {g: t / t.sum((1, 2), keepdim=True) for g, t in a.items()}
    masks = p.choose(a, 3)
    assert masks["target"] == [[], [1, 2, 3], []]
    assert masks == p.choose(a, 3)
    for x, y in zip(masks["target"], masks["random"], strict=True):
        assert len(x) == len(y) and not set(x) & set(y)
    with pytest.raises(ValueError, match="eligible"):
        p.choose(a, 30)
    a["facts"][0] = float("nan")
    with pytest.raises(ValueError, match="scores"):
        p.choose(a, 3)


def test_replay():
    fit, probes = p.pools()
    assert len(fit["code"]) == 32
    a = {g: torch.full((2, 24, 4864), 1 / (24 * 4864)) for g in p.GROUPS}
    stock = {k: [1.0] * len(v) for k, v in probes.items()}
    h = {
        "plan": p.plan(),
        "gpu": "Tesla T4",
        "torch": "test",
        "cuda": "test",
        "transformers": "4.57.6",
        "load_s": 1,
    }
    rows = [
        h,
        *[{g: p.s.encode(v)} for g, v in a.items()],
        {"stock": stock, "selection": p.choose(a)},
        {"target": stock, "restored": stock},
        {"random": stock, "restored": stock},
        {"seconds": 2, "peak": 3},
    ]

    def replay():
        return p.receipt("\n".join(map(json.dumps, rows)).encode())

    assert replay()["means"]["target"]["code"] == 1
    rows[-2]["restored"] = {}
    with pytest.raises(ValueError, match="restore"):
        replay()
    rows.pop()
    with pytest.raises(ValueError, match="stream"):
        replay()
