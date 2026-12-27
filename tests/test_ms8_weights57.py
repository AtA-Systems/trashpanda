import io
import json

import pytest

torch = pytest.importorskip("torch")
from scripts import ms8_weights57 as weights

train = weights.train


@pytest.fixture
def toy(monkeypatch):
    nn = torch.nn
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList()
    layout = {}
    views = []
    for i in range(22):
        layer = nn.Module()
        model.model.layers.append(layer)
        layer.mlp = nn.Module()
        for name in ("gate_proj", "up_proj", "down_proj"):
            down = name == "down_proj"
            proj = nn.Linear(3, 2) if down else nn.Linear(2, 3)
            setattr(layer.mlp, name, proj)
            view = proj.weight.detach().T if down else proj.weight.detach()
            view.copy_(torch.arange(6).reshape(3, 2) + 10 * len(views))
            views.append(view)
            layout[i, name, (2, 0)] = (2, 2)
    views[0][0] = torch.tensor([-0.0, 0.0])
    monkeypatch.setattr(train.old, "shapes", lambda arm: layout)
    monkeypatch.setattr(train.old, "SIZE", 264)
    empty = {"records": {}}
    monkeypatch.setattr(train, "BASE", train.audit(model, empty, empty)[0])
    return model, views


def check(model, views, original, expected, result, state=None):
    assert json.loads(json.dumps(result)) == {
        "base": train.BASE,
        "changed": [int((x[[2, 0]] != y).sum()) for x, y in zip(original, expected)],
        "selected_sha256": train.sha(torch.stack(expected).numpy().tobytes()),
        "state": state,
    }
    for view, old, new in zip(views, original, expected):
        old[[2, 0]] = new
        assert torch.equal(view.view(torch.int32), old.view(torch.int32))
    assert not any(m._forward_hooks or m._backward_hooks for m in model.modules())


@pytest.mark.parametrize("arm", ["stock", "scramble"])
def test_control(toy, arm):
    model, views = toy
    original = [v.clone() for v in views]
    expected = [v[[2, 0]] for v in views]
    if arm == "scramble":
        rng = torch.Generator().manual_seed(5701)
        expected = [x.flatten()[torch.randperm(4, generator=rng)].view(2, 2) for x in expected]
    before = torch.get_rng_state()
    versions = [v._version for v in views]
    result = weights.apply(model, arm)
    assert torch.equal(before, torch.get_rng_state())
    if arm == "stock":
        assert versions == [v._version for v in views]
    check(model, views, original, expected, result)


def test_rejects_nonstock(toy):
    model, views = toy
    with pytest.raises(ValueError, match="arm"):
        weights.apply(model, "other")
    views[0][1].zero_()
    with pytest.raises(ValueError, match="stock identity"):
        weights.apply(model, "scramble")


def test_trained(toy, monkeypatch, tmp_path):
    model, views = toy
    original = [v.clone() for v in views]
    expected = [v[[2, 0]] + 1 for v in views]
    expected[0][0, 0] -= 1
    records = {
        key: {
            "value": x,
            "exp_avg": torch.zeros_like(x),
            "exp_avg_sq": torch.ones_like(x),
            "step": torch.tensor(float(train.COUNT)),
        }
        for key, x in zip(train.old.shapes("refined"), expected)
    }
    plan = train.plan()
    losses = [1.0] * train.COUNT
    parts = []
    for i, shard in enumerate(train.pack({"records": records}, plan, losses)):
        buf = io.BytesIO()
        torch.save(shard, buf)
        parts.append(buf.getvalue())
        (tmp_path / f"part{i}.pt").write_bytes(parts[-1])
    state, _ = train.restore(parts, plan, train.COUNT)
    digest = train.fingerprint(state)
    receipt = {
        "base": train.BASE,
        "parts": [train.sha(p) for p in parts],
        "history_sha": train.sha(json.dumps(losses).encode()),
        "changed": [3] + [4] * 65,
        "state": digest,
    }
    report = {"plan": plan, "records": {"26614": receipt}}
    monkeypatch.setattr(weights, "FINAL", tmp_path)
    monkeypatch.setattr(weights, "REPORT", tmp_path / "report.json")
    for obj, key in [(report, "plan"), *[(receipt, k) for k in receipt]]:
        saved = obj[key]
        obj[key] = None
        weights.REPORT.write_text(json.dumps(report))
        with pytest.raises(ValueError):
            weights.apply(model, "trained")
        obj[key] = saved
        assert all(torch.equal(a, b) for a, b in zip(views, original))
    weights.REPORT.write_text(json.dumps(report))
    result = weights.apply(model, "trained")
    check(model, views, original, expected, result, digest)
