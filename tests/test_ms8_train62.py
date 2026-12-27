import io

import pytest

torch = pytest.importorskip("torch")
from scripts import ms8_train62 as t


def save(obj):
    f = io.BytesIO()
    torch.save(obj, f)
    return f.getvalue()


def test_recipe():
    diff = {k for k, v in t.plan().items() if t.recipe.plan().get(k) != v}
    assert diff == {"arm", "selection", "coordinates", "initialization"}
    assert t.plan()["coordinates"] == 273802
    assert (
        t.plan()["selection"]
        == "5bdad8ebb25728fde96462a65ec4b33c7e6962edbdc0646fbc5f639fccc6bcbf"
    )
    assert t.COUNT == 26614 and len(t.BOUNDARIES) == 26


def test_uneven_shards():
    # Cover all matrices with disjoint sorted synthetic coordinates.
    ids = torch.arange(t.SIZE) * t.MATRIX * 72 // t.SIZE
    spec = {**t.plan(), "selection": t.editor_spec(ids)[1]}
    records = {
        k: {
            "step": torch.tensor(float(t.COUNT)),
            **{f: torch.full(shape, float(i + 1)) for i, f in enumerate(t.old.FIELDS)},
        }
        for k, shape in t.layout(ids).items()
    }
    state = {"version": 1, "spec": t.editor_spec(ids), "records": records}
    losses = [i / 1000 for i in range(t.COUNT)]
    shards = list(t.pack(state, spec, losses, ids))
    assert [len(s["values"]) for s in shards] == [205352, 205352, 205351, 205351]
    parts = list(map(save, shards))
    assert max(map(len, parts)) < 10 * 2**20
    restored, history = t.restore(parts, spec, t.COUNT, ids)
    assert t.fingerprint(restored) == t.fingerprint(state) and losses == history
    with pytest.raises(ValueError, match="metadata"):
        t.restore(parts[::-1], spec, t.COUNT, ids)
    with pytest.raises(ValueError, match="selection"):
        t.restore(parts, spec, t.COUNT, ids + 1)
    shards[1]["losses"][0] += 1
    with pytest.raises(ValueError, match="history"):
        t.restore(list(map(save, shards)), spec, t.COUNT, ids)


def test_physical_audit_and_resume(monkeypatch):
    nn = torch.nn
    m = nn.Module()
    m.model = nn.Module()
    m.model.layers = nn.ModuleList()
    for _ in range(24):
        layer = nn.Module()
        layer.mlp = nn.Module()
        for name in ("gate_proj", "up_proj", "down_proj"):
            f = nn.Linear(2, 2, bias=False)
            f.weight.data.fill_(0.25)
            setattr(layer.mlp, name, f)
        m.model.layers.append(layer)
    p = t.Pruner(m)
    ids = torch.arange(72) * 4
    monkeypatch.setattr(t, "SIZE", 72)
    monkeypatch.setattr(t, "MATRIX", 4)
    monkeypatch.setattr(t, "BOUNDARIES", (1,))
    old = p.zero(ids)
    monkeypatch.setattr(t, "BASE", p.audit(ids, old))
    with t.scalar.ScalarEdit(m, ids, base_id=t.old.small.REV, lr=t.LR) as edit:
        assert t.audit(m, ids, old, edit.state_dict())[1] == [0] * 72
        sum(
            mod(torch.ones(1, 2)).sum()
            for mod in m.modules()
            if isinstance(mod, nn.Linear)
        ).backward()
        edit.step(max_grad_norm=1.0)
        state = edit.state_dict()
        assert t.audit(m, ids, old, state)[1] == [1] * 72
        spec = {**t.plan(), "selection": t.editor_spec(ids)[1]}
        parts = list(map(save, t.pack(state, spec, [0.5], ids)))
        recovered, _ = t.restore(parts, spec, 1, ids)
        edit.load_state_dict(recovered)
        assert t.fingerprint(state) == t.fingerprint(edit.state_dict())
        w = next(m.parameters()).detach()
        w[1, 1] += 1
        with pytest.raises(ValueError, match="frozen identity"):
            t.audit(m, ids, old, state)
        w[0, 0] = 1
        with pytest.raises(ValueError, match="physical writes"):
            t.audit(m, ids, old, state)
