"""Synthetic CPU checks for cumulative scalar pruning."""

import pytest

torch = pytest.importorskip("torch")
from scripts import ms8_edit_pilot
from scripts.ms8_prune58 import Pruner

pytestmark = pytest.mark.unit


@pytest.fixture
def model():
    root = torch.nn.Module()
    root.other = torch.nn.Parameter(torch.tensor([7.0]))
    root.layer = torch.nn.Module()
    root.layer.mlp = torch.nn.Module()
    for name, data in [
        ("up_proj", [[-3, 0, 2], [1, -2, 1]]),
        ("gate_proj", [[1, -1, 3], [1, -1, 1]]),
        ("down_proj", [[-1, 2], [4, 1], [1, 1]]),
        ("other_proj", [[1]]),
    ]:
        layer = torch.nn.Module()
        # Noncontiguous storage must not turn physical writes into scratch writes.
        weight = torch.tensor(data, dtype=torch.float32).T.contiguous().T
        layer.weight = torch.nn.Parameter(weight)
        setattr(root.layer.mlp, name, layer)
    return root


def activity():
    return {
        "layer.mlp.up_proj.weight": torch.tensor([2.0, 1.0, 0.0]),
        "layer.mlp.gate_proj.weight": torch.ones(3),
        "layer.mlp.down_proj.weight": torch.tensor([0.5, 1.0]),
    }


def reference(model, rms):
    scores = []
    offset = 0
    for name, w in model.named_parameters():
        if name in rms:
            for i, value in enumerate(w.detach().flatten().tolist()):
                if value:
                    scores.append(
                        (abs(value) * rms[name][i % w.size(1)].item(), offset + i)
                    )
            offset += w.numel()
    return [i for _, i in sorted(scores)]


def test_rank(model):
    p = Pruner(model)
    rms = activity()
    assert p.layout() == [[name, 6] for name in rms]
    for tied in (False, True):
        if tied:
            for v in rms.values():
                v.zero_()
        expected = reference(model, rms)
        for limit in range(21):
            ids = p.rank(rms, limit)
            assert ids.device.type == "cpu" and ids.dtype == torch.int64
            assert ids.tolist() == expected[:limit]


def test_cumulative_round_trip(model):
    p = Pruner(model)
    stock = ms8_edit_pilot.audit(model, {"records": {}}, {})[0]
    rms = activity()
    parts, values = [], []
    for limit in (4, 6, 262144):
        expected = reference(model, rms)
        ids = p.rank(rms, limit)
        assert ids.tolist() == expected[:limit]
        before = torch.cat(
            [w.flatten() for n, w in model.named_parameters() if n in rms]
        )
        old = p.zero(ids)
        assert old.dtype == torch.float32 and old.device.type == "cpu"
        assert torch.equal(old, before[ids])
        parts.append(ids)
        values.append(old)
        assert p.audit(torch.cat(parts), torch.cat(values)) == stock
        assert reference(model, rms) == expected[limit:]
        rms["layer.mlp.gate_proj.weight"].mul_(10)
    assert p.rank(rms, 5).numel() == 0
    model.other.detach().add_(1)
    assert p.audit(torch.cat(parts), torch.cat(values)) != stock
    model.other.detach().sub_(1)
    for ids, old in reversed(list(zip(parts, values))):
        p.restore(ids, old)
    assert ms8_edit_pilot.audit(model, {"records": {}}, {})[0] == stock


@pytest.mark.parametrize("invalid", [[0, 0], [-1], [18], [0.0], [[0]], [12, 1]])
def test_zero_rejects_without_partial_edits(model, invalid):
    p = Pruner(model)
    before = [w.detach().clone() for w in model.parameters()]
    with pytest.raises(ValueError):
        p.zero(torch.tensor(invalid))
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_verify_before_restore(model):
    p = Pruner(model)
    ids = torch.tensor([0, 12])
    old = p.zero(ids)
    with pytest.raises(ValueError, match="already zero"):
        p.zero(ids)
    model.layer.mlp.down_proj.weight.detach()[0, 0] = 1
    for check in (p.audit, p.restore):
        with pytest.raises(ValueError, match="physical zero"):
            check(ids, old)
    assert model.layer.mlp.up_proj.weight[0, 0] == 0
