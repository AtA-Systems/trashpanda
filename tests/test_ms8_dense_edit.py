"""Tiny CPU checks against ordinary, fully differentiable dense projections."""

from copy import deepcopy
from io import BytesIO

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scripts.ms8_dense_edit import DenseEdit

pytestmark = pytest.mark.unit
SHAPE = (4, 7, 13)
SELECTION = {3: [12, 0], 1: [7, 2, 4]}


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        _, h, w = SHAPE
        self.gate_proj = nn.Linear(h, w, bias=False)
        self.up_proj = nn.Linear(h, w, bias=False)
        self.down_proj = nn.Linear(w, h, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Module() for _ in range(SHAPE[0]))
        for layer in self.layers:
            layer.mlp = MLP()

    def forward(self, x):
        for layer in self.layers:
            x = x + layer.mlp(x)
        return x


def editor(model, selection=SELECTION):
    return DenseEdit(model, selection, shape=SHAPE, base_id='fixture-v1', lr=0.02)


def coordinates(model, *, gradients=False):
    for i in sorted(SELECTION):
        for name in ('gate_proj', 'up_proj', 'down_proj'):
            weight = getattr(model.layers[i].mlp, name).weight
            data = weight.grad if gradients else weight.detach()
            rows = data.T if name == 'down_proj' else data
            yield rows, sorted(SELECTION[i])


def test_dense_equivalence_and_in_place_updates():
    torch.manual_seed(10)
    model = Decoder()
    reference = deepcopy(model)
    original = deepcopy(model)
    pointers = [p.data_ptr() for p in model.parameters()]
    opt = torch.optim.AdamW(reference.parameters(), lr=0.02, foreach=False)
    with editor(model) as edit:
        for batch in (2, 3):
            x = torch.randn(batch, 5, 7).transpose(0, 1)
            model(x).square().sum().backward()
            reference(x).square().sum().backward()
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        for master, (rows, ids) in zip(edit.masters, coordinates(reference, gradients=True),
                                      strict=True):
            torch.testing.assert_close(master.grad, rows[ids])
        edit.step()
        opt.step()
        assert [p.data_ptr() for p in model.parameters()] == pointers
        # Patch only selected entries in the untouched copy, checking everything else bitwise.
        for (rows, ids), (expected, _), (actual, _) in zip(
                coordinates(original), coordinates(reference), coordinates(model), strict=True):
            torch.testing.assert_close(actual[ids], expected[ids])
            assert not torch.equal(rows[ids], actual[ids])
            rows[ids] = actual[ids]
        for before, after in zip(original.parameters(), model.parameters(), strict=True):
            assert torch.equal(before.view(torch.int32), after.view(torch.int32))
    assert not model(x).requires_grad


def test_ablation_restores_on_error():
    model = Decoder()
    x = torch.randn(2, 4, 7)
    with editor(model) as edit:
        model(x).sum().backward()
        edit.step()
        before = deepcopy(model.state_dict())
        with pytest.raises(ZeroDivisionError), edit.ablate():
            assert not model(x).requires_grad
            for rows, ids in coordinates(model):
                assert not rows[ids].count_nonzero()
            with pytest.raises(RuntimeError):
                edit.step()
            raise ZeroDivisionError
        for key, value in model.state_dict().items():
            assert torch.equal(value, before[key])


def test_checkpoint_exact_continuation():
    torch.manual_seed(42)
    model = Decoder()
    resumed = deepcopy(model)
    path = BytesIO()
    with editor(model) as first, editor(resumed) as second:
        for _ in range(3):
            model(torch.randn(2, 3, 7)).sum().backward()
            first.step()
        snapshot = first.state_dict()
        batches = [torch.randn(2, 3, 7) for _ in range(3)]
        for x in batches:
            model(x).sum().backward()
            first.step()
        for record in snapshot['records'].values():
            assert all(t.is_cpu and not t.requires_grad for t in record.values())
        torch.save(snapshot, path)
        path.seek(0)
        second.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
        for p, state in second._optimizer.state.items():
            assert state['step'].is_cpu and state['step'].ndim == 0
            assert state['exp_avg'].device == state['exp_avg_sq'].device == p.device
        for x in batches:
            resumed(x).sum().backward()
            second.step()
        for a, b in zip(model.parameters(), resumed.parameters(), strict=True):
            assert torch.equal(a, b)
        torch.testing.assert_close(first.state_dict()['records'], second.state_dict()['records'],
                                   atol=0, rtol=0)


def test_invalid_restore_is_atomic():
    model = Decoder()
    with editor(model) as edit:
        model(torch.randn(2, 7)).sum().backward()
        with pytest.raises(RuntimeError):
            edit.state_dict()
        edit.step()
        before = deepcopy(model.state_dict())
        state = edit.state_dict()
        for field, bad in [('step', torch.tensor(1.5)), ('step', torch.tensor(2.)),
                           ('step', torch.ones(1)), ('value', torch.ones(1)),
                           ('value', torch.ones(2, 7, dtype=torch.float64)),
                           ('exp_avg', torch.tensor(float('nan')).expand(2, 7)),
                           ('exp_avg_sq', -torch.ones(2, 7))]:
            broken = deepcopy(state)
            records = list(broken['records'].values())
            records[0]['value'].zero_()
            records[-1][field] = bad
            with pytest.raises(ValueError):
                edit.load_state_dict(broken)
        with pytest.raises(ValueError):
            edit.load_state_dict(dict(state, spec=('other', SHAPE, 0.02, 0.01)))
        with pytest.raises(ValueError):
            edit.load_state_dict(dict(state, records={}))
        with pytest.raises(ValueError):
            edit.load_state_dict(dict(state, version=True))
        with pytest.raises(ValueError):
            edit.load_state_dict(dict(state, spec=('fixture-v1', SHAPE, torch.ones(2), 0.01)))
        broken = deepcopy(state)
        record = next(iter(broken['records'].values()))
        del record['step']
        with pytest.raises(ValueError):
            edit.load_state_dict(broken)
        del record['exp_avg'], record['exp_avg_sq']
        with pytest.raises(ValueError):
            edit.load_state_dict(broken)
        torch.testing.assert_close(state['records'], edit.state_dict()['records'], atol=0, rtol=0)
        for key, value in model.state_dict().items():
            assert torch.equal(value, before[key])


@pytest.mark.parametrize('selection', [{}, {4: [1]}, {1: []}, {1: [13]}, {1: [2, 2]}])
def test_invalid_selection(selection):
    with pytest.raises(ValueError):
        editor(Decoder(), selection)


def test_invalid_base():
    with pytest.raises(ValueError):
        DenseEdit(Decoder(), SELECTION, base_id='fixture-v1')
    with pytest.raises(ValueError):
        editor(Decoder().double())
    mixed = Decoder()
    mixed.layers[0].double()
    with pytest.raises(ValueError):
        editor(mixed)
    split = Decoder()
    split.register_buffer('other', torch.empty(1, device='meta'))
    with pytest.raises(ValueError):
        editor(split)


def test_frozen_embedding_accumulation_and_global_clip():
    torch.manual_seed(31)
    model = Decoder()
    model.embed = nn.Embedding(17, 7)
    reference = deepcopy(model)
    with editor(model) as edit:
        for _ in range(2):
            ids = torch.randint(17, (2, 5))
            model(model.embed(ids)).square().sum().backward()
            reference(reference.embed(ids)).square().sum().backward()
        assert not model.embed.weight.requires_grad and model.embed.weight.grad is None
        grads = [rows[ids] for rows, ids in coordinates(reference, gradients=True)]
        norm = torch.cat(grads).norm()
        assert norm > 0.1
        edit.step(max_grad_norm=0.1)
        for p, grad in zip(edit.masters, grads, strict=True):
            # First Adam moment exposes the scale, unlike the normalized first update.
            torch.testing.assert_close(edit._optimizer.state[p]['exp_avg'],
                                       grad * (0.1 / (norm + 1e-6)) * 0.1)
            assert p.grad is None
        assert torch.equal(model.embed.weight, reference.embed.weight)


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), 1e30])
def test_failed_update_rolls_back(bad):
    model = Decoder()
    with editor(model) as edit:
        model(torch.randn(2, 7)).sum().backward()
        edit.step()
        snapshot = edit.state_dict()
        before = deepcopy(model.state_dict())
        model(torch.randn(2, 7)).sum().backward()
        edit.masters[-1].grad.fill_(bad)
        with pytest.raises(FloatingPointError):
            edit.step()
        assert all(p.grad is None for p in edit.masters)
        torch.testing.assert_close(before, model.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(snapshot['records'], edit.state_dict()['records'],
                                   atol=0, rtol=0)


def test_reject_missing_gradients_and_invalid_clip():
    with editor(Decoder()) as edit:
        for limit in (0, -1, float('inf'), float('nan'), True):
            with pytest.raises(ValueError):
                edit.step(max_grad_norm=limit)
        with pytest.raises(RuntimeError, match='missing'):
            edit.step()
