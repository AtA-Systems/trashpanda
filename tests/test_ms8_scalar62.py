"""CPU-only checks against a tiny fully differentiable model."""

import hashlib
from copy import deepcopy

import pytest
import torch
from torch import nn

from scripts.ms8_prune58 import Pruner
from scripts.ms8_scalar62 import ScalarEdit, spec

pytestmark = pytest.mark.unit
IDS = torch.tensor([0, 3, 7, 14, 30, 36, 44])


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Module()
        self.layer.mlp = nn.Module()
        self.layer.mlp.gate_proj = nn.Linear(3, 5)
        self.layer.mlp.up_proj = nn.Linear(3, 5)
        self.layer.mlp.down_proj = nn.Linear(5, 3)

    def forward(self, x):
        mlp = self.layer.mlp
        return mlp.down_proj(mlp.gate_proj(x).tanh() * mlp.up_proj(x))


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(62)
        yield Tiny()


def flat(model, *, grad=False):
    weights = Pruner(model).weights.values()
    return torch.cat([(w.grad if grad else w.detach()).flatten() for w in weights])


def test_physical_step_and_dense_gradients(model):
    Pruner(model).zero(IDS)
    dense = deepcopy(model)
    with ScalarEdit(model, IDS, base_id='tiny') as edit:
        assert all(not p.requires_grad for p in model.parameters())
        for _ in range(2):
            for _ in range(2):
                x = torch.randn(2, 4, 3)
                y = model(x)
                expected = dense(x)
                assert torch.equal(y, expected)
                y.square().sum().backward()
                expected.square().sum().backward()
                assert all(p.grad is None for p in model.parameters())
                torch.testing.assert_close(torch.cat([p.grad for p in edit.masters]),
                                           flat(dense, grad=True)[IDS], rtol=0, atol=0)
            edit.step()
            values = torch.cat(edit.masters).detach()
            assert values.ne(0).all()
            target = flat(dense)
            target[IDS] = values
            assert torch.equal(flat(model), target)
            for name, p in model.named_parameters():
                if name.endswith('.bias'):
                    assert torch.equal(p, dense.get_parameter(name))
            with edit.ablate():
                assert not flat(model)[IDS].any()
            assert torch.equal(flat(model), target)
            dense.load_state_dict(model.state_dict())
            dense.zero_grad()


def test_checkpoint_resume_and_mask_identity(model):
    other = deepcopy(model)
    Pruner(model).zero(IDS)
    fresh = deepcopy(model)
    x = torch.randn(4, 3)
    with ScalarEdit(model, IDS, base_id='tiny') as edit:
        model(x).sum().backward()
        edit.step()
        state = edit.state_dict()
        digest = hashlib.sha256(IDS.numpy().astype('<i8').tobytes()).hexdigest()
        assert state['spec'] == spec(IDS, 'tiny', 1e-5, 0.01) == ('tiny', digest, 1e-5, 0.01)
        assert list(state['records']) == [(0, 'layer.mlp.gate_proj.weight', ()),
                                          (2, 'layer.mlp.down_proj.weight', ())]
        with ScalarEdit(fresh, IDS, base_id='tiny') as resumed:
            resumed.load_state_dict(state)
            assert torch.equal(flat(fresh), flat(model))
            for net, editor in [(model, edit), (fresh, resumed)]:
                net(-x).sum().backward()
                editor.step()
            assert torch.equal(flat(fresh), flat(model))

    changed = IDS.clone()
    changed[0] = 1  # Same keys and shapes, different coordinates.
    Pruner(other).zero(changed)
    before = flat(other)
    with ScalarEdit(other, changed, base_id='tiny') as edit:
        with pytest.raises(ValueError, match='incompatible'):
            edit.load_state_dict(state)
        assert torch.equal(flat(other), before)


def test_reject_unzeroed(model):
    with pytest.raises(ValueError, match='already be zero'):
        ScalarEdit(model, IDS, base_id='tiny')
    assert all(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize('ids', [IDS.flip(0), IDS[:0], IDS.int(), torch.tensor([0, 0]),
                                 torch.tensor([-1]), torch.tensor([45])])
def test_reject_invalid_ids(model, ids):
    Pruner(model).zero(IDS)
    with pytest.raises(ValueError):
        ScalarEdit(model, ids, base_id='tiny')
    assert all(p.requires_grad for p in model.parameters())
