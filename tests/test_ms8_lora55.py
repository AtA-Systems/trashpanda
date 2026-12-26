"""CPU-only checks for additive rank-seven MLP adapters."""

from copy import deepcopy
from math import sqrt

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scripts.ms8_lora55 import LoRA

pytestmark = pytest.mark.unit
SHAPE = (2, 9, 13)
NAMES = ('gate_proj', 'up_proj', 'down_proj')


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


class ToyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Decoder()
        self.head = nn.Linear(9, 17)

    def forward(self, x):
        return self.head(self.model(x))


def adapter(model):
    return LoRA(model, shape=SHAPE, base_id='toy')


def test_initialization_logits_freeze_and_removal():
    model = ToyLM()
    x = torch.randn(2, 3, 9)
    logits = model(x).detach()
    original = deepcopy(model.state_dict())
    rng = torch.get_rng_state()
    with adapter(model) as edit:
        assert torch.equal(rng, torch.get_rng_state())
        assert torch.equal(model(x), logits)
        assert isinstance(edit.masters, tuple)
        snapshot = edit.state_dict()
        assert snapshot['version'] == 1
        assert snapshot['spec'] == ('toy', SHAPE, 5e-5, 0.01)
        keys = [(i, name, f) for i in range(2) for name in NAMES for f in 'AB']
        assert list(snapshot['records']) == keys
        generator = torch.Generator().manual_seed(42)
        for key, p in zip(keys, edit.masters, strict=True):
            i, name, factor = key
            out_dim, in_dim = getattr(model.model.layers[i].mlp, name).weight.shape
            if factor == 'A':
                expected = nn.init.kaiming_uniform_(torch.empty(7, in_dim), a=sqrt(5),
                                                    generator=generator)
            else:
                expected = torch.zeros(out_dim, 7)
            assert torch.equal(p, expected)
            record = snapshot['records'][key]
            assert set(record) == {'value'} and torch.equal(record['value'], p)
        model(x).square().sum().backward()
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        for j, p in enumerate(edit.masters):
            assert bool(p.grad.count_nonzero()) == bool(j % 2)
        edit.step()
        assert all(p.grad is None for p in edit.masters)
        with torch.no_grad():
            assert not torch.equal(model(x), logits)
        torch.testing.assert_close(original, model.state_dict(), atol=0, rtol=0)
    assert torch.equal(model(x), logits)


def test_gradients_against_merged_weights_and_clipped_adamw():
    model = Decoder()
    x = torch.randn(2, 3, 9)
    with adapter(model) as edit:
        with torch.no_grad():
            for b in edit.masters[1::2]:
                b.normal_(std=0.05)
        ref = [nn.Parameter(p.detach().clone()) for p in edit.masters]
        opt = torch.optim.AdamW(ref, lr=5e-5, weight_decay=0.01, foreach=False)
        factors = iter(ref)
        weights = {}
        for name, w in model.named_parameters():
            a, b = next(factors), next(factors)
            weights[name] = w + b @ a
        expected = torch.func.functional_call(Decoder(), weights, (x,))
        actual = model(x)
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        expected.square().mean().backward()
        for p, q in zip(edit.masters, ref, strict=True):
            torch.testing.assert_close(p.grad, q.grad)
            q.grad = p.grad.clone()
        nn.utils.clip_grad_norm_(ref, 0.01, foreach=False)
        opt.step()
        edit.step(max_grad_norm=0.01)
        for p, q, record in zip(edit.masters, ref, edit.state_dict()['records'].values(), strict=True):
            assert torch.equal(p, q)
            assert torch.equal(record['exp_avg'], opt.state[q]['exp_avg'])


def test_exact_restart_and_reset():
    model = Decoder()
    resumed = deepcopy(model)
    x, y = torch.randn(2, 3, 9)
    with adapter(model) as first, adapter(resumed) as second:
        initial = first.state_dict()
        model(x).sum().backward()
        first.step()
        checkpoint = first.state_dict()
        for record in checkpoint['records'].values():
            assert set(record) == {'value', 'step', 'exp_avg', 'exp_avg_sq'}
            assert all(t.is_cpu and not t.requires_grad for t in record.values())
        model(y).sum().backward()
        first.step()
        second.load_state_dict(checkpoint)
        resumed(y).sum().backward()
        second.step()
        assert torch.equal(model(x), resumed(x))
        torch.testing.assert_close(first.state_dict()['records'], second.state_dict()['records'],
                                   atol=0, rtol=0)
        second.load_state_dict(initial)
        torch.testing.assert_close(initial['records'], second.state_dict()['records'], atol=0, rtol=0)


def test_invalid_restore_and_failed_step_are_atomic():
    model = Decoder()
    x = torch.randn(2, 9)
    with adapter(model) as edit:
        model(x).sum().backward()
        edit.step()
        before = edit.state_dict()
        for field, bad in [('value', torch.ones(1)), ('step', torch.tensor(2.)),
                           ('exp_avg', torch.full((9, 7), float('nan'))),
                           ('exp_avg_sq', -torch.ones(9, 7))]:
            broken = deepcopy(before)
            records = list(broken['records'].values())
            records[0]['value'].zero_()
            records[-1][field] = bad
            with pytest.raises(ValueError):
                edit.load_state_dict(broken)
        with pytest.raises(ValueError):
            edit.load_state_dict(dict(before, spec=('other', SHAPE, 5e-5, 0.01)))
        model(x).sum().backward()
        edit.masters[-1].grad.fill_(float('inf'))
        with pytest.raises(FloatingPointError):
            edit.step()
        assert all(p.grad is None for p in edit.masters)
        torch.testing.assert_close(before['records'], edit.state_dict()['records'], atol=0, rtol=0)


def test_invalid_base():
    with pytest.raises(ValueError):
        LoRA(Decoder(), base_id='toy')
    with pytest.raises(ValueError):
        adapter(Decoder().double())
    model = Decoder()
    model.layers[-1].mlp.down_proj = nn.Linear(9, 13)
    with pytest.raises(ValueError):
        adapter(model)
    assert all(p.requires_grad for p in model.parameters())
