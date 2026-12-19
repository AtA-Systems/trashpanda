"""Synthetic CPU checks for a single 16B fit."""
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from trashpanda.cognition.config import resolve
from trashpanda.cognition.language import Tokenizer

pytestmark = pytest.mark.unit


@pytest.fixture
def training(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s16b_train
    return s16b_train


@pytest.fixture
def batch(training):
    from s16_eval import BankedAnchor

    tokenizer = Tokenizer(['<pad>', '<bos>', '<eos>', '<unk>', 'e1', 'e2'])
    tokens = tokenizer.batch(['e1', 'e2 e1'])
    fields = torch.zeros(2, 32, 6, dtype=torch.long)
    fields[:, 0] = 1
    fields[1, 1] = 2
    anchor = BankedAnchor(resolve('latent-core-research')).requires_grad_(False)
    return tokenizer, tokens, anchor.inputs(fields)


@pytest.mark.parametrize('width', [64, 128, 256, 512])
def test_encoder_and_objective(training, batch, width):
    tokenizer, tokens, target = batch
    model = training.make_encoder(width, tokenizer, 123, 'cpu')
    assert model.block.linear1.weight.shape == (4 * width, width)
    assert model.block.norm_first and model.block.self_attn.num_heads == model.pool.num_heads == 4
    assert model.adapter.weight.shape == (256, width)
    assert target.valid.nonzero().tolist() == [[0, 0], [0, 16], [1, 0], [1, 1], [1, 16], [1, 17]]
    slots, logits = model(tokens)
    assert slots.values.shape == target.values.shape == (2, 32, 256)
    errors = (slots.values - target.values).square()
    alignment = torch.stack([row[mask].mean() for row, mask in zip(errors, target.valid)])
    validity = F.binary_cross_entropy_with_logits(logits, target.valid.float(), reduction='none').mean(1)
    loss = training.objective(model, tokens, target)
    torch.testing.assert_close(loss, (alignment + validity).mean())
    loss.backward()
    assert model.adapter.weight.grad.norm() > 0


def test_update_restore_reset(training, batch):
    tokenizer, tokens, target = batch
    fit = training.Fit(13102, 'es', 128, tokenizer, 'cpu')
    assert (fit.key, fit.seed, fit.stream) == ('13102-es-128', 1610211, None)
    def check_state(expected):
        actual = fit.snapshot()
        for key in ('model', 'total'):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        assert actual['optim']['param_groups'] == expected['optim']['param_groups']
        torch.testing.assert_close(actual['optim']['state'], expected['optim']['state'], rtol=0, atol=0)

    initial = fit.snapshot()
    fit.update(tokens, target)
    first = fit.snapshot()
    assert torch.isfinite(fit.total).all() and (fit.total > 0).all()
    assert not torch.equal(initial['model']['adapter.weight'], fit.model.adapter.weight)
    assert torch.nn.utils.get_total_norm([p.grad for p in fit.model.parameters()]) <= 1.00001
    fit.update(tokens, target)
    second = fit.snapshot()
    fit.reset()
    check_state(initial)
    fit.update(tokens, target)
    check_state(first)
    fit.reset()
    fit.restore(first)
    fit.update(tokens, target)
    check_state(second)
    with pytest.raises(ValueError):
        fit.restore(dict(first, key='13100-en-64'))


def test_counted_flops(training, batch):
    tokenizer, tokens, target = batch
    small = training.make_encoder(64, tokenizer, 1, 'cpu')
    large = training.make_encoder(128, tokenizer, 1, 'cpu')
    cost = training.counted_flops(small, tokens, target)
    assert isinstance(cost, int) and cost > 0
    assert small.adapter.weight.grad is not None
    assert training.counted_flops(small, tokens, target) == cost
    assert training.counted_flops(small, F.pad(tokens, (0, 3)), target) > cost
    assert training.counted_flops(large, tokens, target) > cost
