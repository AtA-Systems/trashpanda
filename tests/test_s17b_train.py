"""Synthetic CPU checks for the study-local 17B decoder."""
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from trashpanda.cognition.interfaces import Decoded
from trashpanda.cognition.language import TextDecoder

pytestmark = pytest.mark.unit


@pytest.fixture
def training(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s17b_train
    return s17b_train


@pytest.fixture
def batch(training):
    from s17b_data import slots
    examples = [('literal', 'Zéla'), ('status', 'conflict')] * 16
    return slots(examples, 'typed'), training.tokens(examples, 'es')


def test_character_targets(training):
    tok = training.make_decoder(1, 'cpu').tokenizer
    examples = [('literal', 'Zéla'), ('concept', 'library')]
    for lang, phrase in [('en', 'The library'), ('es', 'La biblioteca')]:
        ids = training.tokens(examples, lang)
        assert ids.shape == (2, 33) and ids.dtype == torch.long
        for row, text in zip(ids.tolist(), ['Zéla', phrase]):
            expected = [tok.BOS, *(tok.ids[c] for c in text), tok.EOS]
            assert row == expected + [tok.PAD] * (33 - len(expected))
    assert tok.batch(['a' * 31])[0, -1] == tok.EOS
    for bad in ([], ['a' * 32], ['€'], ['e\u0301']):
        with pytest.raises(ValueError):
            tok.batch(bad)


def test_greedy_spaces_and_eos(training):
    from s17b_data import slots
    model = training.make_decoder(1, 'cpu').eval()
    tok = model.tokenizer
    text = ' A  ñ! '

    def force_logits(module, inputs, output):
        step = output.shape[1] - 1
        logits = torch.zeros_like(output)
        logits[:, -1, [tok.PAD, tok.BOS]] = 2
        logits[0, -1, tok.ids[text[step]] if step < len(text) else tok.EOS] = 1
        logits[1, -1, tok.ids['A'] if step < 31 else tok.EOS] = 1
        logits[2, -1, tok.ids[' ']] = 1
        return logits

    model.output.register_forward_hook(force_logits)
    answer = slots([('literal', 'Zéla')] * 3, 'class')
    assert model.decode(answer) == [Decoded(text), Decoded('A' * 31), Decoded(' ' * 32, True)]


def test_architecture_objective_and_count(training, batch):
    model = training.make_decoder(1, 'cpu')
    assert isinstance(model, TextDecoder) and TextDecoder.MAX_OUTPUT == 8
    assert model.MAX_OUTPUT == 32 and model.positions.shape == (32, 64)
    assert model.adapter.weight.shape == (64, 256)
    assert model.block.linear1.weight.shape == (256, 64)
    assert model.block.self_attn.num_heads == model.block.multihead_attn.num_heads == 4
    assert model.block.norm_first and model.block.dropout.p == 0
    vocab = len(training.ALPHABET) + 3
    assert model.output.out_features == vocab
    # Positions + adapter + decoder block, then embedding and output head.
    assert sum(p.numel() for p in model.parameters()) == 85248 + 129 * vocab
    answer, ids = batch
    logits = model(answer, ids[:, :-1])
    expected = torch.stack([F.cross_entropy(row, target, ignore_index=model.tokenizer.PAD)
                            for row, target in zip(logits, ids[:, 1:])]).mean()
    torch.testing.assert_close(training.objective(model, *batch), expected)
    answer.values.requires_grad_()
    cost = training.counted_flops(model, *batch)
    assert isinstance(cost, int) and cost > 0
    assert answer.values.grad is None and model.adapter.weight.grad is not None
    with pytest.raises(ValueError):
        training.counted_flops(model, answer, ids[:, :-1])


def test_paired_initialization_and_replay(training, batch):
    fit = training.Fit(2, 'es', 'typed', 'cpu')
    control = training.Fit(2, 'es', 'class', 'cpu')
    assert (fit.parent, fit.lang, fit.width, fit.arm) == (2, 'es', 'typed', 'typed')
    assert (fit.key, fit.seed, fit.stream) == ('2-es-typed', 1702021, None)
    initial = fit.snapshot()
    assert set(initial) == {'key', 'seed', 'model', 'optim', 'total'}
    with pytest.raises(ValueError):
        control.restore(initial)
    fit.update(*batch)
    saved = fit.snapshot()
    torch.testing.assert_close(control.model.state_dict(), initial['model'], rtol=0, atol=0)
    assert not torch.equal(fit.model.adapter.weight, control.model.adapter.weight)
    assert torch.isfinite(fit.total).all() and (fit.total > 0).all()
    assert torch.nn.utils.get_total_norm([p.grad for p in fit.model.parameters()]) <= 1.00001
    fit.update(*batch)
    final = fit.snapshot()
    fit.reset()
    assert not fit.opt.state and not fit.total.any()
    torch.testing.assert_close(fit.model.state_dict(), initial['model'], rtol=0, atol=0)
    fit.restore(saved)
    fit.update(*batch)
    torch.testing.assert_close(fit.model.state_dict(), final['model'], rtol=0, atol=0)
    torch.testing.assert_close(fit.total, final['total'], rtol=0, atol=0)
    torch.testing.assert_close(fit.opt.state_dict()['state'], final['optim']['state'], rtol=0, atol=0)


@pytest.mark.parametrize('args', [(-1, 'en', 'class'), (3, 'es', 'typed'),
                                  (1, 'fr', 'typed'), (0, 'en', 'other')])
def test_invalid_fit(training, args):
    with pytest.raises(ValueError):
        training.Fit(*args, device='cpu')
