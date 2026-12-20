"""CPU parity, greedy generation and checkpoint replay for 16C."""
from pathlib import Path

import pytest
import torch

from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Decoded, Slots
from trashpanda.cognition.language import Anchor, TextDecoder
from trashpanda.cognition.objectives import language_loss
from trashpanda.cognition.tasks import ANSWERS

pytestmark = pytest.mark.unit


@pytest.fixture
def training(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s16c_train
    return s16c_train


@pytest.fixture
def batch(training):
    import s16c_text

    anchor = Anchor(resolve('latent-core-research')).requires_grad_(False)

    def make(lang, step=0):
        examples = s16c_text.batch(step)
        ids = torch.tensor([ANSWERS.index(symbol) for _, symbol in examples])
        return anchor.answers(ids), s16c_text.tokens(lang, examples)

    return make


@pytest.mark.parametrize('width', [64, 128, 256, 512])
def test_checked_objective_parity(training, batch, width, monkeypatch):
    answer, tokens = batch('en')
    model = training.make_decoder(width, 'en', 123, 'cpu')
    assert isinstance(model, TextDecoder)
    assert model.adapter.weight.shape == (width, 256)
    assert model.block.linear1.weight.shape == (4 * width, width)
    assert model.block.norm_first and model.block.self_attn.num_heads == model.block.multihead_attn.num_heads == 4
    assert model.block.dropout.p == 0 and model.MAX_OUTPUT == 8
    expected = language_loss(model(answer, tokens[:, :-1]), tokens[:, 1:]).mean()
    expected.backward()
    grads = [p.grad for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    monkeypatch.setattr(Slots, 'checked', lambda *a, **kw: pytest.fail('revalidated anchor slots'))
    actual = training.objective(model, answer, tokens)
    actual.backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close([p.grad for p in model.parameters()], grads)


@pytest.mark.parametrize('style', ['N', 'C', 'R'])
def test_greedy_start_suppression_and_punctuation(training, batch, style):
    model = training.make_decoder(64, 'es', 123, 'cpu').eval()
    answer, _ = batch('es')
    tok = model.tokenizer
    start = tok.BOS if style == 'N' else tok.ids[f'<{style}>']
    forbidden = [tok.PAD, tok.BOS, tok.ids['<C>'], tok.ids['<R>']]

    def check_start(module, inputs):
        assert (inputs[0][:, 0] == start).all()

    def force_logits(module, inputs, output):
        # Invalid starts outrank the preferred text. Row zero never terminates.
        n = output.shape[1]
        logits = torch.zeros_like(output)
        logits[:, -1, forbidden] = 2
        logits[:, -1, {1: tok.ids['e3'], 2: tok.ids['.']}.get(n, tok.EOS)] = 1
        logits[0, -1, tok.UNK] = 1.5
        return logits

    model.embedding.register_forward_pre_hook(check_start)
    model.output.register_forward_hook(force_logits)
    rows = model.decode(answer) if style == 'N' else model.decode(answer, style)
    assert rows == [Decoded(' '.join(['<unk>'] * 8), True)] + [Decoded('e3.')] * 15
    with pytest.raises(ValueError):
        model.decode(answer, 'X')


def test_update_restore_reset(training, batch, monkeypatch):
    fit = training.Fit(13102, 'es', 64, 'cpu')
    assert (fit.key, fit.seed, fit.stream) == ('13102-es-64', 1620210, None)
    first, second = batch('es'), batch('es', 1)
    initial = fit.snapshot()
    assert set(initial) == {'key', 'seed', 'model', 'optim', 'total'}
    monkeypatch.setattr(Slots, 'checked', lambda *a, **kw: pytest.fail('revalidated anchor slots'))
    fit.update(*first)
    saved = fit.snapshot()
    assert torch.isfinite(fit.total).all() and (fit.total > 0).all()
    assert not torch.equal(initial['model']['adapter.weight'], fit.model.adapter.weight)
    assert torch.nn.utils.get_total_norm([p.grad for p in fit.model.parameters()]) <= 1.00001
    fit.update(*second)
    final = fit.snapshot()

    def check(expected):
        actual = fit.snapshot()
        assert actual['optim']['param_groups'] == expected['optim']['param_groups']
        for key in ('model', 'total'):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        torch.testing.assert_close(actual['optim']['state'], expected['optim']['state'], rtol=0, atol=0)

    fit.reset()
    check(initial)
    fit.update(*first)
    check(saved)
    fit.reset()
    fit.restore(saved)
    fit.update(*second)
    check(final)
    with pytest.raises(ValueError):
        fit.restore(dict(saved, seed=fit.seed + 1))


def test_counted_flops(training, batch):
    answer, tokens = batch('en')
    small = training.make_decoder(64, 'en', 1, 'cpu')
    large = training.make_decoder(128, 'en', 1, 'cpu')
    cost = training.counted_flops(small, answer, tokens)
    assert isinstance(cost, int) and cost > 0
    assert small.adapter.weight.grad is not None
    assert training.counted_flops(small, *batch('en', 1)) == cost
    assert training.counted_flops(large, answer, tokens) > cost
    with pytest.raises(ValueError):
        training.counted_flops(small, answer, tokens[:, :-1])
