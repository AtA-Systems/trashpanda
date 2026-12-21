"""Synthetic CPU contract tests only; no study data or checkpoints."""
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from trashpanda.cognition.interfaces import Decoded, Slots

pytestmark = pytest.mark.unit


@pytest.fixture
def train(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s17a_train
    return s17a_train


def test_tokens(train):
    assert (len(train.SOURCE.words), len(train.TARGET.words)) == (98, 48)
    texts = ['route e0 .', 'e1']
    local = train.input_tokens(texts, 'en', False)
    assert torch.equal(local, train.Tokenizer(train.vocab('en')).batch(texts))
    src = train.input_tokens(texts, 'en', True)
    assert src.dtype == torch.long and src.shape == (2, 6)
    assert [train.SOURCE.words[i] for i in src[1]] == ['<bos>', '<en>', 'e1', '<eos>', '<pad>', '<pad>']
    assert train.input_tokens(['e0 ' * 94], 'es', True).shape == (1, 97)
    for bad in ('ruta', '<bos>', '<eos>', '<unk>', '<pad>', 'e0 ' * 95):
        with pytest.raises(ValueError):
            train.input_tokens([bad], 'en', True)
    examples = [('en', 'e0'), ('es', 'v3')]
    teacher = train.output_tokens(examples)
    assert teacher.dtype == torch.long and teacher.shape == (2, 9)
    for row, (lang, symbol) in zip(teacher, examples):
        local = train.s16c_text.tokens(lang, [('N', symbol)])[0]
        assert [train.TARGET.words[i] for i in row] == [f'<{lang}>', *(
            train.s16c_text.tokenizer(lang).words[i] for i in local[1:])]


@pytest.mark.parametrize('module', ['en', 'es', 'control'])
def test_fit_contract_and_replay(train, module):
    fit, other = [train.Fit(2, module, arm, 'cpu') for arm in train.ARMS]
    assert fit.key == f'2-{module}-limited' and fit.parent == 13102
    assert fit.lang == module and fit.width == fit.arm == 'limited'
    assert fit.seed == 1701020 + train.MODULES.index(module)
    assert all(torch.equal(p, q) for p, q in zip(fit.model.parameters(), other.model.parameters()))
    control = module == 'control'
    inputs = train.input_tokens(['e0', 'e1 .'], 'en' if control else module, control)
    if control:
        targets = train.output_tokens([('en', 'e0'), ('es', 'v1')])
        assert sum(p.numel() for p in fit.model.parameters()) == 2_523_568
        with torch.no_grad():
            logits = fit.model(inputs, targets[:, :-1])
            keep = targets[:, 1:] != train.TARGET.PAD
            expected = F.cross_entropy(logits[keep], targets[:, 1:][keep])
            torch.testing.assert_close(fit.model(inputs, targets[:, :2]), logits[:, :2])
    else:
        assert fit.model.embedding.embedding_dim == 128
        with torch.no_grad():
            slots, _ = fit.model(inputs)
            targets = Slots(torch.zeros_like(slots.values), slots.valid)
            expected = train.s16b_train.objective(fit.model, inputs, targets)
    cost = train.counted_flops(other.model, inputs, targets)
    assert isinstance(cost, int) and cost > 0
    fit.update(inputs, targets)
    torch.testing.assert_close(fit.total[0], expected)
    assert fit.total[1] > 0
    checkpoint = fit.snapshot()
    with pytest.raises(ValueError):
        other.restore(checkpoint)
    fit.update(inputs, targets)
    end = fit.snapshot()
    fit.reset()
    assert not fit.total.any() and not fit.opt.state
    assert all(torch.equal(p, q) for p, q in zip(fit.model.parameters(), other.model.parameters()))
    fit.restore(checkpoint)
    fit.update(inputs, targets)
    torch.testing.assert_close(fit.model.state_dict(), end['model'], rtol=0, atol=0)
    torch.testing.assert_close(fit.total, end['total'], rtol=0, atol=0)
    torch.testing.assert_close(fit.opt.state_dict()['state'], end['optim']['state'], rtol=0, atol=0)


def test_greedy_shared_memory_and_eos(train, monkeypatch):
    model = train.make_model('control', 1701002, 'cpu').eval()
    inputs = train.input_tokens(['e0', 'e1'], 'es', True)
    memories = []
    model.transformer.encoder.register_forward_hook(lambda m, args, out: memories.append(out))

    def scripted(memory, pad, prefix):
        assert memory is memories[0]
        lang = train.TARGET.words[prefix[0, 0]][1:-1]
        teacher = train.output_tokens([(lang, 'e0')])
        logits = torch.zeros(2, prefix.shape[1], 48)
        logits[0, -1, teacher[0, prefix.shape[1]]] = 1
        logits[1, -1, train.TARGET.ids['e1']] = 1
        logits[:, -1, train.TARGET.UNK] = 2
        return logits

    monkeypatch.setattr(model, '_logits', scripted)
    outputs = model.decode(inputs)
    assert len(memories) == 1
    assert outputs == {lang: [Decoded(train.s16c_text.render(lang, 'N', 'e0'), False),
                              Decoded(' '.join(['e1'] * 8), True)] for lang in train.LANGS}
