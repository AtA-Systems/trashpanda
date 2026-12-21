"""Invented CPU-only pairs and randomly initialized interfaces; no checkpoints."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from trashpanda.cognition import tasks
from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Decoded
from trashpanda.cognition.language import Anchor, TextDecoder, TextEncoder, Tokenizer
from trashpanda.cognition.model import Core
from trashpanda.cognition.training import pad_fields

pytestmark = pytest.mark.acceptance


@pytest.fixture
def evaluation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s16_eval
    return s16_eval


def test_invented_pair(evaluation):
    config = resolve('latent-core-research')
    pair = [dict(family='graph', start='e1', labels=['l2'], edges=[['e1', 'l2', 'e3']]),
            dict(family='variables', target='e4', instructions=[['set', 'e4', 'v5']])]
    anchor = Anchor(config)
    core = Core(config).eval().requires_grad_(False)
    parent = dict(anchor=anchor.state_dict(), core=core.state_dict(), vocab={})
    for lang in ['en', 'es']:
        words = sorted({word for t in pair for word in tasks.render(t, lang, 0).split()})
        vocab = parent['vocab'][lang] = ['<pad>', '<bos>', '<eos>', '<unk>', *words]
        tokenizer = Tokenizer(vocab)
        parent[f'encoder_{lang}'] = TextEncoder(config, tokenizer).state_dict()
        parent[f'decoder_{lang}'] = TextDecoder(config, tokenizer).state_dict()
    banked, parts = evaluation.prepare(parent, 'cpu')
    for module in (banked, *parts.values()):
        assert not module.training and not any(p.requires_grad for p in module.parameters())
    cached = evaluation.cache(banked, parts, {'mixed': [pair]}, 'cpu')
    (inputs, gold), = cached['mixed']
    assert gold == ['e3', 'v5']
    fields = pad_fields([tasks.structured_rows(t, 32) for t in pair], 32)
    fields[:, 16, 0] = tasks.FIELDS.index('get')
    fields[:, 16, 4:] = fields[:, 0, 4:]
    fields[:, 0, 4:] = 0
    expected = anchor.inputs(fields)
    torch.testing.assert_close(inputs['structured'].values, expected.values)
    torch.testing.assert_close(inputs['structured'].valid, expected.valid)
    with pytest.raises(ValueError):
        banked.inputs(fields)
    for lang in ['en', 'es']:
        encoded = parts[f'encoder_{lang}'].encode([tasks.render(t, lang, 0) for t in pair])
        torch.testing.assert_close(inputs[lang].values, encoded.values)
    results = evaluation.evaluate(core, cached, parts)
    assert len(results['mixed']) == 6
    json.dumps(results, allow_nan=False)


def test_shared_answers_and_pair_counts(evaluation, monkeypatch):
    import s16_core
    calls = []

    def run(core, slots):
        calls.append(slots)
        return slots, None, None

    class Decoder:
        def __init__(self, outputs):
            self.outputs = outputs

        def decode(self, answer):
            assert answer is calls[-1]
            return self.outputs

    monkeypatch.setattr(s16_core, 'run_core', run)
    parts = {'decoder_en': Decoder([Decoded('The destination is e1.'), Decoded('v2'),
                                    Decoded('The destination is e1.', True), Decoded('The value is v3.')]),
             'decoder_es': Decoder([Decoded('El destino es e1.'), Decoded('El valor es v2.'),
                                    Decoded('e1 e1'), Decoded('v22')])}
    inputs = {key: object() for key in ('structured', 'en', 'es')}
    cached = {'g': [(inputs, ['e1', 'v2'] * 2)]}
    scores = evaluation.evaluate(None, cached, parts)['g']
    assert calls == list(inputs.values())
    for source in inputs:
        for target in ('en', 'es'):
            assert scores[f'{source}->{target}'] == dict(
                pairs=2, both_correct=1, flags=[True, False], correct=2, fidelity=2)
