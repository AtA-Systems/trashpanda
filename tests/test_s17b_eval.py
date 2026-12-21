"""17B scoring checks with synthetic decodes only."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from trashpanda.cognition.interfaces import Decoded

pytestmark = pytest.mark.unit


@pytest.fixture
def scoring(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s17b_data as data
    import s17b_eval as scoring

    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.lang = 'en'

        def load_state_dict(self, state):
            self.lang = state['lang']

        def decode(self, wire):
            assert not self.training and not torch.is_grad_enabled()
            result = []
            for x, mask in zip(wire.values, wire.valid):
                if x[0, 0] and mask.sum() == 1:
                    result.append(Decoded('Zéla', False))
                    continue
                example, = data.inverse(data.Slots(x[None], mask[None]))
                text = data.render(example, self.lang)
                exhausted = example == ('status', 'conflict') or (text == 'Zéla' and self.lang == 'en')
                errors = {'Zála': 'Zala', 'Daro': 'daro'} if self.lang == 'en' else {'Drao': 'Dra'}
                result.append(Decoded(errors.get(text, text), exhausted))
            return result

    monkeypatch.setattr(scoring, 'make_decoder', lambda seed, device: Fake())
    return scoring


@pytest.mark.parametrize('arm', ['typed', 'class'])
def test_validate(scoring, arm, monkeypatch):
    names = tuple('Val' + a + b for a in 'abcdefghijklmnop' for b in 'abcdefghijklmnop')
    monkeypatch.setattr(scoring, 'splits', lambda: {'val': names})
    fit = SimpleNamespace(model=scoring.make_decoder(1, 'cpu'), arm=arm, lang='en')
    assert scoring.validate(fit) == dict(names=len(names), correct=256 if arm == 'typed' else 0,
                                         terminated=256, concept=12, status=1)
    assert fit.model.training


def test_final(scoring, monkeypatch):
    names = ('Zéla', 'Zála', 'Daro', 'Drao')
    monkeypatch.setattr(scoring, 'splits', lambda: {'test': names, 'long': ('Abcdefghijklm',)})
    monkeypatch.setattr(scoring, 'pairs', lambda: [names[:2], names[2:]])
    calls = []

    def load(key):
        calls.append(key)
        return {'lang': key.split('-')[1]}

    report = scoring.final(load)
    assert sorted(calls) == [f'{i}-{lang}-{arm}' for i in range(3)
                             for lang in ('en', 'es') for arm in ('class', 'typed')]
    assert report['class_ceiling']['test'] == .25
    for start in report['starts'].values():
        en = start['en']['typed']
        test = en['test']
        assert test['correct'] == 1 and test['terminated'] == 3
        assert test['case_only'] == test['diacritic_only'] == 1
        assert test['mean_edit_distance'] == .5 and test['length_correct'] == 4
        assert test['accented']['correct'] == 0 and test['by_length']['4']['exact'] == .25
        assert en['long']['exact'] == 1 and en['status']['exact'] == .5
        assert start['es']['typed']['pairs']['minimal']['exact'] == 1
        assert start['both']['typed']['pairs']['permute']['exact'] == 0
        assert start['both']['typed']['pairs']['minimal']['exact'] == 0
        assert start['both']['typed']['test']['correct'] == 0
        assert start['es']['deltas']['typed_minus_class']['test'] == .5
        assert start['es']['ablated']['test']['correct'] == 1
        assert start['es']['deltas']['ablated_minus_class']['test'] == 0
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert not any(name in encoded for name in names)
