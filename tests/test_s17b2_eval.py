"""17B2 scorer tests: synthetic wires and scripted decodes only."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from trashpanda.cognition.interfaces import Decoded

pytestmark = pytest.mark.unit
SHORT = ('Zéla', 'Daro', 'Perla')
LONG = ('Abcdefghijklm', 'Nopqrstuvwxyz')


@pytest.fixture
def scoring(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s17b_data as wire
    import s17b2_eval as scoring

    class Fake(torch.nn.Module):
        def __init__(self, seed, device):
            super().__init__()
            assert device == 'cpu'
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.lang, self.arm = 'en', 'short'

        def load_state_dict(self, state):
            self.lang, self.arm = state['lang'], state['arm']

        def decode(self, slots):
            assert not self.training and not torch.is_grad_enabled()
            if len(slots.values) == 1:
                assert slots.valid.sum() == 1 and slots.values[0, 0, 0] == 1
                return [Decoded('Zéla', False)]
            rows = []
            for example in wire.inverse(slots):
                text = wire.render(example, self.lang)
                exhausted = example == ('status', 'conflict')
                if self.arm == 'short':
                    exhausted |= text == 'Zéla'
                    if text == LONG[0]:
                        text = text[:-2]
                elif self.lang == 'es' and text == 'Daro':
                    text = 'Duro'
                rows.append(Decoded(text, exhausted))
            return rows

    monkeypatch.setattr(scoring, 'make_decoder', Fake)
    return scoring


@pytest.mark.parametrize('arm,short,long', [('short', 191, 191), ('wide', 192, 192)])
def test_validate(scoring, monkeypatch, arm, short, long):
    suffixes = [a + b for a in 'abcdefghijklm' for b in 'abcdefghijklmnop'][:191]
    monkeypatch.setattr(scoring, 'splits', lambda: {
        'val': ['Zéla'] + ['Va' + x for x in suffixes],
        'val_long': [LONG[0]] + ['Vabcdefghij' + x for x in suffixes],
    })
    model = scoring.make_decoder(0, 'cpu')
    model.arm = arm
    model.train(arm == 'short')
    fit = SimpleNamespace(model=model, lang='en', arm=arm, key=f'0-en-{arm}')
    assert scoring.validate(fit) == dict(short=short, long=long, n=192, concept=12, status=1)
    assert model.training == (arm == 'short')


def test_final(scoring, monkeypatch):
    monkeypatch.setattr(scoring, 'splits', lambda: {'test': SHORT, 'long': LONG})
    calls = []

    def load(key):
        calls.append(key)
        _, lang, arm = key.split('-')
        return dict(lang=lang, arm=arm)

    report = scoring.final(load)
    assert sorted(calls) == [f'{i}-{lang}-{arm}' for i in range(3)
                             for lang in ('en', 'es') for arm in ('short', 'wide')]
    assert set(report['starts']) == {'0', '1', '2'}
    for start in report['starts'].values():
        both = start['both']
        test = both['short']['test']
        assert test['terminated'] == test['correct'] == 2
        assert test['premature_eos'] == 0 and test['prefix_char_accuracy'] == 1
        assert both['short']['long']['premature_eos'] == 1
        assert both['short']['long']['normalized_char_accuracy'] == pytest.approx(12 / 13)
        assert start['en']['wide']['test']['exact'] == 1
        assert start['es']['wide']['test']['exact'] == both['wide']['test']['exact'] == 2 / 3
        four = both['wide']['test']['by_length']['4']
        assert four['normalized_char_accuracy'] == .875 and four['prefix_char_accuracy'] == .625
        assert both['paired']['test']['by_length']['4'] == dict(n=2, gains=1, losses=1)
        assert both['paired']['long']['gains'] == 1 and both['paired']['long']['losses'] == 0
        for arm in ('short', 'wide'):
            control = both[arm + '_ablated']
            assert control['test']['correct'] == 1 and control['long']['correct'] == 0
            assert control['status']['exact'] == .5 and control['concept']['exact'] == 1
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert not any(name in encoded for name in SHORT + LONG)
