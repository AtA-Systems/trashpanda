"""Tiny scripted 16C decoders and synthetic slots only; never draw a scoring panel."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from trashpanda.cognition.interfaces import Decoded, Slots
from trashpanda.cognition.tasks import ANSWERS

pytestmark = pytest.mark.acceptance


class Anchor:
    def answers(self, ids):
        return Slots(ids.float()[:, None, None], torch.ones(len(ids), 1, dtype=torch.bool))

    def classify(self, slots):
        return torch.nn.functional.one_hot(slots.values[:, 0, 0].long(), len(ANSWERS)).float()


@pytest.fixture
def ev(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s16c_eval
    return s16c_eval


def _symbols(slots):
    return [ANSWERS[i] for i in slots.values[:, 0, 0].long().tolist()]


def test_permitted_reconstruction(ev):
    seen = []

    class Decoder:
        def decode(self, slots, style):
            symbols = _symbols(slots)
            seen.extend((style, s) for s in symbols)
            return [Decoded(ev.text.render('es', style, s), style == 'R' and s == 'e0') for s in symbols]

    assert ev.reconstruction(Decoder(), 'es', Anchor()) == dict(correct=39, total=40)
    assert sorted(seen) == sorted(ev.text.EXAMPLES)


def test_independent_error_counts(ev):
    rows = [Decoded('You arrive at e0.'), Decoded('You arrive at e1.'),
            Decoded('You arrive at e0.', True), Decoded('You arrive at e0. Again.'),
            Decoded('e0 e0'), Decoded('no answer'), Decoded('e12')]
    counts = ev._counts(rows, ['e0'] * 7, 'en', 'N', ['e0', 'e1'] + ['v0'] * 5)
    assert counts == dict(total=7, meaning=3, form=2, correct=1, terminated=6, exhausted=1,
                          missing=1, multiple=1, invalid=1, extra=4, flags=[True] + [False] * 6,
                          anchor_agreement=2, anchor_correct=1, correct_given_anchor=1)


@pytest.fixture
def synthetic(ev, monkeypatch):
    anchor = Anchor()
    calls = []
    groups = {'hop': ['e0', 'e1'], 'lookup': ['v1', 'v0']}

    class Installed:
        def __init__(self, lang):
            self.lang = lang

        def decode(self, slots):
            return [Decoded(ev.text.render(self.lang, 'C', s)) for s in _symbols(slots)]

    parts = {f'decoder_{lang}': Installed(lang) for lang in ('en', 'es')}

    def inputs(a, p, panel, device):
        assert a is anchor and p is parts and panel is groups and device == 'cpu'
        rows = {}
        for group, gold in groups.items():
            routes = {src: (src, gold) for src in ('en', 'es', 'structured')}
            rows[group] = [(routes, gold)]
        return rows

    def run(core, inputs):
        assert not core.training and not torch.is_grad_enabled()
        calls.append(inputs)
        src, gold = inputs
        # One upstream error on Spanish hop, including a change of R partition.
        read = ['e1', 'e1'] if src == 'es' and gold[0] == 'e0' else gold
        return anchor.answers(torch.tensor([ANSWERS.index(s) for s in read])), None, None

    monkeypatch.setattr(ev.scoring, 'prepare', lambda *args: (anchor, parts))
    monkeypatch.setattr(ev.scoring, 'cache', inputs)
    monkeypatch.setattr(ev, 'make_core', lambda *args: (torch.nn.Identity(), None))
    monkeypatch.setattr(ev, 'run_core', run)
    return groups, calls


def test_cached_validation(ev, synthetic):
    groups, calls = synthetic
    panel = ev.cache({'core': {}}, groups, 'cpu')

    class Decoder:
        def decode(self, slots, style):
            assert style in ('C', 'N') and len(slots.values) == 8
            return [Decoded(s if style == 'N' and s == 'v0' else ev.text.render('en', style, s))
                    for s in _symbols(slots)]

    for _ in range(2):
        assert ev.validate(Decoder(), 'en', panel) == {
            'C': dict(pairs=4, both_correct=3, meaning=3, form=4),
            'N': dict(pairs=4, both_correct=1, meaning=3, form=2)}
    assert len(calls) == 6


@pytest.mark.parametrize('split', ['val', 'test'])
def test_standalone(ev, synthetic, monkeypatch, split):
    groups, calls = synthetic
    monkeypatch.setattr(ev.text, 'panels', lambda: (groups, {}, set()) if split == 'val' else ({}, groups, set()))
    monkeypatch.setattr(ev.train, 'WIDTHS', (64, 256))

    class Decoder(torch.nn.Module):
        def __init__(self, width, lang, seed, device):
            super().__init__()
            self.lang = lang
            self.register_buffer('bad', torch.tensor(0))

        def decode(self, slots, style):
            assert not self.training and not torch.is_grad_enabled()
            assert split == 'test' or style != 'R'
            bad = 'e1' if style == 'R' else ANSWERS[self.bad.item()]
            return [Decoded(s if s == bad else ev.text.render(self.lang, style, s)) for s in _symbols(slots)]

    monkeypatch.setattr(ev.train, 'make_decoder', Decoder)
    states = {f'13100-{lang}-{width}': dict(model={'bad': torch.tensor(0 if width == 64 else 9)},
                                            matched={'bad': torch.tensor(16)} if lang == 'en' else None)
              for lang in ('en', 'es') for width in (64, 256)}
    report = ev.evaluate({13100: {'core': {}}}, states.pop, split, 'cpu')
    json.dumps(report, allow_nan=False)
    assert not states and len(calls) == 6
    ref = report['references']['13100']
    assert set(ref['installed']['es']['direct']) == {'C'}
    assert ref['reads']['hop']['es'] == dict(gold=['e0', 'e1'], anchor=['e1', 'e1'])
    assert set(report['fits']['13100-es-64']) == {'terminal'}
    fit = report['fits']['13100-en-64']
    assert fit['matched']['direct']['N']['correct'] == 16
    direct = fit['terminal']['direct']
    assert direct['N']['vs_fresh256']['gains'] == direct['N']['vs_fresh256']['losses'] == 1
    blocks = fit['terminal']['integrated']
    assert set(blocks['hop']) == {'en->en', 'es->en', 'structured->en'}
    assert blocks['hop']['en->en']['C']['vs_installed']['losses'] == 1
    assert blocks['lookup']['es->en']['N']['vs_fresh256']['gains'] == 1
    assert blocks['hop']['es->en']['N']['pair_flags'] == [False]
    macro = report['macro']['64']['terminal']
    assert macro['language']['N'] == dict(blocks=8, paired_accuracy=.5)
    assert macro['structured']['N']['blocks'] == 4
    if split == 'val':
        assert set(direct) == set(blocks['hop']['en->en']) == {'C', 'N'}
    else:
        subsets = direct['R']['subsets']
        assert subsets['seen_all']['total'] == subsets['held_out_all']['total'] == 8
        assert subsets['seen_e']['vs_N']['gains'] == subsets['held_out_e']['vs_N']['losses'] == 1
        spanish = blocks['hop']['es->en']['R']['subsets']
        assert spanish['seen_e']['total'] == spanish['held_out_e']['total'] == 1
        assert spanish['seen_e']['anchor_agreement'] == 1
        assert spanish['seen_e']['anchor_correct'] == 0
        assert spanish['held_out_v']['total'] == 0
