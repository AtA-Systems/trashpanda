"""Synthetic examples and stand-in modules only; never open the study panels."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    import s17d_eval as ev
finally:
    sys.path.pop(0)

from trashpanda.cognition.interfaces import Decoded

pytestmark = pytest.mark.acceptance


def test_one_pass_controls_and_eos(monkeypatch):
    calls = Counter()
    group = (0, 1, 2, 0, 8, 9, 0, 3)
    panels = {c: [group] * 128 for c in ev.CONDITIONS}
    monkeypatch.setattr(ev.data, 'panels', lambda: {'test': panels})
    monkeypatch.setattr(ev.data, 'answer', int)
    monkeypatch.setattr(ev.text, 'input_tokens', lambda batch, lang: torch.tensor(batch))
    monkeypatch.setattr(ev.model, 'fields', torch.tensor)
    for name in ('input_wire', 'answer_wire', 'rule'):
        monkeypatch.setattr(ev.model, name, lambda x: x)

    class Fake(torch.nn.Module):
        def __init__(self, name, seed, device):
            super().__init__()
            assert device == 'cpu'
            self.name = name

        def encode(self, tokens):
            assert not self.training and not torch.is_grad_enabled()
            assert len(tokens) <= 128
            calls[self.name] += 1
            if self.name == 'enc_es':
                return tokens.masked_fill(tokens == 1, 8)
            return tokens

        def forward(self, slots):
            calls[self.name] += 1
            return torch.nn.functional.one_hot(slots.masked_fill(slots == 8, 0), 10).float()

        def decode(self, wire):
            calls[self.name] += 1
            lang = self.name[-2:]
            return [Decoded(ev.text.answer(i, lang), lang == 'es' and i == 2) for i in wire.tolist()]

    monkeypatch.setattr(ev.model, 'make', Fake)
    loaded = []
    result = ev.evaluate(1, lambda key: loaded.append(key) or {})
    assert loaded == [f'1-{name}' for name in ev.model.MODULES]
    chunks = 3 * 1024 // ev.CHUNK
    assert calls == Counter(enc_en=chunks, enc_es=chunks, core=3*chunks,
                            dec_en=6*chunks, dec_es=6*chunks)
    learned = result['learned']['common']['en->en']
    assert learned['missed_unsupported'] == .5
    assert learned['both_languages'] == .75
    assert learned['both_languages_joint'] == 1
    assert learned['direct_decisive'] == 1
    assert result['learned']['common']['en->es']['direct_decisive'] == 0
    rule = result['rule']['recombined']['es->en']
    assert rule['direct_switch'] == 0 and rule['direct_irrelevant'] == 1
    assert rule['false_refusal'] == 1/6 and rule['missed_unsupported'] == 0
    assert result['structured']['wording']['es->en']['direct_switch'] == 1
    assert result['decoder_only']['wording']['es->en']['exact'] == 1
    assert result['decoder_only']['wording']['es->es']['exact'] == 7/8
    json.dumps(ev.summarize(dict.fromkeys('012', result)), allow_nan=False)


def test_pairs_require_same_group_and_refusal_kind_matters_for_exact():
    gold = torch.tensor([0, 1, 2, 0, 8, 9, 0, 3] * 2)
    en = gold.clone()
    en[0], en[9] = 1, 0  # Opposite halves correct; no successful direct/switch pair.
    en[4], en[5] = 9, -1  # Wrong refusal kind, then invalid text.
    rates = ev._metrics(gold, gold, {'en': en, 'es': gold}, 'en')
    assert rates['direct'] == rates['switched_query'] == .5
    assert rates['direct_switch'] == rates['both_languages_joint'] == 0
    assert rates['missing'] == rates['conflict'] == .5
    assert rates['missed_unsupported'] == .25
    assert rates['same_room_duplicate'] == rates['unrelated_conflict'] == 1


def test_summary_means_and_validation():
    starts = {s: {a: {c: {r: dict.fromkeys(ev.METRICS, 0.) for r in ev.ROUTES}
                       for c in ev.CONDITIONS} for a in ev.ARMS} for s in '012'}
    route = starts['1']['rule']['common']['en->es']
    route['exact'] = 1.
    row = ev.summarize(starts)['rule']['common']
    assert row['by_route']['en->es']['exact'] == 1/3
    assert row['exact'] == 1/12
    for bad in (True, 1, '0', float('nan'), -0.1, 1.1):
        route['exact'] = bad
        with pytest.raises(ValueError):
            ev.summarize(starts)
    del route['exact']
    with pytest.raises(ValueError):
        ev.summarize(starts)
    with pytest.raises(ValueError):
        ev.summarize({'0': starts['0']})
    with pytest.raises(ValueError):
        ev.evaluate(True, None)
    with pytest.raises(ValueError):
        ev._score([(0,) * 8] * 127, {})
