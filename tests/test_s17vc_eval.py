"""Synthetic 17VC tests; no study panels or checkpoints."""
import json
from pathlib import Path

import pytest
import torch

from trashpanda.cognition.interfaces import Decoded, Slots

pytestmark = pytest.mark.unit


@pytest.fixture
def ev(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s17vc_eval
    return s17vc_eval


def test_typed_pair_and_edits(ev):
    from s16c_text import render

    gold = ['v0', 'v7', 'v5', 'v0']
    outputs = {lang: [Decoded(render(lang, 'N', v), False) for v in gold] for lang in ev.data.LANGS}
    outputs['en'][1] = Decoded(outputs['en'][1].text, True)
    outputs['es'][2] = Decoded(render('es', 'N', 'v0'), False)
    outputs['en'][3] = Decoded('The kitchen.', False)
    en, es = ev._metrics(outputs, gold).values()
    assert en['meaning'] == en['agreement'] == es['joint'] == [True]
    assert en['joint'] == en['form'] == es['both_languages'] == [False]
    assert en['relevant'] == es['irrelevant'] == [True]
    assert es['relevant'] == en['irrelevant'] == [False]


def _world():
    facts = ((1, 0, 3), (2, 0, 4), (1, 1, 2))
    return ((facts, (1, 0), 0), (facts, (2, 0), 0),
            (((1, 0, 7), *facts[1:]), (1, 0), 0),
            ((facts[0], (2, 0, 6), facts[2]), (1, 0), 0))


def test_field_recovery_requires_valid_slots(ev):
    fields = ev.pad_fields([ev.tasks.structured_rows(ev.data.task(e), 32) for e in _world()], 32)
    banks = fields.clone()
    banks[:, 16:19, 4] = fields[:, :3, 4]
    banks[:, :3, 4] = 0
    slots = Slots(torch.nn.functional.one_hot(banks).float(), torch.ones(4, 32, dtype=torch.bool))
    anchor = type('Reader', (), {'recover': lambda self, x: x.values})()
    slots.valid[0, 1] = False  # irrelevant room
    assert ev._recovery(anchor, slots, fields) == dict(query_slot=[True], target_room=[True])
    slots.valid[1, [1, 18]] = False
    assert ev._recovery(anchor, slots, fields) == dict(query_slot=[False], target_room=[False])


def test_cpu_readout(ev, monkeypatch):
    monkeypatch.setattr(ev, 'WORLDS', 1)
    monkeypatch.setattr(ev.data, 'panels', lambda: {'test': {c: [_world()] for c in ev.CONDITIONS}})
    parent = dict(anchor=ev.BankedAnchor(ev.resolve('latent-core-research')).state_dict(),
                  core=ev.make_core(256, 42, 'cpu')[0].state_dict())
    decoders = {lang: ev.make_decoder(64, lang, 42, 'cpu').state_dict() for lang in ev.data.LANGS}
    keys = []

    def load(key):
        keys.append(key)
        tok = ev.Tokenizer(ev.text.vocab(key.split('-')[1]))
        return ev.make_encoder(128, tok, 42, 'cpu').state_dict()

    result = ev.evaluate(1, parent, decoders, load)
    assert sorted(keys) == sorted(f'1-{l}-{a}' for l in ev.data.LANGS for a in ev.data.ARMS)
    assert result['base'] == result['expanded']
    assert set(result['base']) == set(ev.CONDITIONS)
    for routes in result['base'].values():
        assert set(routes) == set(ev.DIRECTIONS)
        for metrics in routes.values():
            assert set(metrics) == set(ev.METRICS + ev.DIAGNOSTICS)
            assert all(len(v) == 1 for v in metrics.values())
    json.dumps(result, allow_nan=False)


def test_summary(ev):
    def route():
        return {k: [0.5 if k == 'cosine' else False] * 128 for k in ev.METRICS + ev.DIAGNOSTICS}

    starts = {s: {a: {c: {r: route() for r in ev.DIRECTIONS} for c in ev.CONDITIONS}
                  for a in ev.data.ARMS} for s in ev.STARTS}
    for s, a, r, i in [('0', 'expanded', 'en->es', 0), ('2', 'base', 'es->en', 7)]:
        for k in ('joint', 'meaning', 'form'):
            starts[s][a]['common'][r][k][i] = True
    summary = ev.summarize(starts)
    json.dumps(summary, allow_nan=False)
    common = summary['common']
    assert common['expanded']['joint'] == 1 / (3 * 4 * 128)
    assert common['base']['by_start']['2']['joint'] == 1 / (4 * 128)
    change = common['expanded_vs_base']
    assert change['gains'] == change['losses'] == 1
    assert change['by_route']['en->es']['delta'] == 1 / (3 * 128)
    assert change['by_start']['2']['losses'] == 1
    bad = starts['0']['expanded']['common']['en->es']
    for key, value in [('form', [False] * 128), ('joint', [1] * 128), ('anchor', [True] * 128),
                       ('both_languages', [True] * 128), ('meaning', [True] * 127)]:
        original, bad[key] = bad[key], value
        with pytest.raises(ValueError):
            ev.summarize(starts)
        bad[key] = original
    del starts['1']['base']['wording']
    with pytest.raises(ValueError):
        ev.summarize(starts)
