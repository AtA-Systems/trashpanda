"""Synthetic 17A readout tests; no study checkpoints or final panel."""
import json
from pathlib import Path

import pytest

from trashpanda.cognition.interfaces import Decoded

pytestmark = pytest.mark.unit


@pytest.fixture
def ev(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s17a_eval
    return s17a_eval


def test_world_flags(ev):
    from s16c_text import render

    gold = ['e0', 'e1', 'e2', 'e0'] * 4
    outputs = {lang: [Decoded(render(lang, 'N', s), False) for s in gold] for lang in ('en', 'es')}
    outputs['en'][1] = Decoded(outputs['en'][1].text, True)  # no EOS
    outputs['es'][2] = Decoded(render('es', 'N', 'e0'), False)
    outputs['es'][11] = Decoded('e0 e0', False)
    for lang in outputs:
        outputs[lang][4] = Decoded(render(lang, 'N', 'e3'), False)  # shared error
        outputs[lang][9] = Decoded('', False)  # shared invalid
    en, es = ev._metrics(outputs, gold).values()
    assert en['meaning'] == [True, False, False, True]
    assert en['form'] == [False, True, False, True]
    assert en['joint'] == [False, False, False, True]
    assert es['joint'] == [True, False, False, True]
    for name in ('relevant', 'irrelevant'):
        assert en[name] == [True, False, True, True]
    assert es['relevant'] == [False, False, True, True]
    assert es['irrelevant'] == [True, False, False, True]
    assert en['agreement'] == es['agreement'] == [True, True, False, True]
    assert en['both_languages'] == es['both_languages'] == [False, False, False, True]


def test_cpu_readout(ev, monkeypatch):
    # Tiny synthetic panel with a partial last chunk; random CPU modules only.
    worlds = list(ev.data._worlds('synthetic', 'one', 0, set()))[:3]
    monkeypatch.setattr(ev.data, 'panels', lambda: (None, {'one': worlds}, None))
    monkeypatch.setattr(ev, 'CHUNK', 8)
    parent = dict(anchor=ev.BankedAnchor(ev.resolve('latent-core-research')).state_dict(),
                  core=ev.make_core(256, 42, 'cpu')[0].state_dict())
    decoders = {lang: ev.make_decoder(64, lang, 42, 'cpu').state_dict() for lang in ev.train.LANGS}
    calls, passes, sources = [], [], []
    run_core, encode = ev.run_core, ev.train.Control._encode

    def reason(core, slots):
        passes.append(len(slots.values))
        return run_core(core, slots)

    def count_sources(model, inputs):
        sources.append(len(inputs))
        return encode(model, inputs)

    monkeypatch.setattr(ev, 'run_core', reason)
    monkeypatch.setattr(ev.train.Control, '_encode', count_sources)

    def load(key):
        calls.append(key)
        _, module, arm = key.split('-')
        weights = ev.train.make_model(module, 42, 'cpu').state_dict()
        matched = None if arm == 'limited' else {k: v.clone() for k, v in weights.items()}
        if module == 'es' and arm == 'diverse':
            matched = ev.train.make_model(module, 43, 'cpu').state_dict()
        return dict(model=weights, matched=matched)

    report = ev.evaluate(2, parent, decoders, load)
    json.dumps(report, allow_nan=False)
    assert sorted(calls) == sorted(f'2-{m}-{a}' for m in ev.train.MODULES for a in ev.train.ARMS)
    assert passes == [8, 4] * (1 + 3 * 3)  # structured once, three distinct encoder states
    assert sources == [8, 4] * (2 * 3)  # one control state, two sources
    assert set(report) == {'bridge', 'control'}
    for system, arms in report.items():
        assert set(arms) == set(ev.train.ARMS)
        assert arms['limited']['terminal'] == arms['limited']['matched']
        for tags in arms.values():
            assert set(tags) == {'terminal', 'matched'}
            for conditions in tags.values():
                assert set(conditions) == {'familiar', 'question', 'full'}
                for groups in conditions.values():
                    assert set(groups['one']) == {'en->en', 'en->es', 'es->en', 'es->es'}
                    for metrics in groups['one'].values():
                        keys = {'joint', 'meaning', 'form', 'relevant', 'irrelevant', 'agreement', 'both_languages'}
                        if system == 'bridge':
                            keys.update(('anchor', 'structured', 'exact_mask', 'cosine'))
                        assert set(metrics) == keys
                        for key, values in metrics.items():
                            assert len(values) == 3
                            assert all(type(v) is (float if key == 'cosine' else bool) for v in values)
