from pathlib import Path

import pytest

pytest.importorskip('torch')
from trashpanda.cognition.interfaces import Decoded

pytestmark = pytest.mark.acceptance


@pytest.fixture
def s16d(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s16d
    return s16d


def test_fresh_panel(s16d):
    import s16_data as data
    groups = s16d.panel()
    assert groups == s16d.panel()
    assert tuple(groups) == data.GROUPS
    assert len({data.facts(p) for pairs in groups.values() for p in pairs}) == 512


def test_pair_metrics(s16d):
    outputs = [Decoded('You arrive at e1.', False), Decoded('You arrive at e2.', True),
               Decoded('You arrive at e0.', False), Decoded('You arrive at e2.', False)]
    result = s16d._metrics(outputs, ['e1', 'e2']*2, ['e1', 'e2', 'e1', 'v0'], 'en', 'N')
    assert result == dict(joint=[False, False], meaning=[True, False], form=[False, True],
                          anchor=[True, False], single=2, without_eos=3)


def test_all_routes_random_weights(s16d):
    import random
    import s16_data as data
    import s16b_text as text
    from s16_core import make_core
    from s16_eval import BankedAnchor
    from s16b_train import make_encoder, Tokenizer
    from s16c_train import make_decoder
    from trashpanda.cognition.config import resolve
    from trashpanda.cognition.language import TextEncoder, TextDecoder

    cfg = resolve('latent-core-research')
    pack = dict(vocab={}, anchor=BankedAnchor(cfg).state_dict(), core=make_core(256, 0, 'cpu')[0].state_dict())
    weights = {('core', w): make_core(w, 1, 'cpu')[0].state_dict() for w in (128, 256, 512)}
    for lang in s16d.LANGS:
        pack['vocab'][lang] = text.vocab(lang)
        tok = Tokenizer(text.vocab(lang))
        pack['encoder_'+lang] = TextEncoder(cfg, tok).state_dict()
        pack['decoder_'+lang] = TextDecoder(cfg, tok).state_dict()
        for w in (128, 256):
            weights['encoder', w, lang] = make_encoder(w, tok, 0, 'cpu').state_dict()
        for w in (64, 256):
            weights['decoder', w, lang] = make_decoder(w, lang, 0, 'cpu').state_dict()
    models = s16d.models(pack, weights)
    report = s16d.evaluate({'one': [data.draw(random.Random(123), 'one')]}, models)
    assert set(report) == set(s16d.CONFIGS)
    for name, conditions in report.items():
        assert set(conditions) == (set('C') if name == 'installed' else set('CNP'))
        for groups in conditions.values():
            assert len(groups['one']) == 4
            assert all(len(r['joint']) == 1 for r in groups['one'].values())
