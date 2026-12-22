"""Synthetic observations only: no checkpoints, language systems or reader panels."""
from copy import deepcopy
import json

import pytest

from scripts import ms5c1_reduce as r
from scripts.s18b_prepare import digest


LABELS = ['', '<end>', 'A', 'B', 'older', '+', 'C', *(v[0] for v in r.STATUS.values())]
ZERO = [0]*5
QUERY = [4, 2, 0, 0, 3, 0, 0, 0]


def event(ids):
    return tuple(LABELS[x] for x in ids)


def fixture(family):
    rows = []
    raw = {route: {k: [] for k in ('gold', *r.LANGS)} for route in r.ROUTES}
    for i in range(128):
        ans = 2 + i%2
        fact = [4, ans, 0, 0, 5-ans, 0, 5, 0]
        facts = [fact]*(1 + (i >= 64) + 2*(family == 'scope'))
        grid = facts + [[0]*8]*(7-len(facts)) + [QUERY]
        text = dict.fromkeys(r.LANGS, LABELS[ans])
        rows.append(dict(facts=tuple(map(event, facts)), query=event(QUERY),
                         answer=(LABELS[ans],), text=text))
        for route, obs in raw.items():
            query = route == 'query_only'
            code = ZERO if route == 'blank' else [2 if query else ans, 1, 0, 0, 0]
            obs['gold'].append(code)
            for lang in r.LANGS:
                obs[lang].append(dict(codes=code, overflow=False,
                                      text=dict.fromkeys(r.LANGS, LABELS[code[0]] or None),
                                      grid=[[0]*8]*7+[QUERY] if query else grid))
    return raw, rows


def receipt():
    return dict(weights={f'{a}-{s}.pt': 'a'*64 for a in r.ROUTES[1:4] for s in r.SEEDS},
                returns={f'{s}.json': 'b'*64 for s in r.SEEDS}, restored=True, seconds=1,
                confirmation=r.CONFIRMATION,
                decoder_errors={str(s): dict(en=0, es=0) for s in r.SEEDS})


def test_reversal_and_paired_changes():
    raw, rows = fixture('direct')
    raw['original']['gold'][0] = ZERO
    raw['early']['gold'][2] = ZERO
    raw['early']['gold'][3] = ZERO
    raw['selected']['gold'][66] = ZERO
    raw['selected']['es'][0]['text']['en'] = None
    cells = r.reduce_family(raw, rows, 'direct', LABELS)
    c = cells['selected']
    assert c['counts']['gold'] == 63
    assert c['strata']['single']['gold'] == 32 and c['strata']['distractor']['gold'] == 31
    assert c['vs_original']['gold'] == c['vs_early']['gold'] == [1, 1]
    assert c['counts']['es_both'] == c['counts']['es_en'] == 63
    assert c['counts']['es_es'] == c['counts']['es_codes'] == 64
    assert c['errors']['es_en']['rejected'] == 1
    assert cells['query_only']['counts']['gold'] == 0
    r.check_family('direct', cells)


def test_lookup_direct_only_and_status_errors():
    raw, rows = fixture('edge')
    chain = [[4, 2, 0, 0, 6, 0, 5, 0], [4, 6, 0, 0, 3, 0, 5, 0]]
    rows[0].update(facts=tuple(map(event, chain)), answer=(LABELS[7],), transitive=('A',),
                   text=dict(zip(r.LANGS, r.STATUS['missing'])))
    rows[1].update(answer=(LABELS[8],), text=dict(zip(r.LANGS, r.STATUS['conflict'])))
    for route in r.ROUTES:
        if route != 'query_only':
            raw[route]['en'][0]['grid'] = chain + [[0]*8]*5 + [QUERY]
    raw['selected']['en'][2]['text']['es'] = r.STATUS['missing'][1]
    c = r.reduce_family(raw, rows, 'edge', LABELS)['selected']
    assert c['counts']['en_joint'] == 64
    # The other twin has a conflicting target but still predicts a named field.
    assert c['counts']['en_lookup'] == 63
    assert c['errors']['en_es'] == dict(false_refusal=1, unsupported_assertion=2,
                                        rejected=0, conflict_error=1, missing_error=1)
    assert c['errors']['gold']['unsupported_assertion'] == 2
    rows[1].update(answer=('B',))
    assert r.reduce_family(raw, rows, 'edge', LABELS)['selected']['counts']['en_lookup'] == 64


def test_invalid_observations():
    raw, _ = fixture('direct')
    raw['blank']['es'][0]['text']['es'] = 'A'
    with pytest.raises(ValueError, match='rescued'):
        r.validate(raw, LABELS)
    raw['blank']['es'][0]['text']['es'] = None
    raw['selected']['gold'][0] = [2, 1, 2, 0, 0]
    with pytest.raises(ValueError, match='noncanonical'):
        r.validate(raw, LABELS)
    raw['query_only']['en'][0]['grid'] = raw['original']['en'][0]['grid']
    with pytest.raises(ValueError, match='ablation'):
        r.validate(raw, LABELS)


@pytest.fixture(scope='module')
def perfect():
    templates = {f: r.reduce_family(*fixture(f), f, LABELS)
                 for f in ('direct', 'scope', 'edge', 'roles')}
    return {f: deepcopy(templates[f if f in templates else 'edge' if f in r.COMPARISONS else 'roles'])
            for f in r.FAMILIES}


def test_gates_and_controls(perfect):
    families = deepcopy(perfect)
    assert r.summarize(families)['pass']
    for family, metric, minimum in [('direct', 'en_codes', 63), ('repeat', 'gold', 52),
                                    ('dimension', 'es_both', 52), ('roles', 'es_en', 122),
                                    ('day', 'gold', 122), ('sense', 'en_both', 122)]:
        counts = families[family]['selected']['counts']
        counts[metric] = minimum
        assert r.summarize(families)['pass']
        counts[metric] -= 1
        assert not r.summarize(families)['pass']
        counts[metric] += 1
    for k in r.GATED:
        for s in ('equal', 'unequal'):
            score = families['scope']['selected']['strata'][s]
            score[k] = 25
            assert not r.summarize(families)['pass']
            score[k] = 26
            assert r.summarize(families)['pass']
    families['direct']['query_only']['counts']['gold'] = 1
    assert not r.summarize(families)['pass']
    families['direct']['query_only']['counts']['gold'] = 0
    families['sense']['blank']['errors']['en_es']['rejected'] = 127
    assert not r.summarize(families)['pass']


def test_public_verify(perfect):
    report = {'receipt': receipt(), 'wilson95': r.intervals(), 'pass': True,
              'starts': {str(s): r.summarize(deepcopy(perfect)) for s in r.SEEDS}}
    assert report['wilson95']['64'][52] == r.wilson(52)
    r.verify(json.loads(json.dumps(report)))
    start = report['starts']['18002']
    start['decisions']['early']['comparisons'] = False
    with pytest.raises(ValueError, match='decision'):
        r.verify(report)
    start['decisions']['early']['comparisons'] = True
    report['pass'] = False
    with pytest.raises(ValueError, match='overall'):
        r.verify(report)
    report['pass'] = True
    start['families']['edge']['final']['vs_early']['gold'][0] = 1
    with pytest.raises(ValueError, match='paired'):
        r.verify(report)


def test_replay_pins(tmp_path, monkeypatch):
    manifest = json.dumps({'labels': LABELS}).encode()
    (tmp_path/'manifest.json').write_bytes(manifest)
    monkeypatch.setattr(r, 'MANIFEST', digest(manifest))
    monkeypatch.setattr(r.plan, 'reserve', lambda: ((None, {}),))
    (tmp_path/'receipt.json').write_text(json.dumps(receipt()))
    with pytest.raises(ValueError, match='confirmation drift'):
        r.replay(tmp_path, tmp_path)
    monkeypatch.setattr(r.plan, 'pin', lambda _: r.CONFIRMATION)
    (tmp_path/'18001.json').write_text('{}')
    with pytest.raises(ValueError, match='wrong input'):
        r.replay(tmp_path, tmp_path)


def test_synthetic_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(r, 'SEEDS', (18001,))
    manifest = json.dumps({'labels': LABELS}).encode()
    (tmp_path/'manifest.json').write_bytes(manifest)
    monkeypatch.setattr(r, 'MANIFEST', digest(manifest))
    raw, panel = {}, {}
    for f in r.FAMILIES:
        raw[f], panel[f] = fixture(f)
    monkeypatch.setattr(r.plan, 'reserve', lambda: ((None, panel),))
    monkeypatch.setattr(r, 'CONFIRMATION', r.plan.pin(panel))
    # A failed selected model must not be rescued by a perfect final model.
    raw['direct']['selected']['gold'][:4] = [ZERO]*4
    payload = json.dumps({'details': raw}).encode()
    (tmp_path/'18001.json').write_bytes(payload)
    pins = receipt()
    pins['returns']['18001.json'] = digest(payload)
    (tmp_path/'receipt.json').write_text(json.dumps(pins))
    report = r.replay(tmp_path, tmp_path)
    assert not report['pass']
    assert report['starts']['18001']['decisions']['final']['comparisons']
    r.verify(report)
