"""Synthetic MS5D offline observations only: no reserved people, weights or inference."""
from copy import deepcopy
import json

import pytest
import torch

from scripts import ms5d_report as r
from scripts.ms5d_design import twins
from scripts.s18b_prepare import digest
from scripts.s18b_schema import records

SHA = 'a'*64
LABELS = ['', 'END', '+', 'older', 'heavier', r.MISSING, *'ABCDE']


def synthetic(family):
    rows = []
    order = list(range(3 if family == 'reconnect' else 2))
    for i in range(64):
        for row, _, _ in twins(family, dict(zip('ABCDE', 'ABCDE')), order, 'older', i % 2, False, False):
            rows.append(dict(row, order=order))
    return rows


def code(value):
    return [LABELS.index(value), 1, 0, 0, 0] if value else [0]*5


def raw(rows):
    data = {}
    for route in r.ROUTES:
        obs = data[route] = dict(gold=[], en=[], es=[])
        for row in rows:
            value = row['answer'][0] if route == 'reader' else row['transitive']
            if route in ('blank', 'query_only'):
                value = None
            obs['gold'].append(code(value))
            grid = [[LABELS.index(x) for x in event] for event in records(row['facts'], row['query'])]
            if route == 'query_only':
                grid[:-1] = [[0]*8]*7
            for lang in r.LANGS:
                text = {k: r.STATUS['missing'][i] if value == r.MISSING else value for i, k in enumerate(r.LANGS)}
                obs[lang].append(dict(grid=grid, codes=code(value), text=text, overflow=False))
    for name in ('early', 'final'):
        data[name] = dict(gold=deepcopy(data['selected']['gold']))
    family = rows[0]['family']
    data['deletions'] = {k: [code(r.MISSING)]*64 for k in ('AB', 'BC')} if family in r.INDIRECT else {}
    if family == 'reconnect':
        data['deletions']['DE'] = data['selected']['gold'][::2]
    return data


def exposure(family):
    count = 2 if family in r.INDIRECT else -1
    return [dict(safe=count, asserted=count, queried=True) for _ in range(64)]


def reduce(family, obs):
    return r.reduce_family(family, obs, '10'*32, exposure(family))


def example(family):
    rows = synthetic(family)
    return r.observations(raw(rows), rows, family, LABELS)


def test_intersection_by_side_and_separate_controls():
    obs = example('reconnect')
    pred = obs['predictions']
    pred['reader']['en_es'] = 'OMMM'*6 + 'M'*104
    pred['selected']['es_en'] = 'WM'*12 + 'WMMM'*6 + 'WM'*40
    obs['deletions']['AB'] = 'W'*64  # no transition is not a gate
    obs['deletions']['DE'] = 'W'*52+'M'*12
    result = reduce('reconnect', obs)
    assert all(result['controls'].values())
    assert result['primary']['pairs'] == 52
    assert result['primary']['sides'] == dict(first=26, second=26)
    assert result['reader_to_selected']['all'] == dict(broken=6, fixed=6, shared_errors=0)
    assert result['stages']['reader']['en_es']['errors']['false_assertion'] == 6
    assert result['stages']['selected']['es_en']['errors']['false_refusal'] == 6
    assert result['wrong_installations']['selected']['es_en'] == 6
    assert result['deletions']['BC']['winner_to_missing'] == 64
    assert result['deletions']['AB']['winner_to_missing'] == 0
    assert result['exposure']['primary']['asserted']['2/asked'] == dict(n=64, pairs=52, positive_failures=12)
    assert result['exposure']['primary']['safe']['0/unasked'] == dict(n=0, pairs=0, positive_failures=0)
    pred['selected']['es_en'] = 'WM'*12 + 'MMWM'*6 + 'WM'*40
    obs['deletions']['DE'] = 'W'*51+'M'*13
    controls = reduce('reconnect', obs)['controls']
    assert controls['primary'] and not controls['sides'] and not controls['irrelevant']


def test_shortcut_and_direct_thresholds():
    obs = example('independent')
    for n in (44, 45):
        obs['predictions']['query_only']['gold'] = 'WW'*n + 'XX'*(64-n)
        assert reduce('independent', obs)['controls']['query_only'] is (n == 44)
    obs = example('direct')
    for n in (62, 63):
        obs['predictions']['selected']['gold'] = 'WW'*n + 'WO'*(64-n)
        assert reduce('direct', obs)['controls']['primary'] is (n == 63)
    obs['predictions']['blank']['gold'] = 'O'*128
    assert not reduce('direct', obs)['controls']['blank']


def test_invalid_raw_and_wrong_installations():
    rows = synthetic('edge')
    bad = raw(rows)
    bad['selected']['en'][3]['grid'] = [[0]*8]*8
    with pytest.raises(ValueError, match='partner drift'):
        r.observations(bad, rows, 'edge', LABELS)
    bad = raw(rows)
    bad['early']['gold'][0] = [2]*5
    with pytest.raises(ValueError, match='noncanonical'):
        r.observations(bad, rows, 'edge', LABELS)
    obs = example('edge')
    obs['predictions']['reader']['gold'] = 'WM'*13 + 'MM'*51
    assert not reduce('edge', obs)['controls']['wrong']
    obs['predictions']['blank']['en_en'] = 'M'*128
    with pytest.raises(ValueError, match='rescued'):
        reduce('edge', obs)


def test_offline_build_and_tampering(tmp_path, monkeypatch):
    out, sealed, study = [tmp_path/key for key in ('out', 'sealed', 'study')]
    for d in (out, sealed, study):
        d.mkdir()

    def save(path, value):
        blob = json.dumps(value).encode()
        path.write_bytes(blob)
        return digest(blob)

    monkeypatch.setattr(r.ev, 'c4_receipt', lambda: dict(states=dict.fromkeys(r.STARTS, SHA)))
    monkeypatch.setattr(r, 'MANIFEST', save(study/'manifest.json', dict(labels=LABELS)))
    panel = {f: synthetic(f) for f in r.FAMILIES}
    freq = {}
    for f in panel:
        n = r.SLOTS.count(f)*10000
        roles = ['role_'+k for k in set(r.PAIRS[f][0]) if k != ' ']
        freq[f] = {k: {'dummy': n} for k in ('groups', 'query', 'rows', *roles)}
        freq[f]['fact'] = {'dummy': n*len(r.PAIRS[f][0].split())}
        freq[f]['targets'] = dict(left=n//4, right=n//4, missing=n//2) if f in r.INDIRECT else dict(left=n//2, right=n//2)
    exposures = {s: {f: exposure(f) for f in panel} for s in ('validation', 'confirmation')}
    trainer = dict(pack=SHA, stream=SHA, validation=r.pin(panel))
    pins = dict(trainer=trainer, validation=r.pin(panel), confirmation=r.pin(panel), exposure=r.pin(exposures),
                downstream=r.DOWNSTREAM, inventory=r.INVENTORY_SHA, frequencies=r.pin(freq))
    for k, obj in dict(confirmation=panel, validation=panel, pins=pins, exposure=exposures, frequencies=freq).items():
        save(sealed/(k+'.json'), obj)
    trace = []
    for step in range(5000, 200001, 5000):
        n = 60 if step == 200000 else 64
        trace.append(dict(step=step, sha256=SHA, cumulative=[step, step],
                          lr=torch.tensor(r.train.rate('decay', step)).item(), nll=1 if step == 10000 else 2,
                          masks=dict.fromkeys(panel, '1'*n+'0'*(64-n)),
                          rows=dict.fromkeys(panel, '11'*n+'01'*(64-n))))
    fit = dict(pins=trainer, hardware='Tesla T4', seconds=1, initial=dict.fromkeys(r.STARTS, {'dummy': SHA}),
               traces=dict.fromkeys(r.STARTS, trace))
    save(study/'fit.json', fit)
    started = dict(start=1, panel=r.pin(panel), weights=dict.fromkeys(r.STARTS, 10000), trainer=trainer, fit=r.pin(fit))
    save(out/'started.json', started)
    save(sealed/'score-started.json', started)
    errors = {f: {k: dict.fromkeys(r.LANGS, 0) for k in ('reader', 'selected')} for f in panel}
    details = {f: raw(rows) for f, rows in panel.items()}
    returns = {s+'.json': save(out/(s+'.json'), details) for s in r.STARTS}
    save(out/'receipt.json', dict(started, returns=returns, states=dict.fromkeys(r.STARTS, dict.fromkeys(r.ev.STATE_KEYS, SHA)),
                                  decoder_errors=dict.fromkeys(r.STARTS, errors), restored=True, threads=2,
                                  hardware='synthetic', seconds=1))
    dest = tmp_path/'report.json'
    assert r.build(out, sealed, study, dest)
    data = r.read(dest)
    assert r.verify(data)
    assert dest.with_suffix('.md').read_text() == r.markdown(data)
    seed = r.STARTS[0]
    validation = data['starts'][seed]['validation']
    assert not validation['stable'] and validation['late_range_pp'] == 6.25
    assert validation['declines'] == [200000] and validation['selected'] == 10000
    assert validation['history'][-1]['exposure']['edge']['safe']['2/asked']['positive_failures'] == 4
    data['starts'][seed]['families']['direct']['primary']['pairs'] -= 1
    with pytest.raises(ValueError, match='incorrect reduction'):
        r.verify(data)
    data['receipt']['weights'][seed] = 5000
    with pytest.raises(ValueError, match='custody'):
        r.verify(data)
    save(out/(seed+'.json'), {})
    with pytest.raises(ValueError):
        r.replay(out, sealed, study)
