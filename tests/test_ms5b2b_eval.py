"""Synthetic observations only; no confirmation worlds or trained weights."""
import json

import pytest

from scripts import ms5b2b_eval as ev
from scripts.s18b_schema import records

LABELS = ['', '<end>', 'older', 'younger', 'A', 'B', '+']
QUERY = ('older', 'A', '', '', 'B', '', '', '')
OLDER = ('older', 'A', '', '', 'B', '', '+', '')
YOUNGER = ('younger', 'B', '', '', 'A', '', '+', '')
TEXT = dict(en='A', es='A')
ROWS = [dict(facts=(e,), query=QUERY, answer=('A',), transitive='A', text=TEXT)
        for e in (YOUNGER, OLDER)] * 64


def item(*facts):
    events = records(facts, QUERY) if facts else [('',)*8]*7 + [QUERY]
    grid = [[LABELS.index(x) for x in event] for event in events]
    return dict(grid=grid, text=TEXT, overflow=False)


GOOD = [item(YOUNGER), item(OLDER)] * 64


def test_wording_and_switches():
    routes = {r: GOOD.copy() for r in ev.ROUTES}
    routes['early'][:2] = [item(), item(OLDER, OLDER)]
    routes['final'][2] = item(OLDER)
    routes['selected'][5] = dict(GOOD[5], text=dict(en='A', es=None))
    cell = ev.reduce_cell(routes, ROWS, 'wording', LABELS)
    assert cell['by_predicate']['early'] == {
        'older': dict(exact=63, joint=63, over=1, under=0, missing=0),
        'younger': dict(exact=63, joint=63, over=0, under=1, missing=1)}
    assert cell['by_predicate']['final']['younger']['missing'] == 1
    assert cell['paired']['early->final']['joint'] == [63, 63, 1, 1]
    assert cell['paired']['early->selected']['joint'] == [63, 64, 0, 1]
    for arm in ev.ARMS:
        assert cell['paired']['original->'+arm]['both'][1] == (63 if arm == 'selected' else 64)
    assert ev.reduce_cell(routes, ROWS, 'day', LABELS)['paired']['early->final']['joint'] == [126, 127, 1, 2]


def test_boundaries():
    cells = {f: dict(routes={'selected': dict(joint=52, path=52)}) for f in (*ev.PRIMARY, 'wording')}
    cells['direct']['routes']['selected']['joint'] = 63
    for f in ev.REGRESSION:
        cells[f] = dict(routes={r: dict.fromkeys(('joint', 'both', 'en', 'es'), n)
                                for r, n in [('original', 121), ('selected', 115)]})
    assert all(ev.decision(cells, 'selected').values())
    cells['mixed']['routes']['selected']['path'] = 51
    cells['direct']['routes']['selected']['joint'] = 62
    cells['day']['routes']['selected']['es'] = 114
    cells['wording']['routes']['selected']['joint'] = 51
    assert not any(ev.decision(cells, 'selected').values())


def test_pins_and_new_destination(tmp_path):
    with pytest.raises(FileExistsError):
        ev.evaluate(tmp_path, tmp_path, tmp_path)
    pins = {}
    for arm in ev.ARMS:
        for seed in ev.SEEDS:
            for lang in ev.LANGS:
                name = f'{arm}-{seed}-{lang}.pt'
                (tmp_path/name).write_bytes(name.encode())
                pins[name] = ev.digest(name.encode())
    path = tmp_path/'pins.json'
    path.write_text('{}')
    with pytest.raises(ValueError, match='pin set'):
        ev._pins(tmp_path)
    path.write_text(json.dumps(pins))
    assert ev._pins(tmp_path) == pins
    (tmp_path/name).write_bytes(b'changed')
    with pytest.raises(ValueError, match='wrong input'):
        ev._pins(tmp_path)


def test_replay_one_failed_language(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, 'PRIMARY', ('direct',))
    monkeypatch.setattr(ev, 'REGRESSION', ('day',))
    monkeypatch.setattr(ev, 'FAMILIES', ('direct', 'wording', 'day'))
    data = {f: ROWS for f in ev.FAMILIES}
    monkeypatch.setattr(ev, '_panels', lambda: data)
    metadata = dict(labels=LABELS, worlds=ev.digest(json.dumps(data, sort_keys=True).encode()))
    for seed in ev.SEEDS:
        details = {l: {f: {r: GOOD.copy() for r in ev.ROUTES} for f in data} for l in ev.LANGS}
        if seed == ev.SEEDS[-1]:
            details['es']['wording']['final'][:25] = [item()] * 25
        path = tmp_path/f'{seed}.json'
        path.write_text(json.dumps(dict(seed=seed, metadata=metadata, details=details, seconds={})))
    summary = ev.replay(tmp_path)
    assert summary['gate'] == {'early': True, 'final': False, 'selected': True}
    (tmp_path/'summary.json').write_text(json.dumps(summary))
    assert ev.replay(tmp_path) == summary
    path.write_text('{}')
    with pytest.raises(ValueError, match='wrong input'):
        ev.replay(tmp_path)
