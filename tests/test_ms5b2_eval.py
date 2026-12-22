import json

import pytest

from scripts import ms5b2_eval as ev
from scripts.s18b_schema import records


LABELS = ['', '<end>', 'older', 'A', 'B', 'C', '+']
QUERY = ('older', 'A', '', '', 'B', '', '', '')
TEXT = dict(en='A', es='A')


def fact(a, b):
    return ('older', a, '', '', b, '', '+', '')


ROW = dict(facts=(fact('A', 'B'),), query=QUERY, answer=('A',), transitive='A', text=TEXT)


def item(*facts):
    grid = [[LABELS.index(x) for x in event] for event in records(facts, QUERY)]
    return dict(grid=grid, text=TEXT, overflow=False)


GOOD = item(fact('A', 'B'))
BAD = item(fact('B', 'A'))


def test_diagnostics_multiset_and_overflow():
    duplicate = item(*ROW['facts'], *ROW['facts'], fact('C', 'A'))
    overflow = dict(GOOD, overflow=True, text=dict(en=None, es=None))
    got = ev.diagnostics([BAD, duplicate, overflow], [ROW]*3, LABELS)
    assert got == dict(missing=1, duplicate=1, extra=2, invented_entities=1,
                       missing_entities=0, duplicate_entities=3, reversed_bindings=1,
                       record_count_errors=2, overflow=1, rejected=1)
    with pytest.raises(ValueError, match='observation'):
        ev.diagnostics([dict(GOOD, grid=[[-1]*8]*8)], [ROW], LABELS)


def test_paired_and_unpaired_switches():
    routes = {r: [GOOD]*128 for r in ev.ROUTES}
    routes['B'][:2] = [BAD, BAD]
    routes['C'][3] = BAD
    cell = ev.reduce_cell(routes, [ROW]*128, 'unfamiliar', LABELS)
    assert cell['paired']['B->C']['joint'] == [63, 63, 1, 1]
    assert cell['paired']['original->B']['path'] == [64, 63, 1, 0]
    assert cell['routes']['C_split']['joint'] == 64
    cell = ev.reduce_cell(routes, [ROW]*128, 'day', LABELS)
    assert cell['paired']['B->C']['joint'] == [126, 127, 1, 2]


def test_gate_boundaries_and_exclusions():
    cells = {f: dict(routes={'B': dict(joint=52, path=52)}) for f in ev.PRIMARY}
    cells['direct']['routes']['B']['joint'] = 63
    cells['unfamiliar'] = {}
    for f in ev.REGRESSION:
        cells[f] = dict(routes={r: dict.fromkeys(('joint', 'both', 'en', 'es'), n)
                                for r, n in [('original', 121), ('B', 115)]})
    assert all(ev.decision(cells, 'B').values())
    cells['mixed']['routes']['B']['path'] = 51
    cells['direct']['routes']['B']['joint'] = 62
    cells['day']['routes']['B']['es'] = 114
    assert not any(ev.decision(cells, 'B').values())


def test_replay_one_failed_start_language_and_hash_check(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, 'PRIMARY', ('direct',))
    monkeypatch.setattr(ev, 'REGRESSION', ('day',))
    monkeypatch.setattr(ev, 'FAMILIES', ('direct', 'unfamiliar', 'day'))
    data = {f: [ROW]*128 for f in ev.FAMILIES}
    monkeypatch.setattr(ev, '_panels', lambda: data)
    metadata = dict(labels=LABELS, worlds=ev.digest(json.dumps(data, sort_keys=True).encode()))
    for seed in ev.SEEDS:
        details = {l: {f: {r: [GOOD]*128 for r in ev.ROUTES} for f in data} for l in ev.LANGS}
        if seed == ev.SEEDS[-1]:
            details['es']['direct']['C'][1:3] = [BAD, BAD]
        path = tmp_path/f'{seed}.json'
        path.write_text(json.dumps(dict(seed=seed, metadata=metadata, details=details, seconds={})))
    summary = ev.replay(tmp_path)
    assert summary['gate'] == {'B': True, 'C': False}
    (tmp_path/'summary.json').write_text(json.dumps(summary))
    assert ev.replay(tmp_path) == summary
    path.write_text('{}')
    with pytest.raises(ValueError, match='wrong input'):
        ev.replay(tmp_path)
    with pytest.raises(FileExistsError):
        ev.evaluate(tmp_path, tmp_path, tmp_path)
