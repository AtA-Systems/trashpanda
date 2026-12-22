"""Synthetic codec tests only: no benchmark models or checkpoints."""
import copy

import pytest

from scripts import ms5f0a as f


def example():
    codec = f.Codec(20)
    vocab = ['', 'end', 'at', *f.OBJECTS, *f.COLORS]
    queries = []
    for group, _, obj, color in f.turns('en'):
        row = [vocab.index(x) for x in f.data._event('at', theme=obj, color=color)]
        queries.append(dict(group=group, target=row))
    fixture = dict(queries=queries, outputs=[dict(tokens=[i, 2]) for i in range(3, 12)])
    plan = dict(labels=list(range(20)), fixtures={l: fixture for l in f.LANGS})
    raw = [q['target'][:] for q in queries]
    cell = dict(raw=raw, wires=[f.signature(f.fields_wire(codec, r)) for r in raw],
                outputs=[a['tokens'][:] for a in fixture['outputs']])
    traces = {str(k): {l: copy.deepcopy(cell) for l in f.LANGS} for k in f.SEEDS}
    return plan, traces, codec


def test_update_pairs_have_witnesses():
    for lang in f.LANGS:
        rows = list(f.turns(lang))
        assert len({r[1] for r in rows}) == 12
        assert [r[2:] for r in rows[4:8]] == [r[2:] for r in rows[8:]]
        for group in f.GROUPS:
            for a, b in f.itertools.combinations([r for r in rows if r[0] == group], 2):
                x, y = f.witness(a, b)['keys']
                assert x != y and all(x + y)


def test_repair_erasure_and_plain_gate():
    plan, traces, codec = example()
    assert f.reduce(plan, traces)['complete']
    cell = traces['18002']['es']
    for i in (8, 9):
        cell['raw'][i][0] = 0
        cell['wires'][i] = f.signature(f.fields_wire(codec, cell['raw'][i]))
    result = f.reduce(plan, traces)
    assert result['plain'] and not result['complete']
    assert result['cells']['18002-es']['collisions'][0]['pair'] == [8, 9]
    cell['outputs'][0].pop()
    assert not f.reduce(plan, traces)['plain']


def test_invention_is_not_necessarily_a_collision():
    plan, traces, codec = example()
    cell = traces['18003']['en']
    cell['raw'][5][2] = 3
    cell['wires'][5] = f.signature(f.fields_wire(codec, cell['raw'][5]))
    result = f.reduce(plan, traces)
    assert not result['plain'] and not result['cells']['18003-en']['collisions']
    cell['wires'][5]['mask'][0] = True
    with pytest.raises(ValueError, match='wire mismatch'):
        f.reduce(plan, traces)
