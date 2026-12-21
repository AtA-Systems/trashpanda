"""Synthetic 16B stream checks; no fitted artifacts or score files."""
from collections import Counter
from pathlib import Path

import pytest
from trashpanda.cognition import tasks

pytestmark = pytest.mark.unit


@pytest.fixture
def data(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s16b_data
    return s16b_data


def check_pair(data, group, a, b):
    assert tasks.execute(a)[0] != tasks.execute(b)[0]
    assert a.get('edges') == b.get('edges')
    assert a.get('instructions') == b.get('instructions')
    if group == 'variables':
        assert a['target'] != b['target']
    elif group == 'one':
        assert len(a['labels']) == 1
    else:
        assert [x != y for x, y in zip(a['labels'], b['labels'])] == [group == 'early', group == 'late']
        # Same default 16A draw support for training, validation and test.
        assert sum(int(k[1:]) for k in {edge[1] for edge in a['edges']}) % 4 != 0
    return data.facts([a, b])


def test_reservations(data):
    import s16_data
    val, test, blocked = data.panels()
    assert data.panels() == (val, test, blocked)
    seen = s16_data.panels()[2]
    assert len(seen) == 640
    for groups, count in ((val, 32), (test, 128)):
        assert tuple(groups) == data.GROUPS
        for group, pairs in groups.items():
            assert len(pairs) == count
            for pair in pairs:
                key = check_pair(data, group, *pair)
                assert key not in seen
                seen.add(key)
    assert seen == blocked
    assert len(blocked) == 1280


def test_batch_order_and_replay(data):
    blocked = frozenset(data.panels()[2])
    first = data.batch(0, blocked)
    for step in (0, 249, 4999):
        rows = data.batch(step, blocked)
        assert len(rows) == 32
        assert (rows == first) == (step == 0)
        seen = set()
        for group in data.GROUPS:
            for family in ('C', 'N0', 'N1', 'N2'):
                (a, x), (b, y) = rows[:2]
                rows = rows[2:]
                assert x == y == family
                key = check_pair(data, group, a, b)
                assert key not in blocked and key not in seen
                seen.add(key)
    assert data.batch(0, blocked) == first


@pytest.mark.parametrize('split,index,p', [('val', 0, ('VQ', 'VF')), ('test', 1, ('PQ', 'PF'))])
def test_construction_balance_and_alignment(data, split, index, p):
    groups = dict(reversed(list(data.panels()[index].items())))
    expected = [task for pairs in groups.values() for pair in pairs for task in pair]
    for condition, families in [('C', ('C',)), ('N', ('N0', 'N1', 'N2')), ('P', p), ('control', ('N0',))]:
        rows = data.panel_rows(groups, split, condition)
        assert [task for task, _ in rows] == expected
        assert data.panel_rows(groups, split, condition) == rows
        for group, pairs in groups.items():
            chunk = data.panel_rows({group: pairs}, split, condition)
            assert rows[:len(chunk)] == chunk
            rows = rows[len(chunk):]
            labels = [family for _, family in chunk]
            assert labels[::2] == labels[1::2]
            counts = Counter(labels[::2])
            assert set(counts) == set(families)
            assert max(counts.values()) - min(counts.values()) <= 1
            reversed_rows = data.panel_rows({group: pairs[::-1]}, split, condition)
            assert [family for _, family in reversed_rows] == labels
