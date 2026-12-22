"""CPU-only practice inventory and structural checks."""
from collections import Counter, defaultdict

import pytest

from scripts import ms5b2_data as b2, s18b_data as data
from scripts.ms5c1_practice import practice


_COUNTS = Counter(single=1, independent=1, overlap=2, chain=1, fork=1,
                  mixed=1, conflict=2, consistent=1)
_SAFE = {frozenset(pair) for pair in data._PAIRS}


def _edge(event):
    return frozenset((event[1], event[4]))


def test_replay_and_exclusions():
    for step in (-1, 5000):
        with pytest.raises(ValueError):
            practice(step, set())
    rows = practice(41, set())
    excluded = {r['group'] for r in rows}
    replacement = practice(41, excluded)
    assert [r for r in replacement if r['group'] in excluded] == [
        r for r in rows if r['kind'] == 'single']
    assert rows == practice(41, set())
    assert replacement == practice(41, excluded)


def test_fixed_inventory():
    excluded = b2.exclusions(b2.panels())
    original = {c['group'] for step in range(0, 5000, 4)
                for _, c in b2.train_pairs(step, excluded)}
    singles, wrong_dimension = Counter(), 0
    positions, predicates, orientations = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    lengths, orders = defaultdict(set), set()
    for step in range(5000):
        rows = practice(step, excluded)
        assert Counter(r['kind'] for r in rows) == _COUNTS
        orders.add(tuple(r['kind'] for r in rows))
        assert sum(r['query'][0] in ('older', 'younger') for r in rows) == 5
        off_query = 0
        for row in rows:
            assert set(row) == {'kind', 'facts', 'query', 'group', 'answer'}
            kind, facts, query = row['kind'], row['facts'], row['query']
            assert isinstance(facts, tuple) and 1 <= len(facts) <= 4
            assert all(f[6] == '+' for f in facts) and query[6] == ''
            assert all(_edge(f) in _SAFE for f in (*facts, query))
            names = set().union(*map(_edge, facts))
            assert row['group'] == b2._group(names) and row['group'] not in excluded
            answer = row['answer']
            assert answer == data.resolve(facts, query)
            predicates[kind][query[0]] += 1
            lengths[kind].add(len(facts))
            direct = [f for f in facts if _edge(f) == _edge(query)]
            related = [f for f in facts if _edge(f) & _edge(query) and f not in direct]
            if kind in ('chain', 'fork', 'mixed'):
                assert answer == (data.f.STATUS['missing'][0],)
                if kind == 'mixed':
                    assert len(direct) + len(related) == 2
                    assert sum(f[0] in (query[0], data._INVERSE[query[0]])
                               for f in direct + related) == 1
                    wrong_dimension += bool(direct)
                else:
                    assert not direct and len(related) == 2
                    middle, = _edge(related[0]) & _edge(related[1])
                    winners = [f[1] if f[0] == query[0] else f[4] for f in related]
                    assert (winners.count(middle) == 1) == (kind == 'chain')
                continue
            if kind == 'conflict':
                assert answer == (data.f.STATUS['conflict'][0],)
            else:
                assert answer[0] in _edge(query)
                positions[kind][answer[0] == query[1]] += 1
            if kind == 'single':
                assert len(facts) == 1
                singles[row['group']] += 1
            elif kind == 'independent':
                assert len(names) == 2 * len(facts) and len(facts) >= 2
            elif kind == 'overlap':
                assert len(direct) == 1
                if len(related) == 1:
                    assert related[0][0] not in (query[0], data._INVERSE[query[0]])
                    continue
                off_query += 1
                assert data.resolve(facts, related[0]) == (data.f.STATUS['conflict'][0],)
            repeated = related if kind == 'overlap' else direct
            if kind in ('consistent', 'conflict', 'overlap'):
                first, second = repeated
                assert _edge(first) == _edge(second)
                orientations[kind][first[0] == second[0]] += 1
        assert off_query == 1
    assert len(original) == 40 and singles == Counter(dict.fromkeys(original, 125))
    assert len(orders) > 100 and wrong_dimension == 2500
    for kind, count in _COUNTS.items():
        assert lengths[kind] == ({1} if kind == 'single' else {2, 3, 4})
        assert predicates[kind] == Counter(dict.fromkeys(data._INVERSE, 1250 * count))
    for kind, sides in positions.items():
        assert sides[True] == sides[False] == 2500 * _COUNTS[kind]
    for kind in ('consistent', 'conflict', 'overlap'):
        assert orientations[kind][True] == orientations[kind][False] == (5000 if kind == 'conflict' else 2500)
