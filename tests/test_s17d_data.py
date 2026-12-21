"""CPU integrity checks for all 17D examples, independent of model inputs."""
from collections import Counter, defaultdict
from itertools import product

import pytest

from scripts import s17d_data as data
from scripts import s17vc_text as text

pytestmark = pytest.mark.unit


def _check(example, held=None):
    facts, query, frame = example
    assert isinstance(facts, tuple) and len(facts) == 3
    for o, c, r in (*facts, (*query, 0)):
        assert 0 <= o < len(text.OBJECTS) and c in range(8) and r in range(8)
        assert (o % 8 == c) == ((o, c) == held)
    matches = [r for o, c, r in facts if (o, c) == query]
    expected = 8 if not matches else 9 if min(matches) != max(matches) else matches[0]
    assert data.answer(example) == expected
    return expected


def _changed(a, b):
    index, = [i for i in range(3) if a[i] != b[i]]
    return index


def test_panels():
    panels = data.panels()
    assert panels == data.panels() and set(panels) == {'val', 'test'}
    reserved = set()
    for split, conditions in panels.items():
        assert set(conditions) == {'common', 'recombined', 'wording'}
        for name, groups in conditions.items():
            assert len(groups) == (32 if split == 'val' else 128)
            switches, orders = Counter(), set()
            for i, group in enumerate(groups):
                direct, switched, decisive, irrelevant, missing, conflict, same, other = group
                facts, first, frame = direct
                second = switched[1]
                assert facts == switched[0] == missing[0]
                assert conflict[0] == other[0]
                assert all(e[2] == frame for e in group)
                assert all(e[1] == first for e in (decisive, irrelevant, conflict, same))
                pairs = [row[:2] for row in facts]
                objects, colors = map(set, zip(*pairs))
                assert len(objects) == len(colors) == 2
                assert set(product(objects, colors)) - set(pairs) == {missing[1]}
                assert all(a != b for a, b in zip(first, missing[1]))
                assert sum(a != b for a, b in zip(first, second)) == 1
                switches[first[0] == second[0]] += 1
                p = pairs.index(first)
                orders.add((p, pairs.index(second)))
                for e in group:
                    assert len({r for _, _, r in e[0]}) == (2 if e == same else 3)
                for e in (decisive, irrelevant):
                    assert [row[:2] for row in e[0]] == pairs
                    assert (_changed(facts, e[0]) == p) == (e == decisive)
                j = _changed(facts, conflict[0])
                assert j != p and conflict[0][j] == (*first, facts[j][2])
                assert _changed(facts, same[0]) == j and same[0][j] == facts[p]
                k = 3 - p - j
                assert other[1] == pairs[k]
                held = first if name == 'recombined' else None
                answers = [_check(e, held) for e in group]
                assert answers[2] != answers[0]
                assert answers == [facts[p][2], facts[pairs.index(second)][2],
                                   decisive[0][p][2], facts[p][2], 8, 9, facts[p][2], facts[k][2]]
                if name == 'wording':
                    assert frame == (2 if split == 'val' else 3)
                    assert group == tuple((f, q, frame) for f, q, _ in conditions['common'][i])
                else:
                    assert frame in (0, 1)
                    keys = {tuple(sorted(f)) for f, _, _ in group}
                    assert len(keys) == 5 and reserved.isdisjoint(keys)
                    reserved.update(keys)
            assert len(orders) == 6 and switches[True] == switches[False]
            for role in (0, 1, 2):
                assert Counter(data.answer(g[role]) for g in groups) == dict.fromkeys(range(8), len(groups) // 8)


def test_training_schedule():
    reserved = {tuple(sorted(f)) for conditions in data.panels().values()
                for groups in conditions.values() for group in groups for f, _, _ in group}
    facts_seen, queries = set(), set()
    for step in range(data.STEPS):
        batch = data.batch(step)
        assert Counter(k for _, _, k in batch) == {0: 16, 1: 16}
        statuses = Counter()
        duplicates = defaultdict(set)
        corroborated = 0
        for e in batch:
            f, q, frame = e
            assert tuple(sorted(f)) not in reserved
            facts_seen.update(row[:2] for row in f)
            queries.add(q)
            status = _check(e)
            status = 0 if status < 8 else status
            statuses[status] += 1
            if len(set(f)) == 2:
                assert status == 0 and sum(row[:2] == q for row in f) == 2
                corroborated += 1
            elif len({row[:2] for row in f}) == 2:
                duplicates[f, frame].add(status)
        assert statuses == {0: 20, 8: 6, 9: 6}
        assert corroborated and len(duplicates) == 6
        assert all({0, 9} <= labels for labels in duplicates.values())
        assert any(8 in labels for labels in duplicates.values())
    assert facts_seen == queries == {(o, c) for o in range(len(text.OBJECTS))
                                     for c in range(8) if o % 8 != c}


def test_random_access():
    assert (data.SEED, data.STEPS, data.LANGS) == (170442, 3000, ('en', 'es'))
    expected = data.batch(149)
    data.batch(2999)
    assert data.batch(149) == expected
    for step in (-1, data.STEPS):
        with pytest.raises(ValueError):
            data.batch(step)
