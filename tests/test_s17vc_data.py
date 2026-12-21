"""Exhaustive CPU audits of both 17V/C schedules and reserved interventions."""
from collections import Counter

import pytest

from scripts import s17vc_data as data
from trashpanda.cognition.tasks import execute

pytestmark = pytest.mark.unit


def _check_pair(pair, index):
    (facts, first, frame), (same, second, other_frame) = pair
    assert facts == same and frame == other_frame
    assert isinstance(facts, tuple) and len(facts) == len({r for _, _, r in facts}) == 3
    o, c = first
    assert sum(x == o for x, _, _ in facts) == sum(y == c for _, y, _ in facts) == 2
    assert (second[0] != o, second[1] != c) == (index % 2 == 0, index % 2 == 1)
    pairs = [row[:2] for row in facts]
    assert len(set(pairs)) == 3
    return tuple(pairs.index(q) for q in (first, second))


def _balanced(counts, size):
    assert set(counts) == set(range(size))
    assert max(counts.values()) - min(counts.values()) <= 1


def _audit(rows):
    positions = [Counter(), Counter()]
    answers = [Counter(), Counter()]
    for i, pair in enumerate(rows):
        for role, pos in enumerate(_check_pair(pair, i)):
            positions[role][pos] += 1
            answers[role][pair[role][0][pos][2]] += 1
    for counts in positions:
        _balanced(counts, 3)
    for counts in answers:
        _balanced(counts, 8)


def test_panels():
    panels = data.panels()
    assert panels == data.panels() and set(panels) == {'val', 'test'}
    seen = set()
    for split, groups in panels.items():
        assert set(groups) == {'common', 'expanded', 'recombined', 'wording'}
        for name, worlds in groups.items():
            assert len(worlds) == (32 if split == 'val' else 128)
            _audit([w[:2] for w in worlds])
            for i, world in enumerate(worlds):
                a, b, decisive, irrelevant = world
                facts, anchor, frame = a
                if name == 'wording':
                    assert world == tuple((f, q, 2 if split == 'val' else 3)
                                          for f, q, _ in groups['common'][i])
                    continue
                assert frame in (0, 1)
                assert all((64 <= o < 128 if name == 'expanded' else 0 <= o < 64)
                           for o, _, _ in facts)
                assert [(o, c) for o, c, _ in facts if o % 8 == c] == (
                    [anchor] if name == 'recombined' else [])
                for e in (a, decisive, irrelevant):
                    f, q, k = e
                    assert (q, k) == (anchor, frame)
                    key = tuple(sorted(f))
                    assert key not in seen
                    seen.add(key)
                    assert len({r for _, _, r in f}) == 3
                    assert [row[:2] for row in f] == [row[:2] for row in facts]
                    assert sum(x != y for x, y in zip(facts, f)) == (e is not a)
                for f, q, k in world:
                    t = data.task((f, q, k))
                    pos, = [j for j, row in enumerate(f) if row[:2] == q]
                    assert t['target'] == f'e{pos}'
                    assert execute(t)[0] == f'v{f[pos][2]}'
                original, second, changed, unchanged = [execute(data.task(e))[0] for e in world]
                assert original == unchanged and original not in (second, changed)


def test_complete_training_schedule():
    # Dropping rooms and folding upper nouns back is stricter than excluding
    # canonical fact sets (including every edited world) in either arm.
    reserved = {tuple(sorted((o % 64, c) for o, c, _ in facts))
                for groups in data.panels().values() for worlds in groups.values()
                for world in worlds for facts, _, _ in world}
    coverage = {arm: set() for arm in data.ARMS}
    seen = set()
    for step in range(data.STEPS):
        base, expanded = (data.batch(step, arm) for arm in data.ARMS)
        assert len(base) == len(expanded) == 32
        assert Counter(k for _, _, k in base) == {0: 16, 1: 16}
        _audit(zip(base[::2], base[1::2]))
        masks = Counter()
        for i in range(0, 32, 2):
            facts, (o, c), _ = base[i]
            lifted = expanded[i][0]
            key = tuple(sorted(row[:2] for row in facts))
            assert key not in reserved and key not in seen
            seen.add(key)
            rename = {x: y for (x, _, _), (y, _, _) in zip(facts, lifted)}
            assert all(0 <= x < 64 and y - x in (0, 64) for x, y in rename.items())
            x, = set(rename) - {o}
            masks[rename[o] - o, rename[x] - x] += 1
            for j in (i, i + 1):
                f, (a, b), k = base[j]
                assert expanded[j] == (tuple((rename[z], y, r) for z, y, r in f), (rename[a], b), k)
            coverage['base'].update(key)
            coverage['expanded'].update(row[:2] for row in lifted)
        assert len(masks) == 4 and set(masks.values()) == {4}
    for arm, limit in [('base', 64), ('expanded', 128)]:
        assert coverage[arm] == {(o, c) for o in range(limit) for c in range(8) if c != o % 8}


def test_random_access():
    expected = data.batch(37, 'expanded')
    data.batch(99, 'base')
    assert data.batch(37, 'expanded') == expected
    for args in [(-1, 'base'), (data.STEPS, 'expanded'), (0, 'other')]:
        with pytest.raises(ValueError):
            data.batch(*args)
