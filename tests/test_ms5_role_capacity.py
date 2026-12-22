import json
from collections import Counter
from itertools import product

import pytest

from scripts import ms5_role_capacity as roles


def test_offline_bound():
    result = roles.capacity()
    assert result == json.loads((roles.inv.ROOT/'ms5e1-roles.json').read_bytes())
    assert result['disjoint_object_quartets'] == 4
    assert result['keys_in_every_role'] == 128
    assert result['min_cycle_pair_and_disjoint_changed_hit_pair_per_triple'] >= 1
    assert result['min_step3_pair_and_disjoint_changed_hit_pair_per_triple'] >= 1


def test_every_rotation_balances_both_queries_distractors_and_faults():
    objects, colors = range(4), range(8)
    keys = set(product(objects, colors))
    for di, dj in product((1, -1), (1, 2, 3, 5, 6, 7)):
        rows = list(roles.rotation(objects, colors, di, dj))
        assert len({frozenset(f) for _, f, _ in rows}) == 96
        for kind in range(3):
            counts = [Counter() for _ in range(4)]
            for queries, facts, faults in rows[kind::3]:
                assert len(set(facts)) == 3
                if kind == 2:
                    assert len(queries) == 1 and queries[0] not in facts
                else:
                    assert queries == facts[:2]
                    assert queries[0][kind] == queries[1][kind]
                assert set(faults).isdisjoint(queries + facts)
                for axis in (0, 1):
                    foils = faults[axis::2]
                    for q, k in zip(queries, foils, strict=True):
                        assert q[axis] != k[axis] and q[1-axis] == k[1-axis]
                    counts[2+axis].update(foils)
                counts[0].update(queries)
                counts[1].update(set(facts) - set(queries))
            for count in counts:
                assert count.keys() == keys and len(set(count.values())) == 1


def test_blocked_cross_pairs_and_no_silent_shrinkage(monkeypatch):
    # A single allowed four-room set has three possible local cycle edges.
    rooms = roles.inv.data._ROOMS[:4]
    allowed = {p for p in roles.inv.PAIRS if p <= set(rooms)}
    monkeypatch.setattr(roles.inv, 'BLOCKED', {'query': roles.inv.PAIRS - allowed,
                                              'fault': {frozenset(rooms[::2])}})
    assert roles.room_counts(['query']) == (3, 1)
    assert roles.room_counts(['query', 'fault']) == (0, 0)
    with pytest.raises(ValueError, match='insufficient'):
        roles.bound(set(), set())
    for counts in ((1, 0), (0, 1)):
        monkeypatch.setattr(roles, 'room_counts', lambda keys: counts)
        with pytest.raises(ValueError, match='no fresh'):
            roles.bound(roles.inv.ALL, set())


def test_spent_absent_groups_block_every_rotation():
    objects = list(dict(roles.inv.data.f.OBJECTS))[:4]
    colors = list(dict(roles.inv.data.f.COLORS))
    spent = {frozenset(f) for di, dj in product((1, -1), (1, 2, 3, 5, 6, 7))
             for q, f, _ in roles.rotation(objects, colors, di, dj) if len(q) == 1}
    with pytest.raises(ValueError, match='no fresh'):
        roles.bound(roles.inv.ALL, spent)
