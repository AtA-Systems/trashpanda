"""Symbolic preflight only: freshness, reader layout and single-twin balance."""
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import pytest

from scripts import ms5b2_data as b2, ms5c_worlds as c, ms5c1_plan as plan
from scripts import ms5c3_data as previous, ms5c4_data as data


@pytest.fixture(scope='module')
def preflight():
    # Replay costly historical generation once, preserving independent mutable sets.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plan, 'reserve', lru_cache(maxsize=1)(plan.reserve))
        used, seen = previous.history()
        patch.setattr(previous, 'history', lambda: (used.copy(), seen.copy()))
        extra = set(json.loads(Path('reports/cognition/ms5c3-probe.json').read_bytes())['groups'])
        splits = previous.panels(extra)

        def replay(groups):
            assert groups == extra
            return splits

        patch.setattr(previous, 'panels', replay)
        blocks = data.panel()
        _, swaps, excluded = plan.reserve()
        downstream = {g for split in swaps.values() for groups in split.values() for g in groups}
        assert len(downstream) == 640 and downstream <= excluded <= used
        used.update(extra)
        for split in splits:
            for rows in split.values():
                for row in rows:
                    used.add(row['group'])
                    seen.update(b2._prompts(row))
        return blocks, used, seen


def test_reader(preflight):
    blocks, used, seen = preflight
    forbidden, prompts = used.copy(), seen.copy()
    assert data.SEED == 19020
    assert tuple(blocks) == (*c.PRIMARY, *c.REGRESSION, *plan.CONTROLS, 'singles')
    assert len(blocks) == 17
    retention = c._retention(seen.copy())
    for key, rows in blocks.items():
        assert len(rows) == (44 if key == 'singles' else 128)
        for row in rows:
            ids = b2._prompts(row)
            assert prompts.isdisjoint(ids)
            prompts.update(ids)
            facts, query = row['facts'], row['query']
            assert row['answer'] == b2.data.resolve(facts, query)
            if key in (*c.PRIMARY, 'singles'):
                assert row['transitive'] == c.base.infer(facts, query)
        if key in c.REGRESSION:
            assert rows == retention[key][:128]
            continue
        for a, b in zip(rows[::2], rows[1::2]):
            assert a['group'] == b['group'] and a['group'] not in forbidden
            forbidden.add(a['group'])
            for row in (a, b):
                people = {e[i] for e in (*row['facts'], row['query']) for i in (1, 4)}
                assert row['group'] == b2._group(people)
            if key not in ('direct', 'singles'):
                continue
            n = 2 if key == 'direct' else 1
            assert len(people) == 2*n and len(a['facts']) == len(b['facts']) == n
            assert a['question'] == b['question'] and a['query'] == b['query']
            assert {a['answer'], b['answer']} == {(a['query'][i],) for i in (1, 4)}
            (x, y), = [(x, y) for x, y in zip(a['facts'], b['facts']) if x != y]
            assert {x[1], x[4]} == {a['query'][1], a['query'][4]}
            assert y == (x[0], x[4], *x[2:4], x[1], *x[5:])


def test_all_remaining_singles(preflight):
    blocks, used, _ = preflight
    first = blocks['singles'][::2]
    assert {r['group'] for r in first} == {b2._group(p) for p in combinations(plan.NAMES, 2)} - used
    assert sum(r['query'][0] == 'older' for r in first) == 11
    assert sum(r['facts'][0][0] != r['query'][0] for r in first) == 11
    assert sum(r['answer'][0] == r['query'][1] for r in first) == 11
    assert sum(r['answer'][0] == max(r['query'][1], r['query'][4]) for r in first) == 11
    assert sum(r['query'][1] > r['query'][4] for r in first) in (10, 12)
