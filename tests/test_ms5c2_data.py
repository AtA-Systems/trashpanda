"""Structural checks only, using clean records and symbolic oracles."""
from collections import Counter

import pytest

from scripts import ms5b2_data as b2, ms5c_worlds as c, ms5c1_plan as plan, ms5c2_data as data
from scripts.ms5c1_practice import practice
from scripts.ms5c1_probe import disposable


@pytest.fixture(scope='module')
def panels():
    return data.panels()


def test_fresh_panels(panels):
    assert isinstance(panels, tuple) and len(panels) == 2
    assert list(map(plan.pin, panels)) == [
        '1febf5aa4100120b804f3caddc5feda23ed08dbff4929129dbea1d274da509c7',
        '2b30d3c1e65b6fdfbb7e0e3b05a9865322e65175c8ced192d51d488d7126436c',
    ]
    reader, swaps, excluded = plan.reserve()
    used, seen = c._history()
    used.update(excluded)
    used.update(group for split in swaps.values() for groups in split.values() for group in groups)
    used.update(r['group'] for step in range(5000) for r in practice(step, excluded))
    for old in (*reader, disposable()):
        for rows in old.values():
            for row in rows:
                used.add(row['group'])
                seen.update(b2._prompts(row))
    for panel in panels:
        assert tuple(panel) == (*c.PRIMARY, *c.REGRESSION, *plan.CONTROLS)
        assert len(panel) == 16
        for key, rows in panel.items():
            assert len(rows) == 128
            for row in rows:
                assert row['family'] == ('context' if key == 'day' else key)
                ids = b2._prompts(row)
                assert seen.isdisjoint(ids)
                seen.update(ids)
                assert row['answer'] == b2.data.resolve(row['facts'], row['query'])
                if key in c.PRIMARY:
                    assert row['transitive'] == c.base.infer(row['facts'], row['query'])
            if key in c.REGRESSION:
                continue
            for a, b in zip(rows[::2], rows[1::2]):
                assert a['group'] == b['group'] and a['group'] not in used
                used.add(a['group'])
                for row in (a, b):
                    people = {e[i] for e in (*row['facts'], row['query']) for i in (1, 4)}
                    assert row['group'] == b2._group(people)
                if key in ('edge', 'mixed', 'reconnect'):
                    assert a['transitive'] != b['transitive'] == c.base._MISSING
                    assert a['answer'] == b['answer'] == (c.base._MISSING,)
                elif key == 'independent':
                    assert a['answer'] == b['answer'] != (c.base._MISSING,)
                elif key in ('repeat', 'scope', 'conflict', 'dimension'):
                    status = 'missing' if key == 'dimension' else 'conflict'
                    assert a['answer'] == (c.base.f.STATUS[status][0],)
                    assert b['answer'][0] in (b['query'][1], b['query'][4])


def test_direct_counterbalance(panels):
    for panel in panels:
        counts = Counter()
        rows = panel['direct']
        for a, b in zip(rows[::2], rows[1::2]):
            assert a['query'] == b['query']
            q, x, _, _, y, *_ = a['query']
            assert {a['answer'], b['answer']} == {(x,), (y,)}
            assert len(a['facts']) == len(b['facts']) == 2
            changed, = [i for i in range(2) if a['facts'][i] != b['facts'][i]]
            f, g = a['facts'][changed], b['facts'][changed]
            assert (f[0], f[1], f[4]) == (g[0], g[4], g[1])
            assert {f[1], f[4]} == {x, y}
            extra = a['facts'][1 - changed]
            assert len({x, y, extra[1], extra[4]}) == 4
            counts[q, changed, f[0] == q, a['answer'] == (x,)] += 1
        assert len(counts) == 16 and set(counts.values()) == {4}
