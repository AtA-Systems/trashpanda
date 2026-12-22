"""MS5C structural and codec checks only."""
from collections import Counter
from itertools import combinations
import json
from random import Random

import pytest

from scripts import ms5_worlds as base, ms5b_worlds as previous
from scripts import ms5b2_data as b2, ms5b2b_data as b2b, ms5c_worlds as data
from scripts.s18b_ground import grounded
from scripts.s18b_prepare import digest, encode_rows, inventory, source


@pytest.fixture(scope='module')
def panels():
    return data.panels()


def test_hashes_and_exclusions(panels):
    assert isinstance(panels, tuple) and len(panels) == 2
    assert [digest(json.dumps(p, sort_keys=True).encode()) for p in panels] == [
        '7e23e02112bf8d76a41c22c2cf493488db8606a1cb60d088996df008e30eb474',
        '780506d3e98edfa8f683ff20ed1245afd80d7a6b470f19668cfd984b91c54560',
    ]
    used, seen = b2b._history()
    for old in b2b.panels():
        for rows in old.values():
            for row in rows:
                used.add(row['group'])
                seen.update(b2._prompts(row))
    singles = {b2._group(p) for p in combinations(previous.NAMES, 2)}
    assert len(singles - used) == 86
    for panel in panels:
        assert tuple(panel) == (*b2b.PRIMARY, 'conflict', *b2b.REGRESSION)
        for key, rows in panel.items():
            assert isinstance(rows, list) and len(rows) == 128
            for row in rows:
                assert row['family'] == ('context' if key == 'day' else key)
                ids = b2._prompts(row)
                assert seen.isdisjoint(ids)
                seen.update(ids)
            if key in data.REGRESSION:
                continue
            for a, b in zip(rows[::2], rows[1::2]):
                assert a['question'] == b['question'] and a['query'] == b['query']
                assert a['group'] == b['group'] and a['group'] not in used
                used.add(a['group'])
                for row in (a, b):
                    people = {f[i] for f in row['facts'] for i in (1, 4)}
                    assert row['group'] == b2._group(people)
                    assert row['transitive'] == base.infer(row['facts'], row['query'])
                    assert row['answer'] == b2.data.resolve(row['facts'], row['query'])
                if key == 'independent':
                    assert a['transitive'] == b['transitive'] != base._MISSING
                elif key in ('edge', 'reconnect', 'mixed'):
                    assert a['transitive'] != b['transitive'] == base._MISSING
    assert len(singles - used) == 22


def test_direct(panels):
    for panel in panels:
        rows = panel['direct']
        counts = Counter()
        for a, b in zip(rows[::2], rows[1::2]):
            q, x, _, _, y, *_ = a['query']
            assert {a['transitive'], b['transitive']} == {x, y}
            assert len(a['facts']) == len(b['facts']) in (1, 2)
            changed, = [i for i, f in enumerate(a['facts']) if f != b['facts'][i]]
            f, g = a['facts'][changed], b['facts'][changed]
            assert (f[0], f[1], f[4]) == (g[0], g[4], g[1])
            assert {f[1], f[4]} == {x, y}
            if len(a['facts']) == 2:
                extra = a['facts'][1 - changed]
                assert {x, y}.isdisjoint((extra[1], extra[4]))
            counts[len(a['facts']), changed, q, f[0] == q, a['transitive'] == x] += 1
        assert len(counts) == 24
        assert all(n == (4 if k[0] == 1 else 2) for k, n in counts.items())


def test_conflict(panels):
    for panel in panels:
        rows = panel['conflict']
        orders, conditions = Counter(), Counter()
        for bad, good in zip(rows[::2], rows[1::2]):
            q, x, _, _, y, *_ = bad['query']
            assert bad['answer'] == (base.f.STATUS['conflict'][0],)
            assert bad['transitive'] == base._MISSING
            assert good['transitive'] in (x, y) and good['answer'] == (good['transitive'],)
            assert len(bad['facts']) == len(good['facts']) == 3
            change, = [i for i, f in enumerate(bad['facts']) if f != good['facts'][i]]
            extra, = [i for i, f in enumerate(bad['facts']) if {x, y}.isdisjoint((f[1], f[4]))]
            anchor = 3 - change - extra
            f, g, h = bad['facts'][anchor], bad['facts'][change], good['facts'][change]
            assert {f[1], f[4]} == {x, y}
            assert (g[0], g[1], g[4]) == (base._INVERSE[f[0]], f[1], f[4])
            assert (h[0], h[1], h[4]) == (g[0], g[4], g[1])
            for lang, status in zip(('en', 'es'), base.f.STATUS['conflict']):
                assert bad['text'][lang] == status and good['text'][lang] == good['transitive']
                assert Counter(source(bad['passage'][lang]).split()) == Counter(
                    source(good['passage'][lang]).split())
            orders[anchor, change, extra] += 1
            conditions[q, f[0] == q, good['transitive'] == x, anchor < change] += 1
        assert sorted(orders.values()) == [10, 10, 11, 11, 11, 11]
        assert len(conditions) == 16 and set(conditions.values()) == {4}


def test_bounded_draw(monkeypatch):
    monkeypatch.setattr(previous, 'NAMES', ('A', 'B', 'C', 'D'))
    with pytest.raises(RuntimeError, match='fresh 4-person'):
        list(data.conflict(Random(0), {'people:A|B|C|D'}))


def test_codec(panels):
    labels, tok = inventory(r for i in range(291000, 291064) for r in grounded(i))
    for panel in panels:
        for key, rows in panel.items():
            batch = encode_rows(rows, labels, tok)
            assert all(len(v) == 128 for v in batch.values())
            if key == 'conflict':
                for lang in ('en', 'es'):
                    ids = batch['passage_' + lang].tolist()
                    assert all(sorted(a) == sorted(b) for a, b in zip(ids[::2], ids[1::2]))
