"""CPU structural checks with gold grids, no model or checkpoint."""
from itertools import combinations
import json

import pytest

from scripts import ms5_worlds as base, ms5b_worlds as previous
from scripts import ms5b2_data as b2, ms5b2a_worlds as b2a, ms5b2b_data as data
from scripts.run_ms5b1 import PRIMARY, REGRESSION, compare, split
from scripts.s18b_ground import grounded
from scripts.s18b_prepare import digest, encode_rows, inventory


@pytest.fixture(scope='module')
def panels():
    return data.panels()


def test_capacity_guard():
    blocked = {b2._group(pair) for pair in combinations(previous.NAMES, 2)}
    with pytest.raises(ValueError, match='fresh 2-person'):
        data._check_capacity(blocked)


def test_freshness(panels):
    assert isinstance(panels, tuple) and len(panels) == 2
    assert [digest(json.dumps(p, sort_keys=True).encode()) for p in panels] == [
        '16885c293da9f4d42aae61ebee05faa2ebe9938cd3a8665ddfbf818170830d9b',
        '92e4eff953fa37842c6cdfe7a707667f1ca918e121d9b0feac632c325f21ae43',
    ]
    old = b2.panels()
    excluded = b2.exclusions(old)
    used = set(excluded)
    used.update(c['group'] for i in range(5000) for _, c in b2.train_pairs(i, excluded))
    for row in b2a.worlds():
        used.add(b2._group({f[i] for f in row['facts'] for i in (1, 4)}))
    assert sum(b2._group(p) not in used for p in combinations(previous.NAMES, 2)) == 214
    scored = base.worlds() + [r for panel in (previous.panels(), old)
                              for rows in panel.values() for r in rows]
    seen = {p for row in scored for p in b2._prompts(row)}
    for panel in panels:
        assert set(panel) == {*PRIMARY, *REGRESSION, 'wording'}
        for key, rows in panel.items():
            assert isinstance(rows, list) and len(rows) == 128
            for row in rows:
                assert row['family'] == ('context' if key == 'day' else key)
                ids = b2._prompts(row)
                assert seen.isdisjoint(ids)
                seen.update(ids)
            if key in REGRESSION:
                continue
            for a, b in zip(rows[::2], rows[1::2]):
                assert a['group'] == b['group'] and a['group'] not in used
                used.add(a['group'])
                assert a['query'] == b['query'] and a['question'] == b['question']
                for row in (a, b):
                    assert row['transitive'] == base.infer(row['facts'], row['query'])


def test_wording(panels):
    for panel in panels:
        rows = panel['wording']
        for young, old in zip(rows[::2], rows[1::2]):
            q, a, _, _, c, *_ = old['query']
            assert q == 'older' and old['transitive'] == young['transitive'] == base._MISSING
            edges = {f[1]: f[4] for f in old['facts']}
            b = edges[a]
            d, = [x for x in edges if edges[x] == c]
            assert len({a, b, c, d, edges[b]}) == 5
            assert len(old['facts']) == len(young['facts']) == 3
            for y, o in zip(young['facts'], old['facts']):
                assert (y[0], o[0], y[1], y[4]) == ('younger', 'older', o[4], o[1])
            for row in (young, old):
                assert row['passage'] == b2a._passage(row['facts'])
                assert row['question'] == {'en': f'Who is older, {a} or {c}?',
                                           'es': f'¿Quién es mayor, {a} o {c}?'}


def test_codec_and_gold_comparison(panels):
    labels, tok = inventory(r for i in range(291000, 291064) for r in grounded(i))
    for panel in panels:
        for family, rows in panel.items():
            batch = encode_rows(rows, labels, tok)
            assert all(len(v) == 128 for v in batch.values())
            gold = []
            for row, grid in zip(rows, batch['fields'].tolist()):
                for lang in ('en', 'es'):
                    assert split(row['passage'][lang])
                gold.append(dict(grid=grid, overflow=False, text=row['text']))
            counts = compare((gold, gold), rows, family, labels)
            total = 64 if family in PRIMARY else 128
            assert counts['joint'] == counts['both'] == [total, total, 0, 0]
