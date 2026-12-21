"""CPU-only structural checks for the MS5B.2a diagnostic."""
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
import json

import pytest

from scripts import ms5b2_data as b2
from scripts.ms5_worlds import _ES, _INVERSE
from scripts.ms5b2a_worlds import worlds


@pytest.fixture(scope='module')
def rows():
    return worlds()


def test_regeneration(rows):
    assert worlds() == rows
    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    assert sha256(payload.encode()).hexdigest() == (
        'b4bea0dd9bd622bf0b42a1baae7904a7e3a92ea6c3168a87c9d53b78b7c4a13d')


def test_full_factorial(rows):
    cells = Counter((r['world'], r['family'], r['dimension'], r['mask'], r['order'])
                    for r in rows)
    assert len(rows) == len(cells) == 64 * (16 + 96 + 96)
    for family, indices in [('chain2', '01'), ('chain3', '012'), ('rewire3', '012')]:
        for world, dim, mask, order in product(range(64), ('older', 'heavier'),
                                               range(2 ** len(indices)), permutations(indices)):
            assert cells[world, family, dim, f'{mask:0{len(indices)}b}', ''.join(order)] == 1


def test_fresh_shared_graphs_and_rendering(rows):
    excluded = b2.exclusions(b2.panels())
    used = set(excluded)
    for step in range(5000):
        for pair in b2.train_pairs(step, excluded):
            used.update(r['group'] for r in pair)

    graphs = {}
    for row in rows:
        if (row['family'], row['dimension'], row['mask'], row['order']) != (
                'chain3', 'older', '000', '012'):
            continue
        ab, bc, de = row['facts']
        a, b, c, d, e = ab[1], ab[4], bc[4], de[1], de[4]
        assert len({a, b, c, d, e}) == 5
        for people in [(a, b, c), (a, b, c, d, e)]:
            group = 'people:' + '|'.join(sorted(people))
            assert group not in used
            used.add(group)
        graphs[row['world']] = {'chain2': [(a, b), (b, c)],
                                'chain3': [(a, b), (b, c), (d, e)],
                                'rewire3': [(a, b), (b, e), (d, c)]}

    for row in rows:
        assert set(row) == {'world', 'family', 'dimension', 'mask', 'order', 'passage', 'facts'}
        edges = graphs[row['world']][row['family']]
        dim = row['dimension']
        facts = row['facts']
        assert isinstance(facts, tuple) and len(facts) == len(edges)
        en, es = [], []
        for fact, index in zip(facts, map(int, row['order'])):
            pred, x, _, _, y, *_ = fact
            assert fact == (pred, x, '', '', y, '', '+', '')
            inverse = row['mask'][index] == '1'
            assert pred == (_INVERSE[dim] if inverse else dim)
            assert ((y, x) if inverse else (x, y)) == edges[index]
            en.append(f'{x} is {pred} than {y}.')
            es.append(f'{x} {_ES[pred]} {y}.')
        assert row['passage'] == {'en': ' '.join(en), 'es': ' '.join(es)}
