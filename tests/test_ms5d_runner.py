"""Preflight fixtures: synthetic identities only, no reservation or learned calls."""
from collections import Counter
from itertools import combinations

import pytest

from scripts import ms5d_data as d, ms5d_prepare as prep


def synthetic(family):
    n = len(set(d.PAIRS[family][0].replace(' ', '')))
    return [d.data._group(f'Test{i}-{j}' for j in range(n)) for i in range(64)]


@pytest.mark.parametrize('family', d.PAIRS)
def test_separate_targets_and_roles(family):
    groups = synthetic(family)
    rows = d.render('fixture', family, groups)
    assert rows == d.render('fixture', family, groups)
    assert [r['group'] for r in rows[::2]] == groups
    assert sum(r['answer'][0] != r['transitive'] for r in rows) == (64 if family in d.INDIRECT else 0)
    assert sum(r['transitive'] == r['query'][1] for r in rows[::2]) == 32
    symbols = {x for row in rows for event in (*row['facts'], row['query']) for x in event}
    labels = ['', '<end>', d.MISSING, *sorted(symbols - {''})]
    index = {label: i for i, label in enumerate(labels)}
    result = prep.encode(rows, index)
    assert result['fields'].shape == (128, 8, 8)
    assert result['codes'].tolist() == [[index[r['transitive']], 1, 0, 0, 0] for r in rows]
    rows[0]['transitive'] = d.MISSING
    with pytest.raises(ValueError, match='reasoning target'):
        prep.encode(rows, index)


def test_logical_bridge_exposure_ignores_distractor():
    rows = d.assignments('reconnect', tuple('ABCDE'), [2, 1, 0], 'older', True, True, False)
    result = d.exposure(rows, {frozenset('AB'), frozenset('DE')}, {frozenset('AC')})
    assert result == [dict(safe=0, asserted=1, queried=True)]


def test_practice_block_balance_and_reproducibility():
    population = {f: [[tuple(synthetic(f)[0].split(':')[1].split('|'))]] for f in d.PAIRS}
    batches = list(d.batches(population, blocks=1))
    assert batches == list(d.batches(population, blocks=1))
    counts = Counter()
    for batch in batches:
        assert len(batch) == 24
        assert sum(row['transitive'] == d.MISSING for row, _ in batch) == 9
        for row, _ in batch:
            if row['transitive'] != d.MISSING:
                counts[row['family'], row['query'][0], row['transitive'] == row['query'][1]] += 1
    for family in d.PAIRS:
        assert len({n for (f, _, _), n in counts.items() if f == family}) == 1


def test_reservation_pin_must_precede_rendering(monkeypatch):
    monkeypatch.setattr(d, 'reserve', lambda: (None, {}, None))
    with pytest.raises(ValueError, match='reservation drift'):
        d.panels(set())
