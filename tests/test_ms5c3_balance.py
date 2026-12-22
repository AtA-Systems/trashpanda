"""CPU-only, no saved practice pack required."""
from collections import Counter
from itertools import combinations, islice

import pytest
import torch

from scripts.ms5c3_balance import _slot, rebalance


LABELS = ['', '<end>', '+', 'older', 'younger', 'heavier', 'lighter',
          'not specified', 'conflicting information', 'familiar'] + [f'N{i}' for i in range(22)]


def event(x, y, pred=3):
    return [pred, x, 0, 0, y, 0, 2, 0]


def row(x, y, facts, answer, pred=3):
    query = event(x, y, pred)
    query[6] = 0
    return facts + [[0] * 8] * (7 - len(facts)) + [query], [answer, 1, 0, 0, 0]


def fixture():
    pairs = list(islice(combinations(range(10, 30), 2), 161))
    rows = [row(10, 11, [event(10, 11)], 10, 9), row(10, 11, [event(10, 11)], 10)]
    for i, (x, y) in enumerate(pairs):
        # Only the first pair has a redundant multi-fact example. The second
        # pair needs one extra copy, with a choice of two different donors.
        a, b = event(x, y), event(30, 31)
        rows.extend([row(x, y, [a, b], x), row(x, y, [b, a], x)])
        if i != 1:
            rows.append(row(x, y, [a, b], x) if not i else row(y, x, [a, b], x))
    fields, codes = zip(*rows)
    return dict(fields=torch.tensor(fields).reshape(22, 22, 8, 8),
                codes=torch.tensor(codes).reshape(22, 22, 5))


def test_original_rows_optimal_repeats_and_replay():
    train = fixture()
    result, stats = rebalance(train, LABELS)
    replay, audit = rebalance(train, LABELS)
    assert stats == audit
    for key, original in fixture().items():
        assert torch.equal(original, train[key])
        assert torch.equal(result[key], replay[key])
        assert torch.equal(result[key][0, :2], original[0, :2])
    assert stats['changed'] == stats['singles'] == stats['familiar'] == 1
    for data, stage in [(train, 'before'), (result, 'after')]:
        rows = torch.cat([v.flatten(0, 1).flatten(1) for v in data.values()], dim=1)
        unique = set(map(tuple, rows[1:].tolist()))
        if stage == 'before':
            inventory = unique
        else:
            assert unique == inventory
        assert stats[stage]['unique'] == len(unique) == 482
        assert stats[stage]['repeats'] == 1
        counts = Counter('|'.join(LABELS[i] for i in sorted((q[1], q[4])))
                         for q in data['fields'].flatten(0, 1)[1:, -1].tolist())
        assert stats[stage]['pair_freq'] == counts
    assert set(counts.values()) == {3}


def test_pair_support_guard():
    train = {k: v[:1] for k, v in fixture().items()}
    with pytest.raises(ValueError, match='161'):
        rebalance(train, LABELS)


@pytest.mark.parametrize('facts,answer,kind', [
    ([event(10, 12), event(11, 12, 4)], 7, 'chain'),
    ([event(10, 12), event(11, 12)], 7, 'fork'),
    ([event(10, 12), event(11, 12, 5)], 7, 'mixed outer'),
    ([event(10, 11, 5), event(11, 12)], 7, 'mixed direct'),
    ([event(10, 11), event(11, 12, 5)], 10, 'overlap'),
    ([event(10, 11), event(11, 12), event(12, 11)], 10, 'off-query conflict'),
    ([event(10, 11), event(10, 11, 4)], 8, 'conflict'),
    ([event(10, 11), event(11, 10, 4)], 10, 'consistent'),
])
def test_slot_layout(facts, answer, kind):
    grid, _ = row(10, 11, facts, answer)
    slot = _slot(grid, answer, LABELS)
    assert slot[:4] == (kind, 3, 'left' if answer == 10 else LABELS[answer], len(facts))
    if answer == 10:
        assert _slot(grid, 11, LABELS)[2] == 'right'
