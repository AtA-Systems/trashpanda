from collections import Counter
from itertools import combinations

import pytest

from scripts.s18z_capacity import NAMES, PLACES, activity, edges, key, reserve

pytestmark = pytest.mark.unit


def test_support_is_distinct_and_not_exhausted():
    deck = [key('book', group) for group in combinations(NAMES[:7], 4)]
    chosen = reserve(deck, 10)
    have = Counter(e for w in set(deck)-set(chosen) for e in edges(w))
    assert len(set(chosen)) == 10
    assert all(have[e] >= 5 for w in chosen for e in edges(w))
    with pytest.raises(ValueError):
        reserve(deck, len(deck))


def test_monitored_activity_edges_cannot_enter_training_or_lock():
    deck = [key('study', people, rooms=rooms) for people in combinations(NAMES, 2)
            for rooms in combinations(PLACES[:4], 2)]
    excluded = key('study', NAMES[:2], rooms=PLACES[-2:])
    train, monitor, locked = activity('study', deck, {excluded})
    assert len(monitor) >= 32 and len(locked) >= 64 and excluded not in locked
    groups = [{e for w in group for e in edges(w)} for group in (train, monitor, locked)]
    assert all(not (a & b) for a,b in combinations(groups, 2))
