from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import pytest
import torch

from scripts.s18b2_alloc import ITEMS, NAMES, PLACES, TASKS, WORDS, edges, key, old_worlds, pilot_worlds
from scripts.s18b2_alloc import pools as prior_candidates
from scripts.s18x_data import allocation as allocate_18x
from scripts.s18y_alloc import allocate

pytestmark = pytest.mark.acceptance


@pytest.fixture(scope='module')
def portable_pack():
    # Keep the built-in 18A exclusions without requiring a prepared checkout.
    return {'labels': ['give', 'study', 'cook'],
            'train': {'fields': torch.zeros((0, 0, 8, 8), dtype=torch.int16)}}


@pytest.fixture(scope='module')
def portable_allocation(portable_pack):
    return allocate(portable_pack)


def _links(worlds):
    return {e for w in worlds for e in edges(w)}


def _assert_allocation(pack, result):
    pools, proof = result
    json.dumps(proof)
    old = old_worlds(pack)
    prior, _ = allocate_18x(pack)
    excluded = (old | {w for group in pilot_worlds(old).values() for w in group}
                | {w for chosen, _ in prior.values() for group in chosen.values() for w in group})
    assert pools.keys() == proof.keys() == set(TASKS)
    for task, (chosen, small, large) in pools.items():
        assert {k: len(v) for k, v in chosen.items()} == {
            'dev-H': 32, 'test-H': 32, 'dev-S': 32, 'test-S': 32, 'pilot': 128}
        panels = {w for group in chosen.values() for w in group}
        assert len(panels) == 256
        assert len(set(large)) == len(large)
        assert not (panels & set(large) or (panels | set(large)) & excluded)
        assert large[:len(small)] == small
        assert len(small) == (730 if task in WORDS else 3000 if task in ('at', 'give') else 540)
        assert all(w == key(*w) and w[0] == task for w in panels | set(large))
        if task not in WORDS:  # Lexical arity changed, so those keys cannot overlap.
            assert set(large) & set(prior[task][1])  # 18X training is not reserved.
        h = [_links(chosen[k]) for k in ('dev-H', 'test-H')]
        assert h[0].isdisjoint(h[1])
        if task in WORDS:
            blocked = [set(group) for group in proof[task]['reserved_edges']]
            assert list(map(len, blocked)) == [4, 4]
            s_names = set(NAMES) - {name for group in blocked for _, name in group}
            assert len(s_names) == 26
            assert all(len(w[1]) == 4 and not w[2] and not w[3] for w in panels | set(large))
            for split, group in zip(('dev-H', 'test-H'), blocked):
                assert group <= _links(chosen[split])
                for w in chosen[split]:
                    assert len(edges(w) & group) == 3 and len(set(w[1]) & s_names) == 1
            candidates = {key(task, group) for group in combinations(s_names, 4)}
        elif task in ('study', 'cook'):
            blocked = [set(group) for group in proof[task]['reserved_edges']]
            reserved = set.union(*blocked)
            allowed = {n: {r for r in PLACES if (task, n, r) not in reserved} for n in NAMES}
            assert all(len(rooms) == 6 for rooms in allowed.values())
            assert sorted(Counter(map(frozenset, allowed.values())).values()) == [11, 11, 12]
            assert h[0] <= blocked[0] and h[1] <= blocked[1]
            assert {n for _, n, _ in h[0]}.isdisjoint(n for _, n, _ in h[1])
            assert all(len(w[1]) == len(w[3]) == 2 and not w[2] for w in panels | set(large))
            candidates = {key(task, (a, b), rooms=r) for a, b in combinations(NAMES, 2)
                          for r in combinations(allowed[a] & allowed[b], 2)}
            assert all(edges(w) & reserved for w in chosen['pilot'])
        else:
            blocked = h
            candidates = set(prior_candidates(task, 2))
        assert _links(large).isdisjoint(set.union(*blocked))
        support = Counter(e for w in small for e in edges(w))
        s_edges = _links(chosen['dev-S'] + chosen['test-S'])
        assert min(support[e] for e in s_edges) == proof[task]['min_s_support'] >= 5
        assert len(candidates) == proof[task]['raw_capacity']
        available = candidates - excluded - panels
        assert set(large) <= available
        assert len(available) == proof[task]['available']
        assert len(large) == min(9000, len(available)) >= 5000
        expected = (s_names if task in WORDS else set(NAMES) if task != 'at' else set(),
                    set(ITEMS) if task in ('at', 'give') else set(),
                    set(PLACES) if task in ('at', 'study', 'cook') else set())
        for size, worlds in [('small', small), ('large', large)]:
            for i, label, atoms in zip(range(1, 4), ('names', 'items', 'rooms'), expected):
                counts = Counter(a for w in worlds for a in w[i])
                assert counts.keys() == atoms
                assert counts == dict(proof[task][f'{size}_atoms'][label])
                # Large activity decks exhaust the eligible room-pair pool;
                # their asymmetric room frequencies are structural.
                if counts and not (size == 'large' and task in ('study', 'cook') and label == 'rooms'):
                    assert max(counts.values()) <= 1.5 * min(counts.values())


def test_portable_allocation(portable_pack, portable_allocation):
    _assert_allocation(portable_pack, portable_allocation)


def test_allocation_is_deterministic(portable_pack, portable_allocation):
    assert allocate(portable_pack) == portable_allocation


def test_real_parent_capacity():
    from scripts.run_s18b import load

    parent = Path(__file__).resolve().parents[1] / 'prepared' / 's18b-v2'
    if not (parent / 'stream.pt').is_file():
        pytest.skip('prepared 18B-v2 stream not available')
    pack = load(parent)
    result = allocate(pack)
    _assert_allocation(pack, result)
    _, proof = result
    assert {t: p['large'] for t, p in proof.items()} == {
        'at': 9000, 'give': 9000, 'book': 9000, 'study-noun': 9000,
        'cocina': 9000, 'banco': 9000, 'study': 5046, 'cook': 5050}
