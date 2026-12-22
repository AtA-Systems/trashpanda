"""Symbolic feasibility and counterfactual tests; no checkpoint inference."""
from collections import Counter

import pytest

from scripts import ms5e0b as b


@pytest.fixture(scope='module')
def blocks():
    return b.stimuli()


def test_balanced(blocks):
    assert sum(b.audit(blocks).values()) == 3200
    assert not set(b.OBJECTS).intersection(b.parent.OBJECTS)
    assert not set(b.COLORS).intersection(b.parent.COLORS)
    for (a, x), (c, y) in zip(*(blocks[k] for k in b.ORDERS), strict=True):
        assert a == c[::-1] and x == y and a[0][6] == '+' and c[0][6] == '-'
    assert Counter(facts[0][5] for facts, _ in blocks['positive']) == dict.fromkeys(b.ROOMS, 16)


def test_mention_not_sufficient(blocks):
    pairs = blocks[b.BROAD]
    for (a, x), (c, y) in zip(pairs[::2], pairs[1::2], strict=True):
        assert set(x) == set(y) and len(x) == 3
        assert Counter(x.values()) == Counter(y.values()) and b.MISSING in x.values()
        assert sum(x[k] != y[k] for k in x) == 2
        assert Counter(a) != Counter(c)
        assert Counter(e[2:4] for e in a) == Counter(e[2:4] for e in c) == dict.fromkeys(x, 2)
        for lang in b.LANGS:
            assert sorted(b.render(a, lang).split()) == sorted(b.render(c, lang).split())


def test_gates_and_unfiltered_errors(blocks):
    labels = ['', '<end>', 'at', '+', '-', *b.OBJECTS, *b.COLORS, *b.ROOMS]
    def ids(event):
        return [labels.index(x) for x in event]
    obs = {k: [[[i, ids(f)] for i, f in enumerate(facts)] for facts, _ in rows] for k, rows in blocks.items()}
    obs['query'] = [ids(b.parent.query(k)) for k in b.KEYS]
    obs['positive'][0].append([1, ids(b.fact(b.KEYS[1], b.ROOMS[1], '+'))])
    scores = b.reduce_cell(obs, blocks, labels)
    assert scores['paired_gate'] and scores['mention_gate']
    assert scores['positive']['invented_valid'] == scores['positive']['absent_false_room'] == 1
    assert scores['six']['negative'] == scores['six']['conflict'] == 256
    obs['six'][1] = obs['six'][0]
    obs[b.ORDERS[0]][0].append([2, obs[b.ORDERS[0]][0][0][1]])
    scores = b.reduce_cell(obs, blocks, labels)
    assert not scores['paired_gate'] and not scores['mention_gate']
    assert scores['six']['evidence_pairs'] == scores['six']['exact_pairs'] == 127
    assert scores['six']['negative_false_room'] == 1
    assert scores[b.ORDERS[0]]['duplicate'] == 1 and scores[b.ORDERS[0]]['all_queries'] == 896
    obs['positive'][0].append([1, obs['positive'][0][0][1]])
    with pytest.raises(ValueError, match='slot'):
        b.reduce_cell(obs, blocks, labels)
