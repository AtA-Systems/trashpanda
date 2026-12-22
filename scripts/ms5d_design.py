"""MS5D symbolic design checks only. No reserved groups, learned models or scoring."""
from itertools import permutations

from . import ms5_worlds as worlds, ms5b_worlds as edits, ms5b2_data as data
from .s18b_data import resolve

PAIRS = {k: ('AC BD', 'CA BD') if k == 'direct' else edits._PAIRS[k]
         for k in ('direct', 'independent', 'edge', 'mixed', 'reconnect')}
# Align C's record across the edit: a position-aware query matcher must also fail.
PAIRS['reconnect'] = ('AB BC DE', 'AB DC BE')
INDIRECT = ('edge', 'mixed', 'reconnect')


def twins(family, names, order, dimension, swap, inverse, reverse):
    """One edit with nuisance variables fixed. Return separate targets, never model inputs."""
    rows = []
    for side, pattern in enumerate(PAIRS[family]):
        row = worlds._row(family, names, pattern.split(), order, dimension, swap, inverse, reverse)
        if family == 'mixed' and side:
            edits._mixed(row, order.index(0 if reverse else 1))
        direct = resolve(row['facts'], row['query'])
        path = (worlds.infer(row['facts'], row['query']),)
        if row['answer'] != direct or row['transitive'] != path[0]:
            raise ValueError('inconsistent oracle')
        rows.append((row, direct, path))
    return rows


def reconnect_candidates():
    """Countable practice population BEFORE history exclusions, not a final training set."""
    neighbors = {x: {y for y in data.data.f.NAMES if frozenset((x,y)) in data._ALLOWED}
                 for x in data.data.f.NAMES}
    for triangle in data._TRIANGLES:
        for a,b,c in permutations(triangle):
            for e in sorted(neighbors[b]-set(triangle)):
                for d in sorted((neighbors[e] & neighbors[c])-set(triangle)):
                    yield a,b,c,d,e
