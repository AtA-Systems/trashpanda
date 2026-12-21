"""MS5B.2a: query-free comparison passages crossed over wording and order."""
from itertools import permutations, product
from random import Random

from . import ms5b2_data as b2, s18_frames as frames
from .ms5_worlds import _ES, _INVERSE
from .s18b_data import _event


_FAMILIES = {'chain2': ('AB', 'BC'), 'chain3': ('AB', 'BC', 'DE'),
             'rewire3': ('AB', 'BE', 'DC')}


def _assignments():
    # Replay with the original exclusions, not the growing diagnostic holdout.
    excluded = b2.exclusions(b2.panels())
    used = set(excluded)
    for step in range(5000):
        for pair in b2.train_pairs(step, excluded):
            used.update(row['group'] for row in pair)

    rng = Random(19005)
    for _ in range(64):
        while True:
            people = rng.sample(frames.NAMES, 5)
            groups = {b2._group(people[:3]), b2._group(people)}
            if used.isdisjoint(groups):
                used.update(groups)
                yield dict(zip('ABCDE', people))
                break


def _fact(dimension, a, b, bit):
    if bit == '1':
        dimension, a, b = _INVERSE[dimension], b, a
    return _event(dimension, a, recipient=b, polarity='+')


def _passage(facts):
    en, es = [], []
    for pred, a, _, _, b, *_ in facts:
        en.append(f'{a} is {pred} than {b}.')
        es.append(f'{a} {_ES[pred]} {b}.')
    return {'en': ' '.join(en), 'es': ' '.join(es)}


def worlds():
    """Return all 208 surface variants for each of 64 shared role assignments."""
    rows = []
    for world, names in enumerate(_assignments()):
        for family, edges in _FAMILIES.items():
            for dimension in ('older', 'heavier'):
                for bits in product('01', repeat=len(edges)):
                    canonical = [_fact(dimension, names[a], names[b], bit)
                                 for (a, b), bit in zip(edges, bits)]
                    for order in permutations(range(len(edges))):
                        facts = tuple(canonical[i] for i in order)
                        rows.append(dict(world=world, family=family, dimension=dimension,
                                         mask=''.join(bits), order=''.join(map(str, order)),
                                         passage=_passage(facts), facts=facts))
    return rows
