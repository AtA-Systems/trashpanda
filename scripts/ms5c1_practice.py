"""MS5C.1 fixed comparison practice. No rendering, encoding or fitting."""
from functools import lru_cache
from random import Random

from . import ms5b2_data as b2, s18b_data as data


_SEED = 19011
_SLOTS = (('single', 'independent'), ('overlap', 'overlap'), ('chain', 'fork'),
          ('mixed', 'consistent'), ('conflict', 'conflict'))
_DIMS = ('older', 'heavier')


@lru_cache(maxsize=1)
def _singles():
    # Replay only the one-record steps against C's original, fixed exclusions.
    excluded = b2.exclusions(b2.panels())
    groups = {c['group'] for step in range(0, 5000, 4)
              for _, c in b2.train_pairs(step, excluded)}
    pairs = tuple(pair for pair in data._PAIRS if b2._group(pair) in groups)
    if len(groups) != 40 or len(pairs) != 40:
        raise ValueError('original C single-pair inventory changed')
    return pairs


def _layout(rng, triangle, extra, excluded):
    # A safe triangle covers all three possible queries, including the outer
    # edge. Padding uses disjoint safe pairs, not a much rarer large clique.
    for _ in range(512):
        pool = b2._TRIANGLES if triangle else (_singles() if not extra else data._PAIRS)
        names = list(rng.choice(pool))
        rng.shuffle(names)
        for _ in range(extra):
            a, b = rng.choice(data._PAIRS)
            if a in names or b in names:
                break
            names.extend((a, b))
        else:
            if b2._group(names) not in excluded:
                return names
    raise ValueError('no available practice layout')


def _fact(pred, a, b, invert):
    if invert:
        pred, a, b = data._INVERSE[pred], b, a
    return data._event(pred, a, recipient=b, polarity='+')


def _row(rng, kind, second, step, excluded, phase, orientation):
    dim, other = _DIMS[::-1] if (phase ^ second) & 1 else _DIMS
    q = data._INVERSE[dim] if phase & 2 else dim
    triangle = kind in ('overlap', 'chain', 'fork', 'mixed')
    off_query = kind == 'overlap' and second
    if kind == 'single':
        # Shuffle without replacement within each cycle. The caller audits
        # these historical groups separately; never redraw against excluded.
        cycle = Random(f'{_SEED}:singles:{step // 40}').sample(_singles(), 40)
        names = rng.sample(cycle[step % 40], 2)
    else:
        minimum = 3 if off_query else 2
        count = rng.randint(minimum, 4)
        extra = count - (1 if kind == 'independent' else minimum)
        names = _layout(rng, triangle, extra, excluded)
    a, b = names[:2]
    x, y = a, b
    facts = []

    def add(pred, u, v):
        if rng.randrange(2):
            u, v = v, u
        facts.append(_fact(pred, u, v, rng.randrange(2)))

    def repeat(pred, u, v, conflict):
        inverse = rng.randrange(2)
        facts.append(_fact(pred, u, v, inverse))
        if conflict:
            u, v = v, u
        facts.append(_fact(pred, u, v, inverse ^ orientation))

    if kind in ('chain', 'fork'):
        c = y = names[2]
        u, v = (b, c) if kind == 'chain' else (c, b)
        reverse = rng.randrange(2)
        for left, right in ((a, b), (u, v)):
            if reverse:
                left, right = right, left
            facts.append(_fact(dim, left, right, rng.randrange(2)))
    elif kind == 'mixed':
        # Half ask about a stated pair, but only in the unstated dimension.
        add(other, a, b)
        add(dim, b, names[2])
        if step % 2:
            y = names[2]
    elif kind in ('conflict', 'consistent'):
        repeat(dim, a, b, kind == 'conflict')
    else:
        facts.append(_fact(dim, a, b, rng.randrange(2)))
        if off_query:
            repeat(rng.choice(_DIMS), b, names[2], True)
        elif triangle:
            add(other, b, names[2])

    for i in range(3 if triangle else 2, len(names), 2):
        add(rng.choice(_DIMS), names[i], names[i + 1])
    rng.shuffle(facts)
    facts = tuple(facts)
    # Supported query edge is canonically dim(a,b), regardless of rendering.
    if bool(phase & 4) ^ bool(second) ^ (q != dim):
        x, y = y, x
    query = data._event(q, x, recipient=y)
    return dict(facts=facts, query=query, answer=data.resolve(facts, query),
                group=b2._group(names), kind=kind)


def practice(step: int, excluded: set[str]) -> list[dict]:
    """Return one zero-based fixed batch; repeat by indexing modulo 5000."""
    if not 0 <= step < 5000:
        raise ValueError('practice step must be in 0..4999')
    rng = Random(f'{_SEED}:practice:{step}')
    # Cross dimension, query inversion and answer side in every eight steps.
    # Shuffle independently of mixed layout, fact order and repeat orientation.
    block = Random(f'{_SEED}:block:{step // 8}')
    rows = []
    for pair in _SLOTS:
        phase = block.sample(range(8), 8)[step % 8]
        orientation = block.sample(range(8), 8)[step % 8] % 2
        for second, kind in enumerate(pair):
            rows.append(_row(rng, kind, second, step, excluded, phase, orientation ^ second))
    rng.shuffle(rows)
    return rows
