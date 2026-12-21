"""17B2: matched short-only and extended-length spelling schedules."""
from functools import cache
from random import Random

if __package__:
    from . import s17b_data as wire
else:
    import s17b_data as wire

LANGS = wire.LANGS
KNOWN = wire.KNOWN
ARMS = ('short', 'wide')
STEPS = 2000
SEED = 170252
_SHORT = range(4, 13)
_LONG = range(13, 17)


@cache
def _fixtures():
    rng = Random(SEED)
    forbidden = set()
    for names in wire.splits().values():
        for name in names:
            forbidden.update(wire._family(name))

    def draw(count, lengths, offset=0):
        names = []
        for i in range(count):
            length = lengths[(offset + i) % len(lengths)]
            while True:
                name, = wire._candidate(rng, length, None)
                family = wire._family(name)
                if family.isdisjoint(forbidden):
                    forbidden.update(family)
                    names.append(name)
                    break
        rng.shuffle(names)
        return tuple(names)

    base = draw(3072, _SHORT)

    def interleave(extra):
        return tuple(name for i, new in enumerate(extra)
                     for name in (*base[3*i:3*i+3], new))

    return {
        # Continue the length cycle so the combined short manifest stays balanced.
        'short': interleave(draw(1024, _SHORT, offset=len(base))),
        'wide': interleave(draw(1024, _LONG)),
        'val': draw(192, _SHORT),
        'val_long': draw(192, _LONG),
        'test': draw(384, _SHORT),
        'long': draw(384, _LONG),
    }


def splits():
    return _fixtures().copy()


def batch(step: int, arm: str):
    if type(step) is not int or not 0 <= step < STEPS:
        raise ValueError('Expected a zero-based training step')
    if arm not in ARMS:
        raise ValueError('Expected a training arm')
    train = _fixtures()[arm]
    # Arm-independent sampling and shuffle preserve every shared target position.
    rng = Random(SEED + step)
    rows = [('literal', train[(24 * step + i) % len(train)]) for i in range(24)]
    rows.extend(rng.sample(KNOWN[:12], 6))
    rows.extend(KNOWN[12:])
    rng.shuffle(rows)
    return rows
