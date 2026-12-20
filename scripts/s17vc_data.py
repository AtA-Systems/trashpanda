"""Language-independent 17V/C worlds. Steps are zero-based; queries stay adjacent."""
from functools import lru_cache
from itertools import permutations, product
from random import Random

from trashpanda.cognition.tasks import execute

SEED = 170342
STEPS = 5000
LANGS = ('en', 'es')
ARMS = ('base', 'expanded')


def task(example):
    facts, query, _ = example
    target, = (i for i, fact in enumerate(facts) if fact[:2] == query)
    return dict(family='variables', target=f'e{target}',
                instructions=[['set', f'e{i}', f'v{room}']
                              for i, (_, _, room) in enumerate(facts)])


@lru_cache(maxsize=8)
def _anchors(held, cycle):
    deck = [(o, c) for o in range(64) for c in range(8) if (o % 8 == c) == held]
    Random(f'{SEED}:anchors:{held}:{cycle}').shuffle(deck)
    return deck


@lru_cache(maxsize=512)
def _contrasts(o, c):
    # Only the intersection may be held out. +64 preserves the withheld color.
    others = [x for x in range(64) if x != o and x % 8 != c]
    colors = [y for y in range(8) if y not in (c, o % 8)]
    deck = list(product(others, colors))
    Random(f'{SEED}:contrasts:{o}:{c}').shuffle(deck)
    return deck


def _shape(stream, index):
    # An unordered L identifies its intersection and both contrasts uniquely.
    # Reserve familiar cycle zero for panels; training needs only 179 of the
    # remaining 329 cycles. Even room edits cannot cross this partition.
    held = stream == 'recombined'
    cycle, slot = divmod(index, 64 if held else 448)
    if stream == 'train':
        cycle += 1
    o, c = _anchors(held, cycle)[slot]
    x, y = _contrasts(o, c)[cycle]
    return o, c, x, y


def _positions(stream, block):
    # Each contrast type gets all six ordered target-position pairs plus two
    # extras. Rotate which position is short over three consecutive blocks.
    cycle, offset = divmod(block, 3)
    rng = Random(f'{SEED}:positions:{stream}:{cycle}')
    labels = rng.sample(range(3), 3)
    orders = []
    for kind in range(2):
        pairs = list(permutations(range(3), 2))
        pairs.extend((labels[i], labels[(i + 1) % 3]) for i in range(3)
                     if i != (offset + kind) % 3)
        rng.shuffle(pairs)
        orders.append(pairs)
    return orders


def _block(stream, block, expanded=False):
    rng = Random(f'{SEED}:{stream}:{block}')
    # Start a fresh position cycle at the test boundary.
    if stream != 'train' and block >= 2:
        positions = _positions(f'{stream}:test', block - 2)
    else:
        positions = _positions(stream, block)
    # Each role is lifted in exactly half the worlds, independently of the
    # other role. The repeated noun is always lifted at both occurrences.
    masks = list(product((0, 64), repeat=2)) * 4
    rng.shuffle(masks)
    frames = [0, 1] * 8
    rng.shuffle(frames)
    for kind in range(2):
        rooms = rng.sample(range(8), 8)
        shifts = [0, *rng.sample(range(1, 8), 4)]
        for j, (p, q) in enumerate(positions[kind]):
            i = 2 * j + kind
            o, c, x, y = _shape(stream, block * 16 + i)
            if expanded:
                a, b = masks[i] if stream == 'train' else (64, 64)
                o, x = o + a, x + b
            first = (o, c)
            second, other = ((x, c), (o, y)) if kind == 0 else ((o, y), (x, c))
            r, s, t, new_r, new_s = (rooms[(j + d) % 8] for d in shifts)
            rows = [None] * 3
            rows[p], rows[q], rows[3 - p - q] = (*first, r), (*second, s), (*other, t)
            facts = tuple(rows)
            frame = frames[i]
            pair = ((facts, first, frame), (facts, second, frame))
            if stream == 'train':
                yield i, pair
                continue
            edits = []
            for pos, room in ((p, new_r), (q, new_s)):
                changed = rows.copy()
                changed[pos] = (*rows[pos][:2], room)
                edits.append((tuple(changed), first, frame))
            world = (*pair, *edits)
            if [execute(task(e))[0] for e in world] != [f'v{k}' for k in (r, s, new_r, r)]:
                raise ValueError('Incorrect intervention')
            yield i, world


def batch(step: int, arm: str) -> list:
    if not 0 <= step < STEPS or arm not in ARMS:
        raise ValueError((step, arm))
    return [e for _, pair in sorted(_block('train', step, arm == 'expanded')) for e in pair]


def panels():
    result = {}
    for split, blocks, frame in (('val', range(2), 2), ('test', range(2, 10), 3)):
        groups = {}
        for condition in ('common', 'expanded', 'recombined'):
            stream = 'common' if condition == 'expanded' else condition
            groups[condition] = [world for b in blocks for _, world in
                                 sorted(_block(stream, b, condition == 'expanded'))]
        groups['wording'] = [tuple((facts, query, frame) for facts, query, _ in world)
                             for world in groups['common']]
        result[split] = groups
    return result
