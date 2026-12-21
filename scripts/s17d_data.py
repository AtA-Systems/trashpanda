"""17D semantic examples for the shared 17VC inventory, before rendering."""
from functools import lru_cache
from itertools import permutations
from random import Random

if __package__:
    from .s17vc_text import OBJECTS
else:
    from s17vc_text import OBJECTS

SEED = 170442
STEPS = 3000
LANGS = ('en', 'es')


def answer(example) -> int:
    facts, query, _ = example
    rooms = {r for o, c, r in facts if (o, c) == query}
    if not rooms:
        return 8
    return rooms.pop() if len(rooms) == 1 else 9


def _keys(group):
    # Ignore language, wording, query and order, but retain multiplicity.
    return {tuple(sorted(facts)) for facts, _, _ in group}


def _group(rng, first, switch_color, order, rooms, frame, reserved):
    o, c = first
    r, s, t, new_r, new_s = rooms
    p, q, u = order
    while True:
        # All three other corners (including the absent one) must be familiar.
        x = rng.randrange(len(OBJECTS))
        if x == o or x % 8 == c:
            continue
        y = rng.choice([k for k in range(8) if k not in (c, o % 8, x % 8)])
        second, third = (x, c), (o, y)
        if switch_color:
            second, third = third, second
        rows = [None] * 3
        rows[p], rows[q], rows[u] = (*first, r), (*second, s), (*third, t)
        facts = tuple(rows)

        def edit(i, row):
            return facts[:i] + (row,) + facts[i + 1:]

        # Replace either arm, preserving the room for disagreement or
        # copying the full target fact for corroboration.
        i = rng.choice((q, u))
        conflict = edit(i, (*first, facts[i][2]))
        group = (
            (facts, first, frame),
            (facts, second, frame),
            (edit(p, (*first, new_r)), first, frame),
            (edit(q, (*second, new_s)), first, frame),
            (facts, (x, y), frame),
            (conflict, first, frame),
            (edit(i, facts[p]), first, frame),
            (conflict, facts[u if i == q else q][:2], frame),
        )
        if reserved.isdisjoint(_keys(group)):
            return group


def _anchors(rng, held):
    deck = [(o, c) for o in range(len(OBJECTS)) for c in range(8)
            if (o % 8 == c) == held]
    rng.shuffle(deck)
    return deck


def _panels():
    reserved = set()
    result = {}
    for split, size, wording in (('val', 32, 2), ('test', 128, 3)):
        groups = {}
        for condition in ('common', 'recombined'):
            rng = Random(f'{SEED}:{split}:{condition}')
            deck = _anchors(rng, condition == 'recombined')
            worlds = []
            for start in range(0, size, 8):
                rooms = rng.sample(range(8), 8)
                frames = [0, 1] * 4
                rng.shuffle(frames)
                for j in range(8):
                    group = _group(rng, deck[start + j], j % 2, rng.sample(range(3), 3),
                                   (rooms + rooms)[j:j + 5], frames[j], reserved)
                    reserved.update(_keys(group))
                    worlds.append(group)
            groups[condition] = worlds
        groups['wording'] = [tuple((f, q, wording) for f, q, _ in group)
                             for group in groups['common']]
        result[split] = groups
    return result, reserved


def panels():
    return _panels()[0]


@lru_cache(maxsize=1)
def _reserved():
    return frozenset(_panels()[1])


@lru_cache(maxsize=2)
def _train_deck(cycle):
    return _anchors(Random(f'{SEED}:train:{cycle}'), False)


def batch(step: int) -> list:
    """Six shuffled worlds; 20 supported, six missing and six conflicting."""
    if not 0 <= step < STEPS:
        raise ValueError(step)
    rng = Random(f'{SEED}:batch:{step}')
    orders = list(permutations(range(3)))
    rng.shuffle(orders)
    switches = rng.sample(range(6), 3)
    duplicate_missing = rng.sample(range(6), 3)
    corroborate = rng.sample(range(6), 3)
    extra = rng.sample((2, 3), 2)
    examples = []
    for i, order in enumerate(orders):
        cycle, slot = divmod(6 * step + i, len(OBJECTS) * 7)
        first = _train_deck(cycle)[slot]
        frame = i % 2
        group = _group(rng, first, i in switches, order,
                       rng.sample(range(8), 5), frame, _reserved())
        missing = group[4]
        if i in duplicate_missing:
            missing = (group[5][0], missing[1], frame)
        examples.extend((group[0], group[6 if i in corroborate else 1], missing,
                         group[5], group[7]))
        if i < 2:
            examples.append(group[extra[i]])
    rng.shuffle(examples)
    return examples
