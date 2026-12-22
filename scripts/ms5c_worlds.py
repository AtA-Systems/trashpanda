"""MS5C bilingual validation and confirmation. Only comparison groups are held out.

Regression probes retain familiar tasks; prompts are fresh against scored
history, not necessarily against training. No training rows are returned.
"""
from itertools import combinations, product
from random import Random

from . import ms5_worlds as base, ms5b_worlds as previous
from . import ms5b2_data as b2, ms5b2b_data as b2b
from .s18b_ground import grounded


PRIMARY = (*b2b.PRIMARY, 'conflict')
REGRESSION = b2b.REGRESSION
_FLAGS = (False, True)


def _history():
    used, seen = b2b._history()
    for panel in b2b.panels():
        for rows in panel.values():
            for row in rows:
                used.add(row['group'])
                seen.update(b2._prompts(row))
    return used, seen


class _Draws:
    """Bound the rejection loop in previous._comparisons; caller reserves groups."""
    def __init__(self, rng, used):
        self.rng = rng
        self.used = used
        self.shuffle = rng.shuffle

    def sample(self, population, size):
        for _ in range(512):
            people = self.rng.sample(population, size)
            if b2._group(people) not in self.used:
                return people
        raise RuntimeError(f'could not draw fresh {size}-person group')


def _direct(draws, used, singles):
    # Two repetitions per condition, with BD before/after AC when present.
    conditions = list(product(b2._DIMS, _FLAGS, _FLAGS, _FLAGS, _FLAGS, _FLAGS))
    draws.shuffle(conditions)
    for q, swap, inverse, reverse, extra, last in conditions:
        if extra:
            names = dict(zip('ABCD', draws.sample(previous.NAMES, 4)))
            pair = ('AC BD', 'CA BD')
        else:
            names = dict(zip('AC', draws.rng.sample(singles.pop(), 2)))
            pair = previous._PAIRS['direct']
        used.add(b2._group(names.values()))
        order = ([1, 0] if last else [0, 1]) if extra else [0]
        for edges in pair:
            yield base._row('direct', names, edges.split(), order, q, swap, inverse, reverse)


class _Order:
    """Supply the same counterbalanced shuffle to both b2._render calls."""
    def __init__(self, order):
        self.order = order

    def shuffle(self, lines):
        lines[:] = [lines[i] for i in self.order]


def conflict(rng, used):
    """Yield 64 conflict/consistent twins, reserving one four-person set each.

    A older C + A younger C vs A older C + C younger A. Only the
    inverse sentence's arguments change; even the word bags match.
    """
    draws = _Draws(rng, used)
    orders = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    conditions = list(product(b2._DIMS, _FLAGS, _FLAGS, _FLAGS, range(4)))
    rng.shuffle(conditions)
    for q, swap, inverse, reverse, position in conditions:
        a, b, c, d = draws.sample(previous.NAMES, 4)
        used.add(b2._group((a, b, c, d)))
        x, y = (c, a) if swap else (a, c)
        query = b2.data._event(q, x, recipient=y)
        if reverse:
            a, c = c, a
        pred = base._INVERSE[q] if inverse else q
        if inverse:
            a, c = c, a
        anchor = b2.data._event(pred, a, recipient=c, polarity='+')
        distractor = b2.data._event(pred, b, recipient=d, polarity='+')
        # Pair each permutation with its reverse. Rotate BD across slots.
        shift = (position // 2 + swap + inverse - reverse + (q == 'older')) % 3
        order = orders[shift]
        if position % 2:
            order = order[::-1]
        for left, right in ((a, c), (c, a)):
            other = b2.data._event(base._INVERSE[pred], left, recipient=right, polarity='+')
            row = b2._render(_Order(order), (anchor, other, distractor), query)
            row.update(family='conflict', transitive=base.infer(row['facts'], query))
            yield row


def _retention(seen):
    blocks = {k: [] for k in REGRESSION}
    for step in range(490090, 495090):
        for row in grounded(step):
            key = 'day' if row['family'] == 'context' else row['family']
            if key not in blocks or len(blocks[key]) == 256:
                continue
            ids = b2._prompts(row)
            if seen.isdisjoint(ids):
                seen.update(ids)
                blocks[key].append(row)
        if all(len(rows) == 256 for rows in blocks.values()):
            return blocks
    raise RuntimeError('insufficient fresh regression prompts')


def panels():
    used, seen = _history()
    rng = Random(19009)
    draws = _Draws(rng, used)
    available = [p for p in combinations(previous.NAMES, 2) if b2._group(p) not in used]
    if len(available) < 64:
        raise ValueError('need 64 fresh 2-person groups')
    singles = rng.sample(available, 64)
    splits = ({}, {})
    for panel in splits:
        panel['direct'] = list(_direct(draws, used, singles))
        for key in b2b.PRIMARY[1:]:
            panel[key] = list(previous._comparisons(draws, used, key, previous._PAIRS[key]))
        panel['conflict'] = list(conflict(rng, used))
        for rows in panel.values():
            for row in rows:
                ids = b2._prompts(row)
                if not seen.isdisjoint(ids):
                    raise ValueError('repeated comparison prompt')
                seen.update(ids)
    for key, rows in _retention(seen).items():
        splits[0][key], splits[1][key] = rows[:128], rows[128:]
    return splits
