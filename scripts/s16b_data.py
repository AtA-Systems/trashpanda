"""16B paired worlds and construction assignments, independent of language and fit."""
import random

from s16_data import GROUPS, draw, facts, panels as panels_16a

SEED = 160142
TRAIN = ('C', 'N0', 'N1', 'N2')
HELD_OUT = {'val': ('VQ', 'VF'), 'test': ('PQ', 'PF')}


def _fresh(rng, group, seen, blocked=()):
    while True:
        # Use the same label support on every split, not 16A's test-only rule.
        pair = draw(rng, group)
        key = facts(pair)
        if key not in seen and key not in blocked:
            seen.add(key)
            return pair


def panels():
    # Regenerate only from the synthetic 16A protocol; retain just its canonical keys.
    blocked = panels_16a()[2]
    rng = random.Random(SEED)

    def panel(count):
        return {g: [_fresh(rng, g, blocked) for _ in range(count)] for g in GROUPS}

    validation = panel(32)
    test = panel(128)
    return validation, test, blocked


def batch(step, blocked):
    """Random-access, zero-based training update, group then construction then query."""
    if step < 0:
        raise ValueError('step must be nonnegative')
    rng = random.Random((SEED + 1) * 2**32 + step)
    seen = set()
    rows = []
    for group in GROUPS:
        for family in TRAIN:
            pair = _fresh(rng, group, seen, blocked)
            rows.extend((task, family) for task in pair)
    return rows


def panel_rows(groups, split, condition):
    """Assign one family per world; both P rewrites use N0 as their paired control."""
    if split not in HELD_OUT:
        raise ValueError(f'unknown split: {split}')
    choices = {'C': ('C',), 'N': TRAIN[1:], 'P': HELD_OUT[split], 'control': ('N0',)}
    if condition not in choices:
        raise ValueError(f'unknown condition: {condition}')
    families = choices[condition]
    rows = []
    for group, pairs in groups.items():
        # Independent of answers, other groups, and the other condition's assignment.
        rng = random.Random(f'{SEED}:{split}:{condition}:{group}')
        assignments = [families[i % len(families)] for i in range(len(pairs))]
        rng.shuffle(assignments)
        for pair, family in zip(pairs, assignments):
            rows.extend((task, family) for task in pair)
    return rows
