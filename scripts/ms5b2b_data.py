"""MS5B.2B bilingual validation and confirmation panels, in that order.

Comparison worlds hold out exact people sets. Regression is retention only:
fresh scored prompts, not held-out training groups or training prompts.
"""
from math import comb
from random import Random

from . import ms5_worlds as base, ms5b_worlds as previous
from . import ms5b2_data as b2, ms5b2a_worlds as b2a
from .run_ms5b1 import PRIMARY, REGRESSION
from .s18b_ground import grounded


def _history():
    old = b2.panels()
    excluded = b2.exclusions(old)
    used = set(excluded)
    seen = set(b2._history()[1])
    for rows in old.values():
        for row in rows:
            seen.update(b2._prompts(row))
    # Replay C against the fixed training exclusions, never the growing set.
    for step in range(5000):
        for _, row in b2.train_pairs(step, excluded):
            used.add(row['group'])
    # B2A had no questions. Its two five-person templates share one group.
    for names in b2a._assignments():
        used.add(b2._group(names[k] for k in 'ABC'))
        used.add(b2._group(names.values()))
    return used, seen


def _check_capacity(used):
    # Both splits together: direct, edge+mixed, independent, reconnect+wording.
    for size, required in ((2, 128), (3, 256), (4, 128), (5, 256)):
        available = comb(len(previous.NAMES), size) - sum(
            g.startswith('people:') and g.count('|') == size - 1 for g in used)
        if available < required:
            raise ValueError(f'only {available} fresh {size}-person groups; need {required}')


def _wording(rng, used):
    edges = b2a._FAMILIES['rewire3']
    for _ in range(64):
        for _ in range(512):
            people = rng.sample(previous.NAMES, 5)
            group = b2._group(people)
            if group not in used:
                used.add(group)
                break
        else:
            raise RuntimeError('could not draw fresh wording assignment')
        names = dict(zip('ABCDE', people))
        order = rng.sample(range(3), 3)
        for inverse in (True, False):
            yield base._row('wording', names, edges, order, 'older', False, inverse, False)


def _retention(seen):
    blocks = {k: [] for k in REGRESSION}
    for step in range(390070, 395070):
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
    raise RuntimeError('insufficient fresh retention prompts')


def panels():
    used, seen = _history()
    _check_capacity(used)
    rng = Random(19007)
    splits = ({}, {})
    for panel in splits:
        for key in PRIMARY:
            panel[key] = list(previous._comparisons(rng, used, key, previous._PAIRS[key]))
        panel['wording'] = list(_wording(rng, used))
        for rows in panel.values():
            for row in rows:
                ids = b2._prompts(row)
                if not seen.isdisjoint(ids):
                    raise ValueError('repeated comparison prompt')
                seen.update(ids)
    for key, rows in _retention(seen).items():
        splits[0][key], splits[1][key] = rows[:128], rows[128:]
    return splits
