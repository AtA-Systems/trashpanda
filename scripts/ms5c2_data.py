"""MS5C.2 clean-field diagnostic panels. No model or checkpoint access."""
from random import Random

from . import ms5b2_data as b2, ms5c_worlds as c, ms5c1_plan as plan
from .ms5c1_practice import practice
from .ms5c1_probe import disposable


SEEDS = (19015, 19016)
PRIMARY = c.PRIMARY
REGRESSION = c.REGRESSION
CONTROLS = plan.CONTROLS


def _history():
    reader, _, excluded = plan.reserve()  # Includes both downstream swap reservations.
    used, seen = c._history()
    used.update(excluded)
    used.update(row['group'] for step in range(5000) for row in practice(step, excluded))
    for panel in (*reader, disposable()):
        for rows in panel.values():
            for row in rows:
                used.add(row['group'])
                seen.update(b2._prompts(row))
    return used, seen


def panels():
    """Return validation and confirmation in MS5C.1 reader order, with fresh twins."""
    used, seen = _history()
    retention = c._retention(seen)
    splits = ({}, {})
    for index, (panel, seed) in enumerate(zip(splits, SEEDS)):
        rng = Random(seed)
        draws = c._Draws(rng, used)
        for key in c.b2b.PRIMARY:
            pair = ('AC BD', 'CA BD') if key == 'direct' else c.previous._PAIRS[key]
            panel[key] = list(c.previous._comparisons(draws, used, key, pair))
        panel['conflict'] = list(c.conflict(rng, used))
        for key, rows in retention.items():
            panel[key] = rows[128 * index:128 * (index + 1)]
        for key in CONTROLS:
            panel[key] = list(plan.controls(key, rng, used))
        for key, rows in panel.items():
            for row in rows:
                facts, query = row['facts'], row['query']
                if row['answer'] != b2.data.resolve(facts, query):
                    raise ValueError(f'{key}: incorrect direct target')
                if key in REGRESSION:
                    continue  # _retention already checked and registered these prompts.
                ids = b2._prompts(row)
                if not seen.isdisjoint(ids):
                    raise ValueError(f'{key}: repeated comparison prompt')
                seen.update(ids)
                if key in PRIMARY and row['transitive'] != c.base.infer(facts, query):
                    raise ValueError(f'{key}: incorrect transitive target')
    return splits
