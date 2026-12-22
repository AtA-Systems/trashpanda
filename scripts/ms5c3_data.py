"""Fresh MS5C.3 reader panels, with the MS5C.2 design and A probe held out."""
from random import Random

from . import ms5b2_data as b2, ms5c_worlds as c, ms5c1_plan as plan, ms5c2_data as previous


SEEDS = (19018, 19019)
PRIMARY = previous.PRIMARY
REGRESSION = previous.REGRESSION
CONTROLS = previous.CONTROLS


def history():
    """Include both MS5C.2 splits on top of practice and downstream reservations."""
    used, seen = previous._history()
    for panel in previous.panels():
        for rows in panel.values():
            for row in rows:
                used.add(row['group'])
                seen.update(b2._prompts(row))
    return used, seen


def panels(extra):
    """Return validation and confirmation, excluding full A-probe comparison groups."""
    used, seen = history()
    used.update(extra)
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
                    continue  # _retention already registered these prompts.
                ids = b2._prompts(row)
                if not seen.isdisjoint(ids):
                    raise ValueError(f'{key}: repeated comparison prompt')
                seen.update(ids)
                if key in PRIMARY and row['transitive'] != c.base.infer(facts, query):
                    raise ValueError(f'{key}: incorrect transitive target')
    return splits
