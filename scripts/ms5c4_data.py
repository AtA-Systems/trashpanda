"""MS5C.4: one fresh reader panel plus the last 22 single-assertion twins."""
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

from . import ms5b2_data as b2, ms5c_worlds as c, ms5c1_plan as plan, ms5c3_data as previous


SEED = 19020
PRIMARY = c.PRIMARY
REGRESSION = c.REGRESSION
CONTROLS = plan.CONTROLS


def _history():
    used, seen = previous.history()
    probe = Path(__file__).resolve().parents[1] / 'reports/cognition/ms5c3-probe.json'
    extra = set(json.loads(probe.read_bytes())['groups'])
    if len(extra) != 512:
        raise ValueError('missing C.3 probe groups')
    used.update(extra)
    for split in previous.panels(extra):
        for rows in split.values():
            for row in rows:
                used.add(row['group'])
                seen.update(b2._prompts(row))
    return used, seen


def _singles(rng, used):
    pairs = [sorted(p) for p in combinations(plan.NAMES, 2) if b2._group(p) not in used]
    if len(pairs) != 22:
        raise ValueError('expected exactly 22 fresh single groups')
    # Full factorial plus three complementary pairs. With 11 reversals and
    # 11 second-side winners, their XOR (query swap) must have even weight.
    settings = list(product((False, True), repeat=4))
    for bits in settings[1:4]:
        settings.extend((bits, tuple(not bit for bit in bits)))
    rng.shuffle(settings)
    for pair, (dim, inverse, reverse, second) in zip(pairs, settings, strict=True):
        names = dict(zip('AC', pair))  # canonical order in the group identifier
        used.add(b2._group(pair))
        for edge in ('AC', 'CA'):
            yield c.base._row('singles', names, [edge], [0], b2._DIMS[dim],
                              reverse ^ second, inverse, reverse)


def panel():
    used, seen = _history()
    forbidden = used.copy()
    rng = Random(SEED)
    draws = c._Draws(rng, used)
    blocks = {}
    for key in c.b2b.PRIMARY:
        pair = ('AC BD', 'CA BD') if key == 'direct' else c.previous._PAIRS[key]
        blocks[key] = list(c.previous._comparisons(draws, used, key, pair))
    blocks['conflict'] = list(c.conflict(rng, used))
    for key, rows in c._retention(seen).items():
        blocks[key] = rows[:128]
    for key in CONTROLS:
        blocks[key] = list(plan.controls(key, rng, used))
    blocks['singles'] = list(_singles(rng, used))

    for key, rows in blocks.items():
        if len(rows) != (44 if key == 'singles' else 128):
            raise ValueError(f'{key}: wrong row count')
        for i, row in enumerate(rows):
            facts, query = row['facts'], row['query']
            if row['answer'] != b2.data.resolve(facts, query):
                raise ValueError(f'{key}: incorrect direct target')
            if key in REGRESSION:
                continue  # _retention already registered these prompts.
            group = row['group']
            if i % 2 == 0:
                if group in forbidden or group != rows[i+1]['group']:
                    raise ValueError(f'{key}: reused or mismatched twin group')
                forbidden.add(group)
            ids = b2._prompts(row)
            if not seen.isdisjoint(ids):
                raise ValueError(f'{key}: repeated comparison prompt')
            seen.update(ids)
            if key in (*PRIMARY, 'singles') and row['transitive'] != c.base.infer(facts, query):
                raise ValueError(f'{key}: incorrect transitive target')
    return blocks
