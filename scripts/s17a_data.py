"""Exploratory synthetic 17A corpus. No independent writer panels."""
import random
import sys
from pathlib import Path

from scripts import s16_data, s17a_text
from trashpanda.cognition import tasks

LANGS = ('en', 'es')
ARMS = ('limited', 'diverse')
STEPS = 5000
SEED = 170142


def _prior():
    # Legacy 16B-D scripts use sibling imports even when called as a package.
    directory = str(Path(__file__).resolve().parent)
    sys.path.insert(0, directory)
    try:
        import s16c_text
        import s16d
        blocked = set(s16c_text.panels()[2])
        blocked.update(s16_data.facts(p) for pairs in s16d.panel().values() for p in pairs)
        return blocked
    finally:
        sys.path.remove(directory)


def _terminal(task):
    if task['family'] == 'variables':
        return next(i for i, (_, key, _) in enumerate(task['instructions']) if key == task['target'])
    _, trace = tasks.execute(task)
    node = ([task['start']] + trace)[-2]
    return next(i for i, (src, label, _) in enumerate(task['edges'])
                if (src, label) == (node, task['labels'][-1]))


def _positions(split, group, number):
    # Both terminal facts visit each position once per shuffled cycle.
    size = {'one': 2, 'variables': 3}.get(group, 6)
    cycle, i = divmod(number, size)
    rng = random.Random(f'{SEED}:{split}:{group}:order:{cycle}')
    order = rng.sample(range(size), size)
    return order[i], order[(i + rng.randrange(1, size)) % size]


def _pair(rng, group, answers, positions):
    """Relabel a fresh 16B world bijectively, then permute its shared facts."""
    pair = s16_data.draw(rng, group)
    symbols = tasks.VALUES if group == 'variables' else tasks.ENTITIES
    old = [tasks.execute(t)[0] for t in pair]
    remaining = [s for s in symbols if s not in answers]
    rng.shuffle(remaining)
    rename = dict(zip(old + [s for s in symbols if s not in old], [*answers, *remaining], strict=True))
    field = 'instructions' if group == 'variables' else 'edges'
    rows = pair[0][field]
    first, second = map(_terminal, pair)
    fixed = dict(zip(positions, (first, second), strict=True))
    others = iter(i for i in range(len(rows)) if i not in (first, second))
    ordered = [rows[fixed[i] if i in fixed else next(others)] for i in range(len(rows))]
    renamed = [[rename.get(x, x) for x in row] for row in ordered]
    for task in pair:
        if field == 'edges':
            task['start'] = rename[task['start']]
        task[field] = [row.copy() for row in renamed]
    return pair


def _edit(rng, task, position):
    field, symbols = (('edges', tasks.ENTITIES) if task['family'] == 'graph'
                      else ('instructions', tasks.VALUES))
    rows = [row.copy() for row in task[field]]
    rows[position][-1] = rng.choice([s for s in symbols if s != rows[position][-1]])
    return {**task, field: rows}


def _worlds(split, group, step, seen, blocked=()):
    rng = random.Random(f'{SEED}:{split}:{group}:{step}')
    symbols = tasks.VALUES if group == 'variables' else tasks.ENTITIES
    answers = rng.sample(symbols, 8)
    for i in range(4):
        positions = _positions(split, group, step * 4 + i)
        targets = answers[2*i:2*i+2]
        for _ in range(1000):
            a, b = _pair(rng, group, targets, positions)
            if [tasks.execute(t)[0] for t in (a, b)] != targets:
                raise ValueError('Incorrect paired targets')
            world = (a, b)
            keys = {s16_data.facts(world)}
            if split != 'train':
                # The second query's terminal fact is off the first query's path.
                relevant, irrelevant = (_edit(rng, a, p) for p in positions)
                if tasks.execute(relevant)[0] == targets[0] or tasks.execute(irrelevant)[0] != targets[0]:
                    raise ValueError('Incorrect intervention')
                world += (relevant, irrelevant)
                keys.update(s16_data.facts([t]) for t in world[2:])
            if keys.isdisjoint(blocked) and keys.isdisjoint(seen):
                seen.update(keys)
                yield world
                break
        else:
            raise ValueError(f'No fresh {group} world for {split}')


def panels():
    blocked = _prior()

    def panel(split, count):
        return {g: [world for step in range(count // 4) for world in _worlds(split, g, step, blocked)]
                for g in s16_data.GROUPS}

    return panel('val', 32), panel('test', 128), blocked


def render_panel(groups, split, condition, lang):
    if split not in ('val', 'test') or condition not in ('familiar', 'question', 'full'):
        raise ValueError((split, condition))
    texts = []
    for group, worlds in groups.items():
        count = 2 if split == 'val' else 4
        indices = [i % count for i in range(len(worlds))]
        random.Random(f'{SEED}:{split}:{group}:forms').shuffle(indices)
        for world, index in zip(worlds, indices, strict=True):
            # N0 is the matched familiar control for the N0-facts question rewrite.
            bank, form = ('train', 0) if condition == 'familiar' else (split, index)
            texts.extend(s17a_text.render(t, lang, bank, form, question_only=condition == 'question')
                         for t in world)
    return texts


def batch(step, blocked):
    """Zero-based random access. Exclude all reservations and repeats within a step."""
    if not 0 <= step < STEPS:
        raise ValueError(step)
    seen = set()
    rows = []
    for group in s16_data.GROUPS:
        # Twelve worlds per cycle, independently shuffled for each arm.
        cycle, offset = divmod(step, 3)
        rng = random.Random(f'{SEED}:{group}:forms:{cycle}')
        limited = [n for _ in range(4) for n in rng.sample(range(3), 3)]
        diverse = rng.sample(range(12), 12)
        for i, pair in enumerate(_worlds('train', group, step, seen, blocked)):
            j = 4 * offset + i
            destinations = rng.sample(LANGS, 2)
            rows.extend((task, limited[j], diverse[j], dst)
                        for task, dst in zip(pair, destinations, strict=True))
    return rows


def render_train(rows, arm, lang):
    if arm not in ARMS:
        raise ValueError(arm)
    return [s17a_text.render(t, lang, 'train', limited if arm == 'limited' else diverse)
            for t, limited, diverse, _ in rows]
