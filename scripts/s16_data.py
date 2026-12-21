"""16A: independent synthetic pairs, same MS2 operations and Template 0.

Use a different fact support from the 13D/14 panels, not their exports.
A graph has one terminal edge back to its root; lookups repeat one value.
"""
import random
from hashlib import sha256

import torch
from trashpanda.cognition import tasks

GROUPS = ('one', 'early', 'late', 'variables')
SEED = 160042


def draw(rng, group, test=False):
    if group == 'variables':
        keys = rng.sample(tasks.ENTITIES, 3)
        a, b = rng.sample(tasks.VALUES, 2)
        rows = [['set', k, v] for k, v in zip(keys, (a, b, rng.choice((a, b))))]
        rng.shuffle(rows)
        pair = [dict(family='variables', instructions=rows, target=k) for k in keys[:2]]
    else:
        root, left, right, a, b, c = rng.sample(tasks.ENTITIES, 6)
        if group == 'one':
            x, y = rng.sample(tasks.LABELS, 2)
            edges = [[root, x, root], [root, y, left]]
            paths = [[x], [y]]
        else:
            while True:
                labels = rng.sample(range(8), 4)
                if (sum(labels) % 4 == 0) == test:
                    break
            x, y, z, w = (tasks.LABELS[i] for i in labels)
            edges = [[root, x, left], [root, y, right]]
            leaves = rng.sample((a, b, c, root), 4)
            edges += [[n, k, v] for (n, k), v in zip(((left, z), (left, w), (right, z), (right, w)), leaves)]
            common = rng.choice((z, w) if group == 'early' else (x, y))
            paths = [[x, common], [y, common]] if group == 'early' else [[common, z], [common, w]]
        rng.shuffle(edges)
        pair = [dict(family='graph', start=root, edges=edges, labels=p) for p in paths]
    rng.shuffle(pair)
    return pair


def facts(pair):
    t = pair[0]
    return tuple(sorted(map(tuple, t.get('edges') or t['instructions'])))


def panels():
    rng = random.Random(SEED)
    blocked = set()
    def panel(n, test):
        groups = {g: [] for g in GROUPS}
        for g in GROUPS:
            while len(groups[g]) < n:
                pair = draw(rng, g, test)
                key = facts(pair)
                if key not in blocked:
                    blocked.add(key)
                    groups[g].append(pair)
        return groups
    test = panel(128, True)
    validation = panel(32, False)
    return validation, test, blocked


def batch(step, blocked):
    rng = random.Random((SEED + 1) * 2**32 + step)
    seen = set()
    for group in GROUPS:
        for _ in range(2):
            while True:
                pair = draw(rng, group)
                key = facts(pair)
                if key not in seen and key not in blocked:
                    seen.add(key)
                    yield pair
                    break


def encode(pairs, train=False):
    rows = []
    for pair in pairs:
        for task in pair:
            y, states = tasks.execute(task)
            fields = tasks.structured_rows(task, 32)
            if train and len(fields) == 6 and len(rows) in (6, 7, 10, 11):
                fields.insert(5, (0,) * 6)  # 13B2 position coverage; never in evaluation
            fields += [(0,) * 6] * (32 - len(fields))
            rows.append([i for row in fields for i in row] + [tasks.ANSWERS.index(y)] +
                        [tasks.ANSWERS.index(s) for s in states] + [-1] * (8 - len(states)))
    return torch.tensor(rows, dtype=torch.int16)


def stream(start, end, blocked):
    return torch.stack([encode(batch(i, blocked), train=True) for i in range(start, end)])


def digest(data):
    return sha256(data.contiguous().numpy().tobytes()).hexdigest()
