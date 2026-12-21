"""Development pair scores and paired, family-stratified world intervals."""

from collections import defaultdict

import numpy as np


RESTRICTED = ('bag', 'position', 'question')


def summarize(rows):
    """Summarize a complete balanced bank, keeping starts and routes paired."""
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for row in rows:
        route = row['src'] + '-' + row['dst']
        cell = groups[row['arm'], route, row['kind']]
        totals = cell[row['seed'], row['family'], row['world']]
        a, b = map(int, row['correct'])
        totals[0] += a * b
        totals[1] += a + b
        totals[2] += 1

    result = {}
    draws = defaultdict(dict)
    weights = None
    for (arm, route, kind), cell in sorted(groups.items()):
        seeds = sorted({s for s, _, _ in cell})
        families = sorted({f for _, f, _ in cell})
        # Sorted cells align worlds across all starts, routes and predictors.
        totals = np.array([cell[key] for key in sorted(cell)], dtype=float)
        pairs, members, counts = totals.T
        shape = (len(seeds), len(families), -1)
        world_scores = (pairs / counts).reshape(shape)
        scores = world_scores.mean(axis=2)
        result.setdefault(arm, {}).setdefault(route, {})[kind] = {
            'pair': float(scores.mean()),
            'member': float((members / (2 * counts)).mean()),
            'families': dict(zip(families, scores.mean(axis=0).tolist())),
            'starts': dict(zip(map(str, seeds), scores.mean(axis=1).tolist())),
        }
        if kind == 'bag':
            worlds = world_scores.mean(axis=0)
            if weights is None:
                rng = np.random.default_rng(18042)
                n = worlds.shape[1]
                weights = rng.multinomial(n, np.full(n, 1 / n), (2000, len(families)))
            draws[route][arm] = np.einsum('bfw,fw->b', weights, worlds) / worlds.size

    for route, predictions in draws.items():
        best = np.maximum.reduce([predictions[name] for name in RESTRICTED])
        for arm, samples in predictions.items():
            bag = result[arm][route]['bag']
            bag['interval'] = np.quantile(samples, [.025, .975]).tolist()
            bag['advantage_interval'] = np.quantile(samples - best, [.025, .975]).tolist()
    return result
