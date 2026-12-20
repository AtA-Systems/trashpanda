"""Offline aggregate readout for exploratory synthetic 17A only."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

STARTS = ('0', '1', '2')
SYSTEMS = ('bridge', 'control')
ARMS = ('limited', 'diverse')
TAGS = ('terminal', 'matched')
CONDITIONS = ('familiar', 'question', 'full')
TASKS = ('one', 'early', 'late', 'variables')
DIRECTIONS = ('en->en', 'en->es', 'es->en', 'es->es')
METRICS = ('joint', 'meaning', 'form', 'relevant', 'irrelevant', 'agreement', 'both_languages')
DIAGNOSTICS = ('anchor', 'structured', 'exact_mask', 'cosine')
GROUPS = {'by_start': STARTS, 'by_task': TASKS, 'by_direction': DIRECTIONS}
WORLDS, REPS, SEED = 128, 2000, 170142


def _keys(obj, expected):
    if not isinstance(obj, dict) or obj.keys() != set(expected):
        raise ValueError(f'Expected keys {expected}')
    return obj


def _routes(routes, diagnostics):
    metrics = METRICS + diagnostics
    _keys(routes, DIRECTIONS)
    for route in routes.values():
        for name, values in _keys(route, metrics).items():
            if not isinstance(values, list) or len(values) != WORLDS:
                raise ValueError(f'Expected {WORLDS} values for {name}')
            if name == 'cosine':
                if not all(type(x) in (int, float) and -1.000001 <= x <= 1.000001 for x in values):
                    raise ValueError('Invalid cosine')
            elif not all(type(x) is bool for x in values):
                raise ValueError(f'Invalid flags for {name}')
        if route['joint'] != [m and f for m, f in zip(route['meaning'], route['form'])]:
            raise ValueError('Inconsistent joint')
    for src in ('en', 'es'):
        en, es = routes[src + '->en'], routes[src + '->es']
        if any(en[k] != es[k] for k in ('agreement', 'both_languages', *diagnostics)):
            raise ValueError('Inconsistent shared source metrics')
        if en['both_languages'] != [a and b for a, b in zip(en['joint'], es['joint'])]:
            raise ValueError('Inconsistent both_languages')
        if any((a and b and not agree) or (agree and a != b)
               for a, b, agree in zip(en['meaning'], es['meaning'], en['agreement'])):
            raise ValueError('Inconsistent agreement')


def _validate(starts):
    for start in _keys(starts, STARTS).values():
        for system, arms in _keys(start, SYSTEMS).items():
            diagnostics = DIAGNOSTICS if system == 'bridge' else ()
            for tags in _keys(arms, ARMS).values():
                for conditions in _keys(tags, TAGS).values():
                    for tasks in _keys(conditions, CONDITIONS).values():
                        for routes in _keys(tasks, TASKS).values():
                            _routes(routes, diagnostics)
                if system == 'bridge' and tags['matched'] != tags['terminal']:
                    raise ValueError('Bridge matched differs from terminal')


def _breakdown(values, summarize):
    result = summarize(values)
    for axis, (key, labels) in enumerate(GROUPS.items()):
        result[key] = {label: summarize(row) for label, row in zip(labels, np.moveaxis(values, axis, 0))}
    return result


def _contrast(diff, weights, paired=True):
    def stats(x):
        result = {'delta': float(x.mean())}
        if paired:
            result.update(gains=int((x > 0).sum()), losses=int((x < 0).sum()))
        return result

    result = _breakdown(diff, stats)
    # Average starts/routes first; identical task/world draws for every contrast.
    worlds = diff.mean(axis=(0, 2))
    draws = np.einsum('rtw,tw->r', weights, worlds) / worlds.size
    result['ci95'] = np.quantile(draws, [.025, .975]).tolist()
    return result


def summarize(payload):
    starts = payload.get('starts') if isinstance(payload, dict) else None
    _validate(starts)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(WORLDS, np.full(WORLDS, 1 / WORLDS), (REPS, len(TASKS)))
    scores = {s: {t: {a: {} for a in ARMS} for t in TAGS} for s in SYSTEMS}
    contrasts = {s: {t: {} for t in TAGS} for s in (*SYSTEMS, 'bridge_minus_control')}
    for tag, condition in product(TAGS, CONDITIONS):
        diffs = {}
        for system in SYSTEMS:
            metrics = METRICS + (DIAGNOSTICS if system == 'bridge' else ())
            joint = {}
            for arm in ARMS:
                # Axes: start, task, direction, metric, world.
                axes = (STARTS, TASKS, DIRECTIONS, metrics)
                rows = [starts[i][system][arm][tag][condition][task][d][m]
                        for i, task, d, m in product(*axes)]
                values = np.asarray(rows).reshape(*map(len, axes), WORLDS)
                joint[arm] = values[..., 0, :].astype(np.int8)
                scores[system][tag][arm][condition] = _breakdown(
                    values.mean(axis=-1),
                    lambda x: {'means': dict(zip(metrics, x.reshape(-1, len(metrics)).mean(0).tolist()))})
            diffs[system] = joint['diverse'] - joint['limited']
            contrasts[system][tag][condition] = _contrast(diffs[system], weights)
        contrasts['bridge_minus_control'][tag][condition] = _contrast(
            diffs['bridge'] - diffs['control'], weights, paired=False)
    return dict(scope='exploratory synthetic 17A', scores=scores, contrasts=contrasts,
                bootstrap=dict(seed=SEED, replicates=REPS, worlds_per_task=WORLDS,
                               method='paired within task, percentile 95%', metric='joint'))


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate JSON key')
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = summarize(json.loads(args.input.read_text(), object_pairs_hook=_unique))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
