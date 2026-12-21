"""Build or independently check MS5B.2B aggregate evidence without refitting."""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean, quantiles

from .ms5b2b_data import panels
from .ms5b2b_eval import ARMS, FAMILIES, ROUTES, decision, replay
from .ms5b2b_report import selection
from .run_ms5b1 import PRIMARY, REGRESSION, metrics
from .train_ms5b2b import LANGS, NAMES, PARENT, PARENT_SHA, SEEDS, checked, pin

COMPARISONS = (*PRIMARY, 'wording')
CONTRASTS = (('early', 'final'), ('early', 'selected'), ('final', 'selected'))


def extract(folder):
    fit = json.loads((folder/'raw/fit.json').read_bytes())
    locked = json.loads((folder/'weights/selection.json').read_bytes())
    ev = replay(folder/'out')
    labels = ev['metadata']['labels']
    data = panels()[1]
    successes = {arm: {f: [0]*64 for f in COMPARISONS} for arm in ARMS}
    for seed, run in ev['starts'].items():
        raw = json.loads(checked(folder/'out'/f'{seed}.json', run['sha256']))
        for lang in LANGS:
            for f in COMPARISONS:
                for arm in ARMS:
                    items = raw['details'][lang][f][arm]
                    ok = [metrics(p, r, labels)['joint'] for p, r in zip(items, data[f], strict=True)]
                    for i in range(64):
                        successes[arm][f][i] += ok[2*i] and ok[2*i+1]
    return dict(fit=fit, locked=locked, evaluation=ev, successes=successes)


def bootstrap(successes):
    # Resample the same assignments across all starts, languages and checkpoints.
    rng = Random(19008)
    scale = 100/(len(COMPARISONS)*64*len(NAMES))
    draws = {pair: [] for pair in CONTRASTS}
    totals = {arm: sum(sum(successes[arm][f]) for f in COMPARISONS) for arm in ARMS}
    for _ in range(10000):
        sums = dict.fromkeys(ARMS, 0)
        for family in COMPARISONS:
            indices = rng.choices(range(64), k=64)
            for arm in ARMS:
                values = successes[arm][family]
                sums[arm] += sum(values[i] for i in indices)
        for pair in CONTRASTS:
            a, b = pair
            draws[pair].append(scale*(sums[b]-sums[a]))
    results = {}
    for (a, b), values in draws.items():
        q = quantiles(values, n=1000, method='inclusive')
        results[a+'->'+b] = dict(delta_pp=scale*(totals[b]-totals[a]), ci95_pp=[q[24], q[974]])
    return results


def check_cell(family, cell):
    units = 128 if family in REGRESSION else 64
    if cell['units'] != units or set(cell['routes']) != set(ROUTES):
        raise ValueError('invalid cell')
    required = {'original->'+a for a in ARMS} | {'early->final', 'early->selected'}
    if set(cell['paired']) != required:
        raise ValueError('incomplete comparisons')
    for key, scores in cell['paired'].items():
        left, right = key.split('->')
        if set(scores) != set(cell['routes'][left]) or set(scores) != set(cell['routes'][right]):
            raise ValueError('incomplete metrics')
        for metric, (a, b, lost, gained) in scores.items():
            if (not (0 <= lost <= a <= units and 0 <= gained <= units-a)
                    or a-lost+gained != b or cell['routes'][left][metric] != a
                    or cell['routes'][right][metric] != b):
                raise ValueError('invalid paired counts')


def verify(data):
    checked(PARENT, PARENT_SHA)
    fit, ev = data['fit'], data['evaluation']
    summary, pins = selection(fit)
    validation, confirmation = panels()
    if (pin(validation) != fit['panels']['validation'] or pin(confirmation) != fit['panels']['confirmation']
            or pin(confirmation) != ev['metadata']['worlds'] or ev['metadata']['weights'] != pins
            or summary != data['locked']['summaries'] or set(data['locked']['matches']) != set(NAMES)
            or set(ev['starts']) != set(map(str, SEEDS))):
        raise ValueError('unmatched trajectory, panel or selection')
    gate, scores = dict.fromkeys(ARMS, True), {}
    totals = {arm: dict.fromkeys(COMPARISONS, 0) for arm in ARMS}
    for seed in SEEDS:
        run = ev['starts'][str(seed)]
        for lang in LANGS:
            name = f'{seed}-{lang}'
            cells = run['cells'][lang]
            for family in FAMILIES:
                check_cell(family, cells[family])
            scores[name] = {}
            for arm in ARMS:
                flags = decision(cells, arm)
                if run['decision'][arm][lang] != flags:
                    raise ValueError('incorrect decision')
                gate[arm] &= all(flags.values())
                scores[name][arm] = 100*mean(c['routes'][arm]['joint']/c['units'] for c in cells.values())
                for f in COMPARISONS:
                    totals[arm][f] += cells[f]['routes'][arm]['joint']
    for arm in ARMS:
        for family in COMPARISONS:
            v = data['successes'][arm][family]
            if len(v) != 64 or any(not 0 <= x <= 6 for x in v) or sum(v) != totals[arm][family]:
                raise ValueError('unmatched assignment counts')
    if gate != ev['gate']:
        raise ValueError('gate mismatch')
    macro = {arm: mean(s[arm] for s in scores.values()) for arm in ARMS}
    result = dict(gate=gate, macro_percent=macro, per_fit=scores, comparisons=bootstrap(data['successes']))
    if 'result' in data and data['result'] != result:
        raise ValueError('incorrect aggregate')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--build', type=Path)
    args = parser.parse_args()
    if args.build:
        data = extract(args.build)
        data['result'] = verify(data)
        with args.report.open('x') as out:
            json.dump(data, out, allow_nan=False, sort_keys=True, separators=(',', ':'))
            out.write('\n')
    else:
        data = json.loads(args.report.read_bytes())
        verify(data)
    print(json.dumps(data['result'], indent=2))
