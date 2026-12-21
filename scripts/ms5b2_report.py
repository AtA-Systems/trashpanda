"""Offline MS5B.2 paired world contrast, from retained raw records or public counts."""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean, quantiles

from .ms5b2_data import panels
from .ms5b2_eval import ARMS, FAMILIES, LANGS, ROUTES, SEEDS, decision, replay
from .run_ms5a import checked, digest
from .run_ms5b1 import REGRESSION, metrics

CONTRAST = ('edge', 'reconnect', 'mixed')


def bootstrap(deltas):
    """Each row sums B-C pair differences across two languages × three starts."""
    if (set(deltas) != set(CONTRAST) or any(len(v) != 64 for v in deltas.values())
            or any(not -6 <= x <= 6 for v in deltas.values() for x in v)):
        raise ValueError('expected three families of 64 matched differences')
    scale = 100 / (192 * 6)
    rng = Random(19004)
    samples = [sum(sum(rng.choices(deltas[k], k=64)) for k in CONTRAST)*scale
               for _ in range(10000)]
    q = quantiles(samples, n=1000, method='inclusive')
    return dict(delta_pp=scale*sum(map(sum, deltas.values())), ci95_pp=[q[24], q[974]])


def weight_pins(fit):
    """The frozen trainer keyed terminal digests by fit ID, not file name."""
    expected = {f'{a}-{s}-{l}' for a in ARMS for s in SEEDS for l in LANGS}
    if set(fit['terminal']) != expected:
        raise ValueError('incomplete or unknown fit IDs')
    return {key+'.pt': value for key, value in fit['terminal'].items()}


def extract(fit_path, raw_dir):
    fit = json.loads(fit_path.read_bytes())
    summary = replay(raw_dir)
    data = panels()
    labels = summary['metadata']['labels']
    deltas = {f: [0]*64 for f in CONTRAST}
    for seed, run in summary['starts'].items():
        raw = json.loads(checked(raw_dir/f'{seed}.json', run['sha256']))
        for lang in LANGS:
            for family in CONTRAST:
                for arm, sign in [('B', 1), ('C', -1)]:
                    items = raw['details'][lang][family][arm]
                    ok = [metrics(p, r, labels)['joint']
                          for p, r in zip(items, data[family], strict=True)]
                    for i in range(64):
                        deltas[family][i] += sign * (ok[2*i] and ok[2*i+1])
    return dict(fit=fit, evaluation=summary, world_differences=deltas)


def verify(report):
    fit, ev = report['fit'], report['evaluation']
    panel_hash = digest(json.dumps(panels(), sort_keys=True).encode())
    expected = {f'{a}-{s}-{l}' for a in ARMS for s in SEEDS for l in LANGS}
    if (fit['steps'] != 5000 or weight_pins(fit) != ev['metadata']['weights']
            or set(fit['windows']) != {str(i) for i in range(250, 5001, 250)}
            or any(set(w) != expected for w in fit['windows'].values())
            or fit['info']['panels'] != panel_hash or ev['metadata']['worlds'] != panel_hash
            or set(ev['starts']) != set(map(str, SEEDS))):
        raise ValueError('unmatched terminal weights, panel or fits')
    gate = dict.fromkeys(ARMS, True)
    by_seed = {}
    totals = dict.fromkeys(CONTRAST, 0)
    for seed, run in ev['starts'].items():
        diff = 0
        for lang in LANGS:
            cells = run['cells'][lang]
            for arm in ARMS:
                flags = decision(cells, arm)
                if flags != run['decision'][arm][lang]:
                    raise ValueError('cell gate mismatch')
                gate[arm] &= all(flags.values())
            for family in FAMILIES:
                cell = cells[family]
                units = 128 if family in REGRESSION else 64
                if cell['units'] != units or set(cell['routes']) != set(ROUTES):
                    raise ValueError('bad family layout')
                for key, counts in cell['paired'].items():
                    left, right = key.split('->')
                    for metric, (a, b, lost, gained) in counts.items():
                        if (not (0 <= lost <= a <= units and 0 <= gained <= units-a)
                                or a-lost+gained != b or cell['routes'][left][metric] != a
                                or cell['routes'][right][metric] != b):
                            raise ValueError('invalid matched counts')
                if family in CONTRAST:
                    b, c, *_ = cell['paired']['B->C']['joint']
                    diff += b-c
                    totals[family] += b-c
        by_seed[seed] = 100*diff/384
    deltas = report['world_differences']
    if totals != {f: sum(ds) for f, ds in deltas.items()} or gate != ev['gate']:
        raise ValueError('contrast or decision mismatch')
    result = bootstrap(deltas)
    if abs(result['delta_pp'] - mean(by_seed.values())) > 1e-9:
        raise ValueError('aggregation mismatch')
    return dict(gate=gate, by_seed_pp=by_seed, **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--from-raw', nargs=2, type=Path, metavar=('FIT_JSON', 'RAW_DIR'))
    args = parser.parse_args()
    if args.from_raw:
        report = extract(*args.from_raw)
        report['contrast'] = verify(report)
        with args.report.open('x') as output:
            json.dump(report, output, allow_nan=False, separators=(',', ':'))
            output.write('\n')
    else:
        report = json.loads(args.report.read_bytes())
        if verify(report) != report['contrast']:
            raise ValueError('interval mismatch')
    print(report['contrast'])
