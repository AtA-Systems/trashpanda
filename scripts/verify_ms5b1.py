"""Verify public MS5B.1 counts or additionally replay reductions on returned records."""
import argparse
import json
from pathlib import Path

from .ms5b_worlds import panels
from .run_ms5b1 import (LANGS, MANIFEST, PRIMARY, SEEDS, checked, compare,
                       decision, digest)


def verify(summary, details=None, manifest=None):
    if (details is None) != (manifest is None):
        raise ValueError('supply both details directory and manifest or neither')
    rows = panels()
    if (summary['worlds'] != digest(json.dumps(rows, sort_keys=True).encode())
            or set(summary['starts']) != set(map(str, SEEDS))):
        raise ValueError('unexpected panel or starts')
    for seed, run in summary['starts'].items():
        if details:
            labels = json.loads(checked(manifest, MANIFEST))['labels']
            raw = json.loads(checked(details/f'{seed}.json', run['sha256']))
        for lang in LANGS:
            cells = run['cells'][lang]
            if decision(cells) != run['decision'][lang]:
                raise ValueError('decision mismatch')
            for key, cell in cells.items():
                if details and compare(raw[lang][key], rows[key], key, labels) != cell:
                    raise ValueError(f'raw score mismatch: {seed} {lang} {key}')
                size = 64 if key in PRIMARY or key == 'context' else 128
                metrics = ['facts', 'query', 'joint', 'lookup', 'both', 'en', 'es']
                if size == 64:
                    metrics.append('path')
                for metric in metrics:
                    a, b, lost, gained = cell[metric]
                    if not (0 <= lost <= a <= size and 0 <= gained <= size-a
                            and a-lost+gained == b):
                        raise ValueError(f'inconsistent paired counts: {seed} {lang} {key} {metric}')
                for i in (0, 1):
                    for both, left, right in [('joint', 'query', 'facts'), ('both', 'en', 'es')]:
                        x, y = cell[left][i], cell[right][i]
                        if not x+y-size <= cell[both][i] <= min(x, y):
                            raise ValueError('impossible intersection')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('--details', type=Path)
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    verify(json.loads(args.summary.read_bytes()), args.details, args.manifest)
    print('Verified MS5B.1 counts and decisions' + (' against raw records' if args.details else ''))
