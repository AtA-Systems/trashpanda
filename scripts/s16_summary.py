"""Verify frozen S16A scores offline and write paired aggregate counts as CSV.

Gains and losses count pairs won and lost by the row versus each reference.
Installed rows use the terminal fresh 256; matched rows use the matched 256.
"""
import argparse
import csv
import json
from pathlib import Path

PAIRS = 128
TASKS = ('one', 'early', 'late', 'variables')
ROUTES = tuple(f'{src}->{dst}' for src in ('structured', 'en', 'es') for dst in ('en', 'es'))
WIDTHS = (64, 128, 256, 512, 1024)
CELLS = {f'{parent}-{width}-{tag}': (parent, width, tag)
         for parent in range(13100, 13103)
         for tag, widths in [('installed', (256,)), ('terminal', WIDTHS), ('matched', WIDTHS[1:])]
         for width in widths}
COUNTS = ('pairs', 'both_correct', 'correct', 'fidelity')


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def _keys(obj, expected, path):
    if not isinstance(obj, dict) or obj.keys() != set(expected):
        raise ValueError(f'{path}: expected exactly {list(expected)}')


def _verify(data):
    if not isinstance(data, dict) or not {'step', 'evaluation'} <= data.keys():
        raise ValueError('Input must include step and evaluation')
    if type(data['step']) is not int or data['step'] != 3000:
        raise ValueError('Expected step 3000')
    scores = data['evaluation']
    _keys(scores, CELLS, 'evaluation')
    for cell, groups in scores.items():
        _keys(groups, TASKS, cell)
        for task, routes in groups.items():
            _keys(routes, ROUTES, f'{cell}/{task}')
            for route, row in routes.items():
                path = f'{cell}/{task}/{route}'
                _keys(row, (*COUNTS, 'flags'), path)
                flags = row['flags']
                if not (isinstance(flags, list) and len(flags) == PAIRS and
                        all(type(flag) is bool for flag in flags)):
                    raise ValueError(f'{path}: expected {PAIRS} boolean flags')
                both = sum(flags)
                # A failed pair can contribute at most one correct presentation.
                if not (all(type(row[k]) is int for k in COUNTS) and
                        row['pairs'] == PAIRS and row['both_correct'] == both and
                        2 * both <= row['correct'] <= PAIRS + both and
                        0 <= row['fidelity'] <= 2 * PAIRS):
                    raise ValueError(f'{path}: inconsistent counts')
    return scores


def summarize(data):
    scores = _verify(data)
    rows = []
    for cell, (parent, width, tag) in CELLS.items():
        fresh = 'matched' if tag == 'matched' else 'terminal'
        references = {'installed': f'{parent}-256-installed', 'fresh256': f'{parent}-256-{fresh}'}
        for task in TASKS:
            for direction in ROUTES:
                score = scores[cell][task][direction]
                row = dict(parent=parent, width=width, tag=tag, task=task, direction=direction)
                row.update({key: score[key] for key in COUNTS})
                row['paired_accuracy'] = score['both_correct'] / PAIRS
                for name, ref in references.items():
                    baseline = scores[ref][task][direction]
                    shared = sum(a and b for a, b in zip(score['flags'], baseline['flags'], strict=True))
                    row[f'gains_vs_{name}'] = score['both_correct'] - shared
                    row[f'losses_vs_{name}'] = baseline['both_correct'] - shared
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    try:
        if args.output.exists() and args.output.samefile(args.input):
            raise ValueError('Output must differ from input')
        rows = summarize(json.loads(args.input.read_text(encoding='utf-8'), object_pairs_hook=_unique))
        with args.output.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
