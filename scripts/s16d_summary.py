"""Verify a 16D export offline and summarize paired joint outcomes."""
import argparse
import csv
import json
from pathlib import Path

from s16d import CONDITIONS, CONFIGS, LANGS, PAIRS, PARENTS, TASKS

DIRECTIONS = tuple(f'{a}->{b}' for a in LANGS for b in LANGS)
FLAGS = ('joint', 'meaning', 'form', 'anchor')
COUNTS = ('single', 'without_eos')
REFERENCES = ('compact', 'fresh', 'installed')
FIELDS = ('parent', 'config', 'condition', 'task', 'direction', 'total', *FLAGS, *COUNTS,
          *(f'vs_{ref}_{metric}' for ref in REFERENCES for metric in ('gains', 'losses')))


def check_keys(obj, expected, where):
    if not isinstance(obj, dict) or obj.keys() != set(expected):
        raise ValueError(f'{where}: expected keys {tuple(expected)}')


def verify(flags, where):
    check_keys(flags, (*FLAGS, *COUNTS), where)
    for name in COUNTS:
        if type(flags[name]) is not int or not 0 <= flags[name] <= 2 * PAIRS:
            raise ValueError(f'{where}/{name}: expected integer in 0..{2 * PAIRS}')
    if flags['single'] > flags['without_eos']:
        raise ValueError(f'{where}: single exceeds without_eos')
    for name in FLAGS:
        values = flags[name]
        if not (isinstance(values, list) and len(values) == PAIRS and all(type(v) is bool for v in values)):
            raise ValueError(f'{where}/{name}: expected {PAIRS} booleans')
    if flags['joint'] != [m and f for m, f in zip(flags['meaning'], flags['form'])]:
        raise ValueError(f'{where}: joint must equal meaning AND form')


def summary(data):
    parents = data.get('parents') if isinstance(data, dict) else None
    ids = tuple(map(str, PARENTS))
    check_keys(parents, ids, 'parents')
    rows = []
    for parent in ids:
        configs = parents[parent]
        check_keys(configs, CONFIGS, parent)
        cells = {}
        for config in CONFIGS:
            conditions = ('C',) if config == 'installed' else CONDITIONS
            check_keys(configs[config], conditions, f'{parent}/{config}')
            for condition in conditions:
                tasks = configs[config][condition]
                path = f'{parent}/{config}/{condition}'
                check_keys(tasks, TASKS, path)
                for task in TASKS:
                    check_keys(tasks[task], DIRECTIONS, f'{path}/{task}')
                    for direction in DIRECTIONS:
                        flags = tasks[task][direction]
                        verify(flags, f'{path}/{task}/{direction}')
                        cells[config, condition, task, direction] = flags

        for (config, condition, task, direction), flags in cells.items():
            row = dict(parent=parent, config=config, condition=condition, task=task,
                       direction=direction, total=PAIRS)
            row.update({name: sum(flags[name]) for name in FLAGS})
            row.update({name: flags[name] for name in COUNTS})
            for ref in REFERENCES:
                baseline = cells.get((ref, condition, task, direction))
                if baseline is not None:
                    pairs = list(zip(flags['joint'], baseline['joint']))
                    row[f'vs_{ref}_gains'] = pairs.count((True, False))
                    row[f'vs_{ref}_losses'] = pairs.count((False, True))
            rows.append(row)
    return rows


def unique_object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError('duplicate JSON key')
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, metavar='INPUT.json')
    parser.add_argument('output', type=Path, metavar='OUTPUT.csv')
    args = parser.parse_args()
    try:
        rows = summary(json.loads(args.input.read_text(encoding='utf-8'), object_pairs_hook=unique_object))
    except ValueError as exc:
        parser.error(str(exc))
    with args.output.open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
