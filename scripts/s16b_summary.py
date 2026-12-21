"""Validate one final 16B evaluation JSON and export aggregate counts (no scoring)."""
import argparse
import csv
import json
import math
from pathlib import Path

# Freeze the final panel contract without importing training or model dependencies.
PARENTS = ('13100', '13101', '13102')
LANGS = ('en', 'es')
WIDTHS = (64, 128, 256, 512)
TASKS = ('one', 'early', 'late', 'variables')
TAGS = ('terminal', 'matched')
CONDITIONS = ('C', 'N', 'P', 'control')
FAMILIES = ('PQ', 'PF')
PAIRS = 128
COMPARISON = ('pairs', 'P', 'control', 'gains', 'losses')
FIELDS = ('parent', 'width', 'tag', 'task', 'direction', 'condition', 'pairs', 'both_correct',
          'correct', 'fidelity', 'exact_mask', 'cosine', 'structured_pairs', 'structured_both_correct',
          *(f'{family}_{key}' for family in FAMILIES for key in COMPARISON))


def _keys(obj, expected, where):
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f'{where}: wrong keys, expected {expected}')


def _count(obj, key, low, high):
    value = obj.get(key)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{key}: expected integer in [{low}, {high}]')
    return value


def _counts(route, reference=None):
    flags = route['flags']
    if not isinstance(flags, list) or len(flags) != PAIRS or not all(type(x) is bool for x in flags):
        raise ValueError('Expected 128 boolean flags')
    both = sum(flags)
    result = dict(pairs=_count(route, 'pairs', PAIRS, PAIRS),
                  both_correct=_count(route, 'both_correct', both, both),
                  correct=_count(route, 'correct', 2 * both, PAIRS + both),
                  fidelity=_count(route, 'fidelity', 0, 2 * PAIRS))
    if reference is not None:
        subset = sum(reference)
        hits = sum(a and b for a, b in zip(flags, reference, strict=True))
        result.update(structured_pairs=_count(route, 'structured_pairs', subset, subset),
                      structured_both_correct=_count(route, 'structured_both_correct', hits, hits))
    return result


def _paired(route, control, families):
    comparisons = route['vs_control']
    _keys(comparisons, FAMILIES, 'vs_control')
    result = {}
    for family in FAMILIES:
        pairs = [(a, b) for a, b, f in zip(route['flags'], control, families, strict=True) if f == family]
        values = (len(pairs), sum(a for a, _ in pairs), sum(b for _, b in pairs),
                  pairs.count((True, False)), pairs.count((False, True)))
        _keys(comparisons[family], COMPARISON, family)
        for key, value in zip(COMPARISON, values, strict=True):
            result[f'{family}_{key}'] = _count(comparisons[family], key, value, value)
    return result


def _diagnostics(metrics):
    for key, low, high in [('loss', -1e-5, math.inf), ('exact_mask', 0, 1), ('cosine', -1.00001, 1.00001)]:
        value = metrics[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'Invalid {key}')
    return dict(exact_mask=metrics['exact_mask'], cosine=metrics['cosine'])


def _directions(routes, source):
    names = [f'{source}->{dst}' for dst in LANGS]
    _keys(routes, names, 'directions')
    return names


def _encoder(report, parent, lang, width, tag, structured, assignments):
    _keys(report, TASKS, tag)
    conditions = ('C',) if tag == 'installed' else CONDITIONS
    for task in TASKS:
        scores = report[task]
        _keys(scores, conditions, task)
        if tag != 'installed':
            families = scores['P']['families']
            if (not isinstance(families, list) or len(families) != PAIRS or
                    any(families.count(f) != 64 for f in FAMILIES) or
                    families != assignments.setdefault(task, families)):
                raise ValueError(f'{task}: inconsistent test families')
        for condition in conditions:
            score = scores[condition]
            metrics = _diagnostics(score['diagnostics'])
            for direction in _directions(score['routes'], lang):
                route = score['routes'][direction]
                reference = structured[task]['structured->' + direction.split('->')[1]]['flags']
                row = dict(parent=parent, width=width, tag=tag, task=task, direction=direction,
                           condition=condition, **_counts(route, reference), **metrics)
                if condition == 'P':
                    control = scores['control']['routes'][direction]['flags']
                    row.update(_paired(route, control, families))
                yield row


def summarize(data):
    """Return all rows only after checking the complete panel and paired evidence."""
    if data['split'] != 'test':
        raise ValueError('Expected test split')
    _count(data, 'step', 5000, 5000)
    _count(data, 'generation', 12, 12)
    fits = data['fits']
    _keys(fits, [f'{p}-{l}-{w}' for p in PARENTS for l in LANGS for w in WIDTHS], 'fits')
    _keys(data['references'], PARENTS, 'references')
    rows, assignments = [], {}
    for parent in PARENTS:
        ref = data['references'][parent]
        _keys(ref, ('structured', 'installed'), parent)
        structured = ref['structured']
        _keys(structured, TASKS, 'structured')
        _keys(ref['installed'], LANGS, 'installed')
        for task in TASKS:
            for direction in _directions(structured[task], 'structured'):
                rows.append(dict(parent=parent, tag='structured', task=task, direction=direction,
                                 **_counts(structured[task][direction])))
        for lang in LANGS:
            rows.extend(_encoder(ref['installed'][lang], parent, lang, '', 'installed', structured, assignments))
            for width in WIDTHS:
                key = f'{parent}-{lang}-{width}'
                snapshots = fits[key]
                _keys(snapshots, TAGS, key)
                if width == 64 and snapshots['terminal'] != snapshots['matched']:
                    raise ValueError(f'{key}: width 64 snapshots differ')
                for tag in TAGS:
                    rows.extend(_encoder(snapshots[tag], parent, lang, width, tag, structured, assignments))
    return rows


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError('Duplicate JSON key')
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, metavar='INPUT')
    parser.add_argument('output', type=Path, metavar='OUTPUT.csv')
    args = parser.parse_args()
    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError('Output must differ from input')
        rows = summarize(json.loads(args.input.read_text(encoding='utf-8'), object_pairs_hook=_unique))
        with args.output.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
