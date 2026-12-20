"""Verify a final 16C test export offline and write aggregate counts only."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

# Frozen evaluation contract; no model, panel generator or training dependencies.
PARENTS = ('13100', '13101', '13102')
LANGS = ('en', 'es')
SOURCES = (*LANGS, 'structured')
WIDTHS = ('64', '128', '256', '512')
TASKS = ('one', 'early', 'late', 'variables')
TAGS = ('terminal', 'matched')
SYMBOLS = [f'{k}{i}' for k in 'ev' for i in range(8)]
SEEN = set('e0 e2 e4 e6 v1 v3 v5 v7'.split())
COUNTS = 'total meaning form correct terminated exhausted missing multiple invalid extra'.split()
ANCHOR = ['anchor_correct', 'anchor_agreement', 'correct_given_anchor']
LABELS = ('vs_installed', 'vs_fresh256', 'vs_N')
FIELDS = ['parent', 'width', 'lang', 'source', 'tag', 'task', 'style', 'subset', *COUNTS,
          *ANCHOR, 'pairs', 'both_correct',
          *(f'{label}_{k}' for label in LABELS for k in ('reference', 'gains', 'losses'))]


def check(ok, where):
    if not ok:
        raise ValueError(f'Invalid {where}')


def keys(obj, expected, where):
    check(isinstance(obj, dict) and set(obj) == set(expected), where)


def delta(flags, ref):
    hits = sum(a and b for a, b in zip(flags, ref, strict=True))
    return dict(total=len(flags), correct=sum(flags), reference=sum(ref),
                gains=sum(flags)-hits, losses=sum(ref)-hits)


def counts(row, gold, anchor, paired, comparisons, where):
    n, flags = len(gold), row['flags']
    check(isinstance(flags, list) and len(flags) == n and all(type(x) is bool for x in flags), where+' flags')
    metrics = COUNTS + (ANCHOR if anchor is not None else []) + (['pairs', 'both_correct'] if paired else [])
    out = {k: row[k] for k in metrics}
    check(all(type(x) is int and 0 <= x <= n for x in out.values()), where+' counts')
    valid = n - row['missing'] - row['multiple'] - row['invalid']
    m, f, c = row['meaning'], row['form'], row['correct']
    check(row['total'] == n and c == sum(flags) and m+f-valid <= c <= min(m, f)
          and f <= row['terminated'] == n-row['exhausted'] and row['extra'] <= n-f, where+' joint')
    if anchor is not None:
        hits = [a == g for a, g in zip(anchor, gold, strict=True)]
        overlap = sum(a and b for a, b in zip(flags, hits))
        check(row['anchor_correct'] == sum(hits) and row['correct_given_anchor'] == overlap
              and overlap <= row['anchor_agreement'] <= min(valid, n-c+overlap), where+' anchor')
    if not paired:
        check(not {'pairs', 'pair_flags', 'both_correct'}.intersection(row), where+' unexpected pairs')
    if paired:
        flags = [a and b for a, b in zip(flags[::2], flags[1::2], strict=True)]
        check(row['pair_flags'] == flags and all(type(x) is bool for x in row['pair_flags'])
              and row['pairs'] == len(flags) and row['both_correct'] == sum(flags), where+' pairs')
    check({k for k in row if k.startswith('vs_')} == comparisons.keys(), where+' comparisons')
    for label, ref in comparisons.items():
        expected = delta(flags, ref)
        check(row[label] == expected and all(type(x) is int for x in row[label].values()), where+' '+label)
        for k in ('reference', 'gains', 'losses'):
            out[f'{label}_{k}'] = expected[k]
    return out


def report(rows, rates, info, styles, gold, anchor, installed=None, fresh=None):
    keys(styles, 'CNR' if fresh is not None else 'C', str(info))
    for style, row in styles.items():
        base = dict(info, style=style)
        check(('subsets' in row) == (style == 'R'), str(base)+' subsets')
        check([sample['gold'] for sample in row['sample']] == gold[:2], str(base)+' sample gold')
        paired = anchor is not None and style != 'R'
        flag = 'pair_flags' if paired else 'flags'
        refs = {}
        if fresh is not None:
            refs['vs_fresh256'] = fresh[style][flag]
            if style == 'C':
                refs['vs_installed'] = installed[style][flag]
        result = counts(row, gold, anchor, paired, refs, str(base))
        rows.append(dict(base, **result))
        if paired and fresh is not None:
            group = 'structured' if info['source'] == 'structured' else 'language'
            rates[info['width']][info['tag']][group][style].append(result['both_correct']/result['pairs'])
        if style != 'R':
            continue
        subsets = row['subsets']
        keys(subsets, [f'{s}_{k}' for s in ('seen', 'held_out') for k in ('all', 'e', 'v')], 'R subsets')
        for name, sub in subsets.items():
            part, kind = name.rsplit('_', 1)
            ids = [i for i, g in enumerate(gold) if (g in SEEN) == (part == 'seen') and kind in ('all', g[0])]
            check(sub['flags'] == [row['flags'][i] for i in ids], name+' flags')
            refs = dict(vs_N=[styles['N']['flags'][i] for i in ids],
                        vs_fresh256=[fresh['R']['flags'][i] for i in ids])
            subset = counts(sub, [gold[i] for i in ids], None if anchor is None else [anchor[i] for i in ids],
                            False, refs, str(base)+' '+name)
            rows.append(dict(base, subset=name, **subset))
        for k in COUNTS + (ANCHOR if anchor is not None else []):
            for part in ('seen', 'held_out'):
                check(subsets[part+'_all'][k] == subsets[part+'_e'][k]+subsets[part+'_v'][k], part+' '+k)
            check(row[k] == subsets['seen_all'][k]+subsets['held_out_all'][k], 'R '+k)


def blocks(snapshot, lang):
    keys(snapshot, ('direct', 'integrated'), 'snapshot')
    keys(snapshot['integrated'], TASKS, 'tasks')
    result = {('direct', 'direct'): snapshot['direct']}
    for task, routes in snapshot['integrated'].items():
        keys(routes, [f'{s}->{lang}' for s in SOURCES], task+' routes')
        for src in SOURCES:
            result[task, src] = routes[f'{src}->{lang}']
    return result


def predictions(obj):
    # At 64 both tags use the same weights, but different 256 controls.
    if isinstance(obj, dict):
        return {k: predictions(v) for k, v in obj.items() if k != 'vs_fresh256'}
    return obj


def summarize(data):
    check(data['split'] == 'test' and type(data['step']) is int and data['step'] == 1000
          and type(data['generation']) is int and data['generation'] == 5, 'final boundary')
    fits = data['fits']
    keys(fits, [f'{p}-{l}-{w}' for p in PARENTS for l in LANGS for w in WIDTHS], 'fits')
    keys(data['references'], PARENTS, 'references')
    rates = {w: {t: {g: {s: [] for s in 'CN'} for g in ('language', 'structured')} for t in TAGS} for w in WIDTHS}
    rows, panel = [], {}
    for parent, ref in data['references'].items():
        keys(ref, ('reads', 'installed'), parent)
        keys(ref['installed'], LANGS, 'installed')
        keys(ref['reads'], TASKS, 'reads')
        targets = {('direct', 'direct'): (SYMBOLS, None)}
        for task, reads in ref['reads'].items():
            keys(reads, SOURCES, task)
            family = 'v' if task == 'variables' else 'e'
            for src, read in reads.items():
                gold, anchor = read['gold'], read['anchor']
                check(isinstance(gold, list) and len(gold) == 256 and gold == panel.setdefault(task, gold)
                      and all(g in SYMBOLS and g[0] == family for g in gold)
                      and all(a != b for a, b in zip(gold[::2], gold[1::2])), task+' gold')
                check(isinstance(anchor, list) and len(anchor) == 256 and
                      all(a in SYMBOLS+['unknown', 'stored'] for a in anchor), task+' anchor')
                targets[task, src] = gold, anchor
        for lang in LANGS:
            installed = blocks(ref['installed'][lang], lang)
            snapshots = {('', 'installed'): installed}
            for width in WIDTHS:
                key = f'{parent}-{lang}-{width}'
                fit = fits[key]
                keys(fit, TAGS, key)
                if width == '64':
                    check(predictions(fit['terminal']) == predictions(fit['matched']), key+' snapshots')
                for tag in TAGS:
                    snapshots[width, tag] = blocks(fit[tag], lang)
            for (width, tag), snapshot in snapshots.items():
                for (task, src), styles in snapshot.items():
                    info = dict(parent=parent, width=width, lang=lang, source=src, tag=tag, task=task)
                    fresh = snapshots['256', tag][task, src] if width else None
                    report(rows, rates, info, styles, *targets[task, src], installed[task, src], fresh)
    for width, tags in rates.items():
        for tag, groups in tags.items():
            for group, styles in groups.items():
                for style, values in styles.items():
                    row = data['macro'][width][tag][group][style]
                    check(type(row['blocks']) is int and type(row['paired_accuracy']) in (float, int), 'macro counts')
                    styles[style] = dict(blocks=len(values), paired_accuracy=mean(values))
    check(data['macro'] == rates, 'macro')
    return rows


def unique(items):
    obj = dict(items)
    check(len(obj) == len(items), 'duplicate JSON key')
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    try:
        check(not args.output.exists() or not args.input.samefile(args.output), 'output path')
        rows = summarize(json.loads(args.input.read_text(encoding='utf-8'), object_pairs_hook=unique))
        with args.output.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
