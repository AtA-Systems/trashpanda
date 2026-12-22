"""Add per-member diagnostics and descriptive Wilson intervals to the MS5A summary."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .run_ms5a import LANGS, SEEDS, checked, digest, prepare, resolve
from .s18_frames import NAMES


def wilson(n):
    z = 1.95996398454
    d = 64 + z*z
    mid = (n + z*z/2)/d
    width = z*math.sqrt(n*(1-n/64) + z*z/4)/d
    return [round(100*x, 2) for x in (mid-width, mid+width)]


def diagnose(predictions, rows, labels):
    hist = Counter()
    missing = added = swapped = rejects = 0
    for item, row in zip(predictions, rows, strict=True):
        facts = [tuple(labels[v] for v in e) for e in item['fields'][:-1] if e[0]]
        hist[len(facts)] += 1
        missing += not set(row['facts']) <= set(facts)
        rejects += None in item['outputs'].values()
        expected = row['transitive']
        if expected != row['answer'][0]:
            added += resolve(facts, row['query']) == (expected,)
        roles = {(e[0], e[1], e[4]) for e in row['facts']}
        swapped += any((e[0], e[4], e[1]) in roles for e in facts)
    return dict(predicted_fact_count=hist, lost_premise=missing, reversed_roles=swapped,
                added_correct_conclusion=added, rejects=rejects)


def report(folder, out):
    manifest, _, rows, _ = prepare(folder)
    labels = manifest['labels']
    result = json.loads((out/'summary.json').read_bytes())
    if result['worlds'] != digest(json.dumps(rows, sort_keys=True).encode()):
        raise ValueError('worlds changed')
    result['diagnostics'] = {}
    counts = set()
    for seed in map(str, SEEDS):
        summary = result['starts'][seed]
        data = json.loads(checked(out/f'{seed}.json', summary['details_sha256']))
        details = result['diagnostics'][seed] = {}
        for start in range(0, 512, 128):
            block = rows[start:start+128]
            family = block[0]['family']
            cell = summary['families'][family]
            codes = data['gold_predictions'][start:start+128]
            diag = details[family] = dict(
                named_gold=sum(labels[z[0]] in NAMES and z[1] == 1 for z in codes),
                missing_gold=sum(labels[z[0]] == 'not specified' and z[1] == 1 for z in codes),
                first_matches_transitive=sum(labels[z[0]] == w['transitive'] and z[1] == 1
                                             for z, w in zip(codes[::2], block[::2], strict=True)))
            counts.add(cell['structured'])
            for lang in LANGS:
                counts.update(cell[lang].values())
                diag[lang] = diagnose(data['routes'][family][lang], block, labels)
    result['wilson95_percent_by_count_of_64'] = {n: wilson(n) for n in sorted(counts)}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.folder, args.out), indent=2))
