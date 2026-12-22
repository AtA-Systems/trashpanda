"""Retrospective endpoint-exposure audit of retained MS5C.1 records, no model calls."""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path

import torch

from .ms5c1_reduce import COMPARISONS
from .ms5c1_report import verify
from .run_ms5a import MANIFEST, checked
from .s18b_data import resolve
from .s18b_prepare import LANGS, digest
from .s18b_schema import END


def endpoints(query):
    return tuple(sorted((query[1], query[4])))


def direct_target(grid, labels):
    *facts, query = [tuple(labels[x] for x in rec) for rec in grid]
    answer, = resolve(facts, query)
    return [labels.index(answer), END, 0, 0, 0]


def audit(study, report):
    blob = report.read_bytes()
    data = json.loads(blob)
    verify(data)
    labels = json.loads(checked(study/'train/manifest.json', MANIFEST))['labels']
    pack = checked(study/'train/pack.pt', data['fit']['panels']['pack'])
    fields = torch.load(BytesIO(pack), weights_only=True, map_location='cpu')['train']['fields']
    predicates = {labels.index(p) for p in ('older', 'younger', 'heavier', 'lighter')}
    practice = Counter(endpoints(q) for q in fields[:, :, -1].reshape(-1, 8).tolist() if q[0] in predicates)
    if sum(practice.values()) != 50000:
        raise ValueError('wrong practice exposure')
    ev = data['evaluation']
    starts = {}
    for name, sha in ev['receipt']['returns'].items():
        details = json.loads(checked(study/'out'/name, sha))['details']
        seed = Path(name).stem
        mismatch, families = dict.fromkeys(LANGS, 0), {}
        for family, routes in details.items():
            selected = routes['selected']
            for lang in LANGS:
                mismatch[lang] += sum(code != item['codes'] for code, item in
                                      zip(selected['gold'], selected[lang], strict=True))
            if family not in COMPARISONS:
                continue
            counts = ev['starts'][seed]['families'][family]['selected']['counts']
            # English has exact comparison grids in this run. Never assume this
            # on another panel, or substitute imperfect inputs for supplied facts.
            if counts['en_joint'] != 64 or counts['en_lookup'] != 64:
                raise ValueError('cannot recover supplied labels from these logs')
            strata = {k: dict(correct=0, total=0) for k in ('seen', 'unseen', 'partial')}
            for i in range(0, 128, 2):
                grids = [item['grid'] for item in selected['en'][i:i+2]]
                seen = [endpoints(g[-1]) in practice for g in grids]
                key = 'seen' if all(seen) else 'partial' if any(seen) else 'unseen'
                strata[key]['total'] += 1
                strata[key]['correct'] += [direct_target(g, labels) for g in grids] == selected['gold'][i:i+2]
            if sum(v['correct'] for v in strata.values()) != counts['gold']:
                raise ValueError('audit and gate counts disagree')
            families[family] = strata
        starts[seed] = dict(code_disagreements=mismatch, families=families)
    return dict(report=digest(blob), distinct_query_pairs=len(practice), starts=starts)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('study', 'report', 'output'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    result = audit(args.study, args.report)
    with args.output.open('x') as f:
        json.dump(result, f, sort_keys=True, indent=2)
        f.write('\n')
