"""Score trajectories without confirmation outcomes; verify all encoder snapshots."""
import argparse
import json
import math
from pathlib import Path
import shutil

import torch

from .train_ms5b2b import (CHECKS, FAMILIES, MANIFEST, NAMES, PARENT, PARENT_SHA,
                           REGRESSION, checked, initial)


def score(record):
    c = record['counts']
    if set(c) != set(FAMILIES):
        raise ValueError('incomplete family scores')
    points = 0
    for f in FAMILIES:
        scale = 1 if f in REGRESSION else 2
        if type(c[f]) is not int or not 0 <= c[f]*scale <= 128:
            raise ValueError('invalid validation count')
        points += c[f]*scale
    if not all(math.isfinite(x) and x >= 0 for x in (record['nll'], *record['cumulative'])):
        raise ValueError('invalid objective')
    return points


def trajectory(trace):
    if [r['step'] for r in trace] != list(CHECKS):
        raise ValueError('incomplete trajectory')
    pts = [score(r) for r in trace]
    best = max(range(4, len(pts)), key=lambda i: (pts[i], -trace[i]['nll']))
    denominator = 128*len(FAMILIES)
    reference = sum(pts[2:5])
    stale = 0
    first = None
    resets = []
    for i in range(5, len(pts)):
        now = sum(pts[i-2:i+1])
        if 200*(now-reference) >= 3*denominator:
            reference, stale = now, 0
            resets.append(trace[i]['step'])
        else:
            stale += 1
            if stale == 15 and first is None:
                first = trace[i]['step']
    spread = max(pts[-10:])-min(pts[-10:])
    ranges = {f: max(c)-min(c) for f in FAMILIES if (c := [r['counts'][f] for r in trace[-10:]])}
    return dict(selected=trace[best]['step'], first_plateau=first, resets=resets, stale=stale,
                plateau=stale >= 15, tail_spread_pp=100*spread/denominator, tail_ranges=ranges,
                stable=100*spread <= denominator and all(ranges[f] <= (6 if f in REGRESSION else 3)
                                                        for f in FAMILIES),
                macro_percent=[100*p/denominator for p in pts])


def selection(report):
    if report['parent'] != PARENT_SHA or set(report['traces']) != set(NAMES):
        raise ValueError('wrong parent or fit set')
    summaries, pins = {}, {}
    for name, trace in report['traces'].items():
        summary = summaries[name] = trajectory(trace)
        for route, step in [('early', 5000), ('final', 50000), ('selected', summary['selected'])]:
            pins[f'{route}-{name}.pt'] = trace[step//1000-1]['sha256']
    return summaries, pins


def bundle(folder, monitor, raw, dest):
    torch.set_num_threads(1)
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    parent = json.loads(checked(PARENT, PARENT_SHA))['fit']
    report = json.loads((raw/'fit.json').read_bytes())
    if report['panels'] != json.loads((monitor/'panels.json').read_bytes()):
        raise ValueError('panel mismatch')
    summaries, pins = selection(report)
    match = {}
    for name in NAMES:
        model = initial(int(name[:5]), name[-2:], manifest)
        for r in report['traces'][name]:
            file = raw/f"{name}-{r['step']}.pt"
            checked(file, r['sha256'])
            state = torch.load(file, map_location='cpu', weights_only=True)
            model.load_state_dict(state, strict=True)
            if not all(torch.isfinite(v).all() and v.dtype == torch.float32 for v in state.values()):
                raise ValueError('invalid weights')
            if r['step'] == 5000:
                old = folder/f'C-{name}.pt'
                checked(old, parent['terminal']['C-'+name])
                ref = torch.load(old, map_location='cpu', weights_only=True)
                match[name] = all(torch.equal(v, ref[k]) for k, v in state.items())
    dest.mkdir(exist_ok=False)
    for name in NAMES:
        for route, step in [('early', 5000), ('final', 50000), ('selected', summaries[name]['selected'])]:
            target = dest/f'{route}-{name}.pt'
            shutil.copyfile(raw/f'{name}-{step}.pt', target)
            checked(target, pins[target.name])
    (dest/'pins.json').write_text(json.dumps(pins, sort_keys=True)+'\n')
    (dest/'selection.json').write_text(json.dumps(dict(summaries=summaries, matches=match), sort_keys=True)+'\n')
    print('5k matched:', match, 'selected:', {k: v['selected'] for k, v in summaries.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder', 'monitor', 'raw', 'dest'):
        parser.add_argument(key, type=Path)
    bundle(**vars(parser.parse_args()))
