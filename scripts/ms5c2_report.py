"""MS5C.2: lock trajectories before CPU readout; replay from exact assignment masks."""
import io
import json
import math
from pathlib import Path
import sys
import time

import torch

from .train_ms5c2 import ARMS, INTERVAL, N, PREFIX, base, measure, rate
from .ms5c1_monitor import _drops, _points
from .ms5c1_report import UNITS


def require(condition):
    if not condition:
        raise ValueError('inconsistent MS5C.2 observations')


def score(row, exposure):
    masks = row['masks']
    require(set(masks) == set(UNITS) and set(exposure) == {k for k,n in UNITS.items() if n == 64})
    counts = {}
    strata = {k: [0, 0] for k in ('unseen', 'partial', 'seen')}
    for k, mask in masks.items():
        require(len(mask) == UNITS[k] and not set(mask)-set('01'))
        counts[k] = mask.count('1')
        if k in exposure:
            for flag, code in zip(mask, exposure[k], strict=True):
                require(code in '012')
                pair = strata[('unseen', 'partial', 'seen')[int(code)]]
                pair[0] += int(flag)
                pair[1] += 1
    points = _points(dict(row, counts=counts), row['step'], UNITS)
    return dict(step=row['step'], counts=counts, macro=100*points/2048, exposure=strata,
                comparisons=sum(counts[k] for k in exposure), retention=sum(counts[k] for k in base.REGRESSION))


def summarize(trace, arm, exposure):
    require([r['step'] for r in trace] == list(range(INTERVAL,N+1,INTERVAL)))
    for r in trace:
        require(r['lr'] == torch.tensor(rate(arm,r['step'])).item() and len(r['sha256']) == 64
                and all(math.isfinite(x) and x >= 0 for x in r['cumulative']))
    curve = [score(r, exposure) for r in trace]
    best = min(range(len(trace)), key=lambda i: (-curve[i]['macro'], trace[i]['nll'], trace[i]['step']))
    tail = curve[-10:]
    spread = max(r['macro'] for r in tail) - min(r['macro'] for r in tail)
    ranges = {k: max(r['counts'][k] for r in tail)-min(r['counts'][k] for r in tail) for k in UNITS}
    stable = spread <= 1 and all(v <= (3 if UNITS[k] == 64 else 6) for k,v in ranges.items())
    return dict(selected=trace[best]['step'], spread=spread, ranges=ranges, stable=stable,
                drops=_drops(curve, UNITS), late_drops=_drops(tail, UNITS), curve=curve)


def selection(fit, inventory):
    require(fit['hardware']=='Tesla T4' and 0 < fit['seconds'] <= 2400 and fit['panels']==inventory['panels'])
    traces = fit['traces']
    require(set(traces)==set(fit['initial'])=={f'{a}-{s}' for a in ARMS for s in base.SEEDS})
    for seed in base.SEEDS:
        left, right = (f'{a}-{seed}' for a in ARMS)
        require(fit['initial'][left] == fit['initial'][right])
        for a,b in zip(traces[left][:10], traces[right][:10], strict=True):
            require({k:v for k,v in a.items() if k!='sha256'} == {k:v for k,v in b.items() if k!='sha256'})
    return {k:summarize(rows, k.split('-')[0], inventory['validation']) for k,rows in traces.items()}


def read(path):
    return json.loads(path.read_bytes())


def write(path, result):
    with path.open('x') as f:
        json.dump(result, f, sort_keys=True, allow_nan=False)
        f.write('\n')


def model(folder, name):
    manifest = json.loads(base.checked(folder/'train/manifest.json', base.MANIFEST))
    return base.System('categorical', int(name.split('-')[1]), manifest, None)


def load(folder, core, name, row):
    path = folder/'raw'/f"{name}-{row['step']}.pt"
    state = torch.load(io.BytesIO(base.checked(path,row['sha256'])), weights_only=True, map_location='cpu')
    require(all(x.dtype==torch.float32 and torch.isfinite(x).all() for x in state.values()))
    core.load_state_dict(state, strict=True)


def lock(folder):
    torch.set_num_threads(1)
    fit = read(folder/'raw/fit.json')
    locked = selection(fit, read(folder/'inventory.json'))
    prefix = {}
    for name, trace in fit['traces'].items():
        core = model(folder, name).parts['core']
        require(base.fingerprint(core)==fit['initial'][name])
        for row in trace:
            load(folder, core, name, row)
            if row['step'] <= PREFIX+INTERVAL:
                key = name.split('-')[1],row['step']
                fp = base.fingerprint(core)
                if key in prefix:
                    require((fp == prefix[key]) == (row['step'] <= PREFIX))
                prefix[key] = fp
    write(folder/'locked.json', locked)
    print('240 verified checkpoints', {k:v['selected'] for k,v in locked.items()})


def steps(summary):
    return sorted({PREFIX, N, summary['selected']})


def verify(report):
    inv = report['inventory']
    locked = selection(report['fit'], inv)
    require(locked==report['locked'] and set(locked)==set(report['confirmation']))
    for name, summary in locked.items():
        records = report['confirmation'][name]
        require([r['step'] for r in records]==steps(summary))
        for row in records:
            require(row['result']==score(row, inv['confirmation']))
            if row['step']==PREFIX:
                require(row==report['confirmation']['fixed-'+name.split('-')[1]][0])
    print('verified selections, validation curves and confirmation counts')


def evaluate(folder, output):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    fit, inv, locked = (read(folder/p) for p in ('raw/fit.json','inventory.json','locked.json'))
    require(locked == selection(fit, inv))
    test = torch.load(io.BytesIO(base.checked(folder/'confirmation.pt',inv['test'])), weights_only=True)
    results = {}
    for name, summary in locked.items():
        system = model(folder, name)
        system.net = system.parts['core']
        results[name] = []
        for step in steps(summary):
            load(folder, system.net, name, fit['traces'][name][step//INTERVAL-1])
            row = dict(step=step, **measure(system, test))
            row['result'] = score(row, inv['confirmation'])
            results[name].append(row)
    report = dict(fit=fit, inventory=inv, locked=locked, confirmation=results,
                  cpu_seconds=time.monotonic()-start, cpu_torch=str(torch.__version__))
    write(output, report)
    verify(read(output))


if __name__ == '__main__':
    action, *args = sys.argv[1:]
    if action=='verify':
        verify(read(Path(args[0])))
    else:
        {'lock':lock, 'evaluate':evaluate}[action](*map(Path,args))
