"""MS5C.3: verify matched initializations and lock before clean confirmation."""
import io
import json
from pathlib import Path
import sys
import time

import torch

from .ms5c2_report import load, read, require, score, steps, summarize, write
from .train_ms5c3 import ARMS, INTERVAL, architecture, base, measure


def selection(fit, inventory):
    require(fit['hardware']=='Tesla T4' and 0 < fit['seconds'] <= 2400 and fit['panels']==inventory['panels'])
    traces = fit['traces']
    require(set(traces)==set(fit['initial'])=={f'{a}-{s}' for a in ARMS for s in base.SEEDS})
    for seed in base.SEEDS:
        a,b,c = (fit['initial'][f'{arm}-{seed}'] for arm in ARMS)
        require(a==b and set(c)-set(a)=={'match.weight'} and a=={k:v for k,v in c.items() if k!='match.weight'})
    return {k:summarize(rows, 'decay', inventory['validation']) for k,rows in traces.items()}


def model(folder, name):
    manifest = json.loads(base.checked(folder/'train/manifest.json', base.MANIFEST))
    return base.System(architecture(name.split('-')[0]), int(name.split('-')[1]), manifest, None)


def lock(folder):
    torch.set_num_threads(1)
    fit = read(folder/'raw/fit.json')
    locked = selection(fit, read(folder/'inventory.json'))
    for name, trace in fit['traces'].items():
        core = model(folder, name).parts['core']
        require(base.fingerprint(core)==fit['initial'][name])
        for row in trace:
            load(folder, core, name, row)
    write(folder/'locked.json', locked)
    print('360 verified checkpoints', {k:v['selected'] for k,v in locked.items()})


def verify(report):
    inv = report['inventory']
    locked = selection(report['fit'], inv)
    require(locked==report['locked'] and set(locked)==set(report['confirmation']))
    for name, summary in locked.items():
        records = report['confirmation'][name]
        require([r['step'] for r in records]==steps(summary))
        for row in records:
            require(row['result']==score(row, inv['confirmation']))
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
