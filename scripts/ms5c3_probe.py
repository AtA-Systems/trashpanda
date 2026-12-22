"""Fresh role-preserving name substitutions on frozen MS5C.2 readers."""
from collections import Counter
import json
from pathlib import Path
from random import Random
import sys
import time

import torch

from . import ms5c2_data as prior
from .ms5c1_plan import b2, c, pin
from .ms5c1_prepare import encode
from .ms5c2_report import base, load, model, require, write
from .s18_frames import NAMES, STATUS
from hashlib import sha256

REPORT = 'caf7430833054affd877912d6336977edb932de760092748948ea926154490e0'
STEPS = (5000, 25000, 50000, 75000, 100000, 125000, 150000, 175000, 200000)


class Draw:
    def __init__(self, used, seed, seen):
        self.used, self.seen = used, seen
        self.shuffle = Random(seed).shuffle
        self.rng = Random(f'{seed}:{seen}')

    def sample(self, names, size):
        for _ in range(5000):
            people = self.rng.sample(names, size)
            allowed = frozenset((people[0],people[2])) in b2._ALLOWED
            if allowed == self.seen and b2._group(people) not in self.used:
                return people
        raise ValueError('no available group')


def probe():
    used,_ = prior._history()
    for panel in prior.panels():
        used.update(r['group'] for f,rows in panel.items() if f not in prior.REGRESSION for r in rows)
    result = {}
    for f in ('direct','edge','mixed','reconnect'):
        pair = ('AC BD','CA BD') if f=='direct' else c.previous._PAIRS[f]
        for key in ('seen','unseen'):
            draws = Draw(used, f'19017:{f}', key=='seen')
            result[f+'-'+key] = list(c.previous._comparisons(draws, used, f, pair))
        for a,b in zip(result[f+'-seen'],result[f+'-unseen'],strict=True):
            mapping = {}
            for x,y in zip([a['query'],*a['facts']],[b['query'],*b['facts']],strict=True):
                require(all(mapping.setdefault(u,v)==v if u in NAMES else u==v for u,v in zip(x,y,strict=True)))
            require(len(mapping)==len(set(mapping.values())))
            require(tuple(mapping.get(u,u) for u in a['answer'])==b['answer'])
    return result


def count(pred, target, labels):
    ok = pred.eq(target).all(1)
    statuses = {labels.index(STATUS[k][0]):k for k in ('missing','conflict')}
    names = {labels.index(n) for n in NAMES}
    wrong = Counter()
    for code, success in zip(pred.tolist(),ok.tolist()):
        if not success:
            token = code[0] if code[1]==1 else 0
            wrong['name' if token in names else statuses.get(token,'other')] += 1
    return dict(pairs=int(ok.view(-1,2).all(1).sum()), mask=''.join(map(str,ok.int().tolist())), wrong=dict(wrong))


@torch.inference_mode()
def run(folder,dest):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    old = json.loads(base.checked(Path('reports/cognition/ms5c2.json'), REPORT))
    labels = json.loads(base.checked(folder/'train/manifest.json',base.MANIFEST))['labels']
    index = {x:i for i,x in enumerate(labels)}
    panel = probe()
    groups = sorted({r['group'] for rows in panel.values() for r in rows})
    require(len(groups)==512)
    batches = {k:encode(rows,index,sha256()) for k,rows in panel.items()}
    results = {}
    for seed in base.SEEDS:
        name = f'decay-{seed}'
        system = model(folder,name)
        core = system.parts['core'].eval()
        trace = results[name] = {}
        for row in old['fit']['traces'][name]:
            if row['step'] not in STEPS:
                continue
            load(folder,core,name,row)
            cells = trace[str(row['step'])] = {}
            for key,(fields,target) in batches.items():
                pred = base.canonical_ids(base.argmax(core(system.codec.events(fields))), len(labels))
                cells[key] = count(pred,target,labels)
                exposure = Counter()
                for r,flag in zip(panel[key],cells[key]['mask']):
                    for i in (1,4):
                        exposure[(r['query'][i],flag)] += 1
                cells[key]['names'] = {n:[exposure[n,'0'],exposure[n,'1']] for n in NAMES}
    write(dest,dict(parent=REPORT,panel=pin(panel),groups=groups,results=results,
                    torch=str(torch.__version__),seconds=time.monotonic()-start))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
