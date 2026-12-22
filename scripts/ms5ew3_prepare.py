"""CPU-only prospective W3 data lock and independent full-input audit."""
import gc
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from . import ms5ew2_prepare as w2, ms5ew3_data as data, ms5ew_capacity as capacity
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_data import require
from .s18b_prepare import digest

SOURCES = sorted(set(capacity.FILES + w2.FILES + w2.prior.FILES + [
    'scripts/ms5ew3_prepare.py','scripts/ms5ew3_data.py','tests/test_ms5ew3_data.py',
    'docs/experiments/cognition-ms5ew3.md','docs/experiments/cognition-ms5ew3-data.md']))
RUN = ['scripts/ms5ew3_fit.py','scripts/ms5ew3_eval.py','scripts/train_ms5ew3.py',
       'scripts/ms5ew3_report.py','tests/test_ms5ew3_fit.py','tests/test_ms5ew3_eval.py',
       'tests/test_train_ms5ew3.py','docs/experiments/cognition-ms5ew3-run.md']
PURPOSES = ('preflight','train','validation','confirmation')


def hashes(paths):
    return {name:digest(Path(name).read_bytes()) for name in paths}


def tensors(batch):
    return {name:dict(shape=list(t.shape),sha=w2.gpu.tensor_hash(t)) for name,t in batch.items()}


def check_visible(batch,owners,purpose):
    """Check all distinct initial records via color multiplicities and room start.

    A sufficient separator for W0 L-geometry. Verify components without using
    the candidate enumeration or the names of the objects to separate them.
    """
    xs=batch['inputs']
    require(xs.shape==(1737120,75) and xs.dtype==torch.uint8,'input shape')
    require(batch['expected'].shape==(len(xs),6) and batch['edit'].numel()==len(xs),'annotation shape')
    edges = []
    for n in (4768,4768,4032):
        edges.extend([4*n]*32)
    start=0
    rooms = {w2.s.INDEX[f'r{i}']:i for i in range(8)}
    colors = {w2.s.INDEX[f'c{i}']:i for i in range(8)}
    here=set()
    for count in edges:
        observed=set()
        # Inspect the actual unpadded payload at every change of initial grid.
        v=xs[start:start+count,:64].numpy()
        active=np.r_[True,(v[1:]!=v[:-1]).any(1)]
        for flat in v[active]:
            records=flat.reshape(8,8)[:6]
            pair={rooms[i] for i in records[:,5]}
            a,b=sorted(pair)
            require((b-a)%2==1,'room pair')
            keys={(int(r[2]),colors[r[3]]) for r in records}
            require(len(keys)==3,'keys')
            one,two=sorted({c for o,c in keys},key=lambda c:sum(x==c for _,x in keys))
            observed.add((two,one,a if b-a<4 else b))
        require(len(observed)==1 and not (observed & (owners|here)),'component overlap')
        here.update(observed)
        start+=count
    owners.update(here)
    require(len(here)==96 and len(xs)-start==416 and not xs[start:,:56].any(),'bare controls')
    return dict(purpose=purpose,components=len(here),invariants=pin(sorted(here)),unique=len(batch['unique']))


def prepare(root):
    plan=read(root/'design.json')
    require(plan['sources']==hashes(SOURCES),'design changed')
    write(root/'draw-started.json',dict(lock=pin(plan)))
    old=w2.archive()
    seeds = {str(seed):w2.prior.init(seed) for seed in w2.gpu.SEEDS}
    weights = {k:w2.gpu.fingerprint(m) for k,m in seeds.items()}
    require(weights==old['plan']['weights'],'weight mismatch')
    rows=list(w2.s.schedule())
    modelpack=dict(models={k:v.state_dict() for k,v in seeds.items()},
                   probes=w2.probes(rows),renamed=w2.probes([r.renamed() for r in rows]))
    public=root/'public'
    public.mkdir()
    sealed=root/'sealed'
    sealed.mkdir(mode=0o700)
    torch.save(modelpack,public/'init.pt')
    del old,modelpack,rows,seeds
    gc.collect()
    checks={}
    owners=set()
    for purpose in PURPOSES:
        batch=data.build(purpose)
        info=check_visible(batch,owners,purpose)
        info['fields']=tensors(batch)
        if purpose=='train':
            stream,ledger=data.practice(batch)
            require(stream.shape==(200000,24,72) and stream.dtype==torch.uint8,'training shape')
            write(root/'practice.json',ledger)
            info['ledger']=pin(ledger)
            info['practice']=w2.gpu.tensor_hash(stream)
            torch.save(stream,public/'train.pt')
            del stream
        else:
            torch.save(batch,(sealed if purpose=='confirmation' else public)/(purpose+'.pt'))
        print(purpose,info['components'],info['unique'],flush=True)
        checks[purpose]=info
        write(root/(purpose+'-pins.json'),info)
        del batch
        gc.collect()
    require(len(owners)==384,'disjointness')
    write(root/'data.json',dict(design=pin(plan),checks=checks,weights=weights,meta=w2.META,
        files={p.name:digest(p.read_bytes()) for p in sorted(public.iterdir())},
        sealed=digest((sealed/'confirmation.pt').read_bytes())))


def freeze(root):
    design=read(root/'design.json')
    inventory=read(root/'data.json')
    require(inventory['design']==pin(design) and design['sources']==hashes(SOURCES),'design drift')
    for name,h in inventory['files'].items():
        require(digest((root/'public'/name).read_bytes())==h,'input drift')
    require(digest((root/'sealed/confirmation.pt').read_bytes())==inventory['sealed'],'sealed drift')
    require(pin(read(root/'practice.json'))==inventory['checks']['train']['ledger'],'practice drift')
    sources={**design['sources'],**hashes(RUN)}
    plan=dict(inventory=inventory,sources=sources,seconds=10800,seeds=list(w2.gpu.SEEDS),
              updates=200000,interval=5000,validation_width=1024)
    write(root/'freeze.json',plan)
    print(pin(plan))


if __name__=='__main__':
    torch.set_num_threads(1)
    action,folder=sys.argv[1:]
    root=Path(folder)
    if action=='design':
        config=dict(sources=hashes(SOURCES),torch=str(torch.__version__),python=platform.python_version(),numpy=np.__version__)
        root.mkdir(exist_ok=False,parents=True)
        write(root/'design.json',config)
        print(pin(config))
    elif action=='prepare':
        prepare(root)
    elif action=='freeze':
        freeze(root)
    else:
        raise SystemExit('design|prepare|freeze DEST')
