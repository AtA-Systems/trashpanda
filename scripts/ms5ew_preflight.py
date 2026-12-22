"""MS5E.W1: cost-capped CPU implementation screen. Never update weights."""
from collections import Counter
import gzip
import json
from pathlib import Path
import platform
import resource
import sys
import time

import torch

from trashpanda.cognition.lookup import Initial, Lookup, execute
from trashpanda.cognition.tool_core import ToolCore, decisions
from . import ms5ew_sandbox as s
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_data import require
from .run_ms5a import fingerprint, checked
from .s18b_prepare import digest

SEEDS = (18001,18002,18003)
SIZES = {'same_object':4768,'bare':13,'same_color':4768,'absent':4032}
LIMIT = 240
MAX_RSS = 1536*1024  # Linux ru_maxrss, KiB
FILES = ['src/trashpanda/cognition/tool_core.py','docs/experiments/cognition-ms5ew1.md',
         'scripts/ms5ew_preflight.py','scripts/ms5ew_sandbox.py','scripts/ms5ew_verify.py',
         'scripts/ms5c1_plan.py','scripts/ms5c2_report.py','scripts/run_ms5a.py','scripts/s18b_prepare.py',
         'tests/test_tool_core.py','tests/test_ms5ew_preflight.py']


def plan_for(rows):
    prior = '94a0164dde6676c29f4c48b1b47dc873930f85dfa5d924bba4220c9585bf0b4b'
    sources = json.loads(checked(Path('reports/cognition/ms5ew-capacity.json'),prior))['sources']
    for path,sha in sources.items():
        checked(Path(path),sha)
    sources.update({p:digest(Path(p).read_bytes()) for p in FILES})
    require(len(rows)==sum(SIZES.values()) and sum(r.expected[0] for r in rows)==12557,'schedule')
    return dict(prior=prior,sources=sources,panel=s.schedule_hash(rows),labels=pin(s.LABELS),
                archive=s.HASH,batch=64,seconds=LIMIT,rss_kib=MAX_RSS,sizes=SIZES,seeds=list(SEEDS))


def panels(rows):
    start = 0
    for family,size in SIZES.items():
        yield family,rows[start:start+size]
        start += size


def controls(rows):
    chosen = {}
    for family,group in panels(rows):
        for r in group:
            chosen.setdefault((family,r.version),r)
    return list(chosen.values())


def init(seed):
    torch.manual_seed(seed)
    model = ToolCore().eval().requires_grad_(False)
    require(sum(p.numel() for p in model.parameters())==294008,'architecture')
    return model


def same(a,b):
    return all(torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
               for x,y in zip(a,b,strict=True))


def isolation(model,rows):
    sample = controls(rows)
    turns = [(r,Initial()) for r in sample]+[(r,r.dispatch(r.request)) for r in sample if r.expected[0]]
    require(len(turns)<=64,'control width')
    cases,states = map(list,zip(*turns))
    x = s.wire(cases)
    logits = model.predict(x,states)
    actions = decisions(logits)
    rev = model.predict(s.wire(cases[::-1]),states[::-1])
    require(same(logits,[t.flip(0) for t in rev]),'reordering')
    renamed = [r.renamed() for r in cases]
    other = model.predict(s.wire(renamed),[new.dispatch(new.request) if type(st) is not Initial else st
                                          for new,st in zip(renamed,states)])
    require(same(logits[:3],other[:3]),'renaming logits')
    for a,b in zip(actions,decisions(other),strict=True):
        expected = Lookup(*(s.REVERSE.get(k,k) for k in (a.object_id,a.color_id))) if type(a) is Lookup else a
        require(expected==b,'renaming decision')
    for i,(r,state) in enumerate(turns):
        solo = model.predict(s.wire([r]),[state])
        require(same(solo,[t[i:i+1] for t in logits]),'isolation')
    parity = {}
    for shadow in (False,True):
        batched = s.batches(sample,model,shadow)
        for row,(trace,_) in zip(sample,batched,strict=True):
            def policy(wire,state):
                return s.scripted(wire,[state])[0] if shadow else model.step(wire,state)
            scalar = execute(s.wire([row]),policy,row.dispatch,s.DOMAIN)
            require(trace==scalar,'E.1 scalar parity')
        parity['control' if shadow else 'actual'] = pin(batched)
    return dict(turns=len(turns),requests=len(sample),parity=parity,
                hashes=[digest(x.contiguous().numpy().tobytes()) for x in logits])


def budget(start):
    require(time.monotonic()-start<LIMIT,'time cap')
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=MAX_RSS,'memory cap')


@torch.inference_mode()
def measure(model,rows,start,folder,seed):
    out = dict(isolation=isolation(model,rows),runs={})
    for name in ('actual','control'):
        groups = out['runs'][name] = {}
        for family,group in panels(rows):
            observations,timing = [],Counter()
            tick = time.monotonic()
            try:
                for i in range(0,len(group),64):
                    budget(start)
                    observations.extend(s.batches(group[i:i+64],model,name=='control',timing))
            finally:
                groups[family] = dict(seconds=time.monotonic()-tick,observations=observations,**timing)
                write(folder/f'{seed}-{name}-{family}.json',groups[family])
    return out


def main():
    action,folder = sys.argv[1:]
    require(action in ('freeze','run'),'usage: freeze|run DEST')
    folder = Path(folder)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    rows = list(s.schedule())
    plan = plan_for(rows)
    models = {str(seed):init(seed) for seed in SEEDS}
    plan['weights'] = {k:pin(fingerprint(m)) for k,m in models.items()}
    plan['runtime'] = [platform.machine(),platform.python_version(),str(torch.__version__),torch.get_num_threads()]
    print(pin(plan),plan['weights'],flush=True)
    if action=='freeze':
        folder.mkdir(exist_ok=False)
        write(folder/'freeze.json',plan)
        return
    require(read(folder/'freeze.json')==plan,'freeze drift')
    write(folder/'started.json',dict(freeze=pin(plan),start=time.time()))
    start = time.monotonic()
    raw = {}
    for seed,model in models.items():
        raw[seed] = measure(model,rows,start,folder,seed)
        raw[seed]['after'] = pin(fingerprint(model))
        write(folder/(seed+'.json'),raw[seed])
        require(raw[seed]['after']==plan['weights'][seed],'model drift')
        budget(start)
        print(seed,time.monotonic()-start,flush=True)
    receipt = dict(plan=plan,freeze=pin(plan),raw=raw,seconds=time.monotonic()-start,
                   rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (folder/'raw.json.gz').open('xb') as fh:
        fh.write(gzip.compress(json.dumps(receipt,sort_keys=True,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
