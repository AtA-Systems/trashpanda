"""Portable reduction of pre-argmax margins and raw field predictions. No model calls."""
from collections import Counter, defaultdict
import gzip
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

from . import ms5e2_context as run
from .ms5e2_language_report import canonical, resolve
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_data import require
from .s18b_prepare import digest


def paired(pairs):
    pairs = list(pairs)
    transitions = Counter(str(int(a[0]))+str(int(b[0])) for a,b in pairs)
    delta = [b[1]-a[1] for a,b in pairs]
    return dict(n=len(pairs), wrong=transitions, mean_delta=mean(delta), median_delta=median(delta),
                increased=sum(x>0 for x in delta))


def cell(obs, rows, offsets, labels, plan, archive, lang, seed, old_index):
    size = len(rows)
    require(len(obs)==size+128 and all(len(o)==5 and all(math.isfinite(m) for m in o[1:]) for o in obs), 'payload')
    ref = [obs[i] for i in plan['control']]
    ctrl = obs[size:size+64]+obs[size+64:][::-1]
    checks = dict(changed_ids=sum(x[0]!=y[0] for x,y in zip(ref*2,ctrl)),
                  max_abs=max(abs(x-y) for a,b in zip(ref*2,ctrl) for x,y in zip(a[1:],b[1:])))
    old = archive['raw'][seed][lang]['passage']
    checks['reordered_differences'] = sum(x!=y for x,y in zip(ctrl[:64],ctrl[64:]))
    anchors = {i:dict(identical=old[i]==obs[j][0], margins=obs[j][1:])
               for i,j in zip(run.ANCHORS,plan['anchors'],strict=True)}
    grids = canonical([o[0] for o in obs[:size]],labels,False)
    stats, margins, effects = defaultdict(Counter),defaultdict(list),defaultdict(list)
    by, failures = {},[]
    for i,((key,gold),grid) in enumerate(zip(rows,grids,strict=True)):
        frame,n,p,pos,order,a,c = key
        actual = tuple(x for x in grid if x[0])
        wrong = Counter(actual)!=Counter(gold)
        sign = grid[pos-1][6] != '+'
        diff = [(j+1,k,u,v) for j,(x,y) in enumerate(zip(gold,grid))
                for k,(u,v) in enumerate(zip(x,y)) if u!=v]
        changes = []
        for item in sorted({x[2:4] for x in gold}):
            q = run.b.parent.query(item)
            u,v = resolve(gold,q),resolve(actual,q)
            if u!=v:
                changes.append((item,u,v))
        status = 'old' if gold in old_index else 'additional'
        if wrong or diff or changes:
            failures.append(dict(i=i,key=key,diff=diff,answers=changes,margins=obs[i][1:],original=old_index.get(gold)))
        by[key] = (sign,obs[i][1])
        tags = ['all',status,f'position{pos}',order,str(frame),f'{a}/{c}',f'start{offsets[i]}',
                f'{pos}/{order}', 'target_'+a, 'repeated' if a==c else 'distinct']
        if pos==5 and order=='base' and a==c=='notebook':
            tags.append('base5both')
            if frame in run.FRAMES[:2]:
                tags.append('base5both_suffix')
        for tag in tags:
            stats[tag].update(rows=1,wrong=wrong,ordered=actual!=gold,sign=sign,place=grid[pos-1][5]!=p,
                              answers=len(changes),dispatch=sum((u==(run.b.MISSING,))!=(v==(run.b.MISSING,)) for _,u,v in changes))
            margins[tag].append(obs[i][1])
        if frame in run.FRAMES[:2] and order=='base' and pos in (4,5):
            effects[frame,p,pos,a,c,offsets[i]].append((n,by[key],i))
    paired_axes = defaultdict(list)
    for (frame,n,p,pos,order,a,c),value in by.items():
        alt = 'blanket' if frame in run.FRAMES[:2] else 'towel'
        if a=='notebook':
            paired_axes['target_to_alt'].append((value,by[frame,n,p,pos,order,alt,c]))
        if c=='notebook':
            paired_axes['other_to_alt'].append((value,by[frame,n,p,pos,order,a,alt]))
        if a==c=='notebook':
            paired_axes['both_to_alt'].append((value,by[frame,n,p,pos,order,alt,alt]))
        if pos==5:
            for j in (3,4):
                paired_axes[f'5to{j}'].append((value,by[frame,n,p,j,order,a,c]))
        if order=='base':
            for j in ('12','16'):
                paired_axes['base_to_'+j].append((value,by[frame,n,p,pos,j,a,c]))
    discordant, ranges = [],[]
    for values in effects.values():
        if len(values)<2:
            continue
        scores = [v[1] for _,v,_ in values]
        ranges.append(max(scores)-min(scores))
        for (_,a,i),(_,b,j) in combinations(values,2):
            if a[0]!=b[0]:
                discordant.append([i,j])
    context = dict(groups=len(ranges),median_span=median(ranges),max_span=max(ranges),
                   pairs=sum(len(v)*(len(v)-1)//2 for v in effects.values()), discordant=discordant)
    for tag,v in margins.items():
        stats[tag]['mean_margin'] = mean(v)
    return dict(control=checks,anchors=anchors,stats=stats,failures=failures,context=context,
                paired={k:paired(v) for k,v in paired_axes.items()})


def replay(path):
    payload = path.read_bytes()
    saved = json.loads(gzip.decompress(payload))
    plan,rows,_,offsets,archive,old = run.prepare()
    plan['runtime'] = saved['plan']['runtime']
    require(pin(plan)==saved['freeze']==pin(saved['plan']) and 0<saved['seconds']<=plan['seconds_cap'], 'plan')
    original = {x:i for i,(_,x) in enumerate(run.g.panel()[0])}
    cells = {}
    for seed in map(str,run.g.SEEDS):
        for lang in run.g.LANGS:
            k = seed+'-'+lang
            cells[k] = cell(saved['raw'][k],rows,offsets[lang],old['labels'],plan,archive,lang,seed,original)
    require(set(cells)==set(saved['raw']), 'cells')
    return dict(sha=digest(payload), freeze=saved['freeze'],seconds=saved['seconds'],runtime=plan['runtime'],cells=cells)


if __name__=='__main__':
    raw,out = map(Path,sys.argv[1:])
    result = replay(raw)
    if out.exists():
        require(pin(read(out))==pin(result),'reduction drift')
    else:
        write(out,result)
    print(result['sha'], {k:v['stats']['all']['wrong'] for k,v in result['cells'].items()})
