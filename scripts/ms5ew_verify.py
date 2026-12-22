"""Portable E.W1 receipt reduction: replay transport from recorded decisions, no neural forward."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import sys

import torch

from trashpanda.cognition.lookup import Finish, Lookup, execute
from . import ms5ew_preflight as run
from .lookup_audit import check_transport
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_data import require
from .s18b_prepare import digest

s = run.s


def expected(row):
    call,reply,target = row.expected
    actions,responses = [],[]
    if call:
        actions.append(dict(kind='lookup',object=row.request.object_id,color=row.request.color_id))
        responses.append(dict(kind='miss') if not reply else
                         dict(kind='hit',object=reply[0],color=reply[1],room=reply[2]))
    actions.append(dict(kind='finish',ids=[target,1,0,0,0]))
    return dict(actions=actions,responses=responses,error=None,core_calls=1+int(call),lookups=int(call))


def action(item):
    if item['kind']=='finish':
        return Finish(tuple(item['ids']))
    require(item['kind']=='lookup','unknown action')
    return Lookup(item['object'],item['color'])


def block(group,data,mode):
    stats = Counter(requests=len(group))
    require(0<data['network_seconds']<=data['seconds'] and math.isfinite(data['seconds']),'clock')
    obs = data['observations']
    require(len(obs)==len(group),'partial')
    lanes = 0
    for i in range(0,len(group),64):
        part = group[i:i+64]
        events = s.wire(part)
        called = False
        for j,row in enumerate(part):
            trace,proposals = obs[i+j]
            check_transport(trace,s.DOMAIN)
            require(len(proposals)==trace['core_calls'],'observation count')
            for item in proposals:
                require(s.pack(action(item))==item,'proposal')
            if mode=='actual':
                require(proposals==trace['actions'],'overridden action')
            else:
                require(trace==expected(row),'scripted workload drift')
            steps = iter(map(action,trace['actions']))
            wire = s.Slots(events.values[j:j+1],events.valid[j:j+1])
            scalar = execute(wire,lambda w,st: next(steps),row.dispatch,s.DOMAIN)
            require(scalar==trace,'E.1 trace mismatch')
            stats[trace['error'] or 'accepted'] += 1
            stats['core_calls'] += trace['core_calls']
            stats['lookups'] += trace['lookups']
            called |= bool(trace['lookups'])
        lanes += 64*(1+int(called))
    require(lanes==data['lanes'],'padding accounting')
    return dict(**stats,lanes=lanes,seconds=data['seconds'],network_seconds=data['network_seconds'])


@torch.inference_mode()
def replay(path,logs=None):
    raw = path.read_bytes()
    receipt = json.loads(gzip.decompress(raw))
    rows = list(s.schedule())
    plan = run.plan_for(rows)
    original = receipt['plan']
    plan.update(runtime=original['runtime'],weights=original['weights'])
    require(plan==original and pin(plan)==receipt['freeze'],'freeze drift')
    require(0<receipt['seconds']<=run.LIMIT and 0<receipt['rss_kib']<=run.MAX_RSS,'budget')
    require(set(receipt['raw'])==set(plan['weights'])==set(map(str,run.SEEDS)),'starts')
    if logs:
        require(read(logs/'freeze.json')==plan and read(logs/'started.json')['freeze']==pin(plan),'custody')
    results = {}
    for seed,cell in receipt['raw'].items():
        if logs:
            require(read(logs/f'{seed}.json')==cell,'seed log drift')
        require(cell['after']==plan['weights'][seed],'weight drift')
        control = cell['isolation']
        require(control['requests']==28 and control['turns']==52 and len(control['hashes'])==4,'checks')
        require(set(cell['runs'])=={'actual','control'},'modes')
        result = results[seed] = {}
        for mode,groups in cell['runs'].items():
            require(set(groups)==set(run.SIZES),'families')
            stats = {}
            for fam,part in run.panels(rows):
                if logs:
                    require(read(logs/f'{seed}-{mode}-{fam}.json')==groups[fam],'block log drift')
                stats[fam] = block(part,groups[fam],mode)
            total = Counter()
            for group in stats.values():
                total.update(group)
            result[mode] = dict(groups=stats,total=total)
            if mode=='control':
                require(total['core_calls']==26138 and total['lookups']==12557,'crossing drift')
                result[mode]['projection'] = {k:sum((32 if f=='bare' else 128)*v[k] for f,v in stats.items())
                                              for k in ('requests','core_calls','seconds','network_seconds','lanes')}
                require(result[mode]['projection']['core_calls']==3343168,'estimate drift')
    return dict(raw=digest(raw),freeze=pin(plan),seconds=receipt['seconds'],rss_kib=receipt['rss_kib'],
                weights=plan['weights'],runtime=plan['runtime'],results=results)


if __name__=='__main__':
    torch.set_num_threads(1)
    raw,out,*local = map(Path,sys.argv[1:])
    result = replay(raw,*local)
    if out.exists():
        require(read(out)==result,'report drift')
    else:
        write(out,result)
    print(result['raw'],result['seconds'],result['rss_kib'])
    for seed,x in result['results'].items():
        print(seed,x['actual']['total'],x['control']['total'],x['control']['projection'])
