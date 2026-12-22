"""MS5C.4 Option A: count paired successes and rederive every gate from raw-item masks."""
import json
import math
from pathlib import Path
import re
import sys

import torch

from . import ms5c1_reduce as old
from .ms5c2_report import read, write
from .ms5c4_eval import BLOCKS, PANEL, ROUTES, restore_panel, selected
from .run_ms5a import MANIFEST, checked
from .s18b_schema import SEEDS, canonical_ids

require, keys = old.require, old.keys
PAIRED = (*old.COMPARISONS,'singles')


def interval(k,n):
    z = 1.95996398454
    width = z*math.sqrt(k*(1-k/n) + z*z/4)
    return [round(100*(k+z*z/2+sign*width)/(n+z*z),2) for sign in (-1,1)]


def observations(raw, rows, labels):
    keys(raw,ROUTES)
    rows = [{k:r[k] for k in ('facts','query','answer','text')} for r in rows]
    index = {s:i for i,s in enumerate(labels)}
    targets = [[*(index[s] for s in r['answer']),1,*([0]*(4-len(r['answer'])))] for r in rows]
    result = {}
    for route,obs in raw.items():
        keys(obs, ('gold',*old.LANGS))
        require(all(len(seq)==len(rows) for seq in obs.values()), 'incomplete rows')
        codes = list(obs['gold'])
        for lang in old.LANGS:
            for i,item in enumerate(obs[lang]):
                base = raw['original'][lang][i]['grid']
                expected = [[0]*8]*7 + base[-1:] if route=='query_only' else base
                require(item['grid']==expected and item['overflow'] is False, 'partner drift or incorrect ablation')
                require(len(expected)==8 and all(len(rec)==8 and all(0<=x<len(labels) for x in rec)
                                                for rec in expected), 'malformed event')
                keys(item['text'],old.LANGS)
                if not any(item['codes']):
                    require(all(x is None for x in item['text'].values()), 'rescued invalid answer')
                codes.append(item['codes'])
        ids = torch.tensor(codes)
        require(ids.shape==(3*len(rows),5) and torch.equal(ids,canonical_ids(ids,len(labels))), 'invalid codes')
        require(route!='blank' or not ids.any(), 'invalid blank control')
        vectors,errors = old.score(obs,rows,labels,targets)
        result[route] = dict(masks={k:''.join(str(int(b)) for b in v) for k,v in vectors.items()},errors=errors)
    return result


def units(family,mask):
    require(len(mask)==(44 if family=='singles' else 128) and not set(mask)-set('01'), 'invalid mask')
    bits = [x=='1' for x in mask]
    if family in PAIRED:
        return [a and b for a,b in zip(bits[::2],bits[1::2],strict=True)]
    return bits


def reduce_family(family,obs,scope):
    keys(obs,ROUTES)
    cells = {}
    for route in ROUTES:
        row = obs[route]
        masks = row['masks']
        keys(masks,old.ALL)
        keys(row['errors'],old.OUTPUTS)
        flags = {k:units(family,m) for k,m in masks.items()}
        n = len(flags['gold'])
        for lang in old.LANGS:
            for op,a,b in [('both','en','es'),('joint','facts','query')]:
                x,y,z = (masks[lang+'_'+s] for s in (a,b,op))
                require(z==''.join(min(i,j) for i,j in zip(x,y,strict=True)), 'invalid joint mask')
        for k,err in row['errors'].items():
            keys(err,old.ERRORS)
            wrong = masks[k].count('0')
            for v in err.values():
                old.bounded(v,wrong)
            unsupported = err['conflict_error']+err['missing_error']
            require(err['unsupported_assertion']<=unsupported and unsupported+err['false_refusal']<=wrong,
                    'error accounting')
        counts = {k:sum(v) for k,v in flags.items()}
        cell = cells[route] = dict(counts=counts, n=n, strata={},
            wilson95={k:interval(v,n) for k,v in counts.items()})
        if family=='scope':
            for level in ('equal','unequal'):
                cell['strata'][level] = {k:sum(b for b,s in zip(v,scope,strict=True) if s==level)
                                         for k,v in flags.items()}
        if route!='original':
            changes = cell['vs_original'] = {}
            for k,v in flags.items():
                prior = obs['original']['masks'][k]
                if k in old.FIELDS and route!='query_only':
                    require(masks[k]==prior,'partner mismatch')
                pairs = list(zip(units(family,prior),v,strict=True))
                changes[k] = [sum(a and not b for a,b in pairs),sum(b and not a for a,b in pairs)]
    return cells


def decision(families,route):
    flags = old.decision(families,route)
    flags['singles'] = all(families['singles'][route]['counts'][k]==22 for k in old.GATED)
    return flags


def summarize(observations_,scope):
    keys(observations_,BLOCKS)
    require(len(scope)==64 and scope.count('equal')==scope.count('unequal')==32,'scope balance')
    families = {f:reduce_family(f,obs,scope) for f,obs in observations_.items()}
    decisions = {r:decision(families,r) for r in ROUTES}
    controls = dict(query_zero=all(families[f]['query_only']['counts']['gold']==0 for f in ('direct','singles')),
                    query_fails=not decisions['query_only']['comparisons'],
                    blank_fails=not decisions['blank']['comparisons'],
                    blank_rejected=all(obs['blank']['errors'][k]['rejected']==len(obs['blank']['masks'][k])
                                       for obs in observations_.values() for k in old.OUTPUTS))
    passed = all(controls.values()) and all(decisions['selected'].values())
    return dict(families=families,decisions=decisions,controls=controls,passed=passed)


def verify(data):
    r = data['receipt']
    require(r['panel']==PANEL and r['weights']==selected() and r['restored'] is True, 'unlocked readout')
    require(r['threads']==2 and 0<r['seconds']<=600,'CPU budget')
    keys(r['returns'],[f'{s}.json' for s in SEEDS])
    for field in (r['states'],r['decoder_errors'],data['starts'],data['observations']):
        keys(field,map(str,SEEDS))
    for sha in (*r['states'].values(),*r['returns'].values()):
        require(re.fullmatch('[0-9a-f]{64}',sha),'digest')
    for seed,obs in data['observations'].items():
        keys(r['decoder_errors'][seed],BLOCKS)
        for f,errors in r['decoder_errors'][seed].items():
            keys(errors,old.LANGS)
            for v in errors.values():
                old.bounded(v,44 if f=='singles' else 128)
        require(summarize(obs,data['scope'])==data['starts'][seed],'incorrect reduction')
    require(data['passed'] is all(s['passed'] for s in data['starts'].values()),'qualification decision')
    return data['passed']


def build(folder, panel_path, out, dest):
    labels = json.loads(checked(folder/'manifest.json',MANIFEST))['labels']
    panel = restore_panel(read(panel_path))
    scope = ['equal' if len(r['facts'])==4 else 'unequal' for r in panel['scope'][::2]]
    receipt = read(out/'receipt.json')
    starts, obs = {},{}
    for s in map(str,SEEDS):
        path = out/f'{s}.json'
        raw = json.loads(checked(path,receipt['returns'][path.name]))
        keys(raw,BLOCKS)
        obs[s] = {f:observations(raw[f],panel[f],labels) for f in BLOCKS}
        starts[s] = summarize(obs[s],scope)
    result = dict(receipt=receipt,scope=scope,observations=obs,starts=starts,
                  passed=all(x['passed'] for x in starts.values()))
    verify(result)
    write(dest,result)
    return result['passed']


if __name__=='__main__':
    mode,*args = sys.argv[1:]
    require(mode in ('verify','build'),'mode')
    print('Qualified:',verify(read(Path(args[0]))) if mode=='verify' else build(*map(Path,args)))
