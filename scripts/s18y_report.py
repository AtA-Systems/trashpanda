"""Read fixed 18Y checkpoints on CPU, retaining paired world-level outputs."""
from itertools import product
import json

import numpy as np
import torch
from tokenizers import Tokenizer

from .s18b_noise import canonical_ids
from .s18b_prepare import digest
from .s18b_system import System, argmax
from .s18x_eval import _facts
from .s18x_report import FAMILIES, KINDS, PANELS, TASKS, measure, pins
from .train_s18y import Encoder, SEEDS, LANGS

VERSIONS = {'A0':('A0','matched'), 'A1':('A0','model'), 'A2':('A2','model'),
            'A3':('A3','model'), 'A4':('A4','matched'), 'A5':('A4','model')}
DIAG = tuple(s+e for s in 'FLSB' for e in 'SH')


@torch.inference_mode()
def modifiers(enc, panel, lang):
    keys, data = panel['keys'], panel['data']
    if len(keys)!=1280 or set(keys)!=set(product(TASKS[lang],range(32),DIAG,['bag'])):
        raise ValueError('diagnostic coverage')
    matched = []
    for i in range(0,len(keys)*2,32):
        x = data['p_tokens'][i:i+32].long()
        gold = data['p_fields'][i:i+32].long()
        logits = enc(x,False)['fields']
        pred = canonical_ids(argmax(logits), logits.size(-1))
        matched.append(_facts(pred).eq(_facts(gold)).all(1))
    return dict(keys=keys, pairs={'passage':torch.cat(matched).view(-1,2).all(1).tolist()})


def contrast(delta, familiar):
    if delta.shape!=(3,2,5,32) or familiar.shape!=delta.shape:
        raise ValueError('expected paired starts/languages/families/worlds')
    d = delta[:,:,2:]
    fs = familiar[:,:,2:].mean()
    start = d.mean((1,2,3))
    lang = d.mean((0,2,3))
    blocks = d.mean((0,1))
    indices = np.random.default_rng(18042).integers(32,size=(2000,3,32))
    boot = blocks[np.arange(3)[None,:,None],indices].mean((1,2))
    interval = np.quantile(boot,[.025,.975])
    return dict(difference=float(d.mean()), five_family=float(delta.mean()),
                starts=start.tolist(), languages=lang.tolist(), interval=interval.tolist(),
                familiar=float(fs), meets_rule=bool(d.mean()>=.05 and interval[0]>0 and
                min(lang)>0 and (start>0).sum()>=2 and fs>=-.03))


def summary(dest):
    hashes, cells, passage = {}, {}, {}
    for arm in VERSIONS:
        tables = {}
        for s, seed in enumerate(SEEDS):
            for l, lang in enumerate(LANGS):
                path = dest/f'{seed}-{lang}-{arm}.json'
                raw = path.read_bytes()
                hashes[path.name] = digest(raw)
                records = json.loads(raw)
                for name, panels, kinds in [('main',PANELS,KINDS), ('diag',DIAG,('bag',))]:
                    row = records[name]
                    keys = [tuple(k) for k in row['keys']]
                    expected = set(product(TASKS[lang],range(32),panels,kinds))
                    if len(keys)!=len(expected) or set(keys)!=expected:
                        raise ValueError('missing or repeated keys')
                    ix = np.array([(TASKS[lang].index(t),i,panels.index(p),kinds.index(k)) for t,i,p,k in keys])
                    for metric,values in row['pairs'].items():
                        if len(values)!=len(keys) or not all(isinstance(v,bool) for v in values):
                            raise ValueError('invalid scores')
                        key = (name,metric)
                        if key not in tables:
                            tables[key] = np.full((3,2,5,32,len(panels),len(kinds)),np.nan)
                        tables[key][s,l,*ix.T] = values
        cells[arm] = {}
        if any(not np.isfinite(x).all() for x in tables.values()):
            raise ValueError('incomplete matrix')
        for name, panels, kinds in [('main',PANELS,KINDS), ('diag',DIAG,('bag',))]:
            for i,p in enumerate(panels):
                for j,k in enumerate(kinds):
                    block = {m:x[...,i,j] for (n,m),x in tables.items() if n==name}
                    cells[arm][f'{name}-{p}-{k}'] = {
                        m:dict(mean=float(x.mean()),expanded=float(x[:,:,2:].mean()),
                               families=dict(zip(FAMILIES,x.mean((0,1,3)).tolist())),
                               languages=x.mean((0,2,3)).tolist(),starts=x.mean((1,2,3)).tolist())
                        for m,x in block.items()}
                    if name=='main' and k=='bag':
                        passage[arm,p] = block['passage']
    contrasts = {}
    for a,b in [('A4','A2'),('A3','A0'),('A2','A0'),('A4','A3'),('A1','A0'),('A5','A4'),('A5','A1')]:
        contrasts[f'{a}-{b}'] = contrast(*(passage[a,p]-passage[b,p] for p in ('UH','FS')))
    contrasts['interaction'] = contrast(*(passage['A4',p]-passage['A2',p]-passage['A3',p]+passage['A0',p]
                                         for p in ('UH','FS')))
    return dict(primary=contrasts['A4-A2'],contrasts=contrasts,cells=cells,hashes=hashes)


def read_split(split,folder,dest,pack,original,replacements,partner_hashes):
    if split not in ('dev','test'):
        raise ValueError(split)
    dest.mkdir(exist_ok=False)
    tok = Tokenizer.from_str(pack['tokenizer'])
    for lang in LANGS:
        main,diag = [torch.load(folder/f'{lang}-{split}{suffix}.pt',map_location='cpu',weights_only=True)
                     for suffix in ('','-diag')]
        for seed in SEEDS:
            system = System('categorical',seed,pack['manifest'],pack['vectors']).eval()
            system.load_state_dict(original[seed])
            if pins(system)!=partner_hashes[str(seed)]:
                raise ValueError('partner mismatch')
            for arm,(cell,version) in VERSIONS.items():
                enc = Encoder(False,seed).eval()
                enc.load_state_dict(replacements[f'{seed}-{lang}-{cell}'][version])
                result = dict(main=measure(enc,system,main,lang,tok),diag=modifiers(enc,diag,lang))
                with (dest/f'{seed}-{lang}-{arm}.json').open('x') as out:
                    json.dump(result,out,allow_nan=False)
            if pins(system)!=partner_hashes[str(seed)]:
                raise ValueError('partner mutated')
            print('Completed',split,lang,seed,flush=True)
    result = summary(dest)
    with (dest/'summary.json').open('x') as out:
        json.dump(result,out,allow_nan=False,indent=2)
    return result
