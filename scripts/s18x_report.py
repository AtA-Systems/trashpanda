"""Exact synthetic-only readout and paired block summaries for 18X."""
from collections import defaultdict
from itertools import product
import json

import numpy as np
import torch
from tokenizers import Tokenizer

from .s18b_data import _ES
from .s18b_prepare import decode_text, digest
from .s18b2_model import Encoder
from .s18b_system import System
from .s18x_data import TASKS
from .s18x_eval import evaluate
from .train_s18x import CELLS, LANGS, SEEDS

ARMS = (*CELLS, 'original', 'A1_work', 'A2_work')
PANELS = ('FS','US','FH','UH')
KINDS = ('bag','broad','stable')
FAMILIES = ('location','transfer','pos','sense','combined')


def pins(model):
    return {k:digest(x.detach().cpu().contiguous().numpy().tobytes()) for k,x in model.state_dict().items()}


@torch.inference_mode()
def measure(encoder, system, panel, lang, tokenizer):
    keys,data=panel['keys'],panel['data']
    expected=set(product(TASKS[lang],range(32),PANELS,KINDS))
    if len(keys)!=len(expected) or set(keys)!=expected or any(len(t)!=2*len(keys) for t in data.values()):
        raise ValueError('bad panel matrix')
    results=defaultdict(list)
    for i in range(0,len(keys)*2,32):
        batch={k:t[i:i+32].long() for k,t in data.items()}
        for k,t in evaluate(encoder,system,batch,lang).items():
            results[k].append(t)
    values={k:torch.cat(v) for k,v in results.items()}
    codes=data['codes'].tolist()
    if any(c[1:]!=[1,0,0,0] for c in codes):
        raise ValueError('expected one-unit answer')
    gold=[system.labels[c[0]] for c in codes]
    texts={}
    for dst in LANGS:
        pred=[decode_text(tokenizer,row) for row in values.pop(dst).tolist()]
        texts[dst]=pred
        target=gold if dst=='en' else [_ES.get(w,w) for w in gold]
        values[dst]=torch.tensor([x==y for x,y in zip(pred,target,strict=True)])
        values[dst+'_valid']=torch.tensor([x is not None for x in pred])
    values['both']=values['en'] & values['es']
    pairs={k:v.reshape(-1,2).all(1).tolist() for k,v in values.items()}
    for dst,pred in texts.items():
        pairs[dst+'_changed']=[a is not None and b is not None and a!=b for a,b in zip(pred[::2],pred[1::2])]
    return dict(keys=keys,pairs=pairs,texts=texts,gold=gold)


def read_split(split,folder,dest,pack,original,replacements,partner_hashes):
    if split not in ('dev','test'):
        raise ValueError(split)
    tok=Tokenizer.from_str(pack['tokenizer'])
    dest.mkdir(exist_ok=False)
    for lang in LANGS:
        panel=torch.load(folder/f'{lang}-{split}.pt',weights_only=True,map_location='cpu')
        for seed in SEEDS:
            system=System('categorical',seed,pack['manifest'],pack['vectors']).eval()
            system.load_state_dict(original[seed])
            if pins(system)!=partner_hashes[str(seed)]:
                raise ValueError('partner drift')
            for arm in ARMS:
                enc=None
                if arm!='original':
                    checkpoint=replacements[f'{seed}-{lang}-{arm[:2]}']
                    enc=Encoder(arm[0]=='B',seed).eval()
                    enc.load_state_dict(checkpoint['matched' if arm.endswith('_work') else 'model'])
                result=measure(enc,system,panel,lang,tok)
                with (dest/f'{seed}-{lang}-{arm}.json').open('x') as f:
                    json.dump(result,f,allow_nan=False)
            if pins(system)!=partner_hashes[str(seed)]:
                raise ValueError('partner mutated')
            print('Completed',split,lang,seed,flush=True)
    report=summary(dest)
    with (dest/'summary.json').open('x') as f:
        json.dump(report,f,allow_nan=False,indent=2)
    return report


def effect(delta,fs):
    # Axes: start, language, family, block; shared block IDs across arms.
    if delta.shape!=(3,2,5,32):
        raise ValueError('unexpected contrast')
    worlds=delta.mean((0,1))
    rng=np.random.default_rng(18042)
    idx=rng.integers(32,size=(2000,5,32))
    boot=worlds[np.arange(5)[None,:,None],idx].mean((1,2))
    low,high=np.quantile(boot,[.025,.975])
    langs=delta.mean((0,2,3))
    seeds=delta.mean((1,2,3))
    return dict(difference=float(delta.mean()), interval=[float(low),float(high)],
                languages=langs.tolist(),starts=seeds.tolist(),fs_difference=float(fs.mean()),
                leave_frame_out=[float(worlds[:,(np.arange(32)//2)%4!=j].mean()) for j in range(4)],
                meets_rule=bool(delta.mean()>=.05 and low>0 and min(langs)>0 and (seeds>0).sum()>=2 and fs.mean()>=-.03))


def summary(dest):
    cells={}
    hashes={}
    for arm in ARMS:
        metrics={}
        for s,seed in enumerate(SEEDS):
            for l,lang in enumerate(LANGS):
                path=dest/f'{seed}-{lang}-{arm}.json'
                raw=path.read_bytes()
                hashes[path.name]=digest(raw)
                obj=json.loads(raw)
                ix=np.array([(TASKS[lang].index(task),i,PANELS.index(panel),KINDS.index(kind))
                             for task,i,panel,kind in obj['keys']])
                if ix.shape!=(1920,4) or len(np.unique(ix,axis=0))!=1920:
                    raise ValueError('invalid summary coverage')
                for k,v in obj['pairs'].items():
                    if k not in metrics:
                        metrics[k]=np.full((3,2,5,32,4,3),np.nan)
                    metrics[k][s,l,*ix.T]=v
        if any(not np.isfinite(x).all() for x in metrics.values()):
            raise ValueError('incomplete metrics')
        cells[arm]=metrics
    def passage(a,p=3):
        return cells[a]['passage'][...,p,0]
    primary=effect(passage('B2')-passage('A2'),passage('B2',0)-passage('A2',0))
    work=effect(passage('B2')-passage('A2_work'),passage('B2',0)-passage('A2_work',0))
    result={}
    for arm,metrics in cells.items():
        result[arm]={}
        for j,p in enumerate(PANELS):
            result[arm][p]={}
            for h,kind in enumerate(KINDS):
                block={k:v[...,j,h] for k,v in metrics.items()}
                result[arm][p][kind]=dict(mean={k:float(x.mean()) for k,x in block.items()},
                    families={k:dict(zip(FAMILIES,x.mean((0,1,3)).tolist())) for k,x in block.items()},
                    languages={k:x.mean((0,2,3)).tolist() for k,x in block.items()},
                    starts={k:x.mean((1,2,3)).tolist() for k,x in block.items()})
    return dict(scope='AI-only synthetic exact; no human validation',primary=primary,matched=work,
                cells=result,hashes=hashes)
