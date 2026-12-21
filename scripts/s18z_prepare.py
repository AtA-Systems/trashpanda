"""18Z CPU-only compilation. Locked panels are separate files, never worker inputs."""
import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .run_s18b import load
from .s18b_prepare import digest, LANGS
from .s18b2_pilot import MANIFEST
from .s18x_prepare import Compiler, WIDTH, blank, tensorize, verify
from .s18y_data import stream
from .s18y_prepare import banks as old_banks

N = {'rate':320, 'monitor':640, 'locked':3840, 'locked-diag':2560}
LIMITS = {'p':134, 'q':30}


def hashes(d):
    return {k:digest(memoryview(x.numpy()).cast('B')) for k,x in d.items()}


def bpe(d):
    return {digest(p.tobytes()+q.tobytes()) for p,q in zip(d['p_tokens'],d['q_tokens'],strict=True)}


def prior_bpe(folders,lang):
    seen = set()
    for folder in folders:
        for split in ('dev','test'):
            for path in folder.glob(f'{lang}-{split}*.pt'):
                data = torch.load(path,weights_only=True,map_location='cpu')['data']
                seen.update(bpe({k:t.numpy() for k,t in data.items() if k.endswith('tokens')}))
    return seen


def panels(pools, pack, lang, split, frames, words):
    from .s18z_data import panel
    c = Compiler(pack)
    d = blank(N[split]*2, True)
    keys,coverage,sample = [],[],[]
    source = panel(pools,lang,split.split('-')[0],frames,diagnostic=split.endswith('-diag'))
    for i,(key,examples) in enumerate(source):
        keys.append(key)
        left,right = [c.put(d,2*i+j,x) for j,x in enumerate(examples)]
        coverage.append(set(' '.join(left+right).split())<=words)
        a,b = examples
        if key[-1]=='bag':
            ta,tb = d['p_tokens'][2*i:2*i+2]
            if (a['answer']==b['answer'] or left[1]!=right[1] or left[0]==right[0]
                    or Counter(left[0].split())!=Counter(right[0].split())
                    or not np.array_equal(np.sort(ta),np.sort(tb)) or np.array_equal(ta,tb)):
                raise ValueError(('bad changed pair',key))
        elif (a['answer']==b['answer']) != (key[-1]=='stable'):
            raise ValueError(('control failure',key))
        if i%73==0:
            sample.append([key,left,right,a['answer'],b['answer']])
    if len(set(keys))!=N[split] or len(keys)!=N[split]:
        raise ValueError(('panel coverage',lang,split))
    tokens = bpe(d)
    if len(tokens)!=len(c.prompt):
        raise ValueError('normalized prompt collision under BPE')
    return dict(keys=keys,data=tensorize(d),coverage=coverage), c,tokens,sample


def training(pack,pools,lang,frames,scratch):
    c = Compiler(pack)
    src = stream(pools,lang,'A4',frames)
    seen,layout,sample = set(),{},[]
    for chunk in range(3):
        data = blank(80000)
        for i,(task,index,ex) in enumerate(islice(src,80000)):
            p,q = c.put(data,i,ex)
            if i%997==0:
                sample.append([task,index,p,q,ex['answer']])
        if i!=79999 or any(c.maxima[s]>n for s,n in LIMITS.items()):
            raise ValueError(('invalid training chunk',i,c.maxima))
        seen.update(bpe(data))
        verify(data)
        for key,x in data.items():
            side,attr = key.split('_',1)
            length = LIMITS[side]
            if attr=='links':
                x[x>=WIDTH[side]] -= WIDTH[side]-length
            elif attr!='fields':
                x = x[:,:length]
            with (scratch/(lang+key)).open('ab') as out:
                for start in range(0,len(x),4000):
                    np.ascontiguousarray(x[start:start+4000]).tofile(out)
            layout[key] = (15000,16,*x.shape[1:])
        del data,x
        print(lang,chunk+1,c.maxima,flush=True)
    if next(src,None) is not None or len(seen)!=len(c.prompt):
        raise ValueError('training length or BPE collision')
    train = {k:torch.from_file(str(scratch/(lang+k)),size=int(np.prod(shape)),dtype=torch.int16).view(shape)
             for k,shape in layout.items()}
    return train,c,seen,sample


def prepare(folder,pack,prior=()):
    from .s18z_data import allocate
    from .s18z_reviewed import banks
    from .train_s18z import costs
    pools, proof = allocate(pack)
    frames,_,diag,novel = old_banks()
    held = dict(banks(), **{'locked-diag':diag})
    train,checks,audit = {},{},{}
    manifest = dict(study='s18z',parent=MANIFEST,flops=costs(),steps=15000,
                    schedule=digest(json.dumps(pools,sort_keys=True).encode()),hashes={})
    with TemporaryDirectory(dir=folder) as tmp:
        for lang in LANGS:
            train[lang], c,seen,sample = training(pack,pools,lang,frames,Path(tmp))
            manifest['hashes'][lang] = hashes(train[lang])
            previous = prior_bpe(prior,lang)
            if seen & previous or c.tokens & novel[lang]:
                raise ValueError('prior or diagnostic overlap')
            audit[lang] = dict(train=len(seen),prior=len(previous),words=sorted(c.tokens),maxima=dict(c.maxima))
            (folder/f'{lang}-sample.json').write_text(json.dumps(sample,ensure_ascii=False))
            checks[lang] = {}
            for split in N:
                view,compiler,encoded,examples = panels(pools,pack,lang,split,held[split],c.tokens)
                if seen & encoded or c.prompt & compiler.prompt or previous & encoded:
                    raise ValueError(('input overlap',lang,split,len(seen&encoded),len(previous&encoded)))
                if split in ('rate','monitor'):
                    checks[lang][split] = view
                    seen.update(encoded)
                    c.prompt.update(compiler.prompt)
                else:
                    torch.save(view,folder/f'{lang}-{split}.pt')
                audit[lang][split] = dict(hashes=hashes(view['data']),pairs=len(view['keys']),
                    unseen=sorted(compiler.tokens-c.tokens),maxima=dict(compiler.maxima),
                    frames=digest(json.dumps(sorted(held[split].items())).encode()))
                (folder/f'{lang}-{split}-sample.json').write_text(json.dumps(examples,ensure_ascii=False))
        torch.save(dict(train=train,checks=checks,manifest=manifest),folder/'stream.pt')
        (folder/'audit.json').write_text(json.dumps(dict(proof=proof,audit=audit,manifest=manifest),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--parent',type=Path,default=Path('prepared/s18b-v2'))
    parser.add_argument('--prior',nargs='+',type=Path,required=True)
    args = parser.parse_args()
    if digest((args.parent/'manifest.json').read_bytes())!=MANIFEST:
        raise ValueError('wrong parent')
    if any(not (f/f'{l}-{s}.pt').is_file() for f in args.prior for l in LANGS for s in ('dev','test')):
        raise ValueError('missing prior reader panel')
    args.folder.mkdir(exist_ok=False,parents=True)
    prepare(args.folder,load(args.parent),args.prior)
