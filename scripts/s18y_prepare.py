"""Compile training and disjoint CPU panels; do not ship panels with stream.pt."""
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
from .s18x_reviewed import TRAIN
from .s18y_data import STREAMS, panel, stream


def banks():
    from .s18y_train1 import FRAMES as first
    from .s18y_train2 import FRAMES as second
    from .s18y_held import FRAMES as held
    from .s18y_diag import FRAMES as diag, NOVEL
    extra = first | second
    train = {k:list(v)+list(extra[k]) for k,v in TRAIN.items()}
    test = {k:list(v[:2])+list(held[k]) for k,v in TRAIN.items()}
    # Independent bilingual AI audit: remove overlapping assertions, ambiguous
    # Spanish delivery query, and the held English `book a` invariant.
    give = train['give','es']
    give[13] = (*give[13][:2], '¿[p:quién] recibió de otra persona la [t:{t}] [c:{c}]?')
    for key,i,prefix in [(('give','en'),0,'in person, '), (('give','es'),2,'en persona, '),
                         (('at','es'),4,'en este preciso instante, ')]:
        f = test[key][i+2]
        test[key][i+2] = tuple(prefix+s if s else '' for s in f[:2])+(f[2],)
    books = test['book','en']
    for i in (2,4,6,8):
        books[i] = (books[i][0].replace('[pv:book] a ', '[pv:book] the '), *books[i][1:])
    for k in TRAIN:
        if len(set(map(tuple, train[k]))) != 35 or len(test[k]) != 10 or len(diag[k]) != 4:
            raise ValueError(('frame count',k))
    return train, test, diag, NOVEL


def panels(pools, pack, lang, split, frames, diagnostic):
    n = 1280 if diagnostic else 1920
    c = Compiler(pack)
    d = blank(n*2, True)
    keys = []
    for i,(key,examples) in enumerate(panel(pools,lang,frames,split,diagnostic)):
        keys.append(key)
        left,right = [c.put(d,2*i+j,x) for j,x in enumerate(examples)]
        if key[-1] == 'bag':
            a,b = d['p_tokens'][2*i:2*i+2]
            if (left[1]!=right[1] or left[0]==right[0] or Counter(left[0].split())!=Counter(right[0].split())
                    or not np.array_equal(np.sort(a),np.sort(b))):
                raise ValueError(('bag failure',key))
    if len(set(keys))!=n or len(keys)!=n:
        raise ValueError('panel coverage')
    return dict(keys=keys,data=tensorize(d)),c


def stage(folder, scratch, pack, pools, banks):
    train, held, diag, novel = banks
    audit, shapes = {}, {}
    for lang in LANGS:
        views = {}
        for split in ('dev','test'):
            for aux, frames in enumerate((held,diag)):
                name = split + ('-diag' if aux else '')
                encoded, views[name] = panels(pools,pack,lang,split,frames,bool(aux))
                torch.save(encoded,folder/f'{lang}-{name}.pt')
        if any(a.prompt & b.prompt for k,a in views.items() for l,b in views.items()
               if k.startswith('dev') and l.startswith('test')):
            raise ValueError('dev/test overlap')
        for arm in STREAMS:
            name = lang+arm
            c = Compiler(pack)
            source = stream(pools,lang,arm,train)
            samples = []
            lengths = 3 if arm=='A4' else 1
            shapes[name] = {}
            for chunk in range(lengths):
                data = blank(80000)
                count = 0
                for row,(task,i,ex) in enumerate(islice(source,80000)):
                    p,q = c.put(data,row,ex)
                    if row%503 == 0:
                        samples.append((task,i,p,q,ex['answer']))
                    count += 1
                if count != 80000:
                    raise ValueError('short schedule')
                verify(data)
                for key,x in data.items():
                    with (scratch/(name+key)).open('ab') as out:
                        x.tofile(out)
                    shapes[name][key] = (lengths*5000,16,*x.shape[1:])
                del data,x
                print(name,chunk,c.maxima,flush=True)
            if next(source,None) is not None or any(c.prompt & other.prompt for other in views.values()):
                raise ValueError('overlength or panel leakage')
            if c.tokens & set(novel[lang]):
                raise ValueError(('diagnostic word in training',name,c.tokens & set(novel[lang])))
            audit[name] = dict(maxima=dict(c.maxima),prompts=len(c.prompt),words=len(c.tokens),
                               unseen={s:sorted(v.tokens-c.tokens) for s,v in views.items()})
            (folder/f'{name}-sample.json').write_text(json.dumps(samples,ensure_ascii=False))
    return audit, shapes


def pack_train(scratch, audit, shapes):
    widths = {s:max(a['maxima'][s] for a in audit.values()) for s in WIDTH}
    train = {}
    for name,layout in shapes.items():
        train[name] = {}
        for k,shape in layout.items():
            path = scratch/(name+k)
            arr = np.memmap(path,mode='r',dtype=np.int16,shape=shape)
            side, attr = k.split('_',1)
            limit = widths[side]
            if attr!='fields':
                if attr!='links':
                    arr = arr[:,:,:limit]
                target = path.with_suffix('.packed')
                with target.open('xb') as out:
                    for i in range(0,len(arr),500):
                        x = np.array(arr[i:i+500],copy=True,order='C')
                        if attr=='links':
                            x[x>=WIDTH[side]] -= WIDTH[side]-limit
                        x.tofile(out)
                path.unlink()
                path = target
            train[name][k] = torch.from_file(str(path),size=int(arr.size),dtype=torch.int16).view(arr.shape)
    for lang in LANGS:
        for a,b in [('A0','A2'),('A3','A4')]:
            for key in ('p_fields','q_fields'):
                if not torch.equal(train[lang+a][key],train[lang+b][key][:5000]):
                    raise ValueError('semantic schedule differs by wording')
    return train


def prepare(folder,pack):
    from .s18y_alloc import allocate
    from .train_s18y import validate, measure_flops
    pools,proof = allocate(pack)
    with TemporaryDirectory(dir=folder) as tmp:
        audit, shapes = stage(folder,Path(tmp),pack,pools,banks())
        train = pack_train(Path(tmp),audit,shapes)
        validate(train)
        manifest = dict(study='s18y',steps=15000,parent=MANIFEST,flops=measure_flops(train),
                        hashes={n:{k:digest(memoryview(t.numpy()).cast('B')) for k,t in d.items()}
                                for n,d in train.items()})
        torch.save(dict(train=train,manifest=manifest),folder/'stream.pt')
        (folder/'audit.json').write_text(json.dumps(dict(manifest=manifest,audit=audit,proof=proof),indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--parent',type=Path,default=Path('prepared/s18b-v2'))
    args = p.parse_args()
    if digest((args.parent/'manifest.json').read_bytes())!=MANIFEST:
        raise ValueError('wrong parent')
    args.folder.mkdir(exist_ok=False,parents=True)
    prepare(args.folder,load(args.parent))
