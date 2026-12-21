"""Synthetic-only stream preparation; separate reader panels never sent to GPU."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import torch

from .run_s18b import load
from .s18b_prepare import BOS, EOS, encode_text, LANGS, digest
from .s18b2_pilot import MANIFEST
from .s18b2_route import check_one_hot
from .s18x_data import ROLES, allocation, annotated, evaluation, training
from .s18x_reviewed import TRAIN, HELD
from .train_s18x import measure_flops, validate

WIDTH = dict(p=160,q=64)


def blank(n,eval_only=False):
    result = {}
    for s,t in WIDTH.items():
        e=7 if s=='p' else 1
        for k,shape in [('tokens',(t,)),('starts',(t,)),('unit_ids',(t,8)),('links',(e,8)),('fields',(e,8))]:
            result[s+'_'+k]=np.full((n,*shape), t if k=='links' else 0, dtype=np.int16)
    if eval_only:
        result['codes']=np.zeros((n,5),dtype=np.int16)
    return result


class Compiler:
    def __init__(self,pack):
        self.index={s:i for i,s in enumerate(pack['labels'])}
        self.tok=Tokenizer.from_str(pack['tokenizer'])
        self.word=lru_cache(None)(lambda word:self.tok.encode(word).ids)
        self.tokens=set()
        self.prompt=set()
        self.maxima=Counter()
        self.verified=set()

    def put(self,dest,i,ex):
        sentence=[]
        for s,t in WIDTH.items():
            pos=1
            text=[]
            arr=dest[s+'_tokens'][i]
            arr[0]=BOS
            for j,(event,marked) in enumerate(ex[s]):
                words,ptr=annotated(marked)
                text.extend(words)
                self.tokens.update(words)
                offsets=[]
                for w in words:
                    ids=self.word(w)
                    offsets.append(pos)
                    if pos+len(ids)>=t:
                        raise ValueError(f'overflow {s} {text}')
                    arr[pos:pos+len(ids)]=ids
                    pos+=len(ids)
                expected={r for r,v in zip(ROLES,event) if v and v!='+'}
                if set(ptr)!=expected:
                    raise ValueError((marked,event,expected,ptr))
                for f,(role,value) in enumerate(zip(ROLES,event)):
                    if not value:
                        continue
                    code=self.index[value]
                    dest[s+'_fields'][i,j,f]=code
                    if value=='+':
                        dest[s+'_links'][i,j,f]=t+1
                    else:
                        a=offsets[ptr[role]]
                        dest[s+'_links'][i,j,f]=a
                        dest[s+'_starts'][i,a]=1
                        dest[s+'_unit_ids'][i,a,f]=code
            arr[pos]=EOS
            self.maxima[s]=max(self.maxima[s],pos+1)
            raw=' '.join(text)
            # ByteLevel BPE must not depend on sentence position.
            if i%100==0 and encode_text(self.tok,raw)!=arr[:pos+1].tolist():
                raise ValueError('encoding mismatch')
            sentence.append(raw)
        self.prompt.add(hashlib.sha256('\n'.join(sentence).encode()).digest())
        if 'codes' in dest:
            codes=[self.index[x] for x in ex['answer']]+[1]
            dest['codes'][i,:len(codes)]=codes
        return sentence


def verify(d):
    # Sparse evaluation of the one-hot mixture for every row, plus actual
    # dense soft/hard operations on a deterministic sample in every chunk.
    for s,t in WIDTH.items():
        for i in range(0,len(d['p_tokens']),512):
            tokens,units,starts,links,fields=[torch.from_numpy(d[s+'_'+k][i:i+512]).long()
                                             for k in ('tokens','unit_ids','starts','links','fields')]
            mapped=torch.nn.functional.pad(units,(0,0,0,2))
            if s=='p':
                mapped[:,-1,6]=2
            if not torch.equal(mapped.gather(1,links),fields) or not torch.equal(links.eq(t),fields.eq(0)):
                raise ValueError('sparse routing failure')
            if not check_one_hot(tokens[:2],units[:2],starts[:2],links[:2],fields[:2],concepts=118,plus=2,query=s=='q'):
                raise ValueError('dense routing failure')


def tensorize(d,train=False):
    verify(d)
    return {k:torch.from_numpy(v.reshape(5000,16,*v.shape[1:]) if train else v) for k,v in d.items()}


def panels(pools,pack,lang,split):
    c=Compiler(pack)
    d=blank(3840,True)
    keys=[]
    for i,(key,pair) in enumerate(evaluation(pools,lang,TRAIN,HELD,split)):
        keys.append(key)
        left,right=[c.put(d,i*2+j,x) for j,x in enumerate(pair)]
        if key[-1]=='bag':
            a,b=d['p_tokens'][2*i:2*i+2]
            if (left[1]!=right[1] or left[0]==right[0] or Counter(left[0].split())!=Counter(right[0].split())
                    or not np.array_equal(np.sort(a),np.sort(b))):
                raise ValueError(('shortcut',key))
    if len(set(keys))!=1920 or len(keys)!=1920:
        raise ValueError('panel incomplete')
    return dict(keys=keys,data=tensorize(d)),c


def prepare(folder,pack):
    pools,proof=allocation(pack)
    train={}
    audit={}
    for lang in LANGS:
        print('Checking',lang,flush=True)
        sets={}
        for split in ('dev','test'):
            panel,sets[split]=panels(pools,pack,lang,split)
            torch.save(panel,folder/f'{lang}-{split}.pt')
        if sets['dev'].prompt & sets['test'].prompt:
            raise ValueError('overlapping dev/test inputs')
        paths=[blank(80000) for _ in range(2)]
        compilers=[Compiler(pack),Compiler(pack)]
        sample=[]
        for row,(task,i,examples) in enumerate(training(pools,lang,TRAIN)):
            for j,ex in enumerate(examples):
                sentence=compilers[j].put(paths[j],row,ex)
                if row%887==0:
                    sample.append((task,i,j,*sentence,ex['answer']))
            if examples[0]['answer']!=examples[1]['answer']:
                raise ValueError('unequal answers')
        if row!=79999 or any(not np.array_equal(paths[0][k],paths[1][k]) for k in ('p_fields','q_fields')):
            raise ValueError('exposure mismatch')
        (folder/f'{lang}-sample.json').write_text(json.dumps(sample,ensure_ascii=False))
        for j,c in enumerate(compilers):
            name=lang+str(j+1)
            if any(c.prompt & other.prompt for other in sets.values()):
                raise ValueError('panel input seen in training')
            audit[name]=dict(distinct_prompts=len(c.prompt),maxima=dict(c.maxima),words=len(c.tokens),
                             unseen={k:sorted(v.tokens-c.tokens) for k,v in sets.items()})
            tensors=tensorize(paths[j],True)
            for side,limit in [('p',112),('q',32)]:
                if c.maxima[side]>limit:
                    raise ValueError('training capacity exceeded')
                for attr in ('tokens','starts','unit_ids'):
                    k=side+'_'+attr
                    tensors[k]=tensors[k][:,:,:limit].contiguous()
                link=tensors[side+'_links']
                link[link>=WIDTH[side]]-=WIDTH[side]-limit
            train[name]=tensors
            print(name,audit[name]['maxima'],flush=True)
        del paths,compilers
    validate(train)
    manifest=dict(study='s18x',steps=5000,flops=measure_flops(train),parent=MANIFEST,
                  hashes={name:{k:digest(memoryview(t.numpy()).cast('B')) for k,t in d.items()}
                          for name,d in train.items()})
    torch.save(dict(train=train,manifest=manifest),folder/'stream.pt')
    with (folder/'audit.json').open('x') as out:
        json.dump(dict(manifest=manifest,proof=proof,audit=audit),out,ensure_ascii=False,indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--parent',type=Path,default=Path('prepared/s18b-v2'))
    args=parser.parse_args()
    if digest((args.parent/'manifest.json').read_bytes())!=MANIFEST:
        raise ValueError('wrong parent')
    args.folder.mkdir(exist_ok=False,parents=True)
    prepare(args.folder,load(args.parent))
