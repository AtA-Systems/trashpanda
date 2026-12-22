"""Offline W3 boundary verification and complete-schedule-only selection."""
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

from . import train_ms5ew3 as run
from .ms5c1_plan import pin
from .ms5c2_report import read, write

require=run.require
STEPS=tuple(range(0,run.STEPS+1,run.INTERVAL))


def verify(path,plan,data):
    step=int(path.stem)
    modes=('actual','control') if not step else ('actual',)
    with zipfile.ZipFile(path) as z:
        names=['checkpoint.pt','record.json']+[f'{mode}-{k}.u8' for mode in modes for k in run.SEEDS]
        require(sorted(z.namelist())==sorted(names),'archive members')
        row=json.loads(z.read('record.json'))
        require(row['plan']==pin(plan) and step==row['step'] and step in STEPS,'plan/step')
        blob=z.read('checkpoint.pt')
        require(run.gpu.sha(blob)==row['checkpoint'],'checkpoint digest')
        state=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=True)
        require(state['optimizer']['step']==step and set(state['models'])==set(run.SEEDS),'checkpoint state')
        for k in run.SEEDS:
            model=run.ToolCore()
            model.load_state_dict(state['models'][k],strict=True)
            require(run.gpu.fingerprint(model)==row['weights'][k],'model digest')
            opt=state['optimizer']['optimizers'][k]
            group,=opt['param_groups']
            require(group['lr'].item()==torch.tensor(run.fit.rate(max(1,step))).item(),'rate')
            params=list(model.parameters())
            require(len(params)==len(opt['state'])==len(group['params']),'optimizer coverage')
            for p,i in zip(params,group['params'],strict=True):
                s=opt['state'][i]
                require(s['step'].item()==step and all(s[name].shape==p.shape and torch.isfinite(s[name]).all()
                        for name in ('exp_avg','exp_avg_sq')) and torch.isfinite(p).all(),'optimizer boundary')
            for mode in modes:
                raw=z.read(f'{mode}-{k}.u8')
                trace=torch.from_numpy(np.frombuffer(raw,np.uint8).reshape(39,len(data['inputs'])).T.copy())
                expected=row[mode]['starts'][k]
                measured=run.assess(({k:trace},{k:expected['loss']},0),data,mode=='control')
                require(expected==measured['starts'][k],'observation mismatch')
        if step:
            update=row['update']
            require(update['begin']==step-run.INTERVAL and update['end']==step and update['finite'] and
                    update['overlap']>1,'update span')
        else:
            require(row['weights']==plan['inventory']['weights'],'untrained weights')
        require(row['timing']['overlap_ms']>0,'no overlap')
    return dict(row,archive=run.file_sha(path))


def macro(score):
    a,b,c,d=score['counts']
    return (a+b+c+4*d)/128


def common(scores,field):
    return [int(np.asarray(group).all(axis=0).sum()) for group in zip(*(s[field] for s in scores),strict=True)]


def reduce(rows):
    require([r['step'] for r in rows]==list(STEPS),'incomplete schedule: no selection')
    chosen={}
    for k in run.SEEDS:
        candidates=[]
        for row in rows[1:]:
            obs=row['actual']['starts'][k]
            candidates.append(dict(step=row['step'],score=obs['score'],loss=obs['loss'],
                                   weights=row['weights'][k],macro=macro(obs['score'])))
        best=min(candidates,key=lambda r:(-r['macro'],r['loss'],r['step']))
        late=candidates[-10:]
        spread=max(x['macro'] for x in late)-min(x['macro'] for x in late)
        ranges=np.ptp([x['score']['counts'] for x in late],axis=0).tolist()
        chosen[k]=dict(selected=best,early=candidates[9],final=candidates[-1],
                       stable=spread<=.01 and max(ranges)<=1,spread=spread,ranges=ranges)
    shared={}
    for checkpoint in ('early','final','selected'):
        scores=[v[checkpoint]['score'] for v in chosen.values()]
        shared[checkpoint]=dict(counts=common(scores,'groups'),c_counts=common(scores,'c_groups'))
    return dict(starts=chosen,common=shared)


def report(root):
    plan=read(root/'freeze.json')
    rows=[]
    for step in STEPS:
        if step in (0,5000):
            name='preflight.pt' if not step else 'validation.pt'
            path=root/'public'/name
            require(run.file_sha(path)==plan['inventory']['files'][name],'input mismatch')
            data=torch.load(path,map_location='cpu',weights_only=True)
        rows.append(verify(root/'raw'/f'{step:06d}.zip',plan,data))
    return dict(plan=plan,rows=rows,selection=reduce(rows))


if __name__=='__main__':
    torch.set_num_threads(1)
    root,dest=map(Path,sys.argv[1:])
    result=report(root)
    if dest.exists():
        require(result==read(dest),'report drift')
    else:
        write(dest,result)
    print(pin(result))
