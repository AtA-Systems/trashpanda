"""COG-EXP-019EW3: one locked confirmation or model-free trace verification."""
import io
import json
from pathlib import Path
import sys
import tarfile
import zipfile

import numpy as np
import torch

from . import train_ms5ew3 as w

RECEIPT = Path('reports/cognition/ms5ew3.json')
SHA = '07d932a338a371c38c893f4e518d682cf31ca6ee229c1e7ac5867707a318766f'
STEPS = {'18001':85000, '18002':155000, '18003':50000}
EXTRA = ('scripts/ms5ew3_confirm.py','tests/test_ms5ew3_confirm.py',
         'docs/experiments/COG-EXP-019EW3-protocol.md')
require = w.require


def write(path, obj):
    with path.open('xb') as f:
        f.write(w.canonical(obj)+b'\n')


def original():
    require(w.file_sha(RECEIPT)==SHA,'training receipt drift')
    return json.loads(RECEIPT.read_bytes())


def lock(old, selected):
    plan=old['plan']
    files={**plan['sources'], **{n:w.file_sha(Path(n)) for n in EXTRA}}
    require(all(w.file_sha(Path(n))==h for n,h in files.items()),'source drift')
    choices={k:v['selected'] for k,v in old['selection']['starts'].items()}
    require({k:v['step'] for k,v in choices.items()}==STEPS,'selection changed')
    inv=plan['inventory']
    return dict(sources=files, receipt=SHA, steps=STEPS, weights={k:v['weights'] for k,v in choices.items()},
                selected=selected, sealed=inv['sealed'], fields=inv['checks']['confirmation']['fields'],
                meta=inv['meta'], runtime=old['rows'][0]['runtime'], seconds=600, width=1024)


def prepare(root, dest):
    from . import ms5ew3_report as report
    old=original()
    require(report.reduce(old['rows'])==old['selection'],'selection replay')
    states={}
    for r in old['rows']:
        p=root/'raw'/f"{r['step']:06d}.zip"
        require(w.file_sha(p)==r['archive'],'boundary drift')
        for k,step in STEPS.items():
            if step!=r['step']:
                continue
            with zipfile.ZipFile(p) as z:
                raw=z.read('checkpoint.pt')
            require(w.gpu.sha(raw)==r['checkpoint'],'checkpoint digest')
            state=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)['models'][k]
            net=w.ToolCore()
            net.load_state_dict(state)
            require(w.gpu.fingerprint(net)==r['weights'][k]==old['selection']['starts'][k]['selected']['weights'],
                    'wrong selected weights')
            states[k]=state
    require(set(states)==set(STEPS),'missing start')
    dest.mkdir(exist_ok=False)
    torch.save(states,dest/'selected.pt')
    plan=lock(old,w.file_sha(dest/'selected.pt'))
    write(dest/'lock.json',plan)
    with tarfile.open(dest/'worker.tgz','x:gz') as tar:
        for n in plan['sources']:
            tar.add(n,recursive=False)
        for n in ('lock.json','selected.pt'):
            tar.add(dest/n,n)
    print(w.file_sha(dest/'lock.json'))


def check_data(data,plan):
    fields={k:dict(sha=w.gpu.tensor_hash(t),shape=list(t.shape)) for k,t in data.items()}
    require(fields==plan['fields'],'confirmation tensor drift')


def passes(s):
    require(len(s['counts'])==4 and len(s['c_counts'])==3,'family shape')
    return s['counts'][3]==8 and all(31<=n<=32 for n in s['counts'][:3]+s['c_counts'])


def decision(starts):
    require(set(starts)==set(STEPS),'missing start')
    scores={k:v['score'] for k,v in starts.items()}
    passed={k:passes(s) for k,s in scores.items()}
    def common(field):
        return [int(np.asarray(rows).all(axis=0).sum()) for rows in
                zip(*(s[field] for s in scores.values()),strict=True)]
    return dict(passed=all(passed.values()),per_start=passed,common=common('groups'),common_c=common('c_groups'))


def run(pin):
    require(w.file_sha(Path('lock.json'))==pin,'wrong lock')
    plan=json.loads(Path('lock.json').read_bytes())
    require(all(w.file_sha(Path(n))==h for n,h in plan['sources'].items()),'worker drift')
    require(plan['receipt']==SHA and plan['steps']==STEPS and plan['width']==w.ev.WIDTH,'schedule')
    require(w.file_sha(Path('selected.pt'))==plan['selected'] and
            w.file_sha(Path('confirmation.pt'))==plan['sealed'],'input drift')
    runtime=w.configure()
    require(runtime==plan['runtime'],'runtime mismatch')
    write(Path('started.json'),dict(pin=pin))
    states=torch.load('selected.pt',map_location='cpu',weights_only=True)
    data=torch.load('confirmation.pt',map_location='cpu',weights_only=True)
    check_data(data,plan)
    models={}
    for k in STEPS:
        net=w.ToolCore()
        net.load_state_dict(states[k])
        models[k]=net.cuda().eval().requires_grad_(False)
    def weights():
        return {k:w.gpu.fingerprint(m) for k,m in models.items()}
    require(weights()==plan['weights'],'initial weights')
    streams={k:torch.cuda.Stream() for k in STEPS}
    result=w.ev.evaluate(models,streams,data,plan['meta'])
    timing=w.ev.last_timing
    require(timing['overlap_ms']>0 and len(timing['lanes'])==3,'no common overlap')
    after=weights()
    require(after==plan['weights'],'mutated weights')
    obs=w.assess(result,data)
    rec=dict(plan=plan,lock=pin,runtime=runtime,weights=after,timing=timing,peak=torch.cuda.max_memory_allocated(),
             observed=obs,decision=decision(obs['starts']))
    with zipfile.ZipFile('traces.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('record.json',w.canonical(rec))
        for k,t in result[0].items():
            z.writestr(k+'.u8',t.numpy().T.tobytes())
    print(w.file_sha(Path('traces.zip')))


def verify(archive,dest):
    from . import ms5ew3_data as data
    with zipfile.ZipFile(archive) as z:
        require(sorted(z.namelist())==sorted(['record.json']+[k+'.u8' for k in STEPS]),'trace members')
        rec=json.loads(z.read('record.json'))
        plan=lock(original(),rec['plan']['selected'])
        require(plan==rec['plan'] and w.gpu.sha(w.canonical(plan)+b'\n')==rec['lock'],'lock drift')
        require(rec['runtime']==plan['runtime'] and rec['weights']==plan['weights'],'configuration drift')
        require(rec['timing']['overlap_ms']>0 and set(rec['timing']['lanes'])=={'actual-'+k for k in STEPS},'overlap')
        batch=data.build('confirmation')
        check_data(batch,plan)
        scores={}
        for k in STEPS:
            raw=z.read(k+'.u8')
            trace=torch.from_numpy(np.frombuffer(raw,np.uint8).reshape(39,len(batch['edit'])).T.copy())
            obs=rec['observed']['starts'][k]
            scores[k]=w.assess(({k:trace},{k:obs['loss']},0),batch)['starts'][k]
            require(scores[k]==obs,'trace reduction drift')
        require(decision(scores)==rec['decision'],'decision drift')
    result=dict(rec,archive=w.file_sha(archive))
    if dest.exists():
        require(json.loads(dest.read_bytes())==result,'receipt drift')
    else:
        write(dest,result)
    print(json.dumps(rec['decision']))


if __name__=='__main__':
    action,*args=sys.argv[1:]
    if action=='run':
        run(*args)
    else:
        torch.set_num_threads(1)
        {'prepare':prepare,'verify':verify}[action](*map(Path,args))
