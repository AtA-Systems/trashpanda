import json
import numpy as np
import pytest
import torch

from scripts import ms5ew3_report as report, train_ms5ew3 as run


def test_budget_and_scalars(monkeypatch):
    monkeypatch.setattr(run.time,'time',lambda:1000)
    assert run.initial_forecast(200,3,10)['round_seconds']==180
    run.gate(11800,run.initial_forecast(200,3,10)['remaining'])
    with pytest.raises(ValueError):
        run.gate(11800,run.initial_forecast(400,3,10)['remaining'])
    assert json.loads(run.canonical({'n':np.int64(2)}))=={'n':2}
    with pytest.raises(ValueError):
        run.canonical(float('nan'))


def test_selection():
    def obs(i,k):
        counts=[32,32,32,8]
        if i==0 or (i==40 and k==run.SEEDS[0]):
            counts[0]=28
        score=dict(counts=counts,groups=[[True]*n+[False]*(m-n) for n,m in zip(counts,[32,32,32,8])],
                   c_groups=[[True]*32]*3)
        return dict(score=score,loss=0 if i>=int(k)-18000 else 1)
    rows=[dict(step=step,weights={k:str(step) for k in run.SEEDS},
               actual=dict(starts={k:obs(i,k) for k in run.SEEDS})) for i,step in enumerate(report.STEPS)]
    with pytest.raises(ValueError):
        report.reduce(rows[:-1])
    r=report.reduce(rows)
    assert [x['selected']['step'] for x in r['starts'].values()]==[5000,10000,15000]
    assert r['common']['final']['counts']==[28,32,32,8]
    assert [x['stable'] for x in r['starts'].values()]==[False,True,True]


def test_boundary_roundtrip(tmp_path,monkeypatch):
    torch.manual_seed(88)
    nets={k:run.ToolCore() for k in run.SEEDS}
    practice=torch.zeros(1,24,72,dtype=torch.uint8)
    meta=dict(objects=[4],colors=[10],positive=3,conflict=21,missing=22)
    engine=run.fit.ParallelFit(nets,dict.fromkeys(nets),practice,meta)
    plan=dict(inventory=dict(weights={k:run.gpu.fingerprint(m) for k,m in nets.items()}))
    trace=torch.zeros(1,39,dtype=torch.uint8)
    data=dict(inputs=torch.zeros(1,75,dtype=torch.uint8))
    monkeypatch.setattr(run.ev,'score',lambda *_:dict(correct=np.int64(1),counts=[32,32,32,8],
                       costs=dict(core_calls=np.int64(3343168)),errors=dict(nonfinite=np.int64(0))))
    observations={name:(dict.fromkeys(nets,trace),dict.fromkeys(nets,0.),1.) for name in ('actual','control')}
    row=dict(step=0,plan=report.pin(plan),timing=dict(overlap_ms=1),
             **{n:run.assess(v,data,n=='control') for n,v in observations.items()})
    path=tmp_path/'000000.zip'
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda:0)
    h=run.snapshot(path,row,nets,engine.state_dict(),observations)
    assert report.verify(path,plan,data)==dict(row,archive=h)
    with pytest.raises(ValueError):
        report.verify(path,{},data)
