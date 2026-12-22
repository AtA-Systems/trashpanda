import pytest
import torch

from scripts import train_ms5c2 as t, ms5c2_report as r


def test_schedule_and_optimizer():
    assert t.rate('fixed', 200000) == t.rate('decay', 50000) == .0006
    values = [t.rate('decay', i) for i in range(50001, 200001, 1000)]
    assert all(x > y for x,y in zip([.0006]+values, values))
    assert values[-1] == .00006
    with pytest.raises(ValueError):
        t.rate('fixed', 200001)
    data = dict(fields=torch.zeros(1,24,8,8,dtype=torch.long), codes=torch.tensor([3,1,0,0,0]).expand(1,24,5))
    manifest = {'vocab':32, 'labels':list(range(10))}
    fits = [t.Scheduled(t.base.System('categorical',18001,manifest,None), data) for _ in t.ARMS]
    for fit in fits:
        fit.tick(0)
    assert t.fingerprint(fits[0].net)==t.fingerprint(fits[1].net)
    for arm,fit in zip(t.ARMS,fits):
        fit.set_rate(t.rate(arm,200000))
        fit.tick(0)
        fit.check(2)
        batch = {k:v[0].repeat(6,*([1]*(v.ndim-2)))[:128] for k,v in data.items()}
        result = t.measure(fit, {'direct':batch})
        assert result['masks']['direct'].count('1')==t.base.validate(fit,{'direct':batch})['counts']['direct']
    assert t.fingerprint(fits[0].net)!=t.fingerprint(fits[1].net)


def test_selection_and_strata():
    exposure = {k:'0122'*16 for k,n in r.UNITS.items() if n==64}
    trace = [dict(step=i, masks={k:'1'*n for k,n in r.UNITS.items()}, nll=float(i!=15000),
                  lr=torch.tensor(t.rate('fixed',i)).item(), sha256='a'*64,cumulative=[1.,1.])
             for i in range(5000,200001,5000)]
    summary = r.summarize(trace, 'fixed', exposure)
    assert summary['selected']==15000 and summary['stable']
    assert summary['curve'][0]['exposure']['seen']==[288,288]
    trace[-1]['masks']['direct']='0'*64
    assert not r.summarize(trace,'fixed',exposure)['stable']
    with pytest.raises(ValueError):
        r.summarize(trace[:-1],'fixed',exposure)
