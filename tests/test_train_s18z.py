from types import SimpleNamespace
import time

import pytest
import torch

from scripts import train_s18z as z

pytestmark = pytest.mark.acceptance


def test_work_budget_and_windows():
    torch.set_num_threads(1)
    work = z.cuts(z.costs())
    assert work==dict(S=30000,W=7261,D=6495)
    assert set(work.values())<=set(z.endpoints(False,work))
    assert z.endpoints(True,work)[-1]==5000
    assert z.endpoints(False,work)[-1]==60000
    g = z.gate(.25,10,125,406*2**20,18,30*2**20)
    assert g['projected']==65000*.25+630 and g['required']>g['projected']*1.35
    with pytest.raises(TimeoutError):
        z.guard(dict(deadline_epoch=time.time()+100))


def test_full_schedule_with_disposable_fits(monkeypatch):
    class Fit:
        def __init__(self,shape,seed,peak):
            self.shape,self.seed,self.peak = shape,seed,peak
            self.model = self
            self.step = self.halvings = 0
        def halve(self):
            self.halvings += 1
        def state(self):
            return dict(step=self.step,shape=self.shape,halvings=self.halvings)
        def flush(self):
            return dict(loss=1.,clip_frac=.1,grad_norm=.5)
    class Saves:
        generation = 0
        def save(self,step,items,kind):
            d = dict(items)
            assert d
            self.generation += 1
            if kind=='terminal':
                for key,obj in d.items():
                    if 'final' in obj:
                        assert obj['final']['halvings']==2 and obj['selected']==15000
                    else:
                        assert obj['model']==step
    def tick(active,data,i):
        for f in active.values():
            assert f.step==i
            f.step += 1
    def validate(model,panel):
        return dict(loss=1.,nll=1.,score=float(model.peak==.0003),joint=0.,familiar=.4)
    monkeypatch.setattr(z,'Fit',Fit)
    monkeypatch.setattr(z,'tick',tick)
    monkeypatch.setattr(z,'validate',validate)
    monkeypatch.setattr(z,'weights',lambda f:f.step)
    monkeypatch.setattr(z,'cuda_checks',lambda *args:dict(en=None,es=None))
    monkeypatch.setattr(torch.cuda,'get_rng_state',lambda:None)
    args = (None,None,dict(S=30000,W=7261,D=6495),Saves(),SimpleNamespace(status=lambda *a,**k:None),
            dict(deadline_epoch=time.time()+2000))
    tuning = z.phase(True,None,*args)
    rates = z.pick(tuning['history'],tuning['failed'])
    assert rates==dict.fromkeys('SWD',.0003)
    main = z.phase(False,rates,*args)
    assert len(main['stopped'])==18 and {r['step'] for r in main['stopped'].values()}=={30000}
    assert [e['step'] for e in main['archives'] if e['tag']=='snapshot']==[5000,6495,7261,15000,30000]
