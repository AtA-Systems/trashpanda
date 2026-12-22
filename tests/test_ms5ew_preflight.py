from itertools import islice

import pytest

import torch

from scripts import ms5ew_sandbox as s, ms5ew_preflight as run, ms5ew_verify as verify
from trashpanda.cognition.lookup import Initial, Lookup, Miss, execute
from trashpanda.cognition.tool_core import Prediction


def test_schedule():
    rows = list(s.schedule())
    assert len(rows)==13581 and sum(row.expected[0] for row in rows)==12557
    assert len(set(r.source.version for r in rows))==len(rows)
    assert all(r.renamed().renamed()==r for r in rows)
    assert len(run.controls(rows))==28
    for fam,group in run.panels(rows):
        assert len(group)==run.SIZES[fam]
        assert all(bool(row.grid[0][0])==(fam!='bare') for row in group)


class CopyQuery:
    def predict(self,wire,states):
        ids = s.CODEC.unpack_events(wire).flatten(1)
        n = len(ids)
        positions = torch.zeros(n,2,64)
        positions[:,0,58] = positions[:,1,59] = 100
        return Prediction(torch.tensor([[0.,1.]]*n),positions,torch.zeros(n,5,118),ids)


def test_repeated_call_and_wrong_key():
    rows = list(islice(s.schedule(),32))
    for r,(trace,_) in zip(rows,s.batches(rows,CopyQuery()),strict=True):
        assert trace['error']=='repeated_lookup' and trace['lookups']==1
        assert trace==execute(s.wire([r]),lambda w,st:r.request,r.dispatch,s.DOMAIN)
    r = next(x for x in rows if x.fault is not None)
    assert r.dispatch(r.request)==r.fault
    other = Lookup(*next(iter(r.source.records)))
    assert other!=r.request and r.dispatch(other)==r.source(other)
    assert type(r.dispatch(Lookup(7,116))) is Miss


@torch.inference_mode()
def test_synthetic_isolation_and_relabel():
    rows = list(islice(s.schedule(),6))
    m = run.init(73)
    states = [Initial() if i%2 else row.dispatch(row.request) for i,row in enumerate(rows)]
    output = m.predict(s.wire(rows),states)
    for i,r in enumerate(rows):
        assert run.same(m.predict(s.wire([r]),[states[i]]),[x[i:i+1] for x in output])
    other = [r.renamed() for r in rows]
    changed = m.predict(s.wire(other),[Initial() if i%2 else row.dispatch(row.request) for i,row in enumerate(other)])
    assert run.same(output[:3],changed[:3])
    assert all(r['error'] is None for r,_ in s.batches(rows,m,True))


@torch.inference_mode()
def test_parity_and_no_rescue():
    rows = run.controls(list(s.schedule()))
    m = run.init(74)
    for shadow in (False,True):
        timing = run.Counter()
        obs = s.batches(rows,m,shadow,timing)
        data = dict(observations=obs,seconds=100.,**timing)
        stats = verify.block(rows,data,'control' if shadow else 'actual')
        assert stats['requests']==28
        if shadow:
            assert stats['core_calls']==52 and stats['lookups']==24
        obs[0][0]['core_calls'] += 1
        with pytest.raises(ValueError):
            verify.block(rows,data,'control' if shadow else 'actual')
