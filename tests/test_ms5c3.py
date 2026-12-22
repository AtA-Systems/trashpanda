import json
from pathlib import Path

import pytest
import torch

from scripts import train_ms5c3 as t
from scripts.ms5c3_probe import NAMES, count


def test_architecture_and_gradients():
    manifest = {'vocab':32, 'labels':list(range(10))}
    data = dict(fields=torch.zeros(1,24,8,8,dtype=torch.long), codes=torch.tensor([3,1,0,0,0]).expand(1,24,5))
    data['fields'][:,:,[0,7],:2] = torch.tensor([2,3])
    fits = [t.Scheduled(t.base.System(t.architecture(a),18001,manifest,None),data) for a in t.ARMS]
    a,b,c = [t.fingerprint(f.net) for f in fits]
    assert a==b and c.pop('match.weight') and a==c
    for fit in fits:
        fit.tick(0)
        fit.check(1)
    assert fits[-1].net.match.weight.grad.abs().sum()>0
    with pytest.raises(ValueError):
        t.architecture('combined')


def test_probe_categories():
    labels = ['', '', 'not specified', 'conflicting information', *NAMES]
    target = torch.tensor([[2,1,0,0,0]]*4)
    pred = target.clone()
    pred[:2,0] = torch.tensor([4,3])
    assert count(pred,target,labels)==dict(pairs=1,mask='0011',wrong={'name':1,'conflict':1})


def test_audit_masks():
    p = Path(__file__).resolve().parents[1]/'reports/cognition/ms5c3-probe.json'
    r = json.loads(p.read_bytes())
    assert len(set(r['groups']))==512
    for trace in r['results'].values():
        for cells in trace.values():
            for cell in cells.values():
                mask = cell['mask']
                assert len(mask)==128 and mask.count('0')==sum(cell['wrong'].values())
                assert cell['pairs']==sum(a==b=='1' for a,b in zip(mask[::2],mask[1::2]))
