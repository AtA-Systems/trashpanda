import pytest
import torch

from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.lookup import Finish, Hit, Initial, Lookup, Miss
from trashpanda.cognition.tool_core import Prediction, ToolCore, decisions
from scripts.s18b_schema import Codec


def test_dimensions_and_stateless_heads():
    m = ToolCore().eval()
    assert sum(p.numel() for p in m.parameters())==294008
    assert not list(m.buffers())
    w = Codec(118).events(torch.zeros(3,8,8,dtype=torch.long))
    result = m(w,[Initial(),Miss(),Hit(4,76,103)])
    assert [tuple(x.shape) for x in result]==[(3,2),(3,2,64),(3,5,118),(3,64)]
    assert all(x.requires_grad for x in result[:3])
    assert not torch.equal(result.action[0],result.action[1])
    assert not torch.equal(result.action[1],result.action[2])
    assert result.ids.count_nonzero()==0
    with pytest.raises(ValueError):
        m(w,[Initial(),Miss(),Hit(118,76,103)])


@pytest.mark.parametrize('bad',[0.2,-1.,float('nan'),float('inf'),1.])
def test_wire_validation(bad):
    x = torch.zeros(1,32,256)
    x[0,0,4] = 1
    x[0,0,7] = bad
    valid = torch.ones(1,32,dtype=torch.bool)
    m = ToolCore()
    with pytest.raises(ValueError):
        m(Slots(x,valid),[Initial()])
    x.zero_()
    for i in (0,118,127):
        x.zero_()[0,0,i] = 1
        with pytest.raises(ValueError):
            m(Slots(x,valid),[Initial()])
    valid[0,0] = False
    with pytest.raises(ValueError):
        m(Slots(x.zero_(),valid),[Initial()])


def test_tie_order_aggregate_and_blanks():
    ids = torch.tensor([[7,4]*32])
    out = Prediction(torch.tensor([[0.,1.]]),torch.zeros(1,2,64),torch.zeros(1,5,118),ids)
    assert decisions(out)==[Lookup(7,7)]
    assert decisions(out._replace(ids=11-ids))==[Lookup(4,4)]
    ids[0,0] = 4
    assert decisions(out)==[Lookup(4,4)]
    ids.zero_()[0,0] = 7
    out.positions[0,0,0] = 1
    assert decisions(out)==[Lookup(0,0)]
    out.positions[0,1,0] = 10
    assert decisions(out)==[Lookup(0,7)]
    out.action.zero_()
    assert decisions(out)==[Finish((0,0,0,0,0))]
    out.positions[0,0,0] = float('nan')
    with pytest.raises(ValueError):
        decisions(out)
