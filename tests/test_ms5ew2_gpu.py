"""Test the static device path on local CPU, without allocating compute."""
import torch
from scripts import ms5ew2_prepare as prep
from scripts.ms5ew2_prepare import gpu as g, s


@torch.no_grad()
def test_logits_and_pointer_order():
    net = prep.prior.init(73)
    rows = list(s.schedule())
    packed = prep.probes(rows)
    x = torch.nn.functional.pad(packed,(0,0,0,64-len(packed)))
    states = [s.Initial() if k==0 else s.Hit(o,c,r) if k==1 else s.Miss() for k,o,c,r in x[:,64:].tolist()]
    grid = x[:,:64].reshape(-1,8,8)
    reference = net(s.CODEC.events(grid),states)
    got = g.logits(net,grid,x[:,64:],g.constants(prep.META,'cpu')[0])
    assert all(torch.equal(a,b) for a,b in zip(reference,got))
    action,ok = g.propose(got,grid)
    assert ok.all() and action.tolist()==[prep.action(s.pack(v)) for v in s.decisions(reference)]
    grid = torch.tensor([7,4]*32).view(1,8,8)
    action,_ = g.propose((torch.tensor([[0.,1.]]),torch.zeros(1,2,64),torch.zeros(1,5,118)),grid)
    assert action.tolist()==[[1,7,7,0,0,0,0,0]]


def test_transport_codes():
    params = g.constants(prep.META,'cpu')
    x = torch.tensor([[1,4,53,0,0,0,0,0],[1,4,4,0,0,0,0,0],[0,0,0,20,1,2,0,0],
                      [0,0,0,20,1,118,0,0],[0,0,0,20,0,1,0,0],[0,0,0,1,0,0,0,0]])
    assert g.status(x,params[1],False).tolist()==[4,2,0,1,1,1]
    assert g.status(x,params[1],True).tolist()==[3,2,0,1,1,1]
    store = torch.tensor([[4,53,104,5,53,110,4,53,5,53,103]]*3)
    x = torch.tensor([[1,4,53],[1,5,53],[1,6,53]])
    assert g.source(x,torch.ones(3,dtype=torch.bool),store).tolist()==[[1,5,53,103],[1,5,53,110],[2,0,0,0]]


def test_repeat_padding_hash():
    x = torch.randint(0,118,(2,g.N,39),dtype=torch.uint8)
    padded = torch.nn.functional.pad(x,(0,0,0,g.WAVES*32-g.N))
    y = padded.view(2,g.WAVES,32,39).transpose(0,1).repeat_interleave(4,dim=1)
    a,errors,h = g.summarize(y.reshape(g.WAVES,256,39))
    assert not errors and h==g.tensor_hash(y) and torch.equal(x,a)
    y[0,1,4,0] ^= 1
    assert g.summarize(y)[1]==1
