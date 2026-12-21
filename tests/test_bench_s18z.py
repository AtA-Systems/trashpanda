import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from scripts.bench_s18z import Direct, Group, COUNTS, SEEDS, SHAPES, dummy, finite, parity, stack
from scripts.s18b2_model import Encoder
from scripts.train_s18x import objective, NAMES

pytestmark = pytest.mark.acceptance


def test_reference():
    torch.set_num_threads(1)
    x = dummy(42,'cpu',2)
    batch = {s+'_'+k:t for s,side in zip(('p','q'),x) for k,t in zip(NAMES,side)}
    ref = Encoder(False,18001)
    new = Direct(96,2,18001)
    with sdpa_kernel(SDPBackend.MATH):
        a,b = objective(ref,batch),new(x)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        a.backward()
        b.backward()
    for p,q in zip(ref.parameters(),new.parameters(),strict=True):
        torch.testing.assert_close(p,q,rtol=0,atol=0)
        torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)


@sdpa_kernel(SDPBackend.MATH)
def test_independent_steps():
    torch.set_num_threads(1)
    for shape,count in zip(SHAPES,COUNTS,strict=True):
        assert sum(p.numel() for p in Direct(*shape,1).parameters())==count
        assert parity(shape, SEEDS[:2], 'cpu',2)['passed']
    group = Group(SHAPES[0],SEEDS,'cpu')
    for i in range(2):
        group.step(stack([dummy(j+10*i,'cpu',2) for j in range(6)]))
    finite(group,2)
