import pytest
import torch

from scripts import ms5ew3_confirm as c


def test_no_pooling_and_common_not_gate():
    starts={}
    for i,k in enumerate(c.STEPS):
        mask=[j!=i for j in range(32)]
        starts[k]=dict(score=dict(groups=[mask]*3+[[True]*8],c_groups=[mask]*3,
                                  counts=[31,31,31,8],c_counts=[31]*3))
    d=c.decision(starts)
    assert d['passed'] and d['common']==[29,29,29,8] and d['common_c']==[29]*3
    for key,i in [('counts',0),('counts',1),('counts',2),('c_counts',0),('c_counts',1),('c_counts',2),('counts',3)]:
        row=starts['18003']['score'][key]
        row[i]-=1
        assert not c.decision(starts)['passed']
        row[i]+=1
    del starts['18003']
    with pytest.raises(ValueError):
        c.decision(starts)


def test_selection_pins_and_tensor_drift():
    from scripts.ms5ew3_report import reduce
    old=c.original()
    assert reduce(old['rows'])==old['selection']
    assert c.lock(old,'unused')['steps']==c.STEPS
    old['selection']['starts']['18003']['selected']['step']=200000
    with pytest.raises(ValueError):
        c.lock(old,'unused')
    t=torch.zeros(3,dtype=torch.uint8)
    plan=dict(fields=dict(test=dict(sha=c.w.gpu.tensor_hash(t),shape=[3])))
    c.check_data(dict(test=t),plan)
    t[1]=1
    with pytest.raises(ValueError):
        c.check_data(dict(test=t),plan)
