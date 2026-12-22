import pytest
import torch

from scripts.ms5b2b_report import trajectory
from scripts.train_ms5b2b import CHECKS, FAMILIES, joint


def test_joint_multiset_and_query():
    x = torch.zeros(4, 8, 8, dtype=torch.long)
    x[:, :2, 0] = 117
    x[:, 1, 7] = 84
    y = x.clone()
    y[0, :2] = x[0, :2].flip(0)
    y[1, 2] = x[1, 1]
    y[2, -1, 3] = 8
    y[3, 1] = x[3, 0]
    assert joint(x, y).tolist() == [True, False, False, False]


def test_patience_is_not_stability_or_selection():
    trace = [dict(step=s, nll=0.1, cumulative=[1, 2], counts=dict.fromkeys(FAMILIES, 50)) for s in CHECKS]
    trace[0]['counts']['direct'] = 64
    a = trajectory(trace)
    assert a['selected'] == 5000 and a['first_plateau'] == 20000 and a['stable'] and a['plateau']
    trace[35]['nll'] = 0.01
    trace[42]['counts']['edge'] = 40
    b = trajectory(trace)
    assert b['selected'] == 36000 and not b['stable'] and b['plateau']
    for r in trace[-3:]:
        r['counts']['direct'] = 64
    c = trajectory(trace)
    assert c['selected'] == 48000 and not c['plateau'] and c['first_plateau'] == 20000
    with pytest.raises(ValueError):
        trajectory(trace[:-1])
