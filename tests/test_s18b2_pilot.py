from collections import Counter
import pytest
from scripts.s18b2_pilot import pair, decision, SEEDS, TASKS, pilot_worlds

pytestmark = pytest.mark.unit


def test_all_pilot_graphs_are_contrasts():
    for task,worlds in pilot_worlds(set()).items():
        assert len(set(worlds))==128
        for i,w in enumerate(worlds):
            (a,x),(b,y)=pair(w,i)
            assert Counter(v for e in a for v in e)==Counter(v for e in b for v in e)
            assert a[-1]==b[-1] and x!=y
            assert all(len(t)==1 and t[0] not in ('not specified','conflicting information') for t in (x,y))


def test_thresholds():
    scores={s:dict.fromkeys(TASKS,128) for s in SEEDS}
    for s in SEEDS:
        scores[s]['at']=96
    assert decision(scores)['passed']
    scores[SEEDS[0]]['at']-=1
    assert not decision(scores)['passed']
    with pytest.raises(ValueError):
        decision({})
