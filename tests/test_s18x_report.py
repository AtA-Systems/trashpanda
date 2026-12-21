import json
from itertools import product
import numpy as np
import pytest

from scripts.s18x_report import ARMS, SEEDS, LANGS, TASKS, PANELS, KINDS, effect, summary

pytestmark = pytest.mark.acceptance


def test_effect_requires_signs_and_retention():
    d=np.ones((3,2,5,32))
    assert effect(d,d)['meets_rule']
    assert not effect(d,-d)['meets_rule']
    d[:,1]=0
    assert not effect(d,d)['meets_rule']
    with pytest.raises(ValueError):
        effect(d[0],d[0])


def test_synthetic_matrix(tmp_path):
    for seed,l,a in product(SEEDS,LANGS,ARMS):
        keys=list(product(TASKS[l],range(32),PANELS,KINDS))
        scores=[a=='B2' and panel=='UH' and kind=='bag' and i%2==0 for _,i,panel,kind in keys]
        path=tmp_path/f'{seed}-{l}-{a}.json'
        path.write_text(json.dumps(dict(keys=keys,pairs={'passage':scores})))
    s=summary(tmp_path)
    assert s['primary']['difference']==.5 and s['matched']['meets_rule']
    assert s['cells']['B2']['UH']['stable']['mean']['passage']==0
    assert s['cells']['B2']['UH']['bag']['languages']['passage']==[.5,.5]
    assert len(s['hashes'])==42
