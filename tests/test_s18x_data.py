from collections import Counter
import pytest
import torch
from scripts.s18x_data import TASKS, LANGS, example, realize, annotated, ROLES, auxiliary, AUX
from scripts.s18x_prepare import TRAIN, HELD, tensorize, blank
from scripts.s18b2_alloc import pilot_worlds

pytestmark = pytest.mark.unit


def test_all_final_frame_bindings():
    worlds=pilot_worlds(set(),2)
    for lang in LANGS:
        for task in TASKS[lang]:
            assert len(TRAIN[task,lang])==7 and len(HELD[task,lang])==8
            for frame in TRAIN[task,lang]+HELD[task,lang]:
                rows=[example(*realize(worlds[task][0],0,j,lang,frame)) for j in range(2)]
                assert rows[0]['answer']!=rows[1]['answer'] and rows[0]['q']==rows[1]['q']
                def words(row):
                    bag=Counter()
                    for e,text in row['p']+row['q']:
                        w,p=annotated(text)
                        assert set(p)=={r for r,x in zip(ROLES,e) if x and x!='+'}
                        bag.update(w)
                    return bag
                assert words(rows[0])==words(rows[1])


def test_maintenance_and_routing_fail_closed():
    for lang in LANGS:
        for kind in AUX[:-1]:
            for i in range(16):
                a,b=[example(*auxiliary(kind,i,lang,j)) for j in range(2)]
                assert a['answer']!=b['answer']
    d=blank(2)
    d['q_fields'][0,0,0]=2
    with pytest.raises(ValueError,match='sparse'):
        tensorize(d)
