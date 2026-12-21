from collections import Counter
from itertools import islice

import pytest

from scripts.s18b2_alloc import key, NAMES, ITEMS, PLACES, WORDS, TASKS
from scripts.s18x_data import annotated, ROLES
from scripts.s18x_reviewed import TRAIN
from scripts.s18y_data import graphs, render, stream, STREAMS

pytestmark = pytest.mark.unit


def world(k):
    return key(k, NAMES[:4] if k in WORDS else () if k=='at' else NAMES[:2],
               ITEMS[:2] if k in ('at','give') else (), PLACES[:2] if k in ('at','study','cook') else ())


def test_four_person_binding():
    for k in WORDS:
        lang = 'en' if k in WORDS[:2] else 'es'
        for i in range(32):
            w = world(k)
            (left,a),(right,b) = graphs(w,i)
            assert a!=b and left[-1]==right[-1]
            assert len({e[1] for e in left[:4]})==4
            assert sorted(Counter(e[-1] for e in left[:4]).values())==[2,2]
            bags = []
            for side in (0,1):
                facts,q = render(w,i,side,lang,TRAIN[k,lang][i%7])
                bag = Counter()
                for event,text in facts+[q]:
                    words,ptr = annotated(text)
                    assert set(ptr)=={role for role,v in zip(ROLES,event) if v and v!='+'}
                    bag.update(words)
                bags.append(bag)
            assert bags[0]==bags[1]


def test_schedule():
    pools = {k:({},[world(k)],[world(k)]) for k in TASKS}
    frames = {k:v*5 for k,v in TRAIN.items()}
    for lang in ('en','es'):
        streams = [stream(pools,lang,arm,frames) for arm in STREAMS]
        for row in islice(zip(*streams),320):
            assert len({(k,i,ex['answer'],tuple(e for e,_ in ex['p']+ex['q'])) for k,i,ex in row})==1
