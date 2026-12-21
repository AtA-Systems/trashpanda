import pytest

from scripts.s18z_reviewed import banks, signature, prior
from scripts.s18x_data import annotated, ROLES
from scripts.s18y_data import render
from scripts.s18b2_alloc import NAMES, ITEMS, PLACES, WORDS, key

pytestmark = pytest.mark.acceptance


def test_reviewed_bank_and_roles():
    train,old,_,_ = prior()
    frames = banks()
    assert set(frames)=={'rate','monitor','locked'}
    for task,lang in train:
        seen = {signature(f) for f in train[task,lang]+old[task,lang]}
        world = key(task,NAMES[:4] if task in WORDS else () if task=='at' else NAMES[:2],
                    ITEMS[:2] if task in ('at','give') else (),PLACES[:2] if task in ('at','study','cook') else ())
        for split,group in frames.items():
            assert len(group[task,lang])==(16 if split=='locked' else 8)
            for i,f in enumerate(group[task,lang]):
                assert signature(f) not in seen
                seen.add(signature(f))
                facts,q = render(world,i,0,lang,f)
                for event,text in facts+[q]:
                    w,anchors = annotated(text)
                    assert w and set(anchors)=={r for r,v in zip(ROLES,event) if v and v!='+'}
