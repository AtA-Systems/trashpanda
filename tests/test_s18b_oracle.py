import pytest

from scripts.s18b_oracle import graph, bank, resolve

pytestmark = pytest.mark.acceptance


def test_every_dev_bag_projection_agrees_with_bank():
    count = 0
    for split,fam,kind,i,_,args in bank.worlds():
        if (split,kind)!=('dev','bag'):
            continue
        for lang in bank.LANGS:
            for side in (0,1):
                answer = resolve(*graph(fam,lang,args,i,side))
                for order in (0,1):
                    assert answer==(bank.render(lang,split,fam,kind,args,i,order,side)[1]['en'],)
                    count += 1
    assert count==640
