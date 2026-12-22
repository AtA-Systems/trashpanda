from collections import Counter

from scripts import ms5e2_context as r, ms5e2_context_report as report


def test_design_and_controls():
    plan,rows,tokens,offsets,archive,old = r.prepare()
    assert len(rows)==6768 and len(set(plan['control']))==64
    assert Counter(k[3] for k,_ in rows)=={3:2256,4:2256,5:2256}
    assert all(v.shape==(6768,r.WIDTH[l]) for l,v in tokens.items())
    for (frame,n,p,pos,order,a,c),facts in rows:
        assert facts[pos-1][2]==a and facts[pos-1][5:7]==(p,'+')
        assert all(frozenset((n,p)) not in r.g.inv.BLOCKED[x[2:4]] for x in facts)
    assert not tokens['en'][plan['control'],-1].any()
    for l,v in tokens.items():
        for i in range(0,len(rows),4):
            assert all((v[i]!=v[i+j]).sum().item()==d for j,d in enumerate((0,2,2,4)))
    labels = old['labels']
    obs = [[[[labels.index(s) for s in f] for f in facts]+[[0]*8],1.,2.,1.,2.] for _,facts in rows]
    obs[0][0][2][6] = labels.index('-')
    ctrl = [obs[i] for i in plan['control']]
    result = report.cell(obs+ctrl+ctrl[::-1],rows,offsets['en'],labels,plan,archive,'en','18002',{})
    assert result['stats']['all']['wrong']==result['stats']['all']['sign']==1
    assert result['control']==dict(changed_ids=0,max_abs=0,reordered_differences=0)
    assert result['paired']['target_to_alt']['wrong']['10']==1
    assert result['paired']['5to3']['wrong']['01']==1


def test_direction():
    result = report.paired([((True,-3),(False,2)),((True,-1),(True,-2))])
    assert result['wrong']=={'10':1,'11':1} and result['mean_delta']==2
