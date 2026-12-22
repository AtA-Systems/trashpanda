"""Independent consistency checks on the context archive, never run a model."""
from collections import Counter, defaultdict
import gzip
from itertools import combinations
import json
from pathlib import Path

from scripts import ms5e2_context as r, ms5e2_context_report as report


ROOT = Path('reports/cognition')
RAW = ROOT/'ms5e2-context.json.gz'
COUNTS = ROOT/'ms5e2-context.json'


def test_public_replay():
    result = report.replay(RAW)
    assert (json.dumps(result,sort_keys=True,allow_nan=False)+'\n').encode()==COUNTS.read_bytes()
    assert result['freeze']=='c4526f426bbfc62c9adbb6cd578a8d20e9d0012923c7fa561a26466846d88589'


def test_suffix_pairs_and_margins():
    plan,rows,tokens,offsets,archive,old = r.prepare()
    raw = json.loads(gzip.decompress(RAW.read_bytes()))['raw']
    cells = json.loads(COUNTS.read_bytes())['cells']
    labels = old['labels']
    tok = r.tokenizers.Tokenizer.from_str(old['codec_text'])
    for lang,ids in tokens.items():
        # Form groups by the actual padded token suffix and the text of P,
        # not the target offset field used to define them in the reducer.
        groups = defaultdict(list)
        for i,((frame,n,p,pos,order,a,c),facts) in enumerate(rows):
            if pos==3 or order!='base' or frame not in (893,7901):
                continue
            assert [x[5] for x in facts]==[n]*3+[p]*3
            text = r.b.render(facts[3:],lang)
            tail = r.encode_text(tok,text)[1:]
            end = int(ids[i].count_nonzero())
            start = end-len(tail)
            assert ids[i,start:end].tolist()==tail
            groups[frame,p,pos,a,c,start,tuple(tail)].append(i)
        pairs = [pair for group in groups.values() for pair in combinations(group,2)]
        for seed in map(str,r.g.SEEDS):
            k = seed+'-'+lang
            obs = raw[k]
            assert len(obs)==plan['rows']+128
            wrong = set()
            for i,((_,_,p,pos,*_),facts) in enumerate(rows):
                grid,sign,place,sign_best,place_best = obs[i]
                x = grid[pos-1]
                if labels[x[6]]!='+':
                    wrong.add(i)
                assert sign_best<=sign and place_best<=place
                assert (sign_best>=0 if i not in wrong else sign_best<=0)
                assert (place_best>=0 if labels[x[5]]==p else place_best<=0)
            assert len(wrong)==cells[k]['stats']['all']['sign']
            assert all(a['identical'] for a in cells[k]['anchors'].values())
            assert not any(cells[k]['control'].values())
            context = cells[k]['context']
            assert len(pairs)==context['pairs']
            assert {tuple(x) for x in context['discordant']}=={(i,j) for i,j in pairs if (i in wrong)!=(j in wrong)}


def test_retrospective_position_and_lexical_checks():
    old,_ = r.g.panel()
    rows,_ = r.panel(old)
    previous = {v for _,v in old}
    cells = json.loads(COUNTS.read_bytes())['cells']
    for cell in cells.values():
        assert all(i==5 for v in cell['failures'] for i,j,x,y in v['diff'])
    assert Counter(tuple(d) for v in cells['18001-en']['failures'] for d in v['diff']) == {
        (5,2,'towel','Pilar'):12, (5,2,'towel','magazine'):1}
    assert Counter(tuple(d) for v in cells['18002-es']['failures'] for d in v['diff']) == {
        (5,5,'the basement','the kitchen'):39, (5,5,'the basement','the study'):9}
    en = cells['18002-en']
    bad = {tuple(v['key']) for v in en['failures']}
    assert Counter(((f,n,p,5,o,a,c) in bad,(f,n,p,4,o,a,c) in bad)
                   for (f,n,p,pos,o,a,c),_ in rows if pos==5)=={
                       (True,True):48,(True,False):5,(False,True):13,(False,False):2190}
    assert Counter(rows[v['i']][1][4][2] for v in en['failures'] if [5,6,'+','-'] in v['diff'])=={
        'notebook':77,'calculator':37}
    pairs = en['context']['discordant']
    assert len(pairs)==36 and sum(all(rows[j][1] not in previous for j in pair) for pair in pairs)==26
    assert len({i for pair in pairs for i in pair if rows[i][0] in bad})==19
