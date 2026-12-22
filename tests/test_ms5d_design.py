"""Exercise abstract roles, not the protected people assignments."""
from collections import Counter
from itertools import permutations,product

from scripts import ms5d_design as d
from scripts.s18b_schema import records


def signature(row):
    q = row['query']
    return [(fact[0],tuple(bool(x) and x==y for x in fact for y in q)) for fact in row['facts']]


def test_all_contrasts():
    missing = (d.worlds._MISSING,)
    for family, patterns in d.PAIRS.items():
        names = {k:'Role'+k for k in set(''.join(patterns)) - {' '}}
        for order in permutations(range(len(patterns[0].split()))):
            for dim,swap,inverse,reverse in product(('older','heavier'),(0,1),(0,1),(0,1)):
                (x,r0,t0),(y,r1,t1) = d.twins(family,names,list(order),dim,swap,inverse,reverse)
                assert x['query']==y['query'] and x['question']==y['question']
                assert all(x['passage'][l]!=y['passage'][l] for l in ('en','es'))
                winner = (names['C' if reverse else 'A'],)
                assert t0==winner
                if family in d.INDIRECT:
                    assert r0==r1==t1==missing
                else:
                    assert r0==t0 and r1==t1
                    assert t1==((names['A' if reverse else 'C'],) if family=='direct' else winner)
                if family=='reconnect':
                    assert signature(x)==signature(y)
                    for i in (1,4):
                        assert Counter(f[i] for f in x['facts'])==Counter(f[i] for f in y['facts'])
                    for lang in ('en','es'):
                        assert sorted(x['passage'][lang].replace('.','').split())==sorted(y['passage'][lang].replace('.','').split())


def test_raw_practice_capacity():
    groups=set()
    count=0
    for names in d.reconnect_candidates():
        assert len(set(names))==5
        mapping=dict(zip('ABCDE',names))
        for edge in ('AB','BC','DE','BE','DC','AC'):
            assert frozenset(mapping[k] for k in edge) in d.data._ALLOWED
        count+=1
        groups.add(d.data._group(names))
    assert (count,len(groups))==(19020,3868)


def test_premise_deletions_follow_logical_roles_after_reversal_and_shuffle():
    for family in d.INDIRECT:
        names = {k:'Role'+k for k in 'ABCDE'[:5 if family=='reconnect' else 3]}
        for order in permutations(range(len(d.PAIRS[family][0].split()))):
            for args in product(('older','heavier'),(0,1),(0,1),(0,1)):
                row,_,target = d.twins(family,names,list(order),*args)[0]
                for role in order:
                    subset = tuple(f for i,f in enumerate(row['facts']) if order[i]!=role)
                    packed = records(subset, row["query"])
                    assert packed[:len(subset)] == subset and packed[-1] == row["query"]
                    assert not any(any(event) for event in packed[len(subset):-1])
                    expected = target[0] if role==2 else d.worlds._MISSING
                    assert d.worlds.infer(subset,row['query'])==expected
