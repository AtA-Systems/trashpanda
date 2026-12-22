"""Small independent checks of the symbolic quotient, without any fitted systems."""
from itertools import permutations

from scripts import ms5ew_capacity as cap


def brute(facts,query,hit):
    values = []
    for order in permutations(facts):
        ids = {}
        def rename(row):
            return (ids.setdefault(row[0],len(ids)),*row[1:])
        values.append(((tuple(map(rename,order)),rename(query)),rename(hit)))
    return min(values)


def test_exact_minimum_including_symmetric_handles():
    facts = (('y','red','k','+'),('x','red','k','+'),('y','blue','k','-'),('x','blue','k','-'))
    for q in [('z','blue'),('x','red')]:
        for obj in ('x','y','z','new'):
            hit = obj,'red','b'
            wire,maps = cap.normalized(facts,q,True)
            assert (wire,cap.extension(hit,maps)) == brute(facts,q,hit)
    assert cap.components([3,6,8],4)==[1,3]


def test_distinguish_aliases_and_returns():
    facts = (('a','red','k','+'),('b','blue','s','-'))
    q = ('a','red')
    alt = (('y','blue','s','-'),('x','red','k','+'))
    assert cap.normalized(facts,q,False)[0]!=cap.normalized(alt,('x','red'),False)[0]
    wire,maps = cap.normalized(facts,q,True)
    assert wire==cap.normalized(alt,('x','red'),True)[0]
    assert wire!=cap.normalized(facts,('b','red'),True)[0]
    assert len({cap.extension((obj,'red','k'),maps) for obj in ('a','b','x','y')})==3
    assert cap.extension(None,maps) is None
    assert cap.anchor((('a','red','r7','+'),('b','blue','r2','-')))==7


def test_single_synthetic_switch_and_bare():
    switch,bare = list(cap.world.groups())[:2]
    for group in (switch,bare):
        bucket = (cap.projection(group.keys),0 if group.keys else 'c0')
        counts,kinds,_,_ = cap.audit_bucket(bucket,[group],{})
        assert sum(kinds.values())==counts['requests']==cap.sym.SIZES[group.family]
        assert counts['invocations']==counts['requests']+counts['returned']
        for stage in ('initial','returned'):
            sizes = [counts[m+'/'+stage+'/distinct'] for m in cap.MODES]
            assert sizes==sorted(sizes,reverse=True) and min(sizes)>0
