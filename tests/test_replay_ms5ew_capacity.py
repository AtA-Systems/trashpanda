"""Quick independent capacity identities. Full recomputation: scripts.ms5ew_capacity verify."""
from collections import Counter
import json
from itertools import combinations

from scripts import ms5ew_capacity as c


def test_unordered_key_graph_and_room_projections():
    # Independent invariant for an L: color shared by two items, then singleton color.
    # Swapping color names is NOT an equivalence. Every legal local pair has one start.
    pairs = {frozenset((j,(j+d)%8)):j for j in range(8) for d in (1,3)}
    assert len(pairs)==16
    signed = {f:set() for f in c.FAMILIES[:-1]}
    for (signature,start),items in c.candidates().items():
        if not signature:
            continue
        for g,metadata in items:
            hist = Counter(int(key[1][1:]) for key in g.keys)
            (common,two),(single,one) = hist.most_common()
            assert (two,one)==(2,1)
            signed[g.family].add((single-common)%8)
            assert {pairs[frozenset(int(r[1:]) for r in rooms[:2])] for _,_,rooms,_ in c.world.layouts(g)}=={start}
    assert sorted(map(len,signed.values()))==[2,2,2]
    assert all(not (a & b) for a,b in combinations(signed.values(),2))


def test_receipt_identities():
    receipt = json.loads(c.ROOT.read_bytes())
    assert receipt['sources']==c.lock()
    result = receipt['result']
    for family,stats in result['totals']['expanded'].items():
        n = 8 if family=='bare' else 128
        assert stats['groups']==4*n
        assert stats['unordered/initial/components_size_4']==n
        assert stats['requests']==4*n*c.sym.SIZES[family]==sum(result['versions'][family].values())
        assert stats['invocations']==stats['requests']+stats['returned']
        for phase in ['initial','returned']:
            assert stats[f'literal/{phase}/shared']==0
            sizes = [stats[f'{mode}/{phase}/distinct'] for mode in c.MODES]
            assert sizes==sorted(sizes,reverse=True)
            assert stats[f'unordered/{phase}/memberships']==4*sizes[-1]
        if family!='bare':
            assert sorted(result['balanced_orbits_by_room_offset'][family].values())==[2]*8
    assert result['totals']['expanded']['bare']['unordered/initial/distinct']==8
    assert len(result['shortcut_witnesses'])==11
