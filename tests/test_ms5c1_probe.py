from random import Random

from scripts.ms5c1_plan import controls
from scripts.ms5c1_probe import scores
from scripts.s18b_schema import records


def test_scope_counts_support_and_multiplicity():
    rows = list(controls('scope', Random(19014), set()))
    labels = ['', '<end>'] + sorted({v for r in rows for e in (*r['facts'], r['query']) for v in e if v})
    grids = [[[labels.index(v) for v in e] for e in records(r['facts'], r['query'])] for r in rows]
    i = next(i for i in range(1, 128, 2) if len(rows[i]['facts']) == 4)
    twin = next(j for j in range(4) if grids[i].count(grids[i][j]) == 2)
    grids[i][twin] = [0]*8
    s = scores(rows, grids, labels)
    assert s['joint'] == {'conflict': 64, 'supported': 63, 'pairs': 63}
    assert s['scope3'] == {'joint': 32, 'lookup': 32}
    assert s['scope4'] == {'joint': 31, 'lookup': 32}
