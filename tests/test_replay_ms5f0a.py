"""Audit saved F.0a wires without language models or private checkpoints."""
import gzip
import json
from itertools import combinations
from pathlib import Path

import tokenizers

from scripts import ms5f0a as f


ROOT = Path('reports/cognition')


def test_f0a_receipt_and_shared_language_identity():
    raw = (ROOT / 'COG-EXP-019F0.json').read_bytes()
    assert f.digest(raw) == 'cfaeb2321c6643c084bb0a46f32f9d50b7eda0c65e10f7e42df55e00e93cd3bd'
    record = json.loads(raw)
    plan = record['plan']
    with gzip.open(ROOT / 'COG-EXP-019EB1.json.gz') as file:
        old = json.load(file)['plan']
    assert plan['states'] == old['states'] and plan['labels'] == old['labels']
    assert plan['tokenizer'] == f.digest(old['tokenizer'].encode())
    tok = tokenizers.Tokenizer.from_str(old['tokenizer'])
    assert f.fixtures(tok, plan['labels']) == plan['fixtures']
    result = f.verify(record)
    assert not result['plain'] and not result['complete']
    totals = [0, 0, 0]
    pairs = [0, 0, 0]
    for seed, start in record['traces'].items():
        for lang, cell in start.items():
            # Independently derive canonical field records from the raw IDs.
            canonical = [[x if x > 1 else 0 for x in row] if row[0] > 1 else [0] * 8
                         for row in cell['raw']]
            expected = plan['fixtures'][lang]
            assert cell['outputs'] == [a['tokens'] for a in expected['outputs']]
            observed = result['cells'][seed + '-' + lang]
            for g, name in enumerate(f.GROUPS):
                indices = range(4*g, 4*g+4)
                correct = sum(canonical[i] == expected['queries'][i]['target'] for i in indices)
                assert correct == observed['counts'][name]
                totals[g] += correct
                equal = [(i, j) for i, j in combinations(indices, 2) if canonical[i] == canonical[j]]
                assert equal == sorted(tuple(c['pair']) for c in observed['collisions']
                                       if c['pair'][0] in indices)
                pairs[g] += len(equal)
    assert totals == [4, 0, 0] and pairs == [3, 11, 9]
