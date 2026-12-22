import json
from pathlib import Path

import pytest

from scripts import ms5e0_review as review

SOURCE = Path(__file__).resolve().parents[1] / 'reports/cognition/ms5e0.json'


def test_classify_full_schema():
    gold = ('at', '', 'box', 'red', '', 'the kitchen', '+', '')
    assert review.classify(gold, gold) == 'duplicate'
    other = ('at', '', 'shirt', 'white', '', 'the study', '+', '')
    assert review.classify(other, gold) == 'invented_valid'
    for index, field in [(3, 'the bedroom'), (5, ''), (2, 'red'), (6, ''), (1, 'Julia')]:
        bad = list(other)
        bad[index] = field
        assert review.classify(tuple(bad), gold) == 'malformed'


def test_saved_counts_and_exclusive_replay(tmp_path):
    dest = tmp_path / 'review.json'
    review.main([str(SOURCE), str(dest)])
    saved = json.loads(dest.read_bytes())
    assert set(saved['cells']) == {'18001', '18002', '18003'}
    expected = {'18001': (1, 4, 27, 2, 16), '18002': (9, 16, 7, 0, 7), '18003': (6, 0, 22, 6, 22)}
    for seed, block in saved['cells'].items():
        assert set(block) == {'en', 'es'}
        for lang, cell in block.items():
            dup, bad, invented, original, expanded = expected[seed] if lang == 'es' else (0,) * 5
            assert cell['distinct_passages'] == cell['gold_preserved'] == cell['invariant_fact_grids'] == 32
            assert cell['saved_query_matches'] == 96
            assert cell['exact_facts'] == 32 - dup - bad - invented
            assert cell['extras'] == dict(duplicate=dup, malformed=bad, invented_valid=invented)
            assert cell['malformed_reasons'] == dict(wrong_type=bad if seed == '18001' else 0,
                                                     missing=bad if seed == '18002' else 0)
            assert set(cell['examples']) == {k for k, n in cell['extras'].items() if n}
            assert cell['original_irrelevant'] == dict(rows=64, false_rooms=original)
            assert cell['all_other_saved_keys'] == dict(rows=480, false_rooms=expanded)
            passages = cell['passages']
            assert len({tuple(p['gold']) for p in passages}) == 32
            assert sorted(i for p in passages for i in p['original_rows']) == list(range(96))
            assert all(p['gold_slot'] == 0 for p in passages)
            assert all(e['slot'] == 1 for p in passages for e in p['extras'])
    review.main([str(SOURCE), str(dest)])
    dest.write_bytes(b'other')
    with pytest.raises(ValueError, match='refusing'):
        review.main([str(SOURCE), str(dest)])
    assert dest.read_bytes() == b'other'


@pytest.mark.parametrize('slot, message', [(7, 'query drift'), (0, 'query-dependent')])
def test_reject_drift(slot, message):
    report = json.loads(SOURCE.read_bytes())
    obs = report['raw']['18001']['en']
    obs['single'][0][slot][2] = 0
    with pytest.raises(ValueError, match=message):
        review.review_cell(obs, report['freeze']['labels'])
