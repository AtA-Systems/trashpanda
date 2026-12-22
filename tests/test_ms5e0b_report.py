"""Post hoc checks on retained observations only. No calls to encoders or cores."""
from collections import Counter
from pathlib import Path

from scripts import ms5e0b as b


def test_singleton_error_mechanism_and_query_coverage():
    report = b.read(Path('reports/cognition/ms5e0b.json'))
    blocks, labels = b.stimuli(), report['plan']['labels']
    # (off-key-set valid inventions, false conflicts, false rooms) per sign.
    expected = {
        '18001': {'en': [(0, 0, 0), (0, 0, 0)], 'es': [(69, 3, 0), (38, 4, 6)]},
        '18002': {'en': [(0, 0, 0), (0, 0, 0)], 'es': [(71, 0, 0), (92, 14, 0)]},
        '18003': {'en': [(0, 0, 1), (0, 38, 7)], 'es': [(90, 0, 0), (103, 12, 6)]},
    }
    for seed, cells in expected.items():
        for lang, targets in cells.items():
            cell = report['raw'][seed][lang]
            stats = report['stats'][seed][lang]
            assert stats['queries'] == 16 and stats['paired_gate'] and stats['mention_gate']
            for shape in (*b.ORDERS, 'two_negative', b.BROAD):
                assert stats[shape]['all_queries'] == stats[shape]['exact'] == len(blocks[shape])
            for shape, target in zip(('positive', 'negative'), targets, strict=True):
                outside, conflicts, rooms = 0, 0, 0
                categories = Counter()
                for ((gold,), answers), slots in zip(blocks[shape], cell[shape], strict=True):
                    assert [j for j, _ in slots] in ([0], [0, 1])
                    facts = [tuple(labels[i] for i in row) for _, row in slots]
                    assert facts[0] == gold
                    if len(facts) == 2:
                        extra = facts[1]
                        assert extra[0] == 'at' and extra[6] == '+'
                        kind = b.classify(extra, gold)
                        categories[kind] += 1
                        outside += kind == 'invented_valid' and extra[2:4] not in b.KEYS
                    for key in b.KEYS:
                        got, = b.data.resolve(facts, b.parent.query(key))
                        if got != answers.get(key, b.MISSING):
                            if key in answers:
                                assert got == b.CONFLICT
                                conflicts += 1
                            else:
                                assert got in b.ROOMS
                                rooms += 1
                assert (outside, conflicts, rooms) == target
                assert conflicts + rooms == 2048 - stats[shape]['lookup']
                assert all(categories[k] == stats[shape][k] for k in ('malformed', 'invented_valid', 'duplicate'))


def test_portable_receipt_preserves_original_observations():
    result = b.read(Path('reports/cognition/ms5e0b.json'))
    assert all(not Path(name).is_absolute() for name in result['plan']['sources'])
    assert b.pin({k: result[k] for k in ('raw', 'stats')}) == (
        'c76249cccfdaa31471ea9ddebdfc0ab7b1bbcbd4a62aaa8000dbdef54865d32d')
