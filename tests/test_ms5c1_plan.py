from collections import Counter
import json
from pathlib import Path

import pytest

from scripts import ms5c1_plan as plan
from scripts.s18_frames import STATUS


@pytest.fixture(scope='module')
def reservations():
    return plan.reserve()


def test_installed_inventory(reservations):
    reader, swap, forbidden = reservations
    report = json.loads((Path(__file__).resolve().parents[1]/'reports/cognition/ms5c1-plan.json').read_bytes())
    assert report['reader'] == list(map(plan.pin, reader))
    assert report['downstream'] == plan.pin(swap)
    assert report['exclusions'] == plan.pin(sorted(forbidden))
    assert not report['practice_overlap'] and report['practice_singles'] == 40
    groups = set()
    for panel in reader:
        assert len(panel) == 16
        g = plan._comparisons(panel)
        assert len(g) == 9*64 and not groups & g
        groups.update(g)
    for split in swap.values():
        assert len(split) == 5
        for key, values in split.items():
            size = {'edge': 3, 'mixed': 3, 'reconnect': 5}.get(key, 4)
            assert all(g.count('|')+1 == size for g in values)
            assert len(set(values)) == 64 and groups.isdisjoint(values)
            groups.update(values)
    assert groups <= forbidden


def test_shortcuts_disagree_with_required_answers(reservations):
    reader, _, _ = reservations
    for panel in reader:
        for key in plan.CONTROLS:
            rows = panel[key]
            assert len(rows) == 128
            sizes, winners = Counter(), Counter()
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                sizes[len(a['facts'])] += 1
                assert a['group'] == b['group']
                expected = 'missing' if key == 'dimension' else 'conflict'
                assert a['answer'] == (STATUS[expected][0],)
                assert b['answer'][0] in (b['query'][1], b['query'][4])
                winners[b['answer'][0] == b['query'][1]] += 1
                if key == 'repeat':
                    assert a['query'] == b['query']
                    assert len(set(a['facts'])) == 3 and len(set(b['facts'])) == 2
                    for lang in ('en', 'es'):
                        assert Counter(a['passage'][lang].replace('.', '').split()) == Counter(
                            b['passage'][lang].replace('.', '').split())
                else:
                    assert a['facts'] == b['facts'] and a['passage'] == b['passage']
                    if key == 'dimension':
                        assert a['query'][1:] == b['query'][1:] and a['query'][0] != b['query'][0]
                    else:
                        assert a['query'][0] == b['query'][0]
                        names = Counter(e[i] for e in a['facts'] for i in (1, 4))
                        if len(a['facts']) == 4:
                            assert set(names.values()) == {2}
            assert winners == {True: 32, False: 32}
            if key == 'scope':
                assert sizes == {3: 32, 4: 32}
