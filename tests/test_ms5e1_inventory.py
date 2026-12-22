import json
from math import comb

import pytest

from scripts import ms5e1_inventory as inv


def test_inventory_replay():
    result = inv.inventory()
    assert result == json.loads((inv.ROOT/'ms5e1-inventory.json').read_bytes())
    keys = {inv.NAMES[name] for name in result['keys']}
    assert keys == inv.ALL - set(inv.e.KEYS) - set(inv.b.KEYS)
    assert len(keys) == 176
    assert all(min(v['training_queries'], v['prior_queries']) > 0 for v in result['keys'].values())
    assert result['remaining_groups']['retention'] == {'1': 0, '3': 886767}
    assert result['after_E0b']['key_pairs'] == comb(8, 2)*176 - sum(
        len(v['reserved']) for v in result['keys'].values()) == 4760
    assert result['fresh_paired']['two_negative'] == 9520
    assert result['unseen_after_retention'] == 2
    assert result['bound']['blocks'] >= 8
    assert result['bound']['min_cycle_pairs'] >= 5


def test_counts_exclude_self_and_distinguish_foil_axes():
    keys = {('cup', 'red'), ('cup', 'blue'), ('cup', 'green'), ('box', 'red')}
    counts = inv.foils(keys)
    assert counts['same_object'] == {'directed': 6, 'minimum': 0}
    assert counts['same_color'] == {'directed': 2, 'minimum': 0}


def test_no_silent_shrinkage():
    with pytest.raises(ValueError, match='insufficient capacity'):
        inv.witness(set(inv.b.KEYS), set())

    class AllSpent:
        def __contains__(self, keys):
            return True

    with pytest.raises(ValueError, match='no fresh'):
        inv.witness(inv.ALL, AllSpent())
