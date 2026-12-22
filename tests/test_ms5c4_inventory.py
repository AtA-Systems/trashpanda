"""Capacity and accounting only: no learned scoring, training or fresh panels."""
import json
from pathlib import Path

from scripts import ms5c4_inventory as audit


def test_width_is_not_class_count():
    labels = ['', '<end>', 'older', *audit.NAMES]
    result = audit.slots(labels)
    assert result['names']==34
    assert result['first_out_of_range']==len(labels)<result['width']
    assert result['event_field_erased'] and result['answer_rejected']


def test_people_groups_ignore_order_and_do_not_consume_subsets():
    key = audit.b2._group
    a,b,c = audit.NAMES[:3]
    groups = {key((a,b)),key((b,a)),key((c,a,b)), 'location:other|group'}
    assert audit.capacity(groups,2)==dict(possible=561, excluded=1, remaining=560)
    assert audit.capacity(groups,3)['excluded']==1


def test_frozen_inventory_and_shortfalls():
    folder = Path(__file__).resolve().parents[1]/'reports/cognition'
    data = json.loads((folder/'ms5c4-inventory.json').read_bytes())
    assert data['sources']==audit.PINS
    for name, sha in audit.PINS.items():
        audit.checked(folder/(name+'.json'),sha)
    info = data['interface']
    assert info['concepts']==118 and info['spare_coordinates']==10
    assert info['names']==len(audit.NAMES)==data['practice']['names_in_each_endpoint_and_answers']
    assert data['practice']['query_pairs']==len(audit.b2._ALLOWED)==161
    h = data['history']
    assert h['protected']==640 and h['remaining_training_safe']==0
    assert h['groups']['2']['remaining']==sum(h['remaining_in_18a'].values())==22
    assert h['shortfall_one_panel']==10 and h['shortfall_two_panels']==42
    for size, counts in h['groups'].items():
        assert counts['possible']==counts['excluded']+counts['remaining']==audit.comb(len(audit.NAMES),int(size))
