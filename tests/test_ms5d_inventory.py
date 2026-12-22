"""Tiny synthetic practice ledgers. No evaluation assignments."""
from itertools import permutations

import pytest

from scripts.ms5d_inventory import audit_pool, data


def test_exclude_whole_groups_before_weighting():
    first = list(permutations('ABC'))
    second = list(permutations('DEF'))
    pool = audit_pool(first+second,('AB','BC'),{data._group('FED')})
    assert pool['groups_before']==2 and pool['groups']==1 and pool['assignments']==6
    assert pool['concentration']['query_pair']==dict(support=3,max_share=.333333,effective=3.)
    with pytest.raises(ValueError,match='empty'):
        audit_pool(first,('AB','BC'),{data._group('CBA')})


def test_group_uniform_then_role_uniform():
    candidates = [tuple('ABC'),tuple('CBA'),tuple('DEF')]
    stats = audit_pool(candidates,('AB','BC'),set())['concentration']
    assert stats['query_pair']['max_share']==.5
    assert stats['query_name']['max_share']==.25
