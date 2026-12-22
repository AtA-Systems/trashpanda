import pytest

from scripts.run_ms5b2a import classify, contrast, reduce_fit


def test_extras_and_omissions_are_separate():
    a = ('older', 'x', '', '', 'y', '', '+', '')
    b = ('older', 'y', '', '', 'z', '', '+', '')
    s = ('older', 'y', '', '', 'y', '', '+', '')
    assert classify([a, b], [b, a])['exact'] == 1
    assert classify([a, b], [b, a, b])['surplus_only'] == 1
    assert classify([a, b], [b, s]) == dict(n=1, exact=0, missing=1, surplus_only=0,
                                             over=0, under=0, self_link=1)


def test_inversion_is_graded_in_surface_roles_not_canonical_order():
    labels = ['', '<end>', 'younger', 'x', 'y', '+']
    event = [2, 3, 0, 0, 4, 0, 5, 0]
    gold = tuple(labels[i] for i in event)
    row = dict(mask='111', family='rewire3', dimension='older', facts=(gold,)*3, world=0)
    out = reduce_fit([row, row], [[event]*3, [event]*4], labels)
    assert out['counts']['rewire3:younger']['exact'] == 1
    assert out['rewire_age']['younger'][0] == 1
    assert out['order_switches']['rewire3:older'] == 1


def test_world_resampling_keeps_arms_together():
    fits = {f'{a}-18002-en.pt': {'rewire_age': {'younger': [6]*64, 'older-mixed': [18]*64}}
            for a in 'BC'}
    fits['C-18002-en.pt']['rewire_age']['younger'] = [0]*64
    assert contrast(fits) == dict(by_arm_pp={'B': 50, 'C': -50}, delta_pp=0, ci95_pp=[0, 0])
    fits['B-18002-en.pt']['rewire_age']['younger'].pop()
    with pytest.raises(ValueError):
        contrast(fits)
