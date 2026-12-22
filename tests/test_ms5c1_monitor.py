import copy
import json

import pytest

from scripts.ms5c1_monitor import monitor


UNITS = {'small': 64, 'large': 128}


def trace():
    return [dict(step=i * 1000, counts=dict(small=32, large=64), nll=1.0)
            for i in range(1, 51)]


def test_equal_macro_selection_and_no_decline():
    rows = trace()
    rows[3]['counts'] = UNITS.copy()  # ineligible
    rows[4]['counts']['large'] += 3
    for i in (5, 6, 7):
        rows[i]['counts']['small'] += 2
    rows[6]['nll'] = rows[7]['nll'] = 0.5
    original = copy.deepcopy(rows)
    result = monitor(rows, UNITS)
    assert rows == original
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result['selected'] == 7000
    assert result['best_score_count'] == 3
    assert result['best_score_nll_count'] == 2
    assert result['macro_percent'][5] == 51.5625
    for drop in result['drops']['40000_50000'].values():
        assert drop == dict(drop_pp=0.0, family=None, from_step=None, to_step=None)


def test_patience_is_descriptive_and_uses_rolling_mean():
    rows = trace()
    for row in rows[45:]:
        row['counts']['large'] += 2  # 0.78125 pp: two checks needed
    result = monitor(rows, UNITS)
    assert result['first_plateau'] == 20000
    assert result['selected'] == 46000
    assert result['resets'] == [47000]
    assert result['stale'] == 3 and not result['plateau']
    assert result['stable']


def test_collapse_at_40k_then_recovery():
    rows = trace()
    rows[3]['counts']['small'] = 64
    rows[4]['counts']['small'] = 40
    rows[39]['counts']['small'] = 0
    result = monitor(rows, UNITS)
    assert result['stable'] and result['plateau']
    assert result['tail_spread_pp'] == 0
    full = result['drops']['5000_50000']
    assert full['peak_to_trough'] == dict(drop_pp=62.5, family='small', from_step=5000,
                                          to_step=40000)
    assert full['adjacent'] == dict(drop_pp=50.0, family='small', from_step=39000,
                                    to_step=40000)
    assert result['drops']['40000_50000']['peak_to_trough']['drop_pp'] == 0


def test_terminal_collapse_and_inclusive_late_peak():
    rows = trace()
    for i in range(40, 51):
        rows[i-1]['counts']['large'] = 100 - 10 * (i - 40)
    rows[-1]['counts']['small'] -= 8
    result = monitor(rows, UNITS)
    assert not result['stable']
    assert result['tail_ranges'] == {'small': 8, 'large': 90}
    for window in result['drops'].values():
        assert window['peak_to_trough'] == dict(drop_pp=78.125, family='large',
                                                 from_step=40000, to_step=50000)
        assert window['adjacent'] == dict(drop_pp=12.5, family='small',
                                           from_step=49000, to_step=50000)


@pytest.mark.parametrize('small,large,stable', [(3, -6, True), (4, -6, False),
                                               (3, -7, False), (2, 0, False)])
def test_stability_requires_macro_and_both_family_ranges(small, large, stable):
    rows = trace()
    rows[40]['counts'] = dict(small=32 + small, large=64 + large)
    assert monitor(rows, UNITS)['stable'] is stable


@pytest.mark.parametrize('change', [
    {'step': 49000}, {'step': 50000.0}, {'nll': float('nan')}, {'nll': float('inf')},
    {'nll': -0.1}, {'nll': True}, {'nll': None}, {'counts': None}, {'counts': {}},
    {'counts': dict(large=128, small=64, extra=0)},
    *[{'counts': dict(large=64, small=x)} for x in (-1, 65, True, 1.0)],
])
def test_invalid_record(change):
    rows = trace()
    rows[-1].update(change)
    with pytest.raises(ValueError):
        monitor(rows, UNITS)


def test_invalid_schedule_or_units():
    rows = trace()
    for bad in (rows[:-1], rows + [rows[-1]], rows[::-1], tuple(rows), [None] * 50):
        with pytest.raises(ValueError):
            monitor(bad, UNITS)
    for bad in (None, {}, {'small': 32}, dict(UNITS, small=64.0)):
        with pytest.raises(ValueError):
            monitor(rows, bad)
