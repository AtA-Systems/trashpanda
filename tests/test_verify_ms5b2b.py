import pytest

from scripts.verify_ms5b2b import ARMS, COMPARISONS, ROUTES, bootstrap, check_cell


def test_preserves_paired_policy_deltas():
    scores = {a: {f: [i]*64 for f in COMPARISONS} for i, a in enumerate(ARMS)}
    result = bootstrap(scores)
    for key, delta in [('early->final', 100/6), ('early->selected', 100/3), ('final->selected', 100/6)]:
        assert result[key]['delta_pp'] == pytest.approx(delta)
        assert result[key]['ci95_pp'] == pytest.approx([delta]*2)


def test_breaks_require_a_previous_success():
    cell = dict(units=64, routes={k: dict(joint=2) for k in ROUTES},
                paired={k: dict(joint=[2, 2, 2, 2]) for k in
                        ('original->early', 'original->selected', 'original->final',
                         'early->final', 'early->selected')})
    check_cell('direct', cell)
    cell['paired']['early->selected']['joint'] = [2, 2, 3, 3]
    with pytest.raises(ValueError):
        check_cell('direct', cell)
