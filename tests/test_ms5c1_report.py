import json

import pytest

from scripts.ms5c1_report import PLAN, SEEDS, UNITS, selection


def test_locked_selection_excludes_early_and_resolves_ties():
    plan = json.loads(PLAN.read_bytes())
    traces = {str(seed): [dict(step=i*1000, sha256=f'{seed*i:064x}', nll=float(abs(21-i)),
                              counts=dict(UNITS), cumulative=[1., 1.]) for i in range(1,51)] for seed in SEEDS}
    fit = dict(panels=dict(stream=plan['stream'], validation=plan['reader'][0], confirmation=plan['reader'][1]),
               hardware='Tesla T4', seconds=60, traces=traces)
    result = selection(fit)
    assert len(result['pins']) == 9
    for seed in SEEDS:
        for route, i in [('early', 5), ('final', 50), ('selected', 21)]:
            assert result['pins'][f'{route}-{seed}.pt'] == f'{seed*i:064x}'
    traces[str(SEEDS[0])].pop()
    with pytest.raises(ValueError):
        selection(fit)
