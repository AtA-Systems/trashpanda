import json
from pathlib import Path

import pytest

from scripts.ms5b2_report import CONTRAST, bootstrap, verify, weight_pins


def test_world_contrast_is_stratified_and_paired():
    diffs = dict(zip(CONTRAST, ([6]*64, [0]*64, [-3]*64), strict=True))
    expected = 100/6
    estimates = bootstrap(diffs)
    assert estimates['delta_pp'] == pytest.approx(expected)
    assert estimates['ci95_pp'] == pytest.approx([expected, expected])
    diffs['edge'].pop()
    with pytest.raises(ValueError):
        bootstrap(diffs)


def test_frozen_receipt_uses_fit_ids():
    ids = {f'{a}-{s}-{l}': 'sha' for a in 'BC' for s in (18001, 18002, 18003) for l in ('en', 'es')}
    assert weight_pins({'terminal': ids}) == {k+'.pt': v for k, v in ids.items()}
    ids['B-18001-en.pt'] = ids.pop('B-18001-en')
    with pytest.raises(ValueError, match='fit IDs'):
        weight_pins({'terminal': ids})


def test_published_counts_and_contrast():
    path = Path(__file__).resolve().parents[1] / 'reports/cognition/ms5b2.json'
    data = json.loads(path.read_bytes())
    assert verify(data) == data['contrast']
    data['world_differences']['edge'][0] += 1
    with pytest.raises(ValueError, match='contrast'):
        verify(data)
