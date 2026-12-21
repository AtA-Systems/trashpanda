import json

import numpy as np
import pytest

from scripts import s18z_stats as stats

pytestmark = pytest.mark.unit


def test_paired_intervals_and_omissions():
    uh = np.zeros(stats.SHAPE)
    # A single successful triple shared across starts, languages and both
    # large arms. Its multiplicity in each resample is Binomial(16, 1/16).
    uh[1:, :, :, 0, :4] = 1
    uh[1:, :, :, 1] = 1
    report = stats.analyze(uh, uh)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report == stats.analyze(uh, uh)
    assert report['bootstrap']['confidence'] == pytest.approx(1 - .05 / 3)
    contrasts = report['contrasts']
    assert set(contrasts) == {'W-S', 'D-S', 'D-W'}
    assert contrasts['D-W']['interval'] == [0, 0]
    assert contrasts['D-W']['decision'] == 'unresolved'
    for key in ('W-S', 'D-S'):
        result = contrasts[key]
        assert result['interval'] == pytest.approx([.2, .25])
        assert result['UH']['mean'] == 17 / 80
        assert result['decision'] == 'useful'
        assert result['leave_one_family_out']['location'] == .25
        assert result['leave_one_family_out']['transfer'] == 1 / 64
        omitted = result['leave_one_triple_out']['location']
        assert omitted == pytest.approx([.2] + [16 / 75] * 15)


def test_start_language_and_retention_gates():
    uh = np.zeros(stats.SHAPE)
    fs = np.ones_like(uh)
    uh[1, 0] = 1
    uh[2, :, 0] = 1
    report = stats.analyze(uh, fs)
    assert report['scores']['UH']['W']['starts'] == {'18001': 1, '18002': 0, '18003': 0}
    assert report['contrasts']['D-S']['UH']['languages'] == {'en': 1, 'es': 0}
    for key in ('W-S', 'D-S'):
        assert report['contrasts'][key]['decision'] == 'not established'
    assert report['contrasts']['D-W']['decision'] == 'D'
    uh[1, 1] = 1
    fs[1, :, :, :, :2] = 0
    result = stats.analyze(uh, fs)['contrasts']
    assert result['D-W']['decision'] == 'W'
    assert result['W-S']['decision'] == 'not established'
    fs[1, :, :, :, 1] = 1
    assert stats.analyze(uh, fs)['contrasts']['W-S']['decision'] == 'useful'


def test_exact_thresholds_and_zero_endpoint():
    uh = {'mean': .05, 'languages': {'en': .05, 'es': .05},
          'starts': {'18001': .05, '18002': .1, '18003': 0}}
    fs = {'mean': -.03}
    assert stats._decision('W-S', uh, fs, [.001, .1]) == 'useful'
    assert stats._decision('W-S', uh, fs, [0, .1]) == 'not established'
    assert stats._decision('D-W', {'mean': .03}, fs, [.001, .1]) == 'D'
    assert stats._decision('D-W', {'mean': -.03}, fs, [-.1, 0]) == 'unresolved'
    assert stats._decision('D-W', {'mean': .029}, fs, [.001, .1]) == 'unresolved'


def test_incomplete_or_invalid_panels_rejected():
    scores = np.zeros(stats.SHAPE)
    with pytest.raises(ValueError):
        stats.analyze(scores[:, :2], scores)
    for bad in (np.nan, np.inf, -1, 2):
        invalid = scores.copy()
        invalid.flat[0] = bad
        with pytest.raises(ValueError):
            stats.analyze(scores, invalid)


def test_synthetic_sensitivity(monkeypatch):
    monkeypatch.setattr(stats, 'DRAWS', 200)
    report = stats.sensitivity()
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    rows = report['scenarios']
    assert len(rows) == 6
    for weak, strong in zip(rows[:3], rows[3:]):
        assert weak['mean_interval_width'] < strong['mean_interval_width']
        for row in (weak, strong):
            assert row['mean_estimate'] == pytest.approx(row['true_gain'], abs=.005)
            assert row['D'] + row['W'] <= row['excludes_zero'] + 1e-12
