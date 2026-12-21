import json
import sys

import numpy as np
import pytest

from scripts import s18b2_power as power

pytestmark = pytest.mark.unit


def test_resampling_keeps_family_sizes_and_pairs():
    weights = power.bootstrap_weights(2000)
    assert weights.shape == (2000, 160)
    assert np.all(weights.reshape(-1, 5, 32).sum(axis=2) == 32)
    d = np.zeros((2, 5, 32, 2, 3), dtype=np.int8)
    d[..., 0, :] = 1
    d[..., 1, :] = -1
    result = power.evaluate(d, weights)
    assert result['mean_interval_width_pp'] == result['p_lower_above_zero'] == 0


def test_threshold_inclusive_and_sign_gates_separate():
    d = np.zeros((2, 5, 32, 2, 3), dtype=np.int8)
    d[:, 0, :8] = 1  # 48/960 = exactly five points
    weights = power.bootstrap_weights(2000)
    assert power.evaluate(d, weights)['p_both_and_sign_checks'] == 1
    d[0, 0, 0, 0, 0] = 0
    assert power.evaluate(d, weights)['p_at_least_5pp'] == 0.5
    d[:] = 0
    d[..., 0] = 1  # only one positive start
    result = power.evaluate(d, weights)
    assert result['p_both'] == 1
    assert result['p_both_and_sign_checks'] == 0
    d[:] = 0
    d[..., 0, :] = 1  # only one positive language
    assert power.evaluate(d, weights)['p_both_and_sign_checks'] == 0


def test_margins_and_positive_dependence():
    z = power.latent(np.random.default_rng(7), 500, 0.35, 0.15)
    d = power.differences(z, 0.05, 0.25)
    assert d.mean() == pytest.approx(0.05, abs=0.005)
    assert np.abs(d).mean() == pytest.approx(0.25, abs=0.005)
    same_frame = (d[:, :, ::2] * d[:, :, 1::2]).mean()
    cross_language = (d[..., 0, :] * d[..., 1, :]).mean()
    same_language = (d[..., 0] * d[..., 1]).mean()
    assert same_language > max(same_frame, cross_language)
    assert min(same_frame, cross_language) > 0.01


def test_cli_json_replay(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['power', '--trials', '10', '--draws', '30'])
    power.main()
    report = json.loads(capsys.readouterr().out)
    assert report == power.simulate(10, draws=30)
    assert not report['protocol_draw_count']
    assert report['bootstrap_seed'] == 18042
    assert {0, 5, 10} <= {row['true_pp'] for row in report['scenarios']}
    with pytest.raises(ValueError):
        power.simulate(1)
