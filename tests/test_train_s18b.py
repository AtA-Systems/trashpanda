import pytest
import torch
from scripts.train_s18b import (ARMS, CAL_COST, COST, MATCHES, STEPS, Trial, prefix,
                                 rehearse, sdpa_kernel, SDPBackend, weights)
from scripts.s18b_prepare import prepare, training_batch

pytestmark = pytest.mark.acceptance


def test_timing_replay_and_accounting():
    torch.set_num_threads(1)
    with sdpa_kernel(SDPBackend.MATH):
        _, result = rehearse(prepare(4), 'cpu', repeats=1)
    assert set(result['seconds_per_batch']) == {*ARMS, 'fold', 'predict'}
    for step, charge in zip(MATCHES, [0, CAL_COST], strict=True):
        assert 0 <= STEPS*COST['reader'] + charge - step*COST['text'] < COST['text']
        assert 0 < step < STEPS


def test_clean_sensitivity_identical_until_corruption():
    pack = prefix(prepare(5), 4)
    assert len(pack['groups']) == 64
    trial = Trial(pack, 18001, 'hybrid', 'cpu')
    for i in range(2):
        batch = training_batch(pack, i)
        fields = batch['fields']
        trial.step(batch, i, fields if not i else torch.zeros_like(fields))
        clean = weights(trial.modules['clean'])
        core = weights(trial.modules['core'])
        assert all(torch.equal(clean[k], core[k]) for k in clean) == (i == 0)
    assert trial.state(terminal=True)['optim'] is None
