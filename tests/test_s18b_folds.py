import json

import pytest
import torch

from scripts.s18b_folds import Fitter, calibrate
from scripts.s18b_noise import fold
from scripts.s18b_prepare import LANGS, prepare
from scripts.s18b_system import SEEDS, System

pytestmark = pytest.mark.acceptance


@pytest.fixture(scope='module')
def tiny():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield prepare(2)
    finally:
        torch.set_num_threads(threads)


def test_fold_replay_and_lineage(tiny, monkeypatch):
    steps, held, beats = [], [], []
    step, predict = Fitter.step, Fitter.predict
    seed = SEEDS[0]
    ref = System('no_sense', seed, tiny['manifest'], tiny['vectors'])

    def trace_step(self, indices):
        if len(steps) % 2 == 0:
            assert self.omit == ref.omit
            for lang in LANGS:
                expected = ref.parts['enc_'+lang].state_dict()
                assert all(torch.equal(expected[k], v) for k, v in self.encoders[lang].state_dict().items())
        steps.append(indices.tolist())
        step(self, indices)

    def trace_predict(self, indices, predictions, progress):
        held.append(indices.tolist())
        predict(self, indices, predictions, progress)

    monkeypatch.setattr(Fitter, 'step', trace_step)
    monkeypatch.setattr(Fitter, 'predict', trace_predict)
    state = torch.get_rng_state()
    result = calibrate(tiny, seed, True, 'cpu', 2, lambda: beats.append(len(steps)))
    assert torch.equal(state, torch.get_rng_state())
    assert beats == [2, 4, 6]
    json.dumps(result['audit'], allow_nan=False)
    groups = tiny['groups']
    for k in range(3):
        train = [i for i, g in enumerate(groups) if fold(g) != k]
        assert steps[2*k] + steps[2*k+1] == (train * 32)[:32]
        assert held[k] == [i for i, g in enumerate(groups) if fold(g) == k]
    replay = calibrate(tiny, seed, True, 'cpu', 2, lambda: None)
    for lang in LANGS:
        counts = result[lang]['counts']
        assert torch.equal(counts, replay[lang]['counts'])
        assert counts.sum() == result['audit'][lang]['counts'] == 32 * 64
        assert result['audit'][lang]['errors'] > 0
        assert result['audit'][lang]['support'] > 0


def test_fail_closed(tiny):
    with pytest.raises(ValueError, match='budget'):
        calibrate(tiny, 1, False, 'cpu', 1, lambda: None)
    with pytest.raises(ValueError, match='lineage'):
        calibrate(dict(tiny, groups=tiny['groups'][::-1]), 1, False, 'cpu', 2, lambda: None)
