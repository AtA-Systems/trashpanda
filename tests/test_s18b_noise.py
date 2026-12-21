"""Synthetic CPU-only contracts for the 18B train-only channels."""
import io

import pytest
import torch

from scripts.s18b_noise import corrupt, fit_noise, fold

pytestmark = pytest.mark.unit


GROUPS = ['0', '5', '3', '0']
TRAINED = {0: {'5', '3'}, 1: {'0', '3'}, 2: {'0', '5'}}


def answers(*ids):
    return torch.tensor([[*ids, 1] + [0] * (4 - len(ids))] * 4)


def fit(gold, pred):
    return fit_noise(gold, pred, GROUPS, TRAINED, 10)


def test_sha_and_exact_coverage():
    assert list(map(fold, GROUPS)) == [0, 1, 2, 0]
    x = answers(2)
    for bad in ({0: {'5', '3'}, 1: {'0', '3'}}, {**TRAINED, 3: set()},
                {**TRAINED, 0: {'5', '3', '0'}}, {**TRAINED, 1: {'0'}},
                {**TRAINED, 2: {'0', '5', 'external'}}):
        with pytest.raises(ValueError):
            fit_noise(x, x, GROUPS, bad, 10)
    with pytest.raises(ValueError, match='nonempty'):
        fit_noise(x[:2], x[:2], GROUPS[:2], {0: {'5'}, 1: {'0'}, 2: {'0', '5'}}, 10)
    with pytest.raises(ValueError):
        fit_noise(x, x, GROUPS[:-1], TRAINED, 10)
    with pytest.raises(ValueError):
        fit(x, x[:-1])
    with pytest.raises(ValueError):
        fit(x, x.float())


def test_answer_length_is_predicted_not_supplied():
    short, long = answers(2), answers(2, 3, 4, 5)
    for source, target in ((short, long), (long, short), (short, short)):
        raw = target.clone()
        raw[raw == 0] = 9  # arbitrary predictions after EOS
        assert torch.equal(corrupt(source, fit(source, raw), 17), target)
    with pytest.raises(ValueError):
        corrupt(torch.zeros(4, 8, 8, dtype=torch.long), fit(short, short), 17)


@pytest.mark.parametrize('bad', [[2, 0, 1, 0, 0], [1, 0, 0, 0, 0], [2] * 5,
                                 [10, 1, 0, 0, 0], [-1, 1, 0, 0, 0]])
def test_invalid_answer_is_erased_not_repaired(bad):
    x, y = answers(3), torch.tensor([bad] * 4)
    assert not corrupt(x, fit(x, y), 0).any()
    with pytest.raises(ValueError):
        fit(y, x)


def test_field_controls_padding_insertion_and_predicate_erasure():
    x = torch.zeros(4, 8, 8, dtype=torch.long)
    x[:, :2, :3] = 2
    x[:, -1, :2] = 3
    pred = x.clone()
    pred[:, 0, :3] = torch.tensor([4, 5, 6])
    pred[:, 1, 0] = 1
    pred[:, 2, :2] = 7
    pred[:, -1, 1:4] = torch.tensor([1, 10, -2])
    expected = pred.clone()
    expected[:, 1] = 0
    expected[:, -1, 1:] = 0
    assert torch.equal(corrupt(x, fit(x, pred), 1), expected)
    identity = fit(x, x)
    assert torch.equal(corrupt(x, identity, 1), x)
    x[:, 0, 0] = 8  # no calibration support: erase, don't copy clean
    assert not corrupt(x, identity, 1)[:, 0].any()


def test_empirical_replay_and_matched_control_draws():
    x = answers(2)
    pred = answers(3)
    pred[0, 0] = 4
    noise = fit(x, pred)
    assert noise['counts'][0, 2, 3:5].tolist() == [3, 1]
    stream = io.BytesIO()
    torch.save(noise, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=True)
    batch = x.repeat(64, 1)
    state = torch.random.get_rng_state()
    out = corrupt(batch, restored, 123)
    assert out.device.type == 'cpu' and out.dtype == torch.long
    assert torch.equal(out, corrupt(batch, noise, 123))
    assert torch.equal(out[:4], corrupt(x, noise, 123))
    assert not torch.equal(out, corrupt(batch, noise, 124))
    pred[:, 0] += 2
    paired = corrupt(batch, fit(x, pred), 123)
    assert torch.equal(out[:, 0] + 2, paired[:, 0])
    assert torch.equal(state, torch.random.get_rng_state())
