import pytest
import torch

from scripts import train_s18x as worker

pytestmark = pytest.mark.acceptance


def mock_train():
    stream = {}
    for side, length, events in [('p', 6, 7), ('q', 4, 1)]:
        for name, dims in zip(worker.NAMES, [(length,), (length, 8), (length,), (events, 8), (events, 8)], strict=True):
            # Poison every real label: neither pilot nor counter may use them.
            stream[f'{side}_{name}'] = torch.tensor(-7, dtype=torch.int16).expand(worker.STEPS, 16, *dims)
    return {k: stream.copy() for k in ('en1', 'en2', 'es1', 'es2')}


def test_shapes_and_streams():
    train = mock_train()
    worker.validate(train)
    train['es2']['p_tokens'] = train['es2']['p_tokens'][..., :-1]
    with pytest.raises(ValueError, match='shapes'):
        worker.validate(train)


def test_dummy_replay_and_work():
    torch.set_num_threads(1)
    train = mock_train()
    counts = worker.measure_flops(train)
    states, pilot = worker.rehearse(train, 'cpu', repeats=1)
    assert set(counts) == set(states) == {'A', 'B'}
    assert pilot['projected_seconds'] == pytest.approx(12 * worker.STEPS * sum(pilot['seconds_per_batch'].values()))
    assert pilot['required_seconds'] == 1.35 * pilot['projected_seconds'] + 2000
    for arm, step in worker.cutoffs(counts).items():
        assert 0 <= worker.STEPS * min(counts.values()) - step * counts[arm] < counts[arm]
        assert all(s['step'].item() == 1 for s in states[arm]['optim']['state'].values())


def test_seeds_and_matched_weights():
    torch.set_num_threads(1)
    batch = worker.dummy(mock_train(), 'cpu')
    a = worker.Trial(18001, 'es', 'A1', 'cpu', 1)
    b = worker.Trial(18101, 'en', 'B2', 'cpu', 2)
    assert (a.stream, b.stream) == ('es1', 'en2')
    assert torch.equal(next(a.model.parameters()), next(b.model.parameters()))
    for trial in (a, b):
        trial.step(batch, 1)
        assert (trial.matched is not None) == (trial is a)
        first = worker.weights(trial.model)
        trial.step(batch, 2)
        assert trial.flush(2, 2) > 0
        state = trial.state()
        assert set(state) == {'model', 'matched', 'optim'}
        expected = first if trial is a else state['model']
        assert all(torch.equal(v, expected[k]) for k, v in state['matched'].items())
        trial.total.fill_(float('nan'))
        with pytest.raises(ValueError, match='nonfinite'):
            trial.flush(2, 1)
