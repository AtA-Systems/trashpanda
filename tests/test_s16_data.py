"""16A test fixtures: no model artifacts or historical examples."""
from copy import deepcopy
from pathlib import Path
import random

import pytest
import torch
from trashpanda.cognition import tasks
from trashpanda.cognition.config import resolve

pytestmark = pytest.mark.unit


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import run_s16
    return run_s16


def test_isolation_and_edit_shape(worker):
    d = worker.data
    val, test, blocked = d.panels()
    assert len(blocked) == 640
    for group, pairs in test.items():
        for a, b in pairs:
            assert tasks.execute(a)[0] != tasks.execute(b)[0]
            assert d.facts([a]) == d.facts([b])
            if group == 'variables':
                assert len({v for _, _, v in a['instructions']}) == 2
            else:
                assert sum(dst == a['start'] for _, _, dst in a['edges']) == 1
                if group != 'one':
                    assert sum(int(k[1]) for k in {x[1] for x in a['edges']}) % 4 == 0
    for i in (0, 247, 9999):
        assert all(d.facts(q) not in blocked for q in d.batch(i, blocked))
    x = d.stream(5, 8, blocked)
    assert x.shape == (3, 16, 201)
    assert torch.equal(x[-1], d.stream(7, 8, blocked)[0])
    assert sorted(worker.MATCH.values())[-1] == worker.TARGET
    for w, n in worker.MATCH.items():
        assert n * worker.FLOPS[w] <= worker.TARGET * worker.FLOPS[64] < (n+1) * worker.FLOPS[w]


def test_reset_and_snapshot(worker):
    from s16_train import Fit
    torch.set_num_threads(1)
    anchor = worker.scoring.BankedAnchor(resolve('latent-core-research')).requires_grad_(False)
    fit = Fit(13100, 64, anchor, 8, 'cpu')
    rng = random.Random(124)
    pairs = [worker.data.draw(rng, g) for g in worker.data.GROUPS * 2]
    fit.buffer.copy_(worker.data.encode(pairs, True))
    original = worker.on_cpu(fit.core)
    fit.update()
    state = deepcopy(fit.snapshot())
    fit.update()
    expected = worker.on_cpu(fit.core)
    fit.reset()
    for k, v in fit.core.state_dict().items():
        assert torch.equal(v, original[k])
    fit.restore(state)
    fit.update()
    for k, v in fit.core.state_dict().items():
        assert torch.equal(v, expected[k])
    assert fit.opt.state[fit.core.initial]['step'].item() == 2
    assert worker.validate(fit, fit.buffer)['pairs'] == 8


def test_progress_rule(worker):
    rows = [dict(validation={'a': dict(loss=1., correct_pairs=100, pairs=128)}) for _ in range(8)]
    assert not worker.improving(rows)
    rows[-1]['validation']['a']['loss'] = .5
    assert worker.improving(rows)
