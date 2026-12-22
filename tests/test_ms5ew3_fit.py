"""Tiny CPU-only synthetic checks for the W3 update path."""
import copy
import json
import math

import pytest
import torch

from scripts import ms5ew3_fit as fit
from trashpanda.cognition.tool_core import ToolCore


META = dict(objects=[4], colors=[5], positive=6, conflict=7, missing=8)


def practice():
    rows = torch.zeros(3, 24, 72, dtype=torch.uint8)
    rows[:, :, 56:60] = torch.tensor([2, 3, 4, 5])
    rows[:, :, 69:72] = torch.tensor([4, 5, 8])
    rows[:, 8:16, 68] = 1
    rows[:, 8:16, 71] = 0
    rows[:, 16:, 64] = 2
    rows[1, :, :4] = torch.tensor([3, 2, 4, 5])
    rows[2, 16:, 64:68] = torch.tensor([1, 4, 5, 9])
    rows[2, 16:, 71] = 9
    return rows


def test_losses():
    rows = practice()[1].long()
    rows[:, 3] = 6  # object occurs twice, color once
    outputs = [torch.zeros(*shape, requires_grad=True) for shape in ((24, 2), (24, 2, 64), (24, 5, 12))]
    values = fit.losses(outputs, rows)
    assert values[8].item() == pytest.approx(math.log(2) + (math.log(32) + math.log(64)) / 2)
    assert values[0].item() == pytest.approx(math.log(2) + math.log(12))
    values.sum().backward()
    action, pointers, answer = [t.grad for t in outputs]
    assert action[8, 1] < 0 < action[0, 1]
    assert pointers[8, 0, 2] == pointers[8, 0, 58] < 0 and pointers[8, 1, 59] < 0
    assert not pointers[0].any() and not answer[8].any() and not answer[:, 2:].any()
    assert answer[0, 0, 8] == answer[0, 1, 1] < 0


def test_schedule():
    assert fit.rate(1) == fit.rate(50_000) == .0006
    assert .0006 > fit.rate(50_001) == fit.rate(51_000) > fit.rate(51_001)
    assert fit.rate(200_000) == .00006
    for step in (0, 200_001):
        with pytest.raises(ValueError):
            fit.rate(step)


def test_exact_continuation_and_isolation():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        models = {str(i): ToolCore() for i in range(3)}
        streams = dict.fromkeys(models)
        data = practice()
        initial = copy.deepcopy(models['0'])
        engine = fit.ParallelFit(models, streams, data, META)
        assert all(torch.equal(x, y) for x, y in zip(initial.parameters(), models['0'].parameters()))
        with pytest.raises(ValueError):
            fit.ParallelFit(dict.fromkeys(models, initial), streams, data, META)
        stats = engine.advance(0, 1)
        json.dumps(stats, allow_nan=False)
        assert stats['finite'] and stats['updates'] == 1 and len(stats['seeds']) == 3
        assert all(s['grad_norm'] > 0 for s in stats['seeds'].values())
        saved = engine.state_dict()
        boundary = copy.deepcopy(models)
        with pytest.raises(ValueError):
            engine.advance(0, 2)
        engine.advance(1, 3)
        restored = fit.ParallelFit(boundary, streams, data, META)
        restored.load_state_dict(saved)
        restored.advance(1, 3)
        fit._compare(engine, restored)
        single = fit.ParallelFit({'0': initial}, {'0': None}, data, META)
        single.advance(0, 1)
        single.advance(1, 3)
        fit._compare(single, engine)
        saved['optimizers']['0']['state'][0]['exp_avg'].fill_(float('nan'))
        with pytest.raises(FloatingPointError):
            restored.load_state_dict(saved)
    finally:
        torch.set_num_threads(old)
