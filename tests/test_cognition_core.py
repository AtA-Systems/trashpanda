from dataclasses import replace

import pytest
import torch

from trashpanda.cognition.config import Config
from trashpanda.cognition.interfaces import Context, Retrieval, Slots, Step
from trashpanda.cognition.model import Core
from trashpanda.cognition.runtime import unroll

pytestmark = pytest.mark.unit


def test_shared_core_gradients_and_padding():
    cfg = Config()
    torch.set_num_threads(1)
    core = Core(cfg)
    contexts = [Context('s', 'e', 1)]
    inputs = Slots(torch.randn(1, 8, 32), torch.tensor([[True] * 4 + [False] * 4]))
    count = sum(p.numel() for p in core.parameters())
    for depth in (1, 2, 4, 8):
        result = unroll(core, cfg, inputs, contexts, fixed_depth=depth)
        first = result.steps[0].state
        gradient, = torch.autograd.grad(result.answer.values[0, 0, 0], first)
        assert gradient.isfinite().all() and gradient.abs().sum() > 0
        assert count == sum(p.numel() for p in core.parameters())
    perturbed = Slots(inputs.values.masked_fill(~inputs.valid[..., None], 999), inputs.valid)
    assert torch.equal(unroll(core, cfg, inputs, contexts, fixed_depth=2).answer.values,
                       unroll(core, cfg, perturbed, contexts, fixed_depth=2).answer.values)


def test_mixed_batch_finish_precedes_read_and_cap():
    cfg = replace(Config(), max_steps=2)
    inputs = Slots(torch.stack((torch.ones(8, 32), torch.zeros(8, 32))), torch.ones(2, 8, dtype=torch.bool))

    class Fake:
        def initialize(self, inputs):
            return torch.zeros_like(inputs.values)

        def step(self, state, inputs, memory):
            state = state + 1 + memory.valid.any(1)[:, None, None]
            return Step(state, Slots(state, inputs.valid), torch.ones(len(state), 32), torch.ones(len(state)),
                        inputs.values[:, 0, 0], torch.zeros(len(state), 32))

    class Memory:
        def retrieve(self, query, context):
            assert context.episode == 'b' and query.shape == (32,)
            return Retrieval(Slots(torch.ones(1, 16, 32), torch.ones(1, 16, dtype=torch.bool)), ('r',))

    result = unroll(Fake(), cfg, inputs, [Context('s', 'a', 1), Context('s', 'b', 1)], memory=Memory())
    a, b = result.episodes
    assert a.status == 'finished' and a.decisions == ('finish',) and a.reads == 0
    assert b.status == 'budget_exhausted' and b.decisions == ('read', 'exhaust') and b.record_ids == ('r',)
    assert result.answer.values[:, 0, 0].tolist() == [1., 3.]
