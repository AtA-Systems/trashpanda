from dataclasses import replace
import signal

import pytest
import torch

from trashpanda.cognition.config import Config, STAGES
from trashpanda.cognition.data import load, prepare
from trashpanda.cognition.objectives import expected_steps, halt_targets
from trashpanda.cognition.training import Trainer
from trashpanda.train import backward_microbatch, commit_optimizer_update

pytestmark = pytest.mark.unit


@pytest.fixture
def prepared(tmp_path):
    torch.set_num_threads(1)
    cfg = Config()
    prepare(tmp_path / 'data', cfg)
    _, vocab, data = load(tmp_path / 'data')
    return cfg, vocab, data


def test_each_update_obeys_freeze_plan_and_counters(prepared):
    trainer = Trainer(*prepared)
    for stage, prefixes in STAGES.items():
        before = {k: v.detach().clone() for k, v in trainer.system.named_parameters()}
        trainer.step()
        for k, value in trainer.system.named_parameters():
            intended = any(k.startswith(p + '.') for p in prefixes)
            assert value.requires_grad == intended
            if not intended:
                assert torch.equal(before[k], value), (stage, k)
        trainer.advance()
    assert trainer.stage is None
    assert trainer.counters.updates == len(STAGES)
    assert trainer.counters.examples == 4 * len(STAGES)
    assert trainer.counters.linguistic_tokens > 0 and trainer.counters.iterations > 0
    assert not trainer.counters.writes


def test_accumulation_and_boundary_signal(prepared, monkeypatch):
    cfg, vocab, data = prepared
    split, full = Trainer(cfg, vocab, data), Trainer(replace(cfg, microbatch=4), vocab, data)
    split.step()
    full.step()
    for a, b in zip(split.system.parameters(), full.system.parameters()):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=5e-7)
    called = []
    step = split.step
    def interrupted():
        signal.raise_signal(signal.SIGTERM)
        step()
    monkeypatch.setattr(split, 'step', interrupted)
    split.run(lambda t: called.append((t.stage, t.update)))
    assert called == [('anchor', 2)]


def test_nonfinite_and_halting_math():
    p = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([p])
    with pytest.raises(FloatingPointError):
        backward_microbatch(p.sum() * float('nan'), 1.)
    p.grad = torch.full_like(p, float('inf'))
    with pytest.raises(FloatingPointError):
        commit_optimizer_update(optimizer, [p], 1.)
    assert p.item() == 1 and not optimizer.state
    assert halt_targets(torch.tensor([[True, False, True], [True, True, False]])).tolist() == [[False, False, True], [False, False, False]]
    assert expected_steps(torch.full((1, 3), .5)).item() == 1.75
