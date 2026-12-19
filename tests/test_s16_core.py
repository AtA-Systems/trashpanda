"""Synthetic CPU parity for the fixed 16A graph path."""
import pytest
import torch

from scripts.s16_core import loss, make_core, run_core
from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Context, Slots
from trashpanda.cognition.runtime import unroll
from trashpanda.cognition.tasks import ANSWERS
from trashpanda.cognition.training import System, objective, pad_fields

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('width', [64, 128, 256, 512, 1024])
def test_research_dimensions(width):
    core, head = make_core(width, 16001, 'cpu')
    assert core.initial.shape == (32, width)
    assert core.block.ffn[0].out_features == 4 * width
    assert head.weight.shape == (len(ANSWERS), width)
    assert core.wire == resolve('latent-core-research').wire


@torch.random.fork_rng(devices=[])
def test_checked_core_parity():
    torch.set_num_threads(1)
    torch.manual_seed(16002)
    cfg = resolve('latent-core-research')
    vocab = ['<pad>', '<bos>', '<eos>', '<unk>']
    system = System(cfg, {'en': vocab, 'es': vocab}).requires_grad_(False)
    core, head = make_core(128, 16003, 'cpu')
    system.core, system.core_heads = core, head
    anchor = system.anchor
    rows = [dict(session='fixture', episode=str(i), as_of=0, records=[], expected_reads=[],
                 fields=[(1, i, 0, 0, 0, 0)] * (i + 1), answer=ANSWERS[i], states=list(ANSWERS[:n]))
            for i, n in enumerate((0, 3, 8))]
    slots = anchor.inputs(pad_fields([r['fields'] for r in rows], cfg.wire.input_slots))
    slots = Slots(slots.values.masked_fill(~slots.valid[..., None], 17), slots.valid)
    contexts = [Context(r['session'], r['episode'], r['as_of']) for r in rows]
    with torch.inference_mode():
        expected = unroll(core, cfg, slots, contexts, fixed_depth=8)
        answer, pooled, read = run_core(core, slots)
        torch.testing.assert_close(answer.values, expected.answer.values)
        torch.testing.assert_close(answer.valid, expected.answer.valid)
        torch.testing.assert_close(pooled, torch.stack([s.state.mean(1) for s in expected.steps], 1))
        torch.testing.assert_close(read, expected.steps[0].read)

    reference, _ = objective(system, 'core', rows, 8)
    reference.mean().backward()
    params = dict(system.named_parameters())
    grads = {name: p.grad for name, p in params.items() if p.requires_grad}
    system.zero_grad(set_to_none=True)
    states = torch.tensor([[ANSWERS.index(s) for s in r['states']] + [-1] * (8 - len(r['states'])) for r in rows])
    actual = loss(core, head, anchor, slots, torch.arange(len(rows)), states)
    torch.testing.assert_close(actual, reference.mean())
    actual.backward()
    for name, grad in grads.items():
        torch.testing.assert_close(params[name].grad, grad, msg=lambda detail: f'{name}: {detail}')
