"""CPU contracts for the independent 18B neural modules; no fitting."""
import pytest
import torch
from torch.nn import functional as F

from scripts.s18b_model import Core, Decoder, Encoder
from trashpanda.cognition.interfaces import Slots

pytestmark = pytest.mark.acceptance


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18001)
        yield


def events():
    ids = torch.randint(1, 20, (2, 8, 8))
    ids[0, -1, :2] = ids[0, 0, :2]
    ids[0, :, -1] = 0
    ids[0, 3:7] = 0
    ids[1] = 0
    fields = F.one_hot(ids, 128).float() * ids.ne(0).unsqueeze(-1)
    valid = ids.any(-1).repeat_interleave(4, dim=1)
    return Slots(fields.reshape(2, 32, 256), valid)


def answers():
    valid = torch.arange(32)[None, :] < torch.tensor([[4], [0]])
    return Slots(torch.randn(2, 32, 256).masked_fill(~valid.unsqueeze(-1), 0), valid)


def check_gradients(model, logits):
    assert logits.isfinite().all()
    logits.square().mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and param.grad.isfinite().all(), name
        assert param.grad.count_nonzero(), name


def test_shared_encoder_independent_calls_and_padding():
    model = Encoder(40, 20)
    text = torch.randint(1, 40, (2, 17))
    text[1] = 0
    facts = model(text, question=False)
    question = model(text[:, :6], question=True)
    assert facts.shape == (2, 7, 8, 20)
    assert question.shape == (2, 1, 8, 20)
    with torch.no_grad():
        torch.testing.assert_close(facts, model(F.pad(text, (0, 143)), False))
    check_gradients(model, torch.cat((facts, question), dim=1))


@pytest.mark.parametrize('equality', [False, True])
def test_core_invariant_to_record_order_not_role_order(equality):
    core = Core(20, equality=equality)
    wire = events()
    logits = core(wire)
    assert logits.shape == (2, 5, 20)
    check_gradients(core, logits)
    core.eval()
    with torch.no_grad():
        idx = torch.arange(32).view(8, 4)[[6, 2, 0, 5, 1, 4, 3, 7]].flatten()
        reordered = Slots(wire.values[:, idx], wire.valid[:, idx])
        torch.testing.assert_close(logits, core(reordered))
        swapped = wire.values.clone()
        swapped[:, 0] = swapped[:, 0].roll(128, -1)
        assert not torch.allclose(logits[0], core(Slots(swapped, wire.valid))[0])
        junk = torch.where(wire.valid.unsqueeze(-1), wire.values, torch.randn_like(wire.values))
        torch.testing.assert_close(logits, core(Slots(junk, wire.valid)))


def test_decoder_causal_and_no_skip_from_unused_payload():
    model = Decoder(40)
    wire = answers()
    prefix = torch.randint(1, 40, (2, 32))
    logits = model(wire, prefix)
    assert logits.shape == (2, 32, 40)
    check_gradients(model, logits)
    with torch.no_grad():
        torch.testing.assert_close(logits[:, :9], model(wire, prefix[:, :9]))
        junk = torch.randn_like(wire.values)
        junk[0, :4, :128] = wire.values[0, :4, :128]
        torch.testing.assert_close(logits, model(Slots(junk, wire.valid), prefix))
        # A real answer-unit edit must still reach the decoder.
        junk[0, 0, :128] = 0
        assert not torch.allclose(logits[0], model(Slots(junk, wire.valid), prefix)[0])


def test_greedy_stops_per_row_without_inventing_eos(monkeypatch):
    decoder = Decoder(10)
    wire = answers()

    def scripted(wire, prefix):
        assert prefix[:, 0].eq(1).all()
        ids = torch.tensor([[2, 4, 4], [5, 6, 2]])[:, :prefix.size(1)]
        return F.one_hot(ids, 10).float()

    monkeypatch.setattr(decoder, 'forward', scripted)
    assert decoder.decode(wire, 1, 2).tolist() == [[2, 0, 0], [5, 6, 2]]
    assert decoder.decode(wire, 1, 2, limit=2).tolist() == [[2, 0], [5, 6]]
