"""CPU-only synthetic fixtures for the paired 18B2 readers."""
import pytest
import torch

from scripts.s18b2_model import Encoder, loss
from scripts.s18b2_route import POLARITY, route

pytestmark = pytest.mark.acceptance


def fixture(query):
    tokens = torch.tensor([[1, 13, 23, 2, 0], [1, 34, 45, 53, 2]])
    starts = torch.zeros_like(tokens)
    starts[:, 1:3] = 1
    units = torch.zeros(*tokens.shape, 8, dtype=torch.long)
    units[:, 1, 0] = 7
    units[:, 2, 1] = 9
    fields = torch.zeros(2, 1 if query else 7, 8, dtype=torch.long)
    links = torch.full_like(fields, tokens.size(1))
    fields[:, 0, :2] = torch.tensor([7, 9])
    links[:, 0, :2] = torch.tensor([1, 2])
    if not query:
        fields[:, 0, POLARITY] = 2
        links[:, 0, POLARITY] += 1
    return tokens, units, starts, links, fields, query


def test_paired_initialization():
    rng = torch.get_rng_state()
    a, b = Encoder(False, 18001), Encoder(True, 18001)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(a.state_dict()[k], v) for k, v in b.state_dict().items())
    assert not torch.equal(a.token.weight, Encoder(False, 18002).token.weight)
    counts = [sum(p.numel() for p in model.parameters() if p.requires_grad) for model in (a, b)]
    assert counts == [478857, 467411]
    assert max(counts) < 1.05 * min(counts)


@pytest.mark.parametrize('composed', [False, True])
def test_train_and_field_gradient_path(composed):
    model = Encoder(composed, 18001)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006)
    losses = []
    for query in (False, True):
        data = fixture(query)
        out = model(data[0], query)
        grads = torch.autograd.grad(out['fields'][0, 0, 0, 7],
                                    (model.start.weight, model.unit.weight, model.pointer.weight),
                                    retain_graph=True, allow_unused=True)
        for grad in grads:
            if composed:
                assert grad is not None and grad.abs().sum() > 0
            else:
                assert grad is None
        losses.append(loss(out, *data))
    objective = sum(losses) / 2
    assert objective.ndim == 0 and torch.isfinite(objective)
    objective.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    before = model.unit.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.unit.weight)


@pytest.mark.parametrize('query', [False, True])
@pytest.mark.parametrize('composed', [False, True])
@torch.inference_mode()
def test_raw_replay_masks_and_hard_links(composed, query):
    tokens, _, _, links, fields, _ = fixture(query)
    model = Encoder(composed, 18002).eval()
    soft = model(tokens, query)
    hard = model(tokens, query, hard=True)
    assert soft['fields'].shape == (*fields.shape, 118)
    assert soft['units'].shape == (*tokens.shape, 8, 118)
    assert soft['starts'].shape == tokens.shape
    assert soft['links'].shape == (*links.shape, tokens.size(1) + 2)
    assert torch.equal(soft['fields'], model(tokens, query)['fields'])
    for out in (soft, hard):
        for name in ('links', 'fields', 'units'):
            total = out[name].sum(-1)
            torch.testing.assert_close(total, torch.ones_like(total))
        assert not out['links'][..., :-2].masked_select((tokens <= 2)[:, None, None]).any()
        allowed = torch.zeros_like(links, dtype=torch.bool)
        allowed[..., POLARITY] = not query
        assert torch.equal(out['links'][..., -1].gt(0) & ~allowed, torch.zeros_like(allowed))
        if composed:
            expected, _ = route(tokens, out['units'], out['starts'], out['link_logits'],
                                plus=2, query=query, hard=out is hard)
            assert torch.equal(out['fields'], expected)
    assert torch.equal(hard['links'], hard['links'].round())
    assert not hard['links'][..., :-2].masked_select((hard['starts'] < .5)[:, None, None]).any()
    if not composed:
        assert torch.equal(soft['fields'], hard['fields'])


@torch.no_grad()
def test_eligibility_and_pre_gate_link_loss():
    data = fixture(False)
    out = Encoder(True, 18003)(data[0], False)
    original = loss(out, *data)
    out['start_logits'][0, [0, 3, 4]] = 100
    out['unit_logits'][0, [0, 3, 4], :, 5] = 100
    out['link_logits'][:, 1:, 1:, 1] = 100
    out['fields'][:, 1:, 1:, 0] = 0
    assert torch.equal(original, loss(out, *data))
    # Non-start content competes even for a real event's NULL role.
    out['link_logits'][1, 0, 3, 3] = 100
    assert loss(out, *data) > original
    out['fields'][:, 1:, 0, 0] = 0
    assert loss(out, *data) > original + 10
