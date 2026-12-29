"""Synthetic CPU checks for the final-layer interventions."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scripts.ms8_recycle import CHANNELS, RANK, Intervention, loss, saliency

pytestmark = pytest.mark.unit
H, W = 12, 48
IDX = torch.arange(3, 40)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(H, W, bias=False)
        self.up_proj = nn.Linear(H, W, bias=False)
        self.down_proj = nn.Linear(W, H, bias=False)

    def intermediate(self, x):
        return F.silu(self.gate_proj(x)) * self.up_proj(x)

    def forward(self, x):
        return self.down_proj(self.intermediate(x))


@pytest.fixture
def batch():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(817)
        x = (torch.randn(35, H), torch.randn(35, H))
        yield MLP(), x, nn.LayerNorm(H), nn.Linear(H, 19), torch.randint(19, (35,))


def test_saliency_matches_per_token_dense_gradient(batch):
    base, x, norm, head, labels = batch
    h = base.intermediate(x[1])
    logits = head(norm(x[0] + base.down_proj(h)))
    (grad,) = torch.autograd.grad(F.cross_entropy(logits, labels, reduction="sum"), h)
    expected = (h * grad).abs().mean(0)
    sizes = []
    head.register_forward_hook(lambda m, args, output: sizes.append(len(output)))
    actual = saliency(*batch)
    assert sizes == [16, 16, 3]
    assert actual.dtype == torch.float32 and not actual.requires_grad
    torch.testing.assert_close(actual, expected)
    for module in (base, norm, head):
        assert all(p.grad is None for p in module.parameters())


def test_replacement_is_exactly_one_set_of_channels(batch):
    base, (_, z), *_ = batch
    target = Intervention(base, "target", IDX)
    ablate = Intervention(base, "ablate", IDX)
    assert ablate.train_state() == {}
    h = base.intermediate(z)
    h[:, IDX] = 0
    expected = base.down_proj(h)
    torch.testing.assert_close(ablate(z), expected)
    torch.testing.assert_close(target(z), expected)
    assert not torch.allclose(expected, base(z))
    # Restoring the original three slices must reproduce the unmasked result.
    with torch.no_grad():
        target.gate.copy_(base.gate_proj.weight[IDX])
        target.up.copy_(base.up_proj.weight[IDX])
        target.down.copy_(base.down_proj.weight[:, IDX])
    torch.testing.assert_close(target(z), base(z))


@pytest.mark.parametrize("arm", ["target", "random", "lora"])
def test_chunked_loss_gradients_and_updates(batch, arm):
    base, x, norm, head, labels = batch
    original = {k: p.detach().clone() for k, p in base.named_parameters()}
    model = Intervention(base, arm, IDX if arm == "target" else None)
    if arm == "lora":
        torch.testing.assert_close(model(x[1]), base(x[1]))
    params = [p for p in model.parameters() if p.requires_grad]
    count = 3 * RANK * (H + W) if arm == "lora" else 3 * CHANNELS * H
    assert sum(p.numel() for p in params) == count
    optimizer = torch.optim.SGD(params, lr=0.5)
    before = model(x[1]).detach()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        dense = F.cross_entropy(head(norm(x[0] + model(x[1]))), labels)
        reference = torch.autograd.grad(dense, params)
        sizes = []
        hook = head.register_forward_hook(
            lambda m, args, out, sizes=sizes: sizes.append(len(out))
        )
        reported = loss(model, x, norm, head, labels)
        assert all(p.grad is None for p in params)
        trained = loss(model, x, norm, head, labels, backward=True)
        hook.remove()
        assert sizes == [16, 16, 3] * 2
        for value in (reported, trained):
            assert not value.requires_grad
            torch.testing.assert_close(value, dense)
        for p, expected in zip(params, reference):
            torch.testing.assert_close(p.grad, expected, atol=1e-7, rtol=1e-4)
            if step:
                assert p.grad.norm() > 0
        if arm == "lora":
            for adapter in (model.gate, model.up, model.down):
                assert adapter.b.grad.norm() > 0
        optimizer.step()
    assert not torch.allclose(before, model(x[1]))
    for k, p in base.named_parameters():
        assert not p.requires_grad and p.grad is None
        assert torch.equal(original[k], p)
    assert all(p.grad is None for m in (head, norm) for p in m.parameters())


@pytest.mark.parametrize("arm", ["random", "lora"])
def test_fp16_base_and_strict_fp32_snapshot(batch, arm):
    base, x, norm, head, y = batch
    model = Intervention(base.half(), arm, seed=7)
    state = model.train_state()
    assert state.keys() == {k for k, p in model.named_parameters() if p.requires_grad}
    assert all(t.dtype == torch.float32 and not t.requires_grad for t in state.values())
    z = x[1].half()
    out = model(z)
    assert out.dtype == torch.float16
    loss(model, (x[0].half(), z), norm.half(), head.half(), y, backward=True)
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.parameters())
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.1)
    assert not torch.equal(out, model(z))
    key = next(iter(state))
    for bad in (
        {},
        dict(state, extra=z),
        {**state, key: z.float()},
        {**state, key: state[key].half()},
    ):
        with pytest.raises(ValueError):
            model.restore_train_state(bad)
    model.restore_train_state(state)
    torch.testing.assert_close(out, model(z))
    same = Intervention(base, arm, seed=7)
    if arm == "random":
        assert torch.equal(same.indices, model.indices)
    torch.testing.assert_close(same.train_state(), state)


def test_channel_constraints_and_qwen_budget(batch):
    assert 3 * CHANNELS * 5120 == 3 * RANK * (5120 + 13824) == 568320
    for invalid in (None, IDX[:-1], IDX * 0, IDX - 4, IDX + 9, IDX.float()):
        with pytest.raises(ValueError):
            Intervention(batch[0], "target", invalid)
