"""Last-layer Qwen SwiGLU interventions on cached response positions."""

import torch
from torch import nn
from torch.nn import functional as F

CHANNELS = 37
RANK = 10
CHUNK = 16


def _activation(base, x):
    return F.silu(base.gate_proj(x)) * base.up_proj(x)


class _LoRA(nn.Module):
    def __init__(self, proj, rng):
        super().__init__()
        options = {"device": rng.device, "dtype": torch.float32}
        a = torch.randn(RANK, proj.in_features, generator=rng, **options)
        self.a = nn.Parameter(a / proj.in_features**0.5)
        self.b = nn.Parameter(torch.zeros(proj.out_features, RANK, **options))

    def forward(self, x):
        return F.linear(F.linear(x.float(), self.a), self.b)


class Intervention(nn.Module):
    """Replace selected channels (target/random), remove them, or adapt all projections."""

    def __init__(self, base, arm, indices=None, seed=42):
        super().__init__()
        if arm not in ("target", "random", "ablate", "lora"):
            raise ValueError(f"unknown intervention: {arm}")
        self.arm = arm
        self.base = base.requires_grad_(False)
        device = base.gate_proj.weight.device
        rng = torch.Generator(device=device).manual_seed(seed)
        width = base.gate_proj.out_features
        hidden = base.gate_proj.in_features
        if arm == "lora":
            if indices is not None:
                raise ValueError("LoRA uses no channel selection")
            self.gate = _LoRA(base.gate_proj, rng)
            self.up = _LoRA(base.up_proj, rng)
            self.down = _LoRA(base.down_proj, rng)
            return

        if arm == "random" and indices is None:
            indices = torch.randperm(
                width, generator=torch.Generator().manual_seed(seed)
            )[:CHANNELS]
        if indices is None:
            raise ValueError("missing channel selection")
        idx = torch.as_tensor(indices, device=device)
        if (
            idx.shape != (CHANNELS,)
            or idx.dtype not in (torch.int32, torch.int64)
            or idx.unique().numel() != CHANNELS
            or idx.min() < 0
            or idx.max() >= width
        ):
            raise ValueError(f"expected {CHANNELS} distinct in-range channel indices")
        self.register_buffer("indices", idx.long().clone())
        if arm == "ablate":
            return

        # E[||Wz||²] = ||W||_F² for standard normal z. Estimate each pretrained
        # RMS through the frozen operator, never reading packed NF4 as floats.
        def normal(*shape):
            return torch.randn(
                *shape, device=device, generator=rng, dtype=torch.float32
            )

        dtype = base.gate_proj.weight.dtype
        if not dtype.is_floating_point or hasattr(base.gate_proj, "compute_dtype"):
            dtype = torch.float16
        probe = normal(CHUNK, hidden).to(dtype)
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            for name in ("gate", "up"):
                proj = getattr(base, name + "_proj")
                rms = (proj(probe).float().square().mean() / hidden).sqrt()
                setattr(self, name, nn.Parameter(normal(CHANNELS, hidden) * rms))
        self.down = nn.Parameter(
            torch.zeros(hidden, CHANNELS, device=device, dtype=torch.float32)
        )

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            if self.arm == "lora":
                gate = self.base.gate_proj(x) + self.gate(x).to(x.dtype)
                up = self.base.up_proj(x) + self.up(x).to(x.dtype)
                h = F.silu(gate) * up
                # Frozen down_proj still propagates gradients to gate/up adapters.
                return self.base.down_proj(h) + self.down(h).to(x.dtype)

            h = _activation(self.base, x).index_fill(-1, self.indices, 0)
            out = self.base.down_proj(h)
            if self.arm == "ablate":
                return out
            z = x.float()
            replacement = F.silu(F.linear(z, self.gate)) * F.linear(z, self.up)
            return out + F.linear(replacement, self.down).to(out.dtype)

    def train_state(self):
        """Independent CPU snapshot, excluding base weights and channel selection."""
        return {
            k: p.detach().to("cpu", copy=True)
            for k, p in self.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def restore_train_state(self, state):
        params = {k: p for k, p in self.named_parameters() if p.requires_grad}
        if params.keys() != state.keys():
            raise ValueError("trainable keys do not match")
        for k, p in params.items():
            t = state[k]
            if (
                not isinstance(t, torch.Tensor)
                or t.shape != p.shape
                or t.dtype != p.dtype
            ):
                raise ValueError(f"incompatible trainable tensor: {k}")
        for k, p in params.items():
            p.copy_(state[k])


def _chunks(x, labels):
    residual, inputs = x
    if (
        inputs.ndim != 2
        or inputs.shape != residual.shape
        or not len(inputs)
        or labels.shape != (len(inputs),)
    ):
        raise ValueError(
            "expected two matching [T,H] tensors and nonempty aligned [T] labels"
        )
    for start in range(0, len(inputs), CHUNK):
        s = slice(start, start + CHUNK)
        yield residual[s].detach(), inputs[s].detach(), labels[s]


def _ce(residual, output, norm, head, labels):
    logits = head(norm(residual + output))
    return F.cross_entropy(logits.float(), labels, reduction="sum")


@torch.enable_grad()
def saliency(base, x, norm, head, labels):
    """Mean absolute tokenwise activation times gradient of that token's CE."""
    scores = x[1].new_zeros(base.gate_proj.out_features, dtype=torch.float32)
    for residual, inputs, y in _chunks(x, labels):
        h = _activation(base, inputs).detach().requires_grad_()
        ce = _ce(residual, base.down_proj(h), norm, head, y)
        (grad,) = torch.autograd.grad(ce, h)
        scores.add_((h.detach().float() * grad.float()).abs().sum(0))
    return scores / len(labels)


def loss(module, x, norm, head, labels, backward=False):
    """Detached mean CE; optionally accumulate into module trainables, never the head."""
    total = x[1].new_zeros((), dtype=torch.float32)
    params = [p for p in module.parameters() if p.requires_grad] if backward else []
    with torch.set_grad_enabled(backward):
        for residual, inputs, y in _chunks(x, labels):
            ce = _ce(residual, module(inputs), norm, head, y) / len(labels)
            if backward:
                ce.backward(inputs=params)
            total.add_(ce.detach())
    return total
