"""Physical scalar edits from zero or verified stock. Use eager FP32 without autocast."""

import hashlib
from math import isfinite

import torch
from torch import nn

from .ms8_dense_edit import DenseEdit
from .ms8_prune58 import Pruner


def spec(ids, base_id, lr=1e-5, weight_decay=0.01):
    """Checkpoint identity using the same little-endian mask digest as eval61."""
    if (not isinstance(ids, torch.Tensor) or not ids.is_cpu or ids.dtype != torch.long
            or ids.ndim != 1 or not ids.numel() or ids[0] < 0
            or (ids[1:] <= ids[:-1]).any()):
        raise ValueError('expected strictly increasing nonnegative CPU int64 IDs')
    if not isinstance(base_id, str) or not base_id:
        raise ValueError('expected nonempty base_id')
    if not all(type(v) in (float, int) and isfinite(v) and v >= 0 for v in (lr, weight_decay)):
        raise ValueError('invalid AdamW settings')
    digest = hashlib.sha256(ids.numpy().astype('<i8', copy=False).tobytes()).hexdigest()
    return base_id, digest, lr, weight_decay


class _Scalars:
    def __init__(self, weight, indices):
        # A view is essential: flattening a strided weight could silently copy it.
        self.weight = weight.detach().view(-1)
        self.indices = indices.to(weight.device)
        self.master = nn.Parameter(self.weight.index_select(0, self.indices))

    def write(self, values):
        self.weight.index_copy_(0, self.indices, values.detach())

    def hook(self, module, args, output):
        if not torch.is_grad_enabled():
            return
        if not output.requires_grad:
            output.requires_grad_()
        x = args[0].detach().reshape(-1, args[0].size(-1))

        def collect(grad):
            dy = grad.detach().reshape(-1, grad.size(-1))
            update = (dy.T @ x).flatten().index_select(0, self.indices)
            if self.master.grad is None:
                self.master.grad = update
            else:
                self.master.grad.add_(update)

        output.register_hook(collect)


class ScalarEdit(DenseEdit):
    """Require zeroed coordinates unless the caller pins original FP32 bytes."""

    def __init__(self, model, ids, *, base_id, lr=1e-5, weight_decay=0.01,
                 stock_sha256=None):
        self._spec = spec(ids, base_id, lr, weight_decay)
        pruner = Pruner(model)
        groups = pruner._groups(ids)
        device = next(model.parameters()).device
        if device.type not in ('cpu', 'cuda') or any(
                t.device != device or (t.is_floating_point() and t.dtype != torch.float32)
                or t.is_complex() for t in (*model.parameters(), *model.buffers())):
            raise ValueError('expected one CPU or CUDA device and FP32 model')

        self._parts = {}
        modules = []
        for ordinal, (name, weight) in enumerate(pruner.weights.items()):
            if name not in groups:
                continue
            linear = model.get_submodule(name.removesuffix('.weight'))
            if not isinstance(linear, nn.Linear) or not weight.is_contiguous():
                raise ValueError(f'expected contiguous linear weight: {name}')
            _, row, col = groups[name]
            self._parts[ordinal, name, ()] = _Scalars(weight, row * weight.size(1) + col)
            modules.append(linear)
        self.masters = tuple(p.master for p in self._parts.values())
        if stock_sha256 is None:
            if torch.stack([p.detach().ne(0).any() for p in self.masters]).any():
                raise ValueError('selected weights must already be zero')
        else:
            values = torch.cat([p.detach() for p in self.masters]).cpu()
            if (not torch.isfinite(values).all() or (values == 0).any()
                    or hashlib.sha256(values.numpy().tobytes()).hexdigest() != stock_sha256):
                raise ValueError('stock selection mismatch')
        self._optimizer = torch.optim.AdamW(self.masters, lr=lr, weight_decay=weight_decay,
                                            foreach=False, fused=False, capturable=False)
        model.requires_grad_(False)
        model.zero_grad(set_to_none=True)
        self._ablated = False
        self._handles = [m.register_forward_hook(p.hook)
                         for m, p in zip(modules, self._parts.values())]
