"""Additive rank-7 LoRA for all MLP projections of a frozen FP32 Qwen2.

Use eager execution without autocast or checkpointing. Construct on a pristine
base before forward; step or restore only between graphs. The caller supplies
an exact base revision identifier. Closing removes adapters but leaves the
base frozen.
"""

from math import isfinite, sqrt

import torch
from torch import nn
from torch.nn import functional as F

from .ms8_dense_edit import _finite, _matches


def _adapter(a, b):
    def add(module, args, output):
        # alpha / rank = 7 / 7; no dropout.
        return output + F.linear(F.linear(args[0], a), b)

    return add


class LoRA:
    """Train external A and B matrices; use loss.backward() then step()."""

    def __init__(self, model, *, base_id, lr=5e-5, shape=(24, 896, 4864)):
        layers = getattr(getattr(model, 'model', model), 'layers', ())
        if (not isinstance(shape, (tuple, list)) or len(shape) != 3
                or any(type(n) is not int or n <= 0 for n in shape)
                or len(layers) != shape[0] or type(base_id) is not str or not base_id):
            raise ValueError('expected matching shape and nonempty base_id')
        if type(lr) not in (float, int) or not isfinite(lr) or lr < 0:
            raise ValueError('invalid AdamW learning rate')
        _, hidden, width = shape
        first = next(model.parameters(), None)
        if first is None:
            raise ValueError('expected model parameters')
        device = first.device
        if device.type not in ('cpu', 'cuda') or any(
                t.device != device or (t.is_floating_point() and t.dtype != torch.float32)
                or t.is_complex() for t in (*model.parameters(), *model.buffers())):
            raise ValueError('expected one CPU or CUDA device and FP32 model')
        self._spec = (base_id, tuple(shape), lr, 0.01)
        generator = torch.Generator(device=device).manual_seed(42)
        self._parts = {}
        hooks = {}
        for i, layer in enumerate(layers):
            for name in ('gate_proj', 'up_proj', 'down_proj'):
                linear = getattr(getattr(layer, 'mlp', None), name, None)
                out_dim, in_dim = (hidden, width) if name == 'down_proj' else (width, hidden)
                if (not isinstance(linear, nn.Linear) or linear in hooks
                        or linear.weight.shape != (out_dim, in_dim)
                        or linear.weight.dtype != torch.float32 or linear.weight.device != device):
                    raise ValueError(f'expected distinct FP32 linear {i}.{name} {(out_dim, in_dim)}')
                a = nn.Parameter(linear.weight.new_empty(7, in_dim))
                b = nn.Parameter(linear.weight.new_zeros(out_dim, 7))
                nn.init.kaiming_uniform_(a, a=sqrt(5), generator=generator)
                self._parts[i, name, 'A'] = a
                self._parts[i, name, 'B'] = b
                hooks[linear] = _adapter(a, b)
        self.masters = tuple(self._parts.values())
        self._optimizer = torch.optim.AdamW(self.masters, lr=lr, weight_decay=0.01,
                                            foreach=False, fused=False, capturable=False)
        model.requires_grad_(False)
        model.zero_grad(set_to_none=True)
        self._handles = [m.register_forward_hook(hook) for m, hook in hooks.items()]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Remove hooks, restoring the original forward pass."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _ready(self, *, clean=True):
        if not self._handles:
            raise RuntimeError('adapter closed')
        if clean and any(p.grad is not None for p in self.masters):
            raise RuntimeError('finish or discard pending gradients first')

    def zero_grad(self):
        """Discard accumulated adapter gradients."""
        self._optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, max_grad_norm=1.0):
        """Clip accumulated gradients globally and apply one atomic AdamW update."""
        self._ready(clean=False)
        try:
            if (type(max_grad_norm) not in (int, float)
                    or not isfinite(max_grad_norm) or max_grad_norm <= 0):
                raise ValueError('expected a finite positive max_grad_norm')
            if any(p.grad is None for p in self.masters):
                raise RuntimeError('missing adapter gradients')
            norm = nn.utils.clip_grad_norm_(self.masters, max_grad_norm, foreach=False)
            if not norm.isfinite():
                raise FloatingPointError('nonfinite adapter gradient norm')

            # Finite gradients can overflow the second moment. Keep rollback
            # copies on-device until the entire update has been validated.
            state = self._optimizer.state
            previous = {p: p.detach().clone() for p in self.masters}
            saved = {p: {k: t.clone() for k, t in s.items()} for p, s in state.items()}
            try:
                self._optimizer.step()
                # FP32 step counters stop advancing at 2**24.
                if any(not 1 <= state[p]['step'].item() < 2**24 for p in self.masters):
                    raise FloatingPointError('invalid AdamW step counter')
                if not _finite(t for p in self.masters for t in
                               (p, state[p]['exp_avg'], state[p]['exp_avg_sq'])):
                    raise FloatingPointError('nonfinite AdamW update')
            except Exception:
                for p, value in previous.items():
                    p.copy_(value)
                state.clear()
                state.update(saved)
                raise
        finally:
            self.zero_grad()

    def state_dict(self):
        """Return an independent CPU snapshot between steps."""
        self._ready()
        records = {}
        for key, master in self._parts.items():
            state = self._optimizer.state.get(master, {})
            records[key] = {k: t.detach().to('cpu', copy=True)
                            for k, t in {'value': master, **state}.items()}
        return {'version': 1, 'spec': self._spec, 'records': records}

    def load_state_dict(self, snapshot):
        """Validate all values and AdamW buffers before changing any weights."""
        self._ready()
        if (not isinstance(snapshot, dict) or set(snapshot) != {'version', 'spec', 'records'}
                or type(snapshot['version']) is not int or snapshot['version'] != 1
                or not _matches(snapshot['spec'], self._spec)
                or not isinstance(snapshot.get('records'), dict)
                or snapshot['records'].keys() != self._parts.keys()
                or any(type(key) is not tuple or type(key[0]) is not int
                       or type(key[1]) is not str or type(key[2]) is not str
                       for key in snapshot['records'])):
            raise ValueError('incompatible checkpoint or adapter keys')
        staged = []
        steps = set()
        for key, master in self._parts.items():
            record = snapshot['records'][key]
            if not isinstance(record, dict) or set(record) not in (
                    {'value'}, {'value', 'step', 'exp_avg', 'exp_avg_sq'}):
                raise ValueError('invalid AdamW fields')
            buffers = {}
            for name, t in record.items():
                expected = () if name == 'step' else master.shape
                if (not isinstance(t, torch.Tensor) or not t.is_cpu or t.layout != torch.strided
                        or t.dtype != torch.float32 or t.shape != expected or not t.isfinite().all()
                        or (name == 'step' and (not 1 <= t.item() < 2**24 or not t.item().is_integer()))
                        or (name == 'exp_avg_sq' and (t < 0).any())):
                    raise ValueError(f'invalid checkpoint tensor: {name}')
                device = 'cpu' if name == 'step' else master.device
                buffers[name] = t.detach().to(device, copy=True)
            steps.add(buffers['step'].item() if 'step' in buffers else 0)
            staged.append((master, buffers.pop('value'), buffers))
        if len(steps) != 1:
            raise ValueError('inconsistent AdamW steps')
        self._optimizer.state.clear()
        for master, value, buffers in staged:
            master.detach().copy_(value)
            if buffers:
                self._optimizer.state[master] = buffers
