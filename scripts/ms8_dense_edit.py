"""Single-device CPU or CUDA FP32 coordinate edits for a frozen Qwen2 decoder or causal LM.

Construct once on a pristine base, before forward. Use ordinary loss.backward(),
then step() (which clears gradients). Multiple backwards accumulate until step.
Use eager execution without autocast, checkpointing, or concurrent forwards.
Only the editor may modify the base. Do not step or restore with a live graph.
"""

from contextlib import contextmanager
from math import isfinite

import torch
from torch import nn


def _matches(value, expected):
    """Compare checkpoint metadata without coercing booleans or tensors."""
    if type(value) is not type(expected):
        return False
    if isinstance(expected, tuple):
        return len(value) == len(expected) and all(
            _matches(a, b) for a, b in zip(value, expected))
    return value == expected


def _finite(tensors):
    # One host synchronization per check, not per projection.
    return bool(torch.stack([t.detach().isfinite().all() for t in tensors]).all())


class _Slice:
    """Store both rows and transposed columns as [selected, hidden]."""

    def __init__(self, linear, indices, down):
        self.down = down
        self.indices = indices
        self.weight = linear.weight.detach()
        if down:
            self.weight = self.weight.T
        self.master = nn.Parameter(self.weight.index_select(0, indices))

    def write(self, values):
        self.weight.index_copy_(0, self.indices, values.detach())

    def hook(self, module, args, output):
        if not torch.is_grad_enabled():
            return
        # Start autograd at the first edited projections if the prefix is frozen.
        # Never detach the output: earlier edits need the full input derivative.
        if not output.requires_grad:
            output.requires_grad_()
        x = args[0].detach()
        if self.down:
            x = x.index_select(-1, self.indices)
        x = x.reshape(-1, x.size(-1))

        def collect(grad):
            dy = grad.detach()
            if not self.down:
                dy = dy.index_select(-1, self.indices)
            dy = dy.reshape(-1, dy.size(-1))
            update = x.T @ dy if self.down else dy.T @ x
            if self.master.grad is None:
                self.master.grad = update
            else:
                self.master.grad.add_(update)

        output.register_hook(collect)


class DenseEdit:
    """Edit {layer_index: [intermediate_indices]} in existing Qwen2 weights.

    shape is (layers, hidden, intermediate); override for small fixtures.
    base_id identifies the exact starting revision for checkpoint compatibility;
    the caller is responsible for its accuracy. Freezes all model parameters,
    including after close(). Use as a context manager to remove hooks on exit.
    """

    def __init__(self, model, selection, *, base_id, lr=1e-3, weight_decay=0.01,
                 shape=(24, 896, 4864)):
        layers = getattr(model, 'model', model).layers
        depth, hidden, width = shape
        if len(layers) != depth or not selection or not isinstance(base_id, str) or not base_id:
            raise ValueError('expected matching depth, nonempty selection and base_id')
        if not all(type(v) in (float, int) and isfinite(v) and v >= 0 for v in (lr, weight_decay)):
            raise ValueError('invalid AdamW settings')
        if any(type(i) is not int or not 0 <= i < depth for i in selection):
            raise ValueError('invalid layer')
        device = next(model.parameters()).device
        if device.type not in ('cpu', 'cuda') or any(
                t.device != device or (t.is_floating_point() and t.dtype != torch.float32)
                or t.is_complex() for t in (*model.parameters(), *model.buffers())):
            raise ValueError('expected one CPU or CUDA device and FP32 model')
        self._spec = (base_id, tuple(shape), lr, weight_decay)
        self._parts = {}
        modules = []
        for i in sorted(selection):
            ids = tuple(selection[i])
            if (not ids or any(type(j) is not int or not 0 <= j < width for j in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError('expected unique, in-range intermediate indices')
            ids = tuple(sorted(ids))
            indices = torch.tensor(ids, dtype=torch.long, device=device)
            for name in ('gate_proj', 'up_proj', 'down_proj'):
                linear = getattr(layers[i].mlp, name)
                down = name == 'down_proj'
                expected = (hidden, width) if down else (width, hidden)
                if (not isinstance(linear, nn.Linear) or linear.weight.shape != expected
                        or linear.weight.dtype != torch.float32 or linear.weight.device != device):
                    raise ValueError(f'expected FP32 linear {i}.{name} {expected}')
                self._parts[i, name, ids] = _Slice(linear, indices, down)
                modules.append(linear)
        self.masters = tuple(p.master for p in self._parts.values())
        if not _finite(self.masters):
            raise ValueError('nonfinite selected weights')
        self._optimizer = torch.optim.AdamW(self.masters, lr=lr, weight_decay=weight_decay,
                                            foreach=False, fused=False, capturable=False)
        model.requires_grad_(False)
        model.zero_grad(set_to_none=True)
        self._ablated = False
        self._handles = [m.register_forward_hook(p.hook)
                         for m, p in zip(modules, self._parts.values())]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Remove hooks, leaving the last written weights in place."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _ready(self, *, clean=True):
        if not self._handles or self._ablated:
            raise RuntimeError('editor closed or ablated')
        if clean and any(p.grad is not None for p in self.masters):
            raise RuntimeError('finish or discard pending gradients first')

    def zero_grad(self):
        """Discard accumulated selected gradients."""
        self._optimizer.zero_grad(set_to_none=True)

    def _write(self):
        for part in self._parts.values():
            part.write(part.master)

    @torch.no_grad()
    def step(self, *, max_grad_norm=None):
        """Optionally clip the global accumulated L2 norm, then apply AdamW.

        Require all selected projections to participate. Discard gradients on
        failed updates without publishing nonfinite weights or moments.
        """
        self._ready(clean=False)
        if max_grad_norm is not None and (type(max_grad_norm) not in (int, float)
                                         or not isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError('expected a finite positive max_grad_norm')
        try:
            grads = [p.grad for p in self.masters]
            if any(g is None for g in grads):
                raise RuntimeError('missing selected gradients')
            if not _finite(grads):
                raise FloatingPointError('nonfinite selected gradients')
            if max_grad_norm is not None:
                nn.utils.clip_grad_norm_(self.masters, max_grad_norm, error_if_nonfinite=True,
                                         foreach=False)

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
            self._write()
        finally:
            self.zero_grad()

    @contextmanager
    def ablate(self):
        """Temporarily zero all selected coordinates for no-grad evaluation."""
        self._ready()
        self._ablated = True
        try:
            with torch.no_grad():
                for part in self._parts.values():
                    part.write(torch.zeros_like(part.master))
                yield
        finally:
            self._write()
            self._ablated = False

    def state_dict(self):
        """Return an independent CPU snapshot between steps."""
        self._ready()
        records = {}
        for key, part in self._parts.items():
            state = self._optimizer.state.get(part.master, {})
            records[key] = {k: t.detach().to('cpu', copy=True)
                            for k, t in {'value': part.master, **state}.items()}
        return {'version': 1, 'spec': self._spec, 'records': records}

    def load_state_dict(self, snapshot):
        """Validate all values and AdamW buffers before changing any weights."""
        self._ready()
        if (not isinstance(snapshot, dict) or set(snapshot) != {'version', 'spec', 'records'}
                or type(snapshot['version']) is not int or snapshot['version'] != 1
                or not _matches(snapshot['spec'], self._spec)
                or not isinstance(snapshot.get('records'), dict)
                or snapshot['records'].keys() != self._parts.keys()
                or any(type(i) is not int or type(name) is not str
                       or any(type(j) is not int for j in ids)
                       for i, name, ids in snapshot['records'])):
            raise ValueError('incompatible checkpoint or selection')
        staged = []
        steps = set()
        for key, part in self._parts.items():
            record = snapshot['records'][key]
            if not isinstance(record, dict) or set(record) not in (
                    {'value'}, {'value', 'step', 'exp_avg', 'exp_avg_sq'}):
                raise ValueError('invalid AdamW fields')
            buffers = {}
            for name, t in record.items():
                expected = () if name == 'step' else part.master.shape
                if (not isinstance(t, torch.Tensor) or not t.is_cpu or t.layout != torch.strided
                        or t.dtype != torch.float32 or t.shape != expected or not t.isfinite().all()
                        or (name == 'step' and (not 1 <= t.item() < 2**24 or not t.item().is_integer()))
                        or (name == 'exp_avg_sq' and (t < 0).any())):
                    raise ValueError(f'invalid checkpoint tensor: {name}')
                device = 'cpu' if name == 'step' else part.master.device
                buffers[name] = t.detach().to(device, copy=True)
            steps.add(buffers['step'].item() if 'step' in buffers else 0)
            staged.append((part.master, buffers.pop('value'), buffers))
        if len(steps) != 1:
            raise ValueError('inconsistent AdamW steps')
        self._optimizer.state.clear()
        for master, value, buffers in staged:
            master.detach().copy_(value)
            if buffers:
                self._optimizer.state[master] = buffers
        self._write()
